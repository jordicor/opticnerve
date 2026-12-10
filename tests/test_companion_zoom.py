import struct
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from opticnerve.companion.properties import status_topic, subscribe
from opticnerve.companion.remote import RemoteCamera, execute_command, validate_command
from opticnerve.companion.tools import CompanionTools
from opticnerve.companion.tracking import TrackingView
from opticnerve.companion.wifi import PocketWifi
from opticnerve.companion.zoom import LENS_UNITS, TOPICS, zoom_limit
from opticnerve.errors import ConfigError


class ZoomCamera(PocketWifi):
    def __init__(self):
        self._action_lock = threading.Lock()
        self._condition = threading.Condition()
        self._tracking_view = TrackingView()
        self._properties = {}
        self.position = LENS_UNITS
        self.resolution = 0x10
        self.mode = 1
        self.accept = True
        self.commands = []

    def _check(self):
        pass

    def status(self):
        return {"capture_mode": self.mode, "state_age_seconds": 0}

    def _lens(self):
        self._properties[TOPICS[0]] = time.monotonic(), b"\0" * 14 + struct.pack("<H", self.position)

    def _request(self, command_set, command_id, payload, receiver=1):
        self.commands.append((command_set, command_id, payload, receiver))
        if command_id == 0x99:
            self._lens()
            self._properties[TOPICS[1]] = time.monotonic(), bytes([self.resolution, 3])
        elif command_id == 0xB8:
            if self.accept:
                self.position = struct.unpack_from("<H", payload, 2)[0]
                self._lens()
        else:
            raise AssertionError("Zoom must not change the recording format or move the gimbal")
        return b"\0"


class ZoomTests(unittest.TestCase):
    def test_topic_wire_format_and_truncated_values(self):
        name = TOPICS[0].encode()
        self.assertEqual(
            subscribe(TOPICS[0]),
            b"\x02\x02\0\0\0\x6a\0\0\0\0\0" + struct.pack("<HH", len(name) + 6, len(name)) + name + b"\0" * 4,
        )
        data = b"\0" * 14 + struct.pack("<H", 434)
        rest = struct.pack("<H", len(name)) + name + b"\0" * 6 + struct.pack("<H", len(data)) + data
        payload = b"\x02\x06\0\0" + b"\0" * 7 + struct.pack("<H", len(rest)) + rest
        self.assertEqual(status_topic(payload), (TOPICS[0], data))
        self.assertIsNone(status_topic(b"\0"))
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            status_topic(payload[:-1])

    def test_native_zoom_reads_limits_confirms_and_invalidates_the_old_view(self):
        camera = ZoomCamera()
        state = execute_command(camera, "zoom", {})
        self.assertLessEqual(state.pop("state_age_seconds"), 1.5)
        self.assertEqual(state, {"factor": 1, "min_factor": 1, "max_factor": 2, "changed": False})
        view = camera._tracking_view.issue()
        self.assertEqual(camera.zoom(2)["factor"], 2)
        self.assertIn((2, 0xB8, bytes.fromhex("0a4eb201"), 1), camera.commands)
        with self.assertRaises(ConfigError):
            camera._tracking_view.require(view)
        writes = len([c for c in camera.commands if c[1] == 0xB8])
        self.assertFalse(camera.zoom(2)["changed"])
        with self.assertRaisesRegex(ConfigError, "limited to 2x"):
            camera.zoom(3)
        self.assertEqual(len([c for c in camera.commands if c[1] == 0xB8]), writes)
        for res, maximum in ((0x0A, 4), (0x2D, 3), (0x10, 2)):
            self.assertEqual(zoom_limit(1, res), maximum)
        for mode, res in ((0, 0x0A), (1, 255)):
            with self.assertRaises(ConfigError):
                zoom_limit(mode, res)

    def test_ack_without_requested_readback_does_not_claim_success_or_retry(self):
        camera = ZoomCamera()
        camera.accept = False
        camera._condition.wait = lambda timeout=None: False
        ticks = iter(i / 10 for i in range(200))
        with patch("opticnerve.companion.wifi.time.monotonic", side_effect=lambda: next(ticks)):
            with self.assertRaisesRegex(RuntimeError, "actual zoom may have changed"):
                camera.zoom(2)
        self.assertEqual(len([c for c in camera.commands if c[1] == 0xB8]), 1)

    def test_rpc_rejects_invalid_values_and_wrong_readback(self):
        for args in (
            {"factor": True},
            {"factor": None},
            {"factor": float("nan")},
            {"factor": 4.1},
            {"factor": 0.5},
            {"other": 2},
        ):
            with self.subTest(args=args), self.assertRaises(ConfigError):
                validate_command("zoom", args)
        camera = RemoteCamera(None, can_record=True, can_track=True, can_settings=True)
        reply = {"factor": 1, "min_factor": 1, "max_factor": 2, "changed": True, "service_ms": 0, "state_age_seconds": 0}
        with patch.object(camera, "_call", return_value=reply), self.assertRaisesRegex(RuntimeError, "did not confirm"):
            camera.zoom(2)

    def test_read_does_not_capture_but_a_changed_frame_can_be_shared(self):
        camera = SimpleNamespace(zoom=Mock(return_value={"factor": 1, "changed": False}))
        tools = CompanionTools(camera, "Pocket")
        look = Mock(return_value=b"new framing")
        self.assertIsNone(tools.run("camera_zoom", {}, vision="on-demand", look=look).image)
        look.assert_not_called()
        self.assertEqual(tools.run("camera_zoom", {"factor": 1}, vision="on-demand", look=look).image, b"new framing")
        camera.zoom.return_value = {"factor": 2, "changed": True}
        self.assertEqual(tools.run("camera_zoom", {"factor": 2}, vision="on-demand", look=look).image, b"new framing")
        camera.zoom.assert_called_with(2)

    def test_late_control_ack_cannot_make_old_zoom_reports_current(self):
        for factor, delayed_command in ((None, 0x99), (2, 0xB8)):
            camera = ZoomCamera()
            request = camera._request
            clock = [100.0]

            def late_ack(command_set, command_id, payload, receiver=1):
                result = request(command_set, command_id, payload, receiver)
                if command_id == delayed_command:
                    clock[0] += 4.8
                return result

            camera._request = late_ack
            with self.subTest(factor=factor), patch("opticnerve.companion.wifi.time.monotonic", side_effect=lambda: clock[0]):
                with self.assertRaisesRegex(RuntimeError, "stale"):
                    camera.zoom(factor)

    def test_a_repeated_position_does_not_confirm_a_one_unit_change(self):
        camera = ZoomCamera()
        request = camera._request

        def unchanged(command_set, command_id, payload, receiver=1):
            camera.accept = False
            result = request(command_set, command_id, payload, receiver)
            if command_id == 0xB8:
                camera._lens()
            return result

        camera._request = unchanged
        camera._condition.wait = lambda timeout=None: False
        ticks = iter(i / 10 for i in range(200))
        with patch("opticnerve.companion.wifi.time.monotonic", side_effect=lambda: next(ticks)):
            with self.assertRaisesRegex(RuntimeError, "did not confirm"):
                camera.zoom(1.005)

    def test_phone_adds_transit_to_the_zoom_report_age(self):
        camera = RemoteCamera(None, can_record=True, can_track=True, can_settings=True)
        reply = {"factor": 2, "min_factor": 1, "max_factor": 2, "changed": True, "service_ms": 0, "state_age_seconds": 1.4}
        with (
            patch.object(camera, "_call", return_value=reply),
            patch("opticnerve.companion.remote.time.monotonic", side_effect=[100, 100.2]),
            self.assertRaisesRegex(RuntimeError, "stale"),
        ):
            camera.zoom(2)

    def test_final_result_uses_the_latest_format_and_oldest_input_age(self):
        camera = ZoomCamera()
        camera.resolution = 0x0A
        request = camera._request
        clock = [100.0]

        def changed_format(command_set, command_id, payload, receiver=1):
            result = request(command_set, command_id, payload, receiver)
            if command_id == 0xB8:
                camera._properties[TOPICS[1]] = clock[0], bytes([0x10, 3])
            return result

        camera._request = changed_format
        with patch("opticnerve.companion.wifi.time.monotonic", side_effect=lambda: clock[0]):
            self.assertEqual(camera.zoom(2)["max_factor"], 2)
            with self.assertRaisesRegex(RuntimeError, "disagree"):
                camera.zoom(3)

        def older_format(command_set, command_id, payload, receiver=1):
            result = request(command_set, command_id, payload, receiver)
            camera._properties[TOPICS[1]] = clock[0] - 1.4, bytes([0x10, 3])
            return result

        camera._request = older_format
        camera.position = 2 * LENS_UNITS
        with patch("opticnerve.companion.wifi.time.monotonic", side_effect=lambda: clock[0]):
            reply = camera.zoom()
        self.assertAlmostEqual(reply["state_age_seconds"], 1.4)
        reply["service_ms"] = 0
        remote = RemoteCamera(None, can_record=True, can_track=True, can_settings=True)
        with (
            patch.object(remote, "_call", return_value=reply),
            patch("opticnerve.companion.remote.time.monotonic", side_effect=[100, 100.2]),
            self.assertRaisesRegex(RuntimeError, "stale"),
        ):
            remote.zoom()


if __name__ == "__main__":
    unittest.main()
