import struct
import threading
import time
import unittest
from unittest.mock import Mock, patch

from opticnerve.companion import settings
from opticnerve.companion.properties import status_topic, subscribe
from opticnerve.companion.remote import RemoteCamera, execute_command, validate_command
from opticnerve.companion.tools import CompanionTools
from opticnerve.companion.tracking import TrackingView
from opticnerve.companion.voice_confirmation import VoiceCommandPolicy, VoiceRequest
from opticnerve.companion.wifi import PocketWifi
from opticnerve.errors import ConfigError

from .helpers import phone_audio_state


def property_values():
    exposure = bytearray(22)
    exposure[6], exposure[7], exposure[15] = 0x0E, 4, 0x13
    struct.pack_into("<IH", exposure, 16, 400, 0x8032)
    return {
        "cam_video_param_v2": bytes([0x10, 2, 0, 0, 0, 0, 0, 0, 1]),
        "cam_image_effect": bytes([0, 0, 0x3D, 0, 6, 56]),
        "cam_expo_param": bytes(exposure),
        "cam_lens_state": bytes([0xB2]) + bytes(13) + struct.pack("<H", 217),
        "cam_sensor_aspect_ratio": b"\0",
    }


class SettingsCamera(PocketWifi):
    def __init__(self):
        self._action_lock = threading.Lock()
        self._condition = threading.Condition()
        self._properties = {}
        self.values = property_values()
        self.commands = []
        self._tracking_view = TrackingView()

    def _check(self):
        pass

    def status(self):
        return {"capture_mode": 1, "recording": False, "transitioning": False, "storing": False, "state_age_seconds": 0}

    def _request(self, command_set, command_id, payload=b"", receiver=1):
        self.commands.append((command_set, command_id))
        if command_set == 2 and command_id in (0x2B, 0x29):
            return b"\0\x05" if command_id == 0x2B else b"\0\x01\x32\x80\0"
        if (command_set, command_id, receiver) != (0, 0x99, 0x28):
            raise AssertionError("Reading settings must not write or capture")
        name = payload[15 : 15 + int.from_bytes(payload[13:15], "little")].decode()
        self._properties[name] = time.monotonic(), self.values[name]
        return b"\0"


class SettingsTests(unittest.TestCase):
    def test_pending_exposure_transition_does_not_query_the_old_shutter_mode(self):
        camera = SettingsCamera()
        result = camera._settings(exposure_mode="auto")
        self.assertEqual(result["exposure_mode"], "manual")
        self.assertIsNone(result["selected_shutter"])
        self.assertTrue(all(command == (0, 0x99) for command in camera.commands))

    def test_matching_selection_in_another_mode_is_not_confirmation(self):
        current = SettingsCamera().settings()
        self.assertTrue(settings.confirmed(current, "iso", "400"))
        self.assertFalse(settings.confirmed({**current, "capture_mode": 5}, "iso", "400"))
        self.assertFalse(settings.confirmed({**current, "exposure_mode": "auto", "selected_iso": "auto"}, "iso", "auto"))
        self.assertFalse(settings.confirmed(current, "ev_thirds", "-2"))

    def test_noop_and_rejected_setting_preserve_preview_and_pending_selection(self):
        camera = SettingsCamera()
        camera.routes_voice = True
        camera.command_audio = Mock(return_value=phone_audio_state())
        tools = CompanionTools(camera, "Mochi", command_policy=VoiceCommandPolicy(require_confirmation=False))
        pending = tools._approval = VoiceRequest.create("the tree", phone_audio_state(), tools.command_policy)
        with patch.object(tools.analysis, "clear") as clear:
            result = tools.run("camera_set_setting", {"setting": "color_profile", "value": "d_log_m"})
            self.assertFalse(result.result["changed"])
            with self.assertRaises(ConfigError):
                tools.run("camera_set_setting", {"setting": "ev_thirds", "value": "0"})
            clear.assert_not_called()
        self.assertIs(tools._approval, pending)
        camera.set_setting = Mock(return_value={"changed": True})
        with patch.object(tools.analysis, "clear") as clear:
            tools.run("camera_set_setting", {"setting": "color_profile", "value": "normal"})
            clear.assert_called_once()
        self.assertIsNone(tools._approval)

    def test_reading_uses_only_subscriptions_and_decodes_independent_color_and_exposure(self):
        camera = SettingsCamera()
        result = execute_command(camera, "settings", {})
        self.assertEqual(result["color_profile"], "d_log_m")
        self.assertEqual(result["white_balance"], {"mode": "manual", "kelvin": 5600})
        self.assertEqual((result["iso"], result["shutter"], result["shutter_seconds"]), (400, "1/50", 0.02))
        self.assertEqual((result["ev_thirds"], result["meter_thirds"]), (-2, 3))
        self.assertEqual(result["video_format"], {"resolution": "3840x2160", "fps": 25, "compression": "hevc"})
        self.assertEqual(camera.commands, [(0, 0x99)] * len(settings.TOPICS) + [(2, 0x2B), (2, 0x29)])
        self.assertEqual((result["selected_iso"], result["selected_shutter"]), ("400", "1/50"))

    def test_capture_derived_write_bytes_and_validation(self):
        for name, value, expected in (
            ("color_profile", "d_log_m", (0x42, b"\x3d")),
            ("white_balance", "5600", (0x2C, b"\x06\x38\0\0\0")),
            ("white_balance", "auto", (0x2C, bytes(5))),
            ("exposure_mode", "manual", (0x1E, b"\x04\0")),
            ("iso", "800", (0x2A, b"\x06")),
            ("shutter", "1/120", (0x28, b"\x01\x78\x80\0\0\0\x40")),
            ("ev_thirds", "-2", (0x2E, b"\x0e")),
        ):
            self.assertEqual(settings.command(name, value), expected)
        camera = SettingsCamera()
        for name, value in (("white_balance", "5650"), ("iso", 800), ("shutter", "1/77"), ("ev_thirds", "-10")):
            with self.assertRaises(ConfigError):
                camera.set_setting(name, value)
        self.assertEqual(camera.commands, [])

    def test_write_is_single_ack_then_matching_fresh_readback_and_skips_unchanged(self):
        camera = SettingsCamera()
        before = camera.settings()
        after = {**before, "white_balance": {"mode": "manual", "kelvin": 6000}}
        with patch.object(camera, "_settings", side_effect=[before, after]), patch.object(camera, "_request") as send:
            self.assertTrue(camera.set_setting("white_balance", "6000")["changed"])
            send.assert_called_once_with(2, 0x2C, b"\x06\x3c\0\0\0")
        with patch.object(camera, "_settings", return_value=after), patch.object(camera, "_request") as send:
            self.assertFalse(camera.set_setting("white_balance", "6000")["changed"])
            send.assert_not_called()

    def test_ack_without_matching_state_is_not_success_and_never_rewrites(self):
        camera = SettingsCamera()
        before = camera.settings()
        with (
            patch.object(camera, "_settings", return_value=before),
            patch.object(camera, "_request") as send,
            patch("opticnerve.companion.wifi.time.monotonic", side_effect=[0, 4]),
            self.assertRaisesRegex(RuntimeError, "may have changed"),
        ):
            camera.set_setting("color_profile", "normal")
        send.assert_called_once_with(2, 0x42, b"\0")

    def test_video_mode_recording_and_exposure_preconditions_prevent_all_writes(self):
        camera = SettingsCamera()
        before = camera.settings()
        cases = [({**before, key: True}, "white_balance", "6000") for key in ("recording", "storing", "transitioning")]
        cases.extend(
            [
                ({**before, "capture_mode": 0}, "color_profile", "normal"),
                ({**before, "exposure_mode": "auto"}, "iso", "800"),
                (before, "ev_thirds", "0"),
                ({**before, "video_format": {"fps": 60}}, "shutter", "1/50"),
            ]
        )
        for current, name, value in cases:
            with patch.object(camera, "_settings", return_value=current), patch.object(camera, "_request") as send:
                with self.assertRaises(ConfigError):
                    camera.set_setting(name, value)
                send.assert_not_called()

    def test_unknown_enum_is_not_guessed_and_malformed_report_is_rejected(self):
        values = property_values()
        values["cam_image_effect"] = bytes([0, 0, 255, 0, 255, 255])
        result = settings.decode(values)
        self.assertIsNone(result["color_profile"])
        self.assertEqual(result["white_balance"], {"mode": None, "kelvin": None})
        self.assertEqual(result["raw_codes"]["color"], 255)
        values["cam_expo_param"] = bytes(21)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            settings.decode(values)

    def test_each_property_round_trips_and_truncated_payloads_fail(self):
        for topic, data in property_values().items():
            name = topic.encode()
            rest = struct.pack("<H", len(name)) + name + bytes(6) + struct.pack("<H", len(data)) + data
            payload = b"\x02\x06\0\0" + bytes(7) + struct.pack("<H", len(rest)) + rest
            with self.subTest(topic=topic):
                self.assertEqual(status_topic(payload), (topic, data))
                self.assertIn(name, subscribe(topic))
                with self.assertRaisesRegex(RuntimeError, "incomplete"):
                    status_topic(payload[:-1])

    def test_read_only_rpc_rejects_arguments_and_usb_does_not_advertise_settings(self):
        with self.assertRaises(ConfigError):
            validate_command("settings", {"color_profile": "hlg"})
        camera = RemoteCamera(None, can_record=False, can_track=False, can_settings=False)
        with self.assertRaisesRegex(ConfigError, "Wi-Fi"):
            camera.settings()
        self.assertNotIn("camera_settings", {tool.name for tool in CompanionTools(camera, "Mochi").catalog([])})

    def test_phone_rejects_stale_settings_even_after_successful_rpc(self):
        camera = RemoteCamera(None, can_record=True, can_track=True, can_settings=True)
        reply = {**SettingsCamera().settings(), "state_age_seconds": 1.4, "service_ms": 0}
        with (
            patch.object(camera, "_call", return_value=reply),
            patch("opticnerve.companion.remote.time.monotonic", side_effect=[100, 100.2]),
            self.assertRaisesRegex(RuntimeError, "stale"),
        ):
            camera.settings()
