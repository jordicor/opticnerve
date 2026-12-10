import base64
import struct
import threading
import time
import unittest
from unittest.mock import patch

from opticnerve.companion.remote import RemoteCamera, execute_command, validate_command
from opticnerve.companion.tracking import (
    TrackingView,
    observation_skew,
    selection,
    selfie_parameter,
    selfie_state,
    tracking_box,
    tracking_state,
)
from opticnerve.companion.wifi import PocketWifi
from opticnerve.errors import ConfigError

from .helpers import phone_audio_state

SUBJECT = bytes.fromhex("0000000000a04181cc003f81b6003fc040533da0a0aa3d")


class NativeCamera(PocketWifi):
    """Simulates camera replies, without opening a socket, decoder, or Bluetooth connection."""

    def __init__(self):
        self._action_lock = threading.Lock()
        self._condition = threading.Condition()
        self._move_cancel = threading.Event()
        self._move_generation = 0
        self._tracking_view = TrackingView()
        self._tracking_subject = None
        self._tracking_id = 0
        self._owns_tracking = False
        self.active = False
        self.target = 0
        self.commands = []
        self.visible = True
        self.stream_subject = True
        self.selfie_enabled = False
        self.accept_selfie_write = True

    def picture(self):
        return b"\xff\xd8test\xff\xd9"

    def _picture(self):
        return self.picture(), time.monotonic()

    def _request(self, command_set, command_id, payload=b"", receiver=1):
        self.commands.append((command_set, command_id, payload))
        if command_id == 0x8E:
            if payload == bytes.fromhex("00012400"):
                return bytes.fromhex("000001240001") + bytes([self.selfie_enabled])
            if payload not in (bytes.fromhex("010124000100"), bytes.fromhex("010124000101")):
                raise AssertionError("Unexpected selfie parameter write")
            if self.accept_selfie_write:
                self.selfie_enabled = bool(payload[-1])
            return b"\0"
        if command_id == 0xA5:
            if self.active and self.visible and self.stream_subject:
                self._tracking_subject = time.monotonic(), SUBJECT
            return struct.pack("<BBH", 0, self.active, self.target)
        if command_id != 0xA6:
            raise AssertionError("Native tracking must not drive the gimbal with software")
        self.active = payload[0] == 1
        if self.active:
            self.target = struct.unpack_from("<H", payload, 3)[0]
            if self.visible:
                self._tracking_subject = time.monotonic(), SUBJECT
        return b"\0"


class TrackingTests(unittest.TestCase):
    def test_observation_pairs_one_fresh_picture_with_bounded_subject_age(self):
        camera = NativeCamera()
        _, view = camera.tracking_view()
        camera.start_tracking(view, [0.5, 0.5, 0.2, 0.2])
        jpeg, state = camera.tracking_observation()
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))
        self.assertTrue(state["subject_visible"])
        self.assertLessEqual(state["image_state_skew_ms"], 250)
        self.assertAlmostEqual(observation_skew(1.430, 1.433), 3)
        for at in (0.7, 1.4):
            with self.assertRaisesRegex(RuntimeError, "too far apart"):
                observation_skew(1.08, at)
        camera.target = 33
        camera.commands.clear()
        self.assertTrue(camera.stop_tracking(target_id=7)["selection_replaced"])
        self.assertTrue(camera.active)
        self.assertFalse(camera._owns_tracking)
        self.assertFalse(any(command == 0xA6 for _, command, _ in camera.commands))

    def test_phone_observation_rejects_bad_time_pairing(self):
        camera = RemoteCamera(None, can_record=True, can_track=True, can_settings=True)
        reply = {
            "active": True,
            "subject_visible": True,
            "target_id": 7,
            "subject_age_seconds": 0.05,
            "jpeg": base64.b64encode(b"\xff\xd8test\xff\xd9").decode(),
            "age_ms": 70,
            "service_ms": 0,
            "image_state_skew_ms": 80,
        }
        with patch.object(camera, "_call", return_value=reply):
            self.assertEqual(camera.tracking_observation()[1]["target_id"], 7)
            for skew in (None, True, 251, float("nan")):
                reply["image_state_skew_ms"] = skew
                with self.assertRaisesRegex(RuntimeError, "too far apart"):
                    camera.tracking_observation()

    def test_selfie_setting_reads_writes_and_requires_matching_readback(self):
        camera = NativeCamera()
        self.assertEqual(camera.selfie_tracking(), {"enabled": False, "changed": False})
        _, identity = camera.tracking_view()
        self.assertEqual(execute_command(camera, "selfie_tracking", {"enabled": True}), {"enabled": True, "changed": True})
        with self.assertRaises(ConfigError):
            camera._tracking_view.require(identity)
        camera.commands.clear()
        self.assertEqual(camera.selfie_tracking(True), {"enabled": True, "changed": False})
        self.assertEqual(len(camera.commands), 1)
        camera.accept_selfie_write = False
        with self.assertRaisesRegex(RuntimeError, "did not confirm"):
            camera.selfie_tracking(False)

    def test_selfie_parameter_rejects_ambiguous_arguments_and_other_settings(self):
        self.assertEqual(selfie_parameter().hex(), "00012400")
        self.assertEqual(selfie_parameter(True).hex(), "010124000101")
        self.assertEqual(selfie_parameter(False).hex(), "010124000100")
        self.assertFalse(selfie_state(bytes.fromhex("00000124000100")))
        self.assertTrue(selfie_state(bytes.fromhex("00000124000101")))
        for reply in (bytes.fromhex("00000138000100"), bytes.fromhex("00000124000102"), b"\0"):
            with self.subTest(reply=reply), self.assertRaises(RuntimeError):
                selfie_state(reply)
        for args in ({"enabled": None}, {"enabled": 1}, {"enabled": "true"}, {"other": True}):
            with self.subTest(args=args), self.assertRaises(ConfigError):
                validate_command("selfie_tracking", args)

    def test_phone_selfie_reply_must_be_current_and_match_the_request(self):
        camera = RemoteCamera(None, can_record=True, can_track=True, can_settings=True)
        result = {"enabled": False, "changed": False, "service_ms": 0}
        with patch.object(camera, "_call", return_value=result), self.assertRaisesRegex(RuntimeError, "requested"):
            camera.selfie_tracking(True)
        with (
            patch.object(camera, "_call", return_value=result),
            patch("opticnerve.companion.remote.time.monotonic", side_effect=[100, 103]),
            self.assertRaisesRegex(RuntimeError, "stale"),
        ):
            camera.selfie_tracking()

    def test_wire_selection_and_strict_bounds(self):
        self.assertEqual(selection(7, [0.5, 0.5, 0.2, 0.4]).hex(), "01000007000000003f0000003fcdcc4c3ecdcccc3e")
        for box in (
            None,
            [0.5, 0.5, 0.1],
            [0.5, 0.5, 0.1, 0.1, 0.1],
            [True, 0.5, 0.1, 0.1],
            [0.5, 0.5, float("nan"), 0.1],
            [0.99, 0.5, 0.2, 0.1],
            [0.5, 0.5, 0, 0.1],
        ):
            with self.subTest(box=box), self.assertRaises(ConfigError):
                tracking_box(box)

    def test_idle_retains_target_id_and_loss_can_retain_nonzero_box(self):
        state = tracking_state(bytes.fromhex("00000100"), (10, SUBJECT), 10.1)
        self.assertFalse(state["active"])
        self.assertEqual(state["target_id"], 1)
        self.assertFalse(state["subject_visible"])
        self.assertTrue(tracking_state(bytes.fromhex("00010100"), (10, SUBJECT), 10.1)["subject_visible"])
        lost = SUBJECT[:3] + struct.pack("<f", 1) + SUBJECT[7:]
        for subject, now in (((10, lost), 10.1), ((10, SUBJECT), 11), (None, 10)):
            self.assertFalse(tracking_state(bytes.fromhex("00010100"), subject, now)["subject_visible"])
        with self.assertRaisesRegex(RuntimeError, "unknown"):
            tracking_state(b"\xe1", None, 10)

    def test_view_is_one_use_and_expires(self):
        view = TrackingView()
        with patch("opticnerve.companion.tracking.time.monotonic", return_value=10):
            identity = view.issue()
            view.consume(identity)
            with self.assertRaises(ConfigError):
                view.consume(identity)
            identity = view.issue()
        with patch("opticnerve.companion.tracking.time.monotonic", return_value=21), self.assertRaises(ConfigError):
            view.consume(identity)

    def test_selection_confirms_the_native_target_and_clear_confirms_idle(self):
        camera = NativeCamera()
        _, identity = camera.tracking_view()
        result = camera.start_tracking(identity, [0.5, 0.5, 0.2, 0.4])
        self.assertTrue(result["active"] and result["subject_visible"])
        self.assertTrue(camera._owns_tracking)
        self.assertFalse(camera.stop_tracking()["active"])
        self.assertFalse(camera._owns_tracking)
        self.assertEqual(
            [command[2] for command in camera.commands if command[1] == 0xA6], [selection(1, [0.5, 0.5, 0.2, 0.4]), bytes(21)]
        )

    def test_invalid_view_never_reaches_the_camera(self):
        camera = NativeCamera()
        with self.assertRaises(ConfigError):
            camera.start_tracking("not-a-view", [0.5, 0.5, 0.2, 0.4])
        self.assertFalse(camera.commands)

    def test_a_previous_subject_report_cannot_confirm_a_new_selection(self):
        camera = NativeCamera()
        camera.stream_subject = False
        camera._condition.wait = lambda timeout=None: False
        _, identity = camera.tracking_view()
        ticks = iter(i / 10 for i in range(200))
        with patch("opticnerve.companion.wifi.time.monotonic", side_effect=lambda: next(ticks)):
            with self.assertRaisesRegex(RuntimeError, "did not confirm"):
                camera.start_tracking(identity, [0.8, 0.8, 0.1, 0.1])
        self.assertFalse(camera.active)

    def test_stop_during_confirmation_does_not_report_tracking_success(self):
        camera = NativeCamera()
        _, identity = camera.tracking_view()
        request = camera._request

        def stop_during_poll(command_set, command_id, payload=b"", receiver=1):
            response = request(command_set, command_id, payload, receiver)
            if command_id == 0xA5 and camera.active:
                camera._move_generation += 1
            return response

        camera._request = stop_during_poll
        with self.assertRaisesRegex(RuntimeError, "canceled"):
            camera.start_tracking(identity, [0.5, 0.5, 0.2, 0.4])
        self.assertFalse(camera.active)

    def test_a_view_that_expires_during_the_initial_poll_is_not_selected(self):
        camera = NativeCamera()
        _, identity = camera.tracking_view()
        request = camera._request

        def delayed_poll(*args, **kwargs):
            camera._tracking_view.at -= 11
            return request(*args, **kwargs)

        camera._request = delayed_poll
        with self.assertRaisesRegex(ConfigError, "expired"):
            camera.start_tracking(identity, [0.5, 0.5, 0.2, 0.4])
        self.assertFalse(any(command[1] == 0xA6 for command in camera.commands))

    def test_uncertain_selection_and_failed_clear_require_a_physical_stop(self):
        camera = NativeCamera()
        _, identity = camera.tracking_view()
        request = camera._request

        def lost_ack(command_set, command_id, payload=b"", receiver=1):
            if command_id == 0xA6 and not payload[0]:
                raise RuntimeError("Clear refused")
            result = request(command_set, command_id, payload, receiver)
            if command_id == 0xA6:
                raise RuntimeError("Selection ACK lost")
            return result

        camera._request = lost_ack
        with self.assertRaisesRegex(RuntimeError, "stop it on the Pocket.*ACK lost.*Clear refused"):
            camera.start_tracking(identity, [0.5, 0.5, 0.2, 0.4])
        self.assertTrue(camera.active)

    def test_subject_visibility_expires_while_crossing_the_phone_link(self):
        result = {
            "active": True,
            "subject_visible": True,
            "subject_age_seconds": 0,
            "service_ms": 1000,
            "box": [0.5, 0.5, 0.2, 0.4],
        }
        with patch("opticnerve.companion.remote.time.monotonic", return_value=101.859):
            state = RemoteCamera._tracking_result(result, 100)
        self.assertTrue(state["active"])
        self.assertFalse(state["subject_visible"])
        self.assertNotIn("box", state)
        self.assertAlmostEqual(state["subject_age_seconds"], 0.859)

    def test_a_selection_whose_confirmation_expires_in_transit_is_stopped(self):
        camera = RemoteCamera(None, can_record=True, can_track=True, can_settings=True)
        selected = {"active": True, "subject_visible": True, "target_id": 7, "subject_age_seconds": 0.7, "service_ms": 0}
        stopped = {"active": False, "subject_visible": False, "service_ms": 0}
        for transit in (0.15, 2):
            with (
                self.subTest(transit=transit),
                patch.object(camera, "_call", side_effect=[selected, stopped]) as call,
                patch("opticnerve.companion.remote.time.monotonic", side_effect=[100, 100 + transit, 103, 103.01]),
                self.assertRaisesRegex(RuntimeError, "tracking was stopped"),
            ):
                camera.start_tracking("view", [0.5, 0.5, 0.2, 0.2])
            self.assertEqual([entry.args[0] for entry in call.call_args_list], ["track_start", "track_stop"])
            self.assertEqual(call.call_args_list[-1].args[1], {"target_id": 7})

        replaced = {"active": True, "subject_visible": False, "target_id": 8, "selection_replaced": True, "service_ms": 0}
        with (
            patch.object(camera, "_call", side_effect=[selected, replaced]),
            patch("opticnerve.companion.remote.time.monotonic", side_effect=[100, 102, 103, 103.01]),
            self.assertRaisesRegex(RuntimeError, "left unchanged"),
        ):
            camera.start_tracking("view", [0.5, 0.5, 0.2, 0.2])

        with (
            patch.object(camera, "_call", side_effect=[selected, RuntimeError("Clear refused")]),
            patch("opticnerve.companion.remote.time.monotonic", side_effect=[100, 100.15, 101]),
            self.assertRaisesRegex(RuntimeError, "stop it on the Pocket.*Clear refused"),
        ):
            camera.start_tracking("view", [0.5, 0.5, 0.2, 0.2])

        with (
            patch.object(camera, "_call", side_effect=RuntimeError("Already active")) as call,
            self.assertRaisesRegex(RuntimeError, "Already active"),
        ):
            camera.start_tracking("view", [0.5, 0.5, 0.2, 0.2])
        self.assertEqual([entry.args[0] for entry in call.call_args_list], ["track_start"])

    def test_finger_challenge_uses_actual_audio_route_and_a_number_from_one_to_ten(self):
        from opticnerve.companion.tools import CompanionTools

        camera = RemoteCamera(None, can_record=True, can_track=True, can_settings=True)
        tools = CompanionTools(camera, "Pocket")
        route = phone_audio_state()
        with (
            patch("opticnerve.companion.subject.SubjectMatcher"),
            patch.object(camera, "stop_tracking", return_value={"active": False}),
            patch.object(camera, "_call", return_value={**route, "service_ms": 0}) as call,
        ):
            for random, expected in ((0, 1), (9, 10)):
                with patch("opticnerve.companion.tools.secrets.randbelow", return_value=random):
                    outcome = tools.run("camera_subject_challenge", {}, vision="on-demand")
                self.assertEqual(outcome.result["fingers"], expected)
                self.assertEqual(outcome.result["audio"], route)
                self.assertIsNone(outcome.image)
            self.assertEqual([entry.args[0] for entry in call.call_args_list], ["voice_status", "voice_status"])

    def test_delayed_audio_route_is_not_reported_as_current(self):
        camera = RemoteCamera(None, can_record=True, can_track=True, can_settings=True)
        route = {"route": "headset", "headset_available": True, "headphones_confirmed": True, "service_ms": 10}
        with (
            patch.object(camera, "_call", return_value=route),
            patch("opticnerve.companion.remote.time.monotonic", side_effect=[100, 104]),
            self.assertRaisesRegex(RuntimeError, "route confirmation is stale"),
        ):
            camera.voice_status()

    def test_a_fresh_phone_image_does_not_age_while_waiting_for_its_capture(self):
        result = {"jpeg": base64.b64encode(b"\xff\xd8test\xff\xd9").decode(), "age_ms": 5, "service_ms": 1500}
        with patch("opticnerve.companion.remote.time.monotonic", return_value=101.55):
            self.assertTrue(RemoteCamera._picture_bytes(result, 100).startswith(b"\xff\xd8"))
        with (
            patch("opticnerve.companion.remote.time.monotonic", return_value=103.1),
            self.assertRaisesRegex(RuntimeError, "stale"),
        ):
            RemoteCamera._picture_bytes(result, 100)


if __name__ == "__main__":
    unittest.main()
