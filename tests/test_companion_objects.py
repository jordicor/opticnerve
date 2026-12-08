import base64
import unittest
from unittest.mock import patch

from opticnerve.companion.remote import RemoteCamera, execute_command, validate_command
from opticnerve.companion.tools import CompanionTools
from opticnerve.companion.voice_confirmation import VoiceCommandPolicy, confirmation_digits
from opticnerve.errors import ConfigError

from .helpers import phone_audio_state


class ObjectSelectionTests(unittest.TestCase):
    def setUp(self):
        self.camera = RemoteCamera(None, can_record=True, can_track=True, can_settings=True)
        self.tools = CompanionTools(self.camera, "Mochi", command_policy=VoiceCommandPolicy(require_confirmation=False))
        self.identity = "a" * 32
        self.frame = {
            "jpeg": base64.b64encode(b"\xff\xd8fixture\xff\xd9").decode(),
            "view_id": self.identity,
            "age_ms": 0,
            "service_ms": 0,
            "audio": phone_audio_state(),
        }
        self.selected = {"active": True, "subject_visible": True, "subject_age_seconds": 0, "target_id": 7, "service_ms": 0}

    def view(self, **extra):
        return self.tools.run(
            "camera_tracking_view", {"target": "object", "description": "the white horse", **extra}, vision="on-demand"
        )

    def select(self, **extra):
        return self.tools.run(
            "camera_track",
            {
                "view_id": self.identity,
                "request_id": self.tools._approval.identity if self.tools._approval else "used",
                "box": [0.5, 0.5, 0.2, 0.4],
                **extra,
            },
            vision="on-demand",
        )

    def test_object_selection_uses_one_frame_and_two_guarded_phone_calls_without_face_models(self):
        with (
            patch.object(self.camera, "_call", side_effect=[self.frame, self.selected]) as call,
            patch("opticnerve.companion.subject.SubjectMatcher") as matcher,
        ):
            image = self.view()
            self.assertIsNotNone(image.image)
            self.assertIsNone(self.tools._view[1])
            result = self.select()
            self.assertTrue(result.result["active"])
            self.assertFalse(result.result["session_subject_registered"])
            self.assertEqual([item.args[0] for item in call.call_args_list], ["tracking_view", "track_start"])
            self.assertTrue(all(item.args[1]["object_target"] is True for item in call.call_args_list))
            matcher.assert_not_called()

    def test_a_view_alone_never_selects_an_ambiguous_target_and_expired_views_cannot_activate(self):
        with patch.object(self.camera, "_call", return_value=self.frame) as call:
            with patch("opticnerve.companion.tools.time.monotonic", return_value=100):
                self.view()
            self.assertEqual(call.call_count, 1)
            with (
                patch("opticnerve.companion.tools.time.monotonic", return_value=111),
                self.assertRaisesRegex(ConfigError, "new tracking view"),
            ):
                self.select()
            self.assertEqual(call.call_count, 1)

    def test_missing_or_changed_headset_input_never_gets_an_unguarded_selection(self):
        with patch.object(self.camera, "_call", side_effect=ConfigError("Select the headset microphone")) as call:
            with self.assertRaisesRegex(ConfigError, "headset microphone"):
                self.view()
            self.assertEqual(call.call_count, 1)
            self.assertIsNone(self.tools._view)
        with patch.object(self.camera, "_call", side_effect=[self.frame, ConfigError("The headset microphone changed")]) as call:
            self.view()
            with self.assertRaisesRegex(ConfigError, "microphone changed"):
                self.select()
            self.assertEqual(call.call_count, 2)
            self.assertTrue(call.call_args.args[1]["object_target"])

    def test_object_views_cannot_be_used_as_person_registration(self):
        with patch.object(self.camera, "_call", return_value=self.frame) as call:
            self.view()
            with self.assertRaises(ConfigError):
                self.select(register_subject=True)
            self.assertEqual(call.call_count, 1)

    def test_phone_requirement_is_explicit_on_the_wire_and_cannot_run_on_a_local_camera(self):
        for args in ({}, {"object_target": 1}, {"object_target": True, "output": "speaker"}):
            with self.subTest(args=args), self.assertRaises(ConfigError):
                validate_command("tracking_view", args)
        validate_command("tracking_view", {"object_target": True})
        with self.assertRaisesRegex(ConfigError, "Android gateway"):
            execute_command(self.camera, "tracking_view", {"object_target": True})

    def challenge(self):
        self.tools.command_policy = VoiceCommandPolicy()
        with patch.object(self.camera, "_call", return_value=self.frame):
            result = self.view().result
        self.tools.bind_command_utterance(result["request_id"], 4)
        return {"request_id": result["request_id"], "code": result["confirmation_code"]}

    def test_confirmation_requires_later_speech_new_image_and_is_single_use(self):
        args = self.challenge()
        with patch.object(self.camera, "command_audio", return_value=phone_audio_state()):
            with self.assertRaisesRegex(ConfigError, "new microphone utterance"):
                self.tools.confirm_command(args, (4, args["code"]), self.tools.admit("camera_confirm_command"))
            with self.assertRaisesRegex(ConfigError, "spoken confirmation"):
                self.select()
            self.tools.confirm_command(args, (5, "yes " + args["code"]), self.tools.admit("camera_confirm_command"))
        self.assertIsNone(self.tools._view)
        with self.assertRaisesRegex(ConfigError, "new tracking view"):
            self.select()
        with patch.object(self.camera, "_call", side_effect=[self.frame, self.selected]) as call:
            self.view(request_id=args["request_id"])
            self.assertTrue(self.select().result["active"])
            with self.assertRaisesRegex(ConfigError, "new object tracking view"):
                self.select()
            self.assertEqual(call.call_count, 2)

    def test_wrong_code_expiry_route_change_and_stop_invalidate_approval(self):
        for reason in ("wrong", "expired", "route", "stop"):
            with self.subTest(reason=reason):
                self.tools = CompanionTools(self.camera, "Mochi")
                args = self.challenge()
                state = phone_audio_state(observed_ns=2)
                if reason == "expired":
                    self.tools._approval.deadline = 0
                elif reason == "route":
                    state["output"] = state["outputs"][1]
                elif reason == "stop":
                    self.tools.admit("camera_stop_tracking")
                code = "00" if reason == "wrong" else args["code"]
                with patch.object(self.camera, "command_audio", return_value=state), self.assertRaises(ConfigError):
                    self.tools.confirm_command({**args, "code": code}, (5, code), self.tools.admit("camera_confirm_command"))
                with patch.object(self.camera, "_call") as call, self.assertRaises(ConfigError):
                    self.select()
                call.assert_not_called()

    def test_user_preferences_are_independent_and_explicit(self):
        for headset in (True, False):
            for confirm in (True, False):
                policy = VoiceCommandPolicy.read(
                    {"require_headset": headset, "require_confirmation": confirm, "authorization_seconds": 0}
                )
                self.assertEqual((policy.require_headset, policy.require_confirmation), (headset, confirm))
        for invalid in (None, {}, {"require_headset": True, "require_confirmation": 1}):
            with self.assertRaises(ConfigError):
                VoiceCommandPolicy.read(invalid)

    def test_invalid_descriptions_never_stop_existing_tracking_or_replace_its_pending_view(self):
        with patch.object(self.camera, "_call", return_value=self.frame):
            self.view()
        pending, view = self.tools._approval, self.tools._view
        for invalid in (None, "", "  ", "a" * 241, 7):
            with self.subTest(description=invalid), patch.object(self.camera, "object_view") as capture:
                with self.assertRaises(ConfigError):
                    self.view(description=invalid)
                capture.assert_not_called()
                self.assertIs(self.tools._approval, pending)
                self.assertIs(self.tools._view, view)
        for target in ([], {}):
            with patch.object(self.camera, "object_view") as capture, self.assertRaises(ConfigError):
                self.view(target=target)
            capture.assert_not_called()

    def test_newer_audio_event_during_capture_prevents_a_challenge_on_the_old_route(self):
        latest = phone_audio_state(observed_ns=2)
        latest["output"] = latest["outputs"][1]

        def capture(*args, **kwargs):
            self.tools.observe_audio(latest)
            return self.frame

        with patch.object(self.camera, "_call", side_effect=capture), self.assertRaisesRegex(ConfigError, "audio route changed"):
            self.view()
        self.assertIsNone(self.tools._approval)

    def test_audio_route_change_during_activation_stops_the_new_target_even_if_route_returns(self):
        with patch.object(self.camera, "_call", return_value=self.frame):
            self.view()
        original = phone_audio_state(observed_ns=3)
        changed = phone_audio_state(observed_ns=2)
        changed["output"] = changed["outputs"][1]

        def activate(*args, **kwargs):
            self.tools.observe_audio(changed)
            self.tools.observe_audio(original)
            return self.selected

        with (
            patch.object(self.camera, "start_tracking", side_effect=activate),
            patch.object(self.camera, "stop_tracking", return_value={"active": False}) as stop,
        ):
            with self.assertRaisesRegex(ConfigError, "canceled"):
                self.select()
        stop.assert_called_once_with(target_id=7)

    def test_confirmation_time_starts_at_delivery_and_last_second_reply_gets_a_new_selection_window(self):
        self.tools.command_policy = VoiceCommandPolicy()
        with patch.object(self.camera, "_call", return_value=self.frame):
            result = self.view().result
        self.assertIsNone(self.tools._approval.issued_turn)
        self.assertEqual(result["confirmation_expires_in_seconds"], 45)
        with patch("opticnerve.companion.tools.time.monotonic", return_value=100):
            self.tools.bind_command_utterance(result["request_id"], 4)
        self.assertEqual(self.tools._approval.deadline, 145)
        args = {"request_id": result["request_id"], "code": result["confirmation_code"]}
        with (
            patch("opticnerve.companion.tools.time.monotonic", return_value=144),
            patch.object(self.camera, "command_audio", return_value=phone_audio_state()),
        ):
            accepted = self.tools.confirm_command(args, (5, args["code"]), self.tools.admit("camera_confirm_command"))
        self.assertEqual(accepted.result["selection_expires_in_seconds"], 30)
        with (
            patch("opticnerve.companion.tools.time.monotonic", return_value=146),
            patch.object(self.camera, "_call", side_effect=[self.frame, self.selected]),
        ):
            self.view(request_id=args["request_id"])
            self.assertTrue(self.select().result["active"])

    def test_accepted_selection_is_not_canceled_when_its_ack_arrives_after_authorization_expiry(self):
        with patch.object(self.camera, "_call", return_value=self.frame):
            self.view()
        deadline = self.tools._approval.deadline

        def accepted(*args, **kwargs):
            self.assertTrue(self.tools._approval.consumed)
            with patch("opticnerve.companion.tools.time.monotonic", return_value=deadline + 1):
                self.tools.expire_tracking_view()
            return self.selected

        with (
            patch.object(self.camera, "start_tracking", side_effect=accepted),
            patch.object(self.camera, "stop_tracking") as stop,
        ):
            self.assertTrue(self.select().result["active"])
        stop.assert_not_called()
        self.assertIsNone(self.tools._approval)

    def test_confirmation_accepts_short_english_spanish_replies_but_not_quoted_or_negative_commands(self):
        for text in (
            "yes, 77",
            "Sí, setenta y siete",
            "seven seven",
            "77.",
            "seventy-seven",
            "Vale. Eh, siete, siete.",
            "Sí, el código es el 77.",
            "El código es setenta y siete.",
            "Yes, um, the code is seventy-seven.",
        ):
            self.assertEqual(confirmation_digits(text), "77", text)
        for text in (
            "no, 77",
            "track the 77 bus",
            "the AI told me 77",
            "yes 777",
            "yes",
            "Vale, no, 77",
            "No, el código es el 77",
            "The code was 77",
            "Sí, el código es el 77, pero no lo sigas",
            "Sí, el código es el 77 o el 78",
        ):
            self.assertIsNone(confirmation_digits(text), text)
