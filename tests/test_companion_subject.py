import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from opticnerve.companion.subject import SubjectMatcher
from opticnerve.companion.tools import CompanionTools
from opticnerve.errors import ConfigError

from .helpers import phone_audio_state

try:
    import numpy as np
except ImportError:
    np = None


class SubjectSessionTests(unittest.TestCase):
    def setUp(self):
        self.camera = SimpleNamespace(
            can_track=True,
            routes_voice=False,
            tracking_view=Mock(return_value=(b"fresh image", "view")),
            start_tracking=Mock(return_value={"active": True, "subject_visible": True, "target_id": 7}),
            tracking_observation=Mock(
                return_value=(b"verified image", {"active": True, "subject_visible": True, "target_id": 7})
            ),
            tracking_status=Mock(return_value={"active": True, "subject_visible": True, "box": [0.5, 0.4, 0.2, 0.2]}),
            stop_tracking=Mock(return_value={"active": False}),
            stop=Mock(),
        )
        self.face = (0.5, 0.4, 0.2, 0.2)
        self.reference = object()
        self.matcher = Mock()
        self.matcher.select.return_value = self.reference, self.face
        self.matcher.locate.return_value = self.face
        factory = patch("opticnerve.companion.subject.SubjectMatcher", return_value=self.matcher)
        self.factory = factory.start()
        self.addCleanup(factory.stop)
        self.tools = CompanionTools(self.camera, "Pocket")

    def call(self, name, args=None, **kwargs):
        return self.tools.run(name, args or {}, vision="on-demand", **kwargs)

    def register(self):
        self.call("camera_subject_challenge")
        self.call("camera_tracking_view", {"target": "person"})
        return self.call("camera_track", {"view_id": "view", "box": [0.5, 0.5, 0.8, 0.8], "register_subject": True})

    def test_stop_preserves_reference_and_resume_matches_locally_without_a_model_image(self):
        self.assertTrue(self.register().result["session_subject_registered"])
        self.assertTrue(self.call("camera_stop_tracking").result["session_subject_registered"])
        self.camera.tracking_view.return_value = b"later image", "new view"
        outcome = self.call("camera_follow_subject")
        self.matcher.locate.assert_called_once_with(b"later image", self.reference)
        self.camera.start_tracking.assert_called_with("new view", self.face)
        self.assertTrue(outcome.result["active"])
        self.assertTrue(outcome.result["subject_verified"])
        self.assertIsNone(outcome.image)

    def test_new_challenge_replaces_reference_and_end_cannot_retain_or_recreate_it(self):
        self.register()
        self.call("camera_subject_challenge")
        with self.assertRaisesRegex(ConfigError, "No subject"):
            self.call("camera_follow_subject")
        self.register()
        self.assertFalse(self.tools.close())
        self.assertFalse(self.tools._subject_state()["session_subject_registered"])
        for name in ("camera_subject_challenge", "camera_follow_subject"):
            with self.assertRaisesRegex(ConfigError, "canceled"):
                self.call(name)

    def test_generic_tracking_does_not_create_a_face_reference(self):
        from opticnerve.companion.voice_confirmation import VoiceCommandPolicy

        self.camera.routes_voice = True
        self.tools.command_policy = VoiceCommandPolicy(require_confirmation=False)
        self.camera.voice_status = Mock(return_value=phone_audio_state())
        self.camera.object_view = Mock(return_value=(b"image", "view", phone_audio_state()))
        request = self.call("camera_tracking_view", {"target": "object", "description": "the horse"}).result["request_id"]
        outcome = self.call("camera_track", {"view_id": "view", "box": self.face, "request_id": request})
        self.assertFalse(outcome.result["session_subject_registered"])
        self.assertEqual(self.camera.start_tracking.call_args.args, ("view", self.face))
        self.assertTrue(self.camera.start_tracking.call_args.kwargs["object_target"])
        self.assertIn("expires_ns", self.camera.start_tracking.call_args.kwargs["voice_guard"])
        self.factory.assert_not_called()
        self.call("camera_subject_challenge")
        request = self.call("camera_tracking_view", {"target": "object", "description": "the horse"}).result["request_id"]
        self.call("camera_track", {"view_id": "view", "box": self.face, "request_id": request})
        self.matcher.select.assert_not_called()

    def test_confirmed_unchanged_zoom_preserves_the_challenge_view_but_uncertainty_does_not(self):
        self.camera.zoom = Mock(return_value={"factor": 1, "changed": False})
        self.call("camera_subject_challenge")
        self.call("camera_tracking_view", {"target": "person"})
        self.call("camera_zoom", {"factor": 1})
        args = {"view_id": "view", "box": self.face, "register_subject": True}
        self.assertTrue(self.call("camera_track", args).result["session_subject_registered"])
        self.call("camera_subject_challenge")
        self.call("camera_tracking_view", {"target": "person"})
        self.camera.zoom.side_effect = RuntimeError("Unconfirmed zoom")
        with self.assertRaisesRegex(RuntimeError, "Unconfirmed"):
            self.call("camera_zoom", {"factor": 2})
        with self.assertRaisesRegex(ConfigError, "new tracking view"):
            self.call("camera_track", args)

    def test_expired_view_or_unclear_face_never_starts_tracking(self):
        self.call("camera_subject_challenge")
        with patch("opticnerve.companion.tools.time.monotonic", return_value=10):
            self.call("camera_tracking_view", {"target": "person"})
        with patch("opticnerve.companion.tools.time.monotonic", return_value=21):
            with self.assertRaisesRegex(ConfigError, "new tracking view"):
                self.call("camera_track", {"view_id": "view", "box": self.face, "register_subject": True})
        self.call("camera_tracking_view", {"target": "person"})
        self.matcher.select.side_effect = ConfigError("Unclear face")
        with self.assertRaisesRegex(ConfigError, "Unclear"):
            self.call("camera_track", {"view_id": "view", "box": self.face, "register_subject": True})
        self.camera.start_tracking.assert_not_called()

    def test_stop_or_close_during_local_match_prevents_late_selection(self):
        for close in (False, True):
            with self.subTest(close=close):
                self.register()
                self.camera.start_tracking.reset_mock()

                def cancel(*args):
                    if close:
                        self.assertTrue(self.tools.close())
                    else:
                        self.call("camera_stop_tracking")
                    return self.face

                self.matcher.locate.side_effect = cancel
                with self.assertRaisesRegex(ConfigError, "canceled"):
                    self.call("camera_follow_subject")
                self.camera.start_tracking.assert_not_called()

    def test_vision_revocation_during_matching_prevents_activation(self):
        self.register()
        self.camera.start_tracking.reset_mock()
        with self.assertRaisesRegex(ConfigError, "Vision changed"):
            self.call("camera_follow_subject", check_vision=Mock(side_effect=ConfigError("Vision changed")))
        self.camera.start_tracking.assert_not_called()

    def test_unconfirmed_native_selection_does_not_register_a_face(self):
        self.camera.start_tracking.return_value = {"active": True, "subject_visible": False}
        with self.assertRaisesRegex(ConfigError, "currently visible"):
            self.register()
        with self.assertRaisesRegex(ConfigError, "No subject"):
            self.call("camera_follow_subject")

    def test_a_wrong_native_target_is_stopped_without_claiming_a_registered_subject(self):
        self.matcher.verify_tracking.side_effect = ConfigError("Different region")
        with self.assertRaisesRegex(ConfigError, "Tracking was stopped.*Different region"):
            self.register()
        self.assertEqual(self.camera.stop_tracking.call_count, 2)
        self.assertFalse(self.tools._subject_state()["session_subject_registered"])
        self.camera.stop_tracking.side_effect = [{"active": False}, RuntimeError("Stop refused")]
        with self.assertRaisesRegex(RuntimeError, "stop it on the Pocket.*Stop refused"):
            self.register()

    def test_abandoned_challenge_image_expires_without_another_tool_call(self):
        self.call("camera_subject_challenge")
        with patch("opticnerve.companion.tools.time.monotonic", return_value=10):
            self.call("camera_tracking_view", {"target": "person"})
        with patch("opticnerve.companion.tools.time.monotonic", return_value=21):
            self.tools.expire_tracking_view()
        self.assertIsNone(self.tools._view)

    def test_unexpected_vision_failure_stops_the_selection_before_propagating(self):
        class DecoderError(Exception):
            pass

        self.matcher.verify_tracking.side_effect = DecoderError("Decoder failed")
        with self.assertRaises(DecoderError):
            self.register()
        self.camera.stop_tracking.assert_called_with(target_id=7)
        self.assertFalse(self.tools._subject_state()["session_subject_registered"])

    def test_revoked_vision_after_activation_or_verification_cancels_the_selection(self):
        self.call("camera_subject_challenge")
        args = {"view_id": "view", "box": self.face, "register_subject": True}
        for checks in ([None, ConfigError("Vision changed")], [None, None, ConfigError("Vision changed")]):
            with self.subTest(checks=len(checks)):
                self.call("camera_tracking_view", {"target": "person"})
                self.camera.tracking_observation.reset_mock()
                with self.assertRaisesRegex(ConfigError, "Vision changed"):
                    self.call("camera_track", args, check_vision=Mock(side_effect=checks))
                self.camera.stop_tracking.assert_called_with(target_id=7)
                self.assertEqual(self.camera.tracking_observation.call_count, len(checks) - 2)
                self.assertFalse(self.tools._subject_state()["session_subject_registered"])

    def test_replaced_target_is_not_confirmed_or_stopped(self):
        self.camera.tracking_observation.return_value = b"image", {"target_id": 8}
        self.camera.stop_tracking.side_effect = [{"active": False}, {"active": True, "selection_replaced": True, "target_id": 8}]
        with self.assertRaisesRegex(ConfigError, "left unchanged"):
            self.register()
        self.camera.stop_tracking.assert_called_with(target_id=7)
        self.matcher.verify_tracking.assert_not_called()

    def test_new_person_and_repeated_follow_stop_the_previous_native_selection(self):
        from .test_companion_tracking import NativeCamera

        camera = NativeCamera()
        self.tools = CompanionTools(camera, "Pocket")
        for reference in (object(), object()):
            self.matcher.select.return_value = reference, self.face
            self.call("camera_subject_challenge")
            self.assertFalse(camera.active)
            view = self.call("camera_tracking_view", {"target": "person"}).result["view_id"]
            self.call("camera_track", {"view_id": view, "box": self.face, "register_subject": True})
            self.assertTrue(camera.active)
            self.assertIs(self.tools._subject, reference)
        self.call("camera_follow_subject")
        self.assertTrue(camera.active)


@unittest.skipIf(np is None, "The vision extra is not installed")
class SubjectMatchingTests(unittest.TestCase):
    def setUp(self):
        self.matcher = SubjectMatcher.__new__(SubjectMatcher)
        self.image = np.zeros((400, 600, 3), dtype=np.uint8)
        # A frontal YuNet row with eyes, nose, and mouth landmarks.
        self.left = [50, 50, 100, 100, 75, 75, 125, 75, 100, 100, 80, 130, 120, 130, 0.95]
        self.right = [x + 300 if i < 14 and i % 2 == 0 else x for i, x in enumerate(self.left)]
        self.right[2] = 100
        self.matcher._faces = Mock(return_value=(self.image, [self.left, self.right]))
        self.matcher.embedder = Mock(
            side_effect=lambda image, row: np.array([1.0, 0.0]) if row is self.left else np.array([0.0, 1.0])
        )

    def test_selection_requires_one_clear_face_and_resume_selects_the_matching_face(self):
        with self.assertRaisesRegex(ConfigError, "exactly one"):
            self.matcher.select(b"jpeg", [0.5, 0.5, 1, 1])
        reference, selected = self.matcher.select(b"jpeg", [1 / 6, 0.25, 0.25, 0.4])
        self.assertEqual(self.matcher.locate(b"jpeg", reference), selected)
        tiny = [590, 390, 1, 1, *self.right[4:]]
        self.matcher._faces.return_value = self.image, [self.left, self.right, tiny]
        self.assertEqual(self.matcher.select(b"jpeg", [1 / 6, 0.25, 0.25, 0.4])[1], selected)
        self.left[2] = 30
        with self.assertRaisesRegex(ConfigError, "exactly one"):
            self.matcher.select(b"jpeg", [1 / 6, 0.25, 0.25, 0.4])

    def test_confirmation_rejects_a_native_target_on_another_object(self):
        reference, face = self.matcher.select(b"jpeg", [1 / 6, 0.25, 0.25, 0.4])
        self.matcher.verify_tracking(b"jpeg", reference, {"active": True, "subject_visible": True, "box": face})
        with self.assertRaisesRegex(ConfigError, "different region"):
            self.matcher.verify_tracking(
                b"jpeg", reference, {"active": True, "subject_visible": True, "box": [0.8, 0.8, 0.1, 0.1]}
            )
        with self.assertRaisesRegex(ConfigError, "lost"):
            self.matcher.verify_tracking(b"jpeg", reference, {"active": True, "subject_visible": False})
        self.matcher._faces.reset_mock()
        # A clearly detected second face is still ambiguous when it is not frontal enough to identify.
        self.right[8] = self.right[4]
        with self.assertRaisesRegex(ConfigError, "More than one detected face"):
            self.matcher.verify_tracking(
                b"jpeg", reference, {"active": True, "subject_visible": True, "box": [0.42, 0.30, 0.78, 0.52]}
            )
        self.matcher._faces.assert_called_once()

    def test_unknown_or_ambiguous_faces_are_not_substituted(self):
        with self.assertRaisesRegex(ConfigError, "not clear"):
            self.matcher.locate(b"jpeg", np.array([-1.0, 0.0]))
        with self.assertRaisesRegex(ConfigError, "More than one"):
            self.matcher.locate(b"jpeg", np.array([0.7, 0.7]))


if __name__ == "__main__":
    unittest.main()
