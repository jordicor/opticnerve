import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from opticnerve.companion.remote import PHONE_COMMANDS, RemoteCamera, validate_command
from opticnerve.companion.tools import CompanionTools
from opticnerve.companion.voice_confirmation import AUTHORIZATION_SECONDS, VoiceCommandPolicy, audio_identity
from opticnerve.errors import ConfigError
from opticnerve.realtime.tools import VISION_TOOLS

from .helpers import phone_audio_state
from .test_companion_settings import SettingsCamera


class VoiceAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.audio = phone_audio_state()
        self.camera = SimpleNamespace(
            can_record=True,
            can_settings=True,
            can_track=True,
            can_aim=False,
            routes_voice=True,
            settings=Mock(return_value=SettingsCamera().settings()),
            command_audio=Mock(side_effect=lambda: self.audio),
            set_setting=Mock(return_value={"changed": True}),
            object_view=Mock(side_effect=lambda: (b"jpeg", "a" * 32, self.audio)),
        )
        self.tools = CompanionTools(self.camera, "Mochi")

    def setting(self, value="6000", **extra):
        return self.tools.run("camera_set_setting", {"setting": "white_balance", "value": value, **extra}).result

    def object(self):
        return self.tools.run(
            "camera_tracking_view", {"target": "object", "description": "the white horse"}, vision="on-demand"
        ).result

    def confirm(self, pending, utterance=2):
        self.tools.bind_command_utterance(pending["request_id"], 1)
        return self.tools.confirm_command(
            {"request_id": pending["request_id"], "code": pending["confirmation_code"]},
            (utterance, "yes " + pending["confirmation_code"]),
            self.tools.admit("camera_confirm_command"),
        ).result

    def test_setting_waits_for_a_new_spoken_reply_and_exact_approved_change(self):
        pending = self.setting()
        self.assertTrue(pending["confirmation_required"])
        self.camera.set_setting.assert_not_called()
        with self.assertRaises(ConfigError):
            self.confirm(pending, utterance=1)
        self.assertTrue(self.confirm(pending)["ok"])
        with self.assertRaisesRegex(ConfigError, "setting request"):
            self.setting("6100", request_id=pending["request_id"])
        self.assertTrue(self.setting(request_id=pending["request_id"])["changed"])
        self.assertEqual(self.camera.set_setting.call_args.args, ("white_balance", "6000"))
        self.assertEqual(self.camera.set_setting.call_args.kwargs["voice_guard"]["audio"], audio_identity(self.audio))
        with self.assertRaises(ConfigError):
            self.setting(request_id=pending["request_id"])

    def test_delegated_confirmation_after_rec_standby_uses_the_new_microphone_timeline(self):
        from opticnerve.body import RecordingBody
        from opticnerve.config import Config
        from opticnerve.realtime import RealtimeEvent
        from opticnerve.realtime.openai_live import OpenAILive
        from opticnerve.realtime.session import RealtimeSession

        from .helpers import temp_home
        from .test_realtime import FakeMic, FakeOut

        self.enterContext(temp_home({"OPENAI_API_KEY": "test"}))
        config = Config.load()
        provider = OpenAILive(config)
        session = RealtimeSession(
            config, provider, RecordingBody(config), FakeMic([], rate=provider.input_rate), FakeOut(provider.output_rate)
        )

        def speak(key, start, text):
            session.provider._handle(
                {"type": "session.input_transcript.delta", "start_ms": start, "end_ms": start + 700, "delta": text}
            )
            session.provider._handle({"type": "session.delegation.created", "delegation": {"id": key}, "offset_ms": start + 800})
            return RealtimeEvent("tool_call", turn=key)

        pending = self.setting()
        args = {"request_id": pending["request_id"], "code": pending["confirmation_code"]}
        command = speak("command", 12000, "Set white balance to 6000")
        issued = session._current_utterance(command, 0)
        self.tools.bind_command_utterance(args["request_id"], issued[0])
        cancellation = self.tools.admit("camera_confirm_command")
        with self.assertRaisesRegex(ConfigError, "new microphone utterance"):
            self.tools.confirm_command(args, session._current_utterance(command, 0), cancellation)
        session.provider = session.provider.fresh()
        answer = speak("answer", 0, "Yes " + args["code"])
        self.assertIsNone(session._current_utterance(command, 0))
        self.assertTrue(self.tools.confirm_command(args, session._current_utterance(answer, 0), cancellation).result["ok"])

    def test_default_asks_every_time_and_disabling_code_still_checks_phone_audio(self):
        pending = self.setting()
        self.confirm(pending)
        self.setting(request_id=pending["request_id"])
        self.assertTrue(self.setting("6100")["confirmation_required"])
        self.tools = CompanionTools(self.camera, "Mochi", command_policy=VoiceCommandPolicy(require_confirmation=False))
        self.assertTrue(self.setting()["changed"])
        self.camera.command_audio.side_effect = ConfigError("Select a headset microphone and output")
        with self.assertRaisesRegex(ConfigError, "headset"):
            self.setting("6200")
        self.assertEqual(self.camera.set_setting.call_count, 2)

    def test_setting_authorization_covers_objects_and_settings_without_extending_expiry(self):
        self.tools = CompanionTools(self.camera, "Mochi", command_policy=VoiceCommandPolicy(authorization_seconds=300))
        with patch("opticnerve.companion.tools.time.monotonic", return_value=100):
            pending = self.setting()
            self.assertEqual(self.confirm(pending)["authorization_remaining_seconds"], 300)
            self.setting(request_id=pending["request_id"])
        with patch("opticnerve.companion.tools.time.monotonic", return_value=390):
            self.assertFalse(self.object()["confirmation_required"])
            self.assertEqual(self.tools._approval.deadline, 400)
            self.assertEqual(self.setting("6100")["authorization_remaining_seconds"], 10)
        with patch("opticnerve.companion.tools.time.monotonic", return_value=400):
            self.assertTrue(self.setting("6200")["confirmation_required"])

    def test_object_confirmation_also_authorizes_settings(self):
        self.tools = CompanionTools(self.camera, "Mochi", command_policy=VoiceCommandPolicy(authorization_seconds=600))
        pending = self.object()
        self.confirm(pending)
        result = self.setting()
        self.assertTrue(result["changed"])
        self.assertGreater(result["authorization_remaining_seconds"], 590)

    def test_audio_changes_and_conversation_end_revoke_the_window(self):
        self.tools = CompanionTools(self.camera, "Mochi", command_policy=VoiceCommandPolicy(authorization_seconds=3600))
        self.confirm(self.setting())
        original = self.audio
        self.audio = phone_audio_state(observed_ns=original["observed_ns"] + 1)
        self.audio["output"] = self.audio["outputs"][1]
        self.tools.observe_audio(self.audio)
        self.audio = original
        self.assertTrue(self.setting()["confirmation_required"])
        self.tools.close()
        self.assertEqual(self.tools._authorized_until, 0)
        self.assertIsNone(self.tools._approval)

    def test_durations_are_explicit_and_unsupported_values_fail(self):
        for seconds in AUTHORIZATION_SECONDS:
            value = {"require_headset": True, "require_confirmation": True, "authorization_seconds": seconds}
            self.assertEqual(VoiceCommandPolicy.read(value).authorization_seconds, seconds)
        for seconds in (True, -1, 60, 3601, "300"):
            with self.assertRaises(ConfigError):
                VoiceCommandPolicy(authorization_seconds=seconds)
        self.assertNotIn("camera_confirm_command", VISION_TOOLS)
        self.camera.can_track = False
        self.assertIn("camera_confirm_command", {tool.name for tool in self.tools.catalog([])})

    def test_voice_setting_rpc_carries_the_exact_audio_guard(self):
        camera = RemoteCamera(None, can_record=True, can_track=True, can_settings=True)
        current = {**SettingsCamera().settings(), "changed": True}
        with (
            patch.object(camera, "_call", return_value=current) as call,
            patch.object(camera, "_settings_reply", return_value=current),
        ):
            guard = {"audio": audio_identity(self.audio), "expires_ns": 30_000_000_001}
            camera.set_setting("color_profile", "d_log_m", voice_guard=guard)
            arguments = call.call_args.args[1]
            self.assertEqual(arguments["voice_guard"], guard)
            validate_command("set_setting", arguments, PHONE_COMMANDS)
            with self.assertRaises(ConfigError):
                validate_command("set_setting", {**arguments, "voice_guard": ["fake"]}, PHONE_COMMANDS)

    def test_approved_noop_consumes_the_exact_request(self):
        pending = self.setting()
        self.confirm(pending)
        current = self.camera.settings.return_value
        self.camera.settings.return_value = {**current, "white_balance": {"mode": "manual", "kelvin": 6000}}
        with self.assertRaises(ConfigError):
            self.setting(request_id="wrong")
        self.assertFalse(self.setting(request_id=pending["request_id"])["changed"])
        self.camera.set_setting.assert_not_called()
        self.camera.settings.return_value = current
        with self.assertRaises(ConfigError):
            self.setting(request_id=pending["request_id"])

    def test_unchanged_audio_operations_preserve_the_window_but_a_round_trip_revokes_it(self):
        self.tools = CompanionTools(self.camera, "Mochi", command_policy=VoiceCommandPolicy(authorization_seconds=300))
        self.confirm(self.setting())
        for name, args in (
            ("audio_check", {"microphone": "conversation"}),
            ("voice_route", {"output": self.audio["output"]["key"]}),
        ):
            self.tools.admit(name, args)
            self.tools.observe_audio(self.audio)
            self.assertGreater(self.tools._authorization_remaining(self.audio), 0)
        # A -> B -> A still changes the phone's route generation, even if B's event was delayed.
        self.audio = {**self.audio, "route_revision": 2, "observed_ns": 2}
        self.assertTrue(self.setting()["confirmation_required"])

    def test_phone_guard_cannot_outlive_the_shared_window(self):
        self.tools = CompanionTools(self.camera, "Mochi", command_policy=VoiceCommandPolicy(authorization_seconds=300))
        with patch("opticnerve.companion.tools.time.monotonic", return_value=100):
            self.confirm(self.setting())
        self.audio = {**self.audio, "observed_ns": 290_000_000_001}
        with patch("opticnerve.companion.tools.time.monotonic", return_value=390):
            self.setting("6100")
        self.assertEqual(self.camera.set_setting.call_args.kwargs["voice_guard"]["expires_ns"], 300_000_000_001)

    def test_local_camera_only_offers_read_settings_and_confirmation_fails_clearly(self):
        self.camera.routes_voice = False
        names = {tool.name for tool in self.tools.catalog([])}
        self.assertIn("camera_settings", names)
        self.assertNotIn("camera_set_setting", names)
        self.assertNotIn("camera_confirm_command", names)
        with self.assertRaisesRegex(ConfigError, "Android"):
            self.tools.confirm_command({}, (2, "77"), self.tools.admit("camera_confirm_command"))
