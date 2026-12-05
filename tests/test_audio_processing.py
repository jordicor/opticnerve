import asyncio
import builtins
import importlib.util
import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from opticnerve import paths
from opticnerve.body import RecordingBody
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.realtime import RealtimeEvent
from opticnerve.realtime.gemini import GeminiLive, gemini_setup_message
from opticnerve.realtime.processing import (
    SETTINGS_FILE,
    EchoStream,
    SpeechActivity,
    create_processor,
    processing_mode,
    save_processing_mode,
)
from opticnerve.realtime.session import RealtimeSession, VoiceGate

from .helpers import temp_home
from .test_realtime import FakeMic, FakeOut, FakeProvider, square

QUIET = bytes(640)
VOICE = square(0.01)


class AudioProcessingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(temp_home({"GEMINI_API_KEY": "test-key"}))
        self.config = Config.load()
        # Classifier output is controlled; the real native classifier is exercised on saved audio separately.
        detector = SimpleNamespace(is_speech=lambda pcm, rate: pcm == VOICE)
        real_import = builtins.__import__
        self.enterContext(
            patch(
                "builtins.__import__",
                side_effect=lambda name, *args, **kwargs: (
                    SimpleNamespace(Vad=lambda mode: detector) if name == "webrtcvad" else real_import(name, *args, **kwargs)
                ),
            )
        )

    def test_settings_are_scoped_to_one_camera_and_invalid_settings_fail(self):
        self.assertEqual(processing_mode(""), "off")
        save_processing_mode("", "aec-nvidia")
        self.assertEqual(processing_mode(""), "aec-nvidia")
        self.assertEqual(processing_mode("other"), "off")
        self.assertEqual(processing_mode("", "off"), "off")
        path = paths.camera_runtime_file(SETTINGS_FILE, "")
        path.write_text(json.dumps({"mode": "guess"}), encoding="utf-8")
        with self.assertRaises(ConfigError):
            processing_mode("")
        with self.assertRaisesRegex(ConfigError, "requires Gemini"):
            create_processor("aec-nvidia", FakeProvider(), 1.0)

    def test_clean_speech_opens_gate_without_a_volume_threshold_and_keeps_preroll(self):
        gate = VoiceGate(16000, speech_activity=SpeechActivity())
        for _ in range(5):
            self.assertFalse(gate.feed(QUIET, 0))
        for _ in range(9):
            self.assertFalse(gate.feed(VOICE, 0.00001))
        self.assertTrue(gate.feed(VOICE, 0.00001))
        self.assertEqual(gate.preroll(), [QUIET] * 5 + [VOICE] * 10)
        self.assertFalse(gate.feed(VOICE, 1.0, trusted=False))
        self.assertEqual(gate.preroll(), [])

    def make_session(self, **kwargs):
        provider = FakeProvider()
        provider.name = "gemini"
        provider.send_activity = AsyncMock()
        out = FakeOut(speaking=True)
        session = RealtimeSession(
            self.config,
            provider,
            RecordingBody(self.config),
            FakeMic([]),
            out,
            local_activity=True,
            gate="always",
            log=lambda line: None,
            **kwargs,
        )
        self.addCleanup(session._motion_executor.shutdown, wait=True)
        self.addCleanup(session._io_executor.shutdown, wait=True)
        return session, provider, out

    def test_repeated_interruptions_keep_first_words_and_reject_old_output(self):
        session, provider, out = self.make_session()
        session._current_turn = "old"

        async def check():
            for frame in [QUIET] * 5 + [VOICE] * 10:
                await session._send_speech(frame)
            self.assertEqual(out.cleared, 1)
            self.assertEqual(provider.audio, [QUIET] * 5 + [VOICE] * 10)
            provider.send_activity.assert_awaited_once_with(True)
            session._on_audio(RealtimeEvent(kind="audio", turn="old", pcm=b"old", rate=24000))
            self.assertEqual(out.written, [])
            for _ in range(45):
                await session._send_speech(QUIET)
            self.assertEqual(provider.send_activity.await_args_list[-1].args, (False,))
            session._on_audio(RealtimeEvent(kind="audio", turn="new", pcm=b"new!", rate=24000))
            self.assertEqual(out.written, [b"new!"])
            for _ in range(10):
                await session._send_speech(VOICE)
            self.assertEqual(out.cleared, 2)
            self.assertIn("new", session._cancelled_turns)

        asyncio.run(check())
        another, _, _ = self.make_session()
        self.assertFalse(another._speech_activity.active)
        self.assertEqual(list(another._speech_preroll), [])

    def test_no_barge_in_and_conversation_end_do_not_start_speech_during_output(self):
        session, provider, out = self.make_session(barge_in=False)

        async def check():
            for _ in range(20):
                await session._send_speech(VOICE)
            provider.send_activity.assert_not_awaited()
            self.assertEqual(out.cleared, 0)
            out.speaking_flag = False
            for _ in range(10):
                await session._send_speech(VOICE)
            session._ending_since = time.monotonic()
            await session._send_speech(QUIET)
            self.assertEqual([c.args for c in provider.send_activity.await_args_list], [(True,), (False,)])
            self.assertFalse(session._speech_activity.active)

        asyncio.run(check())

    def test_gemini_manual_activity_messages_and_setup(self):
        setup = gemini_setup_message("test", "", [], manual_activity=True, activity_interrupts=False)["setup"]
        self.assertEqual(
            setup["realtimeInputConfig"],
            {
                "automaticActivityDetection": {"disabled": True},
                "activityHandling": "NO_INTERRUPTION",
            },
        )
        provider = GeminiLive(self.config)
        provider.manual_activity = True
        provider._send_json = AsyncMock()

        async def check():
            await provider.send_activity(True)
            await provider.send_activity(False)

        asyncio.run(check())
        self.assertEqual(
            [c.args[0] for c in provider._send_json.await_args_list],
            [
                {"realtimeInput": {"activityStart": {}}},
                {"realtimeInput": {"activityEnd": {}}},
            ],
        )

    @unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("av"), "requires audio-processing extras")
    def test_echo_reference_tracks_played_samples_and_effective_gain(self):
        import numpy as np

        # Return the far-end signal so the test can inspect exactly what AEC receives.
        native = SimpleNamespace(EchoCanceller=lambda **kwargs: SimpleNamespace(process=lambda near, far: far))
        real_import = builtins.__import__
        with patch(
            "builtins.__import__",
            side_effect=lambda name, *args, **kwargs: native if name == "pywebrtc_audio" else real_import(name, *args, **kwargs),
        ):
            echo = EchoStream(16000, gain=0.5)
        for index in range(3):
            frame = np.full(320, 2000 + index * 200, np.int16).tobytes()
            echo.render(frame, 10.0 + index * 0.02)
        # A burst delivers all three microphone chunks at the same wall time.
        # First establish the clock, then catch up without reusing the latest reference.
        first = echo.capture(QUIET, 10.02)
        second = echo.capture(QUIET, 10.06)
        third = echo.capture(QUIET, 10.06)
        self.assertEqual([np.frombuffer(x, "<i2")[0] for x in (first, second, third)], [1000, 1100, 1200])
