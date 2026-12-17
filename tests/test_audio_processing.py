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
from .test_realtime import FakeAttention, FakeContinuousProvider, FakeMic, FakeOut, FakeProvider, square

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

    def test_duplex_uses_local_speech_only_to_open_the_conversation(self):
        provider = FakeContinuousProvider()
        provider.name = "gemini"
        with self.assertRaisesRegex(ConfigError, "--no-barge-in"):
            RealtimeSession(
                self.config,
                provider,
                RecordingBody(self.config),
                FakeMic([]),
                FakeOut(),
                barge_in=False,
                log=lambda line: None,
            )
        out = FakeOut(speaking=True)
        # Ignore the pet's own sound. The classifier detects quiet speech below the energy threshold.
        blocked = iter(["speaking"] * 12)
        frames = [QUIET] * 5 + [VOICE] * 10 + [QUIET] * 2 + [VOICE] * 16
        mic = FakeMic([(time.monotonic(), frame, 0.00001) for frame in [VOICE] * 12 + frames])
        session = RealtimeSession(
            self.config,
            provider,
            RecordingBody(self.config),
            mic,
            out,
            gate="voice",
            attention=FakeAttention(looking=True, named=None),
            input_gate=lambda: next(blocked, None),
            local_activity=True,
            log=lambda line: None,
        )
        summary = asyncio.run(asyncio.wait_for(session.run(), 3))
        self.assertEqual(summary["opened_because"], "looking")
        self.assertTrue(summary["local_activity"])
        self.assertEqual(summary["barge_ins"], 0)
        self.assertEqual(session._local_turn, 1)
        self.assertEqual(provider.audio, frames)
        self.assertFalse(getattr(provider, "manual_activity", False))
        self.assertEqual(out.cleared, 0)
        self.assertEqual(provider.cancels, [])

    def test_duplex_quiet_cleaned_speech_unblocks_history_and_tracks_activity(self):
        provider = FakeContinuousProvider()
        provider.name = "gemini"
        out = FakeOut(speaking=True)
        mic = FakeMic([], end=False)
        clock = [100.0]
        frames = [QUIET] * 2 + [VOICE] * 10 + [QUIET] * 2
        session = RealtimeSession(
            self.config,
            provider,
            RecordingBody(self.config),
            mic,
            out,
            gate="always",
            history=lambda audience: [("user", "Earlier question")],
            local_activity=True,
            clock=lambda: clock[0],
            log=lambda line: None,
        )
        self.assertIsNotNone(session._local_speech)
        self.assertIsNone(session._speech_activity)

        async def check():
            task = asyncio.create_task(session.run())
            try:
                async with asyncio.timeout(2):
                    while session._connected_at is None:
                        await asyncio.sleep(0.005)
                self.assertTrue(session._fresh_voice_required)
                self.assertEqual(session._last_activity, 100.0)
                provider.emit(kind="tool_call", call_id="early", name="look_at", args={"pan": 0.2, "tilt": 0.0})
                await provider.wait_results(1)
                self.assertFalse(provider.results[0][2]["ok"])

                clock[0] = 105.0
                for frame in frames:
                    mic.queue.put((clock[0], frame, 0.00001))
                async with asyncio.timeout(2):
                    while session._fresh_voice_required or len(provider.audio) < len(frames):
                        await asyncio.sleep(0.005)
                self.assertTrue(session._fresh_voice_heard)
                self.assertEqual(session._local_turn, 1)
                self.assertEqual(session._speech_turn, 1)
                self.assertEqual(session._last_activity, 105.0)

                provider.emit(kind="tool_call", call_id="fresh", name="look_at", args={"pan": 0.2, "tilt": 0.0})
                await provider.wait_results(2)
                self.assertTrue(provider.results[1][2]["ok"])
                session.request_stop()
                return await asyncio.wait_for(task, 2)
            finally:
                if not task.done():
                    session.request_stop()
                    await asyncio.gather(task, return_exceptions=True)

        summary = asyncio.run(check())
        self.assertTrue(summary["local_activity"])
        self.assertEqual(summary["barge_ins"], 0)
        self.assertEqual(provider.audio, frames)
        self.assertFalse(getattr(provider, "manual_activity", False))
        self.assertEqual(out.cleared, 0)
        self.assertEqual(provider.cancels, [])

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
