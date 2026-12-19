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
        bad_rate = SimpleNamespace(name="openai-live", input_rate=44100, output_rate=44100)
        with self.assertRaisesRegex(ConfigError, "8/16/24 kHz"):
            create_processor("aec-nvidia", bad_rate, 1.0)
        with patch("opticnerve.realtime.processing.MicrophoneProcessor") as mp:
            create_processor("aec-nvidia", SimpleNamespace(name="openai-live", input_rate=8000, output_rate=8000), 0.6)
            mp.assert_called_once_with(8000, 0.6, capture_rate=8000)
        with patch("opticnerve.realtime.processing.MicrophoneProcessor") as mp:
            create_processor("aec-nvidia", SimpleNamespace(name="openai-live", input_rate=24000, output_rate=24000), 1.0)
            mp.assert_called_once_with(24000, 1.0, capture_rate=24000)

    def test_openai_live_local_activity_barge_in_and_no_barge_in(self):
        # 8 kHz C210 telephone stream with aec-nvidia: continuous pass + local VAD barge-in when speaking.
        quiet_8k = bytes(320)
        voice_8k = square(0.02, 20, 8000)
        detector = SimpleNamespace(is_speech=lambda pcm, rate: pcm == voice_8k and rate == 8000)
        real_import = builtins.__import__
        with patch(
            "builtins.__import__",
            side_effect=lambda name, *args, **kwargs: (
                SimpleNamespace(Vad=lambda mode: detector) if name == "webrtcvad" else real_import(name, *args, **kwargs)
            ),
        ):
            provider = FakeProvider()
            provider.name = "openai-live"
            provider.input_rate = 8000
            provider.output_rate = 8000
            out = FakeOut(speaking=True, rate=8000)
            mic = FakeMic([], rate=8000)
            session = RealtimeSession(
                self.config,
                provider,
                RecordingBody(self.config),
                mic,
                out,
                local_activity=True,
                barge_in=True,
                gate="always",
                log=lambda line: None,
            )
            self.addCleanup(session._motion_executor.shutdown, wait=True)
            self.addCleanup(session._io_executor.shutdown, wait=True)
            self.assertIsNotNone(session._local_speech)
            self.assertIsNone(session._speech_activity)
            self.assertFalse(getattr(provider, "manual_activity", False))
            session._current_turn = "speech-1"

            async def run_barge():
                now = time.monotonic()
                # 180 ms of speech BEFORE the pet starts speaking + 20 ms overlap must NOT false-trigger barge-in.
                out.speaking_flag = False
                for i in range(9):
                    await session._send_chunk((now + i * 0.02, voice_8k, 0.0001))
                out.speaking_flag = True
                await session._send_chunk((now + 0.18, voice_8k, 0.0001))
                # Quiet frames during the 900 ms VAD hangover while speaking must NOT trigger barge-in either.
                for i in range(10):
                    await session._send_chunk((now + 0.20 + i * 0.02, quiet_8k, 0.0))
                self.assertTrue(session._local_speech.active)
                self.assertEqual(out.cleared, 0)
                self.assertEqual(session.stats["barge_ins"], 0)
                # Sustained 200 ms of speech during the <900 ms hangover DOES trigger barge-in.
                for i in range(10):
                    await session._send_chunk((now + 0.40 + i * 0.02, voice_8k, 0.0001))
                self.assertEqual(out.cleared, 1)
                self.assertIn("speech-1", session._cancelled_turns)
                self.assertEqual(session.stats["barge_ins"], 1)
                # A second SpeechGate stretch arriving while the user keeps talking is also cut after 200 ms.
                session._on_audio(RealtimeEvent(kind="audio", turn="speech-2", pcm=quiet_8k, rate=8000))
                for i in range(10):
                    await session._send_chunk((now + 0.60 + i * 0.02, voice_8k, 0.0001))
                self.assertEqual(out.cleared, 2)
                self.assertIn("speech-2", session._cancelled_turns)
                self.assertEqual(session.stats["barge_ins"], 2)
                # 180 ms of voice on one turn + 20 ms after a new turn begins (without prior barge-in)
                # must NOT prematurely cancel the new turn while output stays speaking.
                session._on_audio(RealtimeEvent(kind="audio", turn="speech-3", pcm=quiet_8k, rate=8000))
                for i in range(9):
                    await session._send_chunk((now + 0.80 + i * 0.02, voice_8k, 0.0001))
                self.assertEqual(out.cleared, 2)
                session._on_audio(RealtimeEvent(kind="audio", turn="speech-4", pcm=quiet_8k, rate=8000))
                await session._send_chunk((now + 0.98, voice_8k, 0.0001))
                self.assertEqual(out.cleared, 2)
                self.assertNotIn("speech-4", session._cancelled_turns)
                for i in range(9):
                    await session._send_chunk((now + 1.00 + i * 0.02, voice_8k, 0.0001))
                self.assertEqual(out.cleared, 3)
                self.assertIn("speech-4", session._cancelled_turns)
                self.assertEqual(session.stats["barge_ins"], 3)
                self.assertEqual(len(provider.audio), 59)

            asyncio.run(run_barge())

            # Leaving REC standby resets SpeechActivity so stale 900 ms hangover does not fake post-REC speech.
            from opticnerve.companion.recording_voice import RecordingState

            clock = [time.monotonic()]
            rec_state = RecordingState()
            rec_state.observe(False, clock[0])
            p_first = FakeProvider()
            p_first.name = "openai-live"
            p_first.input_rate = 8000
            p_first.output_rate = 8000
            p_second = FakeProvider()
            p_second.name = "openai-live"
            p_second.input_rate = 8000
            p_second.output_rate = 8000
            rec_mic = FakeMic([], rate=8000, end=False)
            rec_standby = AsyncMock()
            rec_session = RealtimeSession(
                self.config,
                p_first,
                RecordingBody(self.config),
                rec_mic,
                FakeOut(speaking=False, rate=8000),
                local_activity=True,
                gate="voice",
                attention=FakeAttention(True, True),
                recording=rec_state,
                recording_standby=rec_standby,
                next_provider=lambda: p_second,
                clock=lambda: clock[0],
                log=lambda line: None,
            )

            async def run_rec_standby_reset():
                with (
                    patch("opticnerve.realtime.session.TICK_SECONDS", 0.01),
                    patch("opticnerve.realtime.session.PUMP_POLL_SECONDS", 0.01),
                ):
                    task = asyncio.create_task(rec_session.run())
                    try:
                        async with asyncio.timeout(2):
                            while not rec_session.waiting:
                                await asyncio.sleep(0.005)
                        # Open via real voice gate (leaving _local_speech active in its 900 ms hangover).
                        base = rec_state.changed_at + 0.05
                        for i in range(10):
                            rec_mic.queue.put((base + i * 0.02, voice_8k, 0.02))
                        async with asyncio.timeout(2):
                            while rec_session._connected_at is None or len(p_first.audio) < 10:
                                await asyncio.sleep(0.005)
                        self.assertTrue(rec_session._local_speech.active)
                        # Advance clock so the first segment records connected time, then start REC into standby.
                        clock[0] += 5.0
                        rec_state.observe(True, clock[0])
                        async with asyncio.timeout(2):
                            while rec_standby.await_count == 0:
                                await asyncio.sleep(0.005)
                        clock[0] += 1.0
                        rec_state.observe(False, clock[0])
                        # Silent chunk triggers recording_stopped reconnect without voice.
                        after_rec = rec_state.changed_at + 0.05
                        rec_mic.queue.put((after_rec, quiet_8k, 0.0))
                        async with asyncio.timeout(2):
                            while rec_session.provider is not p_second or rec_session._connected_at is None:
                                await asyncio.sleep(0.005)
                        self.assertFalse(rec_session._local_speech.active)
                        self.assertTrue(rec_session._fresh_voice_required)
                        self.assertTrue(rec_session._awaiting_post_rec_speech)
                        rec_mic.queue.put((after_rec + 0.02, quiet_8k, 0.0))
                        async with asyncio.timeout(2):
                            while len(p_second.audio) < 2:
                                await asyncio.sleep(0.005)
                        self.assertTrue(rec_session._fresh_voice_required)
                        self.assertTrue(rec_session._awaiting_post_rec_speech)
                    finally:
                        rec_session.request_stop()
                        await asyncio.wait_for(task, 2)

            asyncio.run(run_rec_standby_reset())

            # --no-barge-in mutes to silence while speaking, then resumes passing cleaned speech when silent.
            provider2 = FakeProvider()
            provider2.name = "openai-live"
            provider2.input_rate = 8000
            provider2.output_rate = 8000
            out2 = FakeOut(speaking=True, rate=8000)
            session2 = RealtimeSession(
                self.config,
                provider2,
                RecordingBody(self.config),
                FakeMic([], rate=8000),
                out2,
                local_activity=True,
                barge_in=False,
                gate="always",
                log=lambda line: None,
            )
            self.addCleanup(session2._motion_executor.shutdown, wait=True)
            self.addCleanup(session2._io_executor.shutdown, wait=True)

            async def run_no_barge():
                now = time.monotonic()
                for i in range(12):
                    await session2._send_chunk((now + i * 0.02, voice_8k, 0.02))
                self.assertEqual(out2.cleared, 0)
                self.assertEqual(provider2.audio, [quiet_8k] * 12)
                out2.speaking_flag = False
                await session2._send_chunk((now + 0.3, voice_8k, 0.02))
                self.assertEqual(provider2.audio[-1], voice_8k)

            asyncio.run(run_no_barge())

    @unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("av"), "requires audio-processing extras")
    def test_microphone_processor_and_vad_resample_exact_20ms_frames_for_8k_and_24k(self):
        import numpy as np

        from opticnerve.body import AudioStream
        from opticnerve.realtime.processing import MicrophoneProcessor

        seen_rates = []
        detector = SimpleNamespace(
            is_speech=lambda pcm, rate: seen_rates.append((len(pcm), rate)) or (np.max(np.abs(np.frombuffer(pcm, "<i2"))) > 500)
        )
        native_aec = SimpleNamespace(EchoCanceller=lambda **kwargs: SimpleNamespace(process=lambda near, far: near))
        real_import = builtins.__import__
        fake_denoiser = SimpleNamespace(process=lambda pcm: pcm, close=lambda: None)

        def fake_import(name, *args, **kwargs):
            if name == "webrtcvad":
                return SimpleNamespace(Vad=lambda mode: detector)
            if name == "pywebrtc_audio":
                return native_aec
            return real_import(name, *args, **kwargs)

        with (
            patch("builtins.__import__", side_effect=fake_import),
            patch("opticnerve.realtime.processing.NvidiaDenoiser", return_value=fake_denoiser),
        ):
            for rate in (8000, 24000):
                proc = MicrophoneProcessor(rate, 0.8, capture_rate=rate)
                self.assertEqual(proc.capture_rate, rate)
                samples_per_frame = rate // 50
                expected_bytes = samples_per_frame * 2
                # Speech-band 440 Hz tone (not Nyquist fs/2) should survive 8<->16 and 24<->16 anti-aliasing cleanly.
                t = np.arange(samples_per_frame, dtype=np.float64) / rate
                for idx in range(50):
                    phase = idx * 0.02
                    wave = np.rint(np.sin(2.0 * np.pi * 440.0 * (t + phase)) * 4000.0).astype("<i2").tobytes()
                    out = proc.capture(wave, 10.0 + phase)
                    self.assertEqual(len(out), expected_bytes)
                self.assertGreater(int(np.max(np.abs(np.frombuffer(out, "<i2")))), 2500)

            # 24 kHz SpeechActivity resamples 20 ms chunks to 16 kHz for webrtcvad.
            seen_rates.clear()
            vad24 = SpeechActivity(24000)
            t24 = np.arange(480, dtype=np.float64) / 24000
            quiet24 = bytes(960)
            changes = [
                vad24.feed(np.rint(np.sin(2.0 * np.pi * 440.0 * (t24 + idx * 0.02)) * 4000.0).astype("<i2").tobytes())
                for idx in range(10)
            ]
            self.assertEqual(changes[-1], "start")
            self.assertTrue(all(item == (640, 16000) for item in seen_rates))
            end_changes = [vad24.feed(quiet24) for _ in range(46)]
            self.assertIn("end", end_changes)

            # AudioStream rejects mismatched processor capture_rate before starting FFmpeg.
            with self.assertRaisesRegex(ConfigError, "8000 Hz audio in 20 ms chunks"):
                AudioStream(self.config, sample_rate=16000, chunk_ms=20, processor=SimpleNamespace(capture_rate=8000))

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
