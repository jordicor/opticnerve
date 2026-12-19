import asyncio
import base64
import dataclasses
import io
import json
import math
import os
import queue
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from unittest.mock import Mock, patch

from opticnerve import files, memory, paths
from opticnerve.body import RecordingBody, pcm16_rms
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.memory import Audience
from opticnerve.mind.seek import Found
from opticnerve.probes import EchoCalibration
from opticnerve.realtime import RealtimeEvent, ToolSpec, VisionState, create_provider, validate_ws_url
from opticnerve.realtime import budget as usage
from opticnerve.realtime import session as session_module
from opticnerve.realtime.audio import (
    LocalSpeaker,
    SpeechGate,
    VoiceBus,
    alaw_decode,
    alaw_encode,
    local_speaker_command,
    mix_pcm16,
    pcm16_bytes,
    pcm16_samples,
    resample_pcm16,
    sweep_pcm,
    voice_bus_command,
)
from opticnerve.realtime.gemini import GeminiLive, gemini_setup_message, history_turns, parse_duration_seconds
from opticnerve.realtime.openai_compat import OpenAICompatRealtime, session_update_message
from opticnerve.realtime.openai_live import BACKEND_PREAMBLE, OpenAILive, live_session_config
from opticnerve.realtime.session import EnergyVad, HalfDuplex, RealtimeSession, VoiceGate
from opticnerve.realtime.tools import VISION_GUIDANCE, ToolRunner, build_instructions, build_tools

try:
    # onvif.client calls logging.basicConfig(level=INFO) at import time; keep the test run's logging as it is.
    with patch("logging.basicConfig"):
        from onvif.exceptions import ONVIFError
        from zeep.exceptions import Fault
except ImportError:  # onvif-zeep is a core dependency; only a broken install lacks it
    ONVIFError = Fault = None

from .helpers import enroll_owner, temp_home

HAS_FFMPEG = shutil.which("ffmpeg") is not None
try:
    import websockets.asyncio.server  # noqa: F401

    HAS_WEBSOCKETS = True
except ImportError:
    HAS_WEBSOCKETS = False

KEYS = {"GEMINI_API_KEY": "gemini-test-key", "OPENAI_API_KEY": "openai-test-key", "XAI_API_KEY": "xai-test-key"}
MIC_RATE = 16000
OUT_RATE = 24000
REPO_ROOT = Path(__file__).resolve().parents[1]


def square(amplitude: float, ms: float = 20, rate: int = MIC_RATE) -> bytes:
    """Constant-magnitude PCM whose RMS is exactly ``amplitude`` (0..1)."""
    value = int(amplitude * 32767)
    count = int(rate * ms / 1000)
    return pcm16_bytes(array("h", [value if index % 2 else -value for index in range(count)]))


def mic_item(amplitude: float, ms: float = 20) -> tuple:
    chunk = square(amplitude, ms)
    return (time.monotonic(), chunk, pcm16_rms(chunk))


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


# ---------------------------------------------------------------------------
# Audio helpers and paced outputs


class PcmHelpersTests(unittest.TestCase):
    def test_alaw_round_trip_keeps_13_bit_precision(self):
        pcm = sweep_pcm(8000, 0.2, 300, 3400, 0.8)
        decoded = array("h")
        decoded.frombytes(alaw_decode(alaw_encode(pcm)))
        original = array("h")
        original.frombytes(pcm)
        self.assertEqual(len(decoded), len(original))
        worst = max(abs(a - b) / max(1, abs(a)) for a, b in zip(original, decoded) if abs(a) > 1000)
        self.assertLess(worst, 0.07)

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg is not installed")
    def test_alaw_decodes_like_ffmpeg_and_encodes_like_g711(self):
        pcm = sweep_pcm(8000, 0.3, 100, 3900, 0.9) + square(1.0, 20, 8000) + bytes(320)
        with tempfile.TemporaryDirectory() as directory:
            raw, encoded, decoded = (Path(directory) / name for name in ("in.raw", "out.alaw", "back.raw"))
            raw.write_bytes(pcm)
            base = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
            subprocess.run(
                base + ["-f", "s16le", "-ar", "8000", "-i", str(raw), "-c:a", "pcm_alaw", "-f", "alaw", str(encoded)], check=True
            )
            subprocess.run(base + ["-f", "alaw", "-ar", "8000", "-i", str(encoded), "-f", "s16le", str(decoded)], check=True)
            self.assertEqual(alaw_decode(encoded.read_bytes()), decoded.read_bytes())
            # ffmpeg picks the nearest level even across a G.711 segment edge; the reference encoder keeps the
            # standard decision levels, so the two only differ right at those edges.
            ours, theirs = alaw_encode(pcm), encoded.read_bytes()
            mismatches = sum(a != b for a, b in zip(ours, theirs))
            self.assertEqual(len(ours), len(theirs))
            self.assertLess(mismatches / len(ours), 0.02)

    def test_resample_and_mix(self):
        pcm = square(0.5, 100, 16000)
        self.assertEqual(len(resample_pcm16(pcm, 16000, 8000)), len(pcm) // 2)
        self.assertEqual(len(resample_pcm16(pcm, 16000, 24000)), len(pcm) * 3 // 2)
        loud = mix_pcm16(square(0.9, 10), square(0.9, 20))
        self.assertEqual(len(loud), len(square(0.9, 20)))
        samples = array("h")
        samples.frombytes(loud)
        self.assertEqual(max(samples), 32767)  # saturated, not wrapped
        with self.assertRaises(ValueError):
            alaw_encode(b"\x00")

    def test_command_lines(self):
        cmd = voice_bus_command(24000, "rtsp://127.0.0.1:8554/tapo_cam_voice", "pcma")
        self.assertEqual(cmd[cmd.index("-ar") + 1], "24000")
        self.assertEqual(cmd[cmd.index("-c:a") + 1], "pcm_alaw")
        self.assertEqual(cmd[-4:], ["rtsp", "-rtsp_transport", "tcp", "rtsp://127.0.0.1:8554/tapo_cam_voice"])
        self.assertIn("aresample=8000,asetnsamples=n=640:p=0,arealtime", cmd)
        mulaw = voice_bus_command(8000, "rtsp://127.0.0.1:8554/tapo_cam_voice", "pcmu")
        self.assertEqual(mulaw[mulaw.index("-c:a") + 1], "pcm_mulaw")
        self.assertIn("aresample=8000,asetnsamples=n=640:p=0,arealtime", mulaw)
        play = local_speaker_command(24000)
        self.assertEqual(play[0], "ffplay")
        self.assertEqual(play[-6:], ["-f", "s16le", "-ar", "24000", "-i", "-"])
        self.assertIn("-nodisp", play)
        self.assertNotIn("-ac", play)


class FakeStdin:
    def __init__(self):
        self.data = bytearray()
        self.writes = 0
        self.closed = False
        self.lock = threading.Lock()

    def write(self, data: bytes) -> None:
        with self.lock:
            self.data.extend(data)
            self.writes += 1

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class FakeProcess:
    def __init__(self, cmd: List[str], **kwargs: Any):
        self.cmd = cmd
        self.stdin = FakeStdin()
        self.stderr = io.BytesIO(b"")
        self.returncode: Optional[int] = None

    def poll(self) -> Optional[int]:
        return self.returncode

    def wait(self, timeout: Optional[float] = None) -> int:
        self.returncode = 0
        return 0

    def kill(self) -> None:
        self.returncode = -9


class PacedOutputTests(unittest.TestCase):
    def test_render_reference_is_only_dispatched_audio_including_mixed_sounds(self):
        rendered = []
        speaker = LocalSpeaker(8000, tail_seconds=0, popen=self.popen, on_render=lambda pcm, at: rendered.append(pcm))
        try:
            speaker.write(square(0.1, 2000, 8000))
            speaker.mix(square(0.1, 100, 8000))
            time.sleep(0.14)
            self.assertGreater(speaker.clear(), 1.5)
            time.sleep(0.04)
        finally:
            speaker.close()
        self.assertEqual(b"".join(rendered), bytes(self.processes[0].stdin.data))
        self.assertTrue(any(pcm16_rms(chunk) > 0.15 for chunk in rendered))
        self.assertLess(len(b"".join(rendered)), 8000)

    def setUp(self):
        self.processes: List[FakeProcess] = []

    def popen(self, cmd: List[str], **kwargs: Any) -> FakeProcess:
        process = FakeProcess(cmd, **kwargs)
        self.processes.append(process)
        return process

    def test_local_speaker_writes_silence_when_idle_and_audio_in_order(self):
        speaker = LocalSpeaker(8000, tail_seconds=0.05, popen=self.popen)
        try:
            time.sleep(0.25)
            stdin = self.processes[0].stdin
            with stdin.lock:
                idle = bytes(stdin.data)
            self.assertGreaterEqual(len(idle), 320 * 5)
            self.assertEqual(idle, bytes(len(idle)))
            self.assertFalse(speaker.speaking())
            tone = square(0.5, 100, 8000)
            speaker.write(tone)
            self.assertTrue(speaker.speaking())
            self.assertTrue(speaker.flush(timeout=3))
            self.assertFalse(speaker.speaking())
            with stdin.lock:
                self.assertIn(tone, bytes(stdin.data))
            self.assertGreater(speaker.stats()["audio_seconds"], 0.09)
        finally:
            speaker.close()
        self.assertTrue(self.processes[0].stdin.closed)
        self.assertEqual(self.processes[0].cmd[0], "ffplay")

    def test_clear_drops_pending_audio_and_mix_overlays_it(self):
        speaker = LocalSpeaker(8000, tail_seconds=0.0, popen=self.popen)
        try:
            speaker.write(square(0.1, 2000, 8000))
            speaker.mix(square(0.1, 100, 8000))
            self.assertGreater(speaker.pending_seconds(), 1.5)
            self.assertGreater(speaker.clear(), 1.5)
            self.assertEqual(speaker.pending_seconds(), 0.0)
            with self.assertRaises(ValueError):
                speaker.write(b"\x00")
        finally:
            speaker.close()

    def test_dead_process_fails_every_later_call(self):
        speaker = LocalSpeaker(8000, popen=self.popen)
        try:
            self.processes[0].returncode = 1
            deadline = time.monotonic() + 2
            while speaker.stats()["running"] and time.monotonic() < deadline:
                time.sleep(0.01)
            with self.assertRaisesRegex(RuntimeError, "exited with code 1"):
                speaker.write(square(0.1))
        finally:
            speaker.close()

    def test_close_kills_a_child_that_stopped_reading(self):
        # The pacer is stuck in stdin.write, and closing stdin would wait behind that write.
        killed = threading.Event()

        class StuckStdin(FakeStdin):
            def __init__(self):
                super().__init__()
                self.writing = threading.Event()
                self.io_lock = threading.Lock()

            def write(self, data: bytes) -> None:
                with self.io_lock:
                    self.writing.set()
                    if not killed.wait(timeout=3):
                        raise AssertionError("the child was never killed")
                    raise BrokenPipeError(32, "Broken pipe")

            def close(self) -> None:
                with self.io_lock:
                    self.closed = True

        class StuckProcess(FakeProcess):
            def __init__(self, cmd: List[str], **kwargs: Any):
                super().__init__(cmd, **kwargs)
                self.stdin = StuckStdin()
                self.kills = 0

            def kill(self) -> None:
                self.kills += 1
                killed.set()
                super().kill()

        processes: List[StuckProcess] = []

        def popen(cmd: List[str], **kwargs: Any) -> StuckProcess:
            processes.append(StuckProcess(cmd, **kwargs))
            return processes[-1]

        with patch("opticnerve.realtime.audio.CLOSE_TIMEOUT_SECONDS", 0.2):
            speaker = LocalSpeaker(8000, popen=popen)
            self.assertTrue(processes[0].stdin.writing.wait(timeout=2))
            started = time.monotonic()
            speaker.close()
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertGreaterEqual(processes[0].kills, 1)
        self.assertTrue(processes[0].stdin.closed)

    def test_voice_bus_publishes_at_once_but_plays_only_when_started(self):
        publisher = {"producers": [{"remote_addr": "127.0.0.1:50000"}], "consumers": []}
        playing = {"producers": [{"remote_addr": "127.0.0.1:50000"}], "consumers": [{"remote_addr": "127.0.0.1:50001"}]}
        with temp_home():
            config = Config.load()
            infos = [{"producers": None}, {"producers": None}, publisher, publisher, playing, playing, publisher]
            with (
                patch("opticnerve.realtime.audio.go2rtc_stream_info", side_effect=infos) as info,
                patch("opticnerve.realtime.audio.go2rtc_play_live", return_value={}) as play,
                patch("opticnerve.realtime.audio.stop_audio_go2rtc") as stop,
            ):
                bus = VoiceBus(config, sample_rate=24000, popen=self.popen)
                try:
                    self.assertEqual(info.call_args_list[0].args[1], "tapo_cam_voice")
                    self.assertIn("rtsp://127.0.0.1:8554/tapo_cam_voice", self.processes[0].cmd)
                    self.assertEqual(self.processes[0].cmd[self.processes[0].cmd.index("-c:a") + 1], "pcm_alaw")
                    # A session may wait hours at its gate: the camera speaker stays free until then.
                    play.assert_not_called()
                    bus.start_playback()
                    play.assert_called_once_with(config, "tapo_cam", "rtsp://127.0.0.1:8554/tapo_cam_voice")
                    bus.check_playback()
                    # Another POST to the camera stream replaced the live voice: go2rtc dropped its reader.
                    with self.assertRaisesRegex(RuntimeError, "stopped playing the live voice"):
                        bus.check_playback()
                    stop.assert_not_called()
                finally:
                    bus.close()
                stop.assert_called_once_with(config, "tapo_cam")

    def test_voice_bus_fails_when_go2rtc_never_pulls_the_voice(self):
        publisher = {"producers": [{"remote_addr": "127.0.0.1:50000"}], "consumers": []}
        with temp_home():
            config = Config.load()
            with (
                patch("opticnerve.realtime.audio.go2rtc_stream_info", side_effect=[{}] + [publisher] * 50),
                patch("opticnerve.realtime.audio.go2rtc_play_live", return_value={}),
                patch("opticnerve.realtime.audio.stop_audio_go2rtc") as stop,
            ):
                bus = VoiceBus(config, sample_rate=24000, ready_timeout=0.1, popen=self.popen)
                try:
                    with self.assertRaisesRegex(RuntimeError, "did not start playing tapo_cam_voice"):
                        bus.start_playback()
                finally:
                    bus.close()
                stop.assert_called_once_with(config, "tapo_cam")

    def test_voice_bus_codec_follows_the_clip_playback_setting(self):
        publisher = {"producers": [{"remote_addr": "127.0.0.1:50000"}]}
        with temp_home({"OPTICNERVE_GO2RTC_AUDIO_CODEC": "pcmu"}):
            with patch("opticnerve.realtime.audio.go2rtc_stream_info", side_effect=[{}, publisher]):
                VoiceBus(Config.load(), sample_rate=8000, popen=self.popen).close()
            self.assertEqual(self.processes[0].cmd[self.processes[0].cmd.index("-c:a") + 1], "pcm_mulaw")
        with temp_home({"OPTICNERVE_GO2RTC_AUDIO_CODEC": "opus"}):
            with patch("opticnerve.realtime.audio.go2rtc_stream_info") as info:
                with self.assertRaisesRegex(ConfigError, "OPTICNERVE_GO2RTC_AUDIO_CODEC pcma or pcmu; got 'opus'"):
                    VoiceBus(Config.load(), popen=self.popen)
            info.assert_not_called()
        self.assertEqual(len(self.processes), 1)

    def test_voice_bus_volume_and_playback_that_detaches_and_comes_back(self):
        publisher = {"producers": [{"remote_addr": "127.0.0.1:50000"}], "consumers": []}
        playing = {"producers": [{"remote_addr": "127.0.0.1:50000"}], "consumers": [{"remote_addr": "127.0.0.1:50001"}]}
        with temp_home({"OPTICNERVE_SPEAKER_VOLUME": "40"}):
            config = Config.load()
            with (
                patch("opticnerve.realtime.audio.go2rtc_stream_info", side_effect=[{}, publisher, playing, playing]),
                patch("opticnerve.realtime.audio.go2rtc_play_live", return_value={}) as play,
                patch("opticnerve.realtime.audio.stop_audio_go2rtc") as stop,
            ):
                bus = VoiceBus(config, sample_rate=24000, popen=self.popen)
                try:
                    cmd = self.processes[0].cmd
                    self.assertTrue(cmd[cmd.index("-af") + 1].startswith("volume=0.4000,aresample=8000"))
                    with self.assertRaisesRegex(RuntimeError, "does not play"):
                        bus.stop_playback()
                    bus.start_playback()
                    self.assertTrue(bus.playing)
                    bus.stop_playback()
                    self.assertFalse(bus.playing)
                    self.assertEqual(stop.call_count, 1)
                    bus.start_playback()
                    self.assertEqual(play.call_count, 2)
                finally:
                    bus.close()
                self.assertEqual(stop.call_count, 2)
        self.assertNotIn("volume=", " ".join(voice_bus_command(24000, "rtsp://x", "pcma")))

    def test_a_missing_voice_stream_names_the_fix_for_each_stream(self):
        with temp_home():
            config = Config.load()
            with patch("opticnerve.realtime.audio.go2rtc_stream_info", return_value=None):
                with self.assertRaisesRegex(ConfigError, "opticnerve go2rtc stop && opticnerve go2rtc start"):
                    VoiceBus(config, "tapo_cam", popen=self.popen)
                # The managed go2rtc.yaml only declares tapo_cam_voice: a restart cannot fix another stream.
                with self.assertRaises(ConfigError) as caught:
                    VoiceBus(config, "my_cam", popen=self.popen)
            message = str(caught.exception)
            self.assertIn("declare an empty stream 'my_cam_voice:'", message)
            self.assertNotIn("go2rtc stop", message)
            self.assertEqual(self.processes, [])

    def test_voice_bus_needs_a_declared_voice_stream_and_a_local_go2rtc(self):
        with temp_home():
            config = Config.load()
            with patch("opticnerve.realtime.audio.go2rtc_stream_info", return_value=None):
                with self.assertRaisesRegex(ConfigError, "tapo_cam_voice"):
                    VoiceBus(config, popen=self.popen)
            with patch("opticnerve.realtime.audio.go2rtc_stream_info", return_value={"producers": [{"url": "x"}]}):
                with self.assertRaisesRegex(RuntimeError, "already streaming"):
                    VoiceBus(config, popen=self.popen)
            self.assertEqual(self.processes, [])
        with temp_home({"OPTICNERVE_GO2RTC_URL": "http://192.0.2.5:1984"}):
            with self.assertRaisesRegex(ConfigError, "this machine"):
                VoiceBus(Config.load(), popen=self.popen)


# ---------------------------------------------------------------------------
# Budget


class BudgetTests(unittest.TestCase):
    def test_charges_accumulate_and_refuse_when_used_up(self):
        with temp_home():
            self.assertEqual(usage.require_budget(10, "2026-10-25"), 10)
            usage.charge("2026-10-25", 0.0, new_session=True)
            usage.charge("2026-10-25", 4.5)
            self.assertEqual(usage.load_usage()["2026-10-25"], {"minutes": 4.5, "sessions": 1})
            self.assertAlmostEqual(usage.require_budget(10, "2026-10-25"), 5.5)
            usage.charge("2026-10-25", 5.5)
            with self.assertRaisesRegex(ConfigError, "used up"):
                usage.require_budget(10, "2026-10-25")
            self.assertEqual(usage.require_budget(10, "2026-10-26"), 10)
            with self.assertRaisesRegex(ConfigError, "greater than 0"):
                usage.require_budget(0, "2026-10-26")

    def test_old_days_are_pruned_and_a_corrupt_file_fails(self):
        with temp_home():
            for day in range(1, 41):
                usage.charge(f"2026-08-{day:02d}" if day <= 31 else f"2026-09-{day - 31:02d}", 1.0)
            self.assertEqual(len(usage.load_usage()), usage.KEEP_DAYS)
            self.assertNotIn("2026-08-01", usage.load_usage())
            usage.usage_file().write_text("{broken", encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "delete it"):
                usage.load_usage()

    def test_non_finite_minutes_and_undecodable_files_fail_with_the_path(self):
        with temp_home():
            path = usage.usage_file()
            for value in ("NaN", "Infinity"):
                path.write_text(f'{{"version": 1, "days": {{"2026-10-25": {{"minutes": {value}, "sessions": 1}}}}}}', "utf-8")
                # NaN used to load, and "nan <= 0" is false: the daily guard was off for good.
                with self.assertRaisesRegex(ConfigError, "finite minutes"):
                    usage.require_budget(60, "2026-10-25")
            path.write_bytes(b"\xff\xfe{\x00}\x00")  # a UTF-16 save from an editor
            with self.assertRaises(ConfigError) as caught:
                usage.minutes_used("2026-10-25")
            self.assertIn(str(path), str(caught.exception))
            self.assertIn("delete it", str(caught.exception))
            path.unlink()
            for minutes in (math.nan, math.inf, -1.0):
                with self.assertRaisesRegex(ValueError, "finite"):
                    usage.charge("2026-10-25", minutes)
            with self.assertRaisesRegex(ConfigError, "finite number"):
                usage.validate_limit(math.inf)

    def test_concurrent_processes_never_lose_a_charge(self):
        child = (
            "import sys, time\n"
            "from opticnerve.realtime import budget\n"
            "for _ in range(int(sys.argv[1])):\n"
            "    budget.charge('2026-10-25', 0.01)\n"
            "    time.sleep(0.001)\n"
        )
        with temp_home():
            processes = [
                subprocess.Popen([sys.executable, "-c", child, "20"], cwd=REPO_ROOT, env=dict(os.environ), stderr=subprocess.PIPE)
                for _ in range(2)
            ]
            errors = [process.communicate(timeout=60)[1].decode("utf-8", "replace") for process in processes]
            self.assertEqual([process.returncode for process in processes], [0, 0], errors)
            self.assertAlmostEqual(usage.minutes_used("2026-10-25"), 0.4, places=4)

    def test_a_held_lock_fails_fast_with_the_lock_file(self):
        with temp_home():
            with open(usage.lock_file(), "a+b") as holder:
                self.assertTrue(files.try_lock(holder))
                try:
                    with patch.object(usage, "LOCK_TIMEOUT_SECONDS", 0.2), self.assertRaises(RuntimeError) as caught:
                        usage.charge("2026-10-25", 1.0)
                finally:
                    files.unlock(holder)
            self.assertIn(str(usage.lock_file()), str(caught.exception))
            self.assertEqual(usage.charge("2026-10-25", 1.0)["minutes"], 1.0)


# ---------------------------------------------------------------------------
# Gate, half duplex and barge-in logic


class DuplexLogicTests(unittest.TestCase):
    def test_vad_adapts_to_the_noise_floor(self):
        vad = EnergyVad(noise_rms=0.004)
        self.assertEqual(vad.threshold(), 0.012)
        self.assertFalse(vad.voiced(0.01))
        self.assertTrue(vad.voiced(0.05))
        for _ in range(200):
            vad.voiced(0.001)
        self.assertEqual(vad.threshold(), vad.min_rms)

    def test_voice_gate_keeps_the_preroll(self):
        gate = VoiceGate(MIC_RATE)
        quiet, loud = square(0.0005), square(0.1)
        for _ in range(100):
            self.assertFalse(gate.feed(quiet, pcm16_rms(quiet)))
        opened = [gate.feed(loud, pcm16_rms(loud)) for _ in range(20)]
        self.assertEqual(opened.count(True), 1)
        preroll = gate.preroll()
        self.assertEqual(len(preroll), 75)  # 1.5 s of 20 ms chunks
        self.assertEqual(preroll[-20:], [loud] * 20)

    def test_short_bursts_never_open_the_gate(self):
        gate = VoiceGate(MIC_RATE)
        quiet, loud = square(0.0005), square(0.1)
        for _ in range(30):
            results = [gate.feed(loud, pcm16_rms(loud)) for _ in range(8)]
            results += [gate.feed(quiet, pcm16_rms(quiet)) for _ in range(10)]
            self.assertFalse(any(results))

    def test_camera_rate_speech_opens_the_gate_in_room_noise(self):
        with wave.open(str(paths.data_file("hearing") / "check.es.wav")) as wav:
            phrase = wav.readframes(wav.getnframes())
            source_rate = wav.getframerate()
        for rate in (8000, 16000):
            with self.subTest(rate=rate):
                rng = random.Random(2026)
                # A second of room tone around -55 dBFS, then the packaged Spanish phrase attenuated by 20 dB.
                samples = array("h", [0]) * rate
                samples.extend(pcm16_samples(resample_pcm16(phrase, source_rate, rate)))
                pcm = pcm16_bytes(array("h", (int(sample / 10) + rng.randint(-100, 100) for sample in samples)))
                gate = VoiceGate(rate)
                chunk_bytes = rate * 2 // 50
                opened = []
                for offset in range(0, len(pcm), chunk_bytes):
                    chunk = pcm[offset : offset + chunk_bytes]
                    if gate.feed(chunk, pcm16_rms(chunk)):
                        opened.append(offset)
                self.assertTrue(opened)
                self.assertGreaterEqual(opened[0], rate * 2)

    def test_muting_discards_partial_speech_and_its_preroll(self):
        gate = VoiceGate(MIC_RATE, noise_rms=0.001)
        speech, echo = square(0.1), square(0.3)
        for _ in range(10):
            self.assertFalse(gate.feed(speech, pcm16_rms(speech)))
        self.assertFalse(gate.feed(echo, pcm16_rms(echo), trusted=False))
        self.assertEqual(gate.preroll(), [])
        for _ in range(10):
            self.assertFalse(gate.feed(speech, pcm16_rms(speech)))

    def test_half_duplex_mutes_while_speaking_and_barges_in_after_300_ms(self):
        duplex = HalfDuplex(echo_gain=0.2)
        self.assertEqual(duplex.decide(0.5, 20, False, 0.0), "pass")
        self.assertAlmostEqual(duplex.barge_threshold(0.05), 0.03)
        decisions = [duplex.decide(0.2, 20, True, 0.05) for _ in range(15)]
        self.assertEqual(decisions, ["mute"] * 14 + ["barge"])
        # Echo-level audio never barges in.
        self.assertEqual({duplex.decide(0.025, 20, True, 0.05) for _ in range(50)}, {"mute"})
        self.assertEqual({HalfDuplex(0.2, barge_in=False).decide(0.9, 20, True, 0.05) for _ in range(50)}, {"mute"})


# ---------------------------------------------------------------------------
# Tools


class ToolTests(unittest.TestCase):
    def test_concurrent_requests_render_a_new_sound_once(self):
        from opticnerve.realtime import tools

        with temp_home():
            config = Config.load()
            runner = ToolRunner(config, RecordingBody(config, time_scale=0), FakeOut())
            entered = threading.Event()
            release = threading.Event()
            render = tools.sound_path

            def slow_render(config, name):
                entered.set()
                self.assertTrue(release.wait(2))
                return render(config, name)

            with patch.object(tools, "sound_path", side_effect=slow_render) as cached, ThreadPoolExecutor(2) as pool:
                first = pool.submit(runner.sound_pcm, "curious")
                self.assertTrue(entered.wait(2))
                second = pool.submit(runner.sound_pcm, "curious")
                release.set()
                self.assertEqual(first.result(), second.result())
                cached.assert_called_once()

    def test_look_at_answers_once_there_with_what_it_sees_there(self):
        with temp_home():
            config = Config.load()
            jpeg = b"\xff\xd8\xff\xe0" + b"jpeg" * 50
            runner = ToolRunner(
                config, RecordingBody(config, time_scale=0), FakeOut(), vision=VisionState("on-demand"), picture=lambda: jpeg
            )
            outcome = runner.run("look_at", {"pan": -0.4, "tilt": -0.2})
            self.assertEqual((outcome.result["arrived"], outcome.image, outcome.motion), (True, jpeg, None))
            self.assertEqual(runner.body.actions[-1]["action"], "look_at", "the head moved before the answer")
            off = ToolRunner(
                config, RecordingBody(config, time_scale=0), FakeOut(), vision=VisionState("off"), picture=lambda: jpeg
            )
            outcome = off.run("look_at", {"pan": -0.4, "tilt": -0.2})
            self.assertIsNone(outcome.image)
            self.assertNotIn("image", outcome.result)
            self.assertIn("stay must be true or false", off.run("look_at", {"pan": 0, "tilt": 0, "stay": "yes"}).result["error"])

            def snapshot(config, output, *args):
                Path(output).write_bytes(jpeg)

            standalone = ToolRunner(
                config, RecordingBody(config, time_scale=0), FakeOut(), vision=VisionState("on-demand"), snapshot_fn=snapshot
            )
            self.assertEqual(standalone.run("look_at", {"pan": 0.1, "tilt": 0}).image, jpeg)

    def test_a_long_turn_is_filled_with_a_soft_sound_unless_the_pet_is_speaking(self):
        from opticnerve.realtime import tools

        class SlowHead(RecordingBody):
            def look_at(self, pan: float, tilt: float, speed: float = 0.5) -> Dict[str, Any]:
                time.sleep(0.12)
                return super().look_at(pan, tilt, speed)

        with temp_home(), patch.object(tools, "FILLER_AFTER_SECONDS", 0.05), patch.object(tools, "FILLER_EVERY_SECONDS", 0.1):
            config = Config.load()
            quiet = FakeOut()

            class TurnsUntilTwoSounds(RecordingBody):
                """A turn that lasts until the second sound (rendering one may be slow on a busy machine)."""

                def look_at(self, pan: float, tilt: float, speed: float = 0.5) -> Dict[str, Any]:
                    deadline = time.monotonic() + 5.0
                    while len(quiet.mixed) < 2 and time.monotonic() < deadline:
                        time.sleep(0.01)
                    return super().look_at(pan, tilt, speed)

            ToolRunner(config, TurnsUntilTwoSounds(config, time_scale=0), quiet).run("look_at", {"pan": 0.5, "tilt": 0.0})
            self.assertGreaterEqual(len(quiet.mixed), 2, "a sound soon, then another while it still turns")
            talking = FakeOut(speaking=True)
            ToolRunner(config, SlowHead(config, time_scale=0), talking).run("look_at", {"pan": 0.5, "tilt": 0.0})
            self.assertEqual(talking.mixed, [], "nothing over its own voice")
            quick = FakeOut()
            ToolRunner(config, RecordingBody(config, time_scale=0), quick).run("look_at", {"pan": 0.5, "tilt": 0.0})
            self.assertEqual(quick.mixed, [], "a quick turn needs no filling")
            # "Move in silence": the tool switches it off for the rest of the run, and on again.
            hushed = FakeOut()
            runner = ToolRunner(config, SlowHead(config, time_scale=0), hushed)
            self.assertEqual(runner.run("movement_sounds", {"on": False}).result, {"ok": True, "movement_sounds": False})
            runner.run("look_at", {"pan": 0.5, "tilt": 0.0})
            self.assertEqual(hushed.mixed, [])
            self.assertFalse(runner.move_sounds.on)
            runner.run("movement_sounds", {"on": True})
            runner.run("look_at", {"pan": -0.5, "tilt": 0.0})
            self.assertGreaterEqual(len(hushed.mixed), 1)
            self.assertIn("needs on: true or false", runner.run("movement_sounds", {"on": "no"}).result["error"])
            self.assertIn("movement_sounds", [tool.name for tool in build_tools(config, True)])

            stopped = threading.Event()

            class EndingOut(FakeOut):
                def mix(self, pcm):
                    super().mix(pcm)
                    stopped.set()

            ending = EndingOut()
            runner = ToolRunner(config, SlowHead(config, time_scale=0), ending, stopped=stopped.is_set)
            runner.run("look_at", {"pan": 0.5, "tilt": 0.0})
            self.assertEqual(len(ending.mixed), 1, "no filler after the session ends, even if the head is still moving")

    def test_speaker_volume_changes_the_voice_only_where_the_output_has_one(self):
        from opticnerve.live import VoiceVolume

        with temp_home() as home:
            config = Config.load()
            volume = VoiceVolume(home / "voice-volume.json")
            runner = ToolRunner(config, RecordingBody(config, time_scale=0), FakeOut(), volume=volume)
            self.assertEqual(runner.run("speaker_volume", {"percent": 35}).result, {"ok": True, "percent": 35, "before": 100})
            self.assertEqual(volume.percent, 35)
            self.assertIn("whole percent", runner.run("speaker_volume", {"percent": 3}).result["error"])
            plain = ToolRunner(config, RecordingBody(config, time_scale=0), FakeOut())
            self.assertIn("Unknown tool", plain.run("speaker_volume", {"percent": 35}).result["error"])
            self.assertIn("speaker_volume", [tool.name for tool in build_tools(config, True, volume=True)])
            self.assertNotIn("speaker_volume", [tool.name for tool in build_tools(config, True)])

    def test_find_person_faces_them_and_attaches_their_picture(self):
        with temp_home():
            config = Config.load()
            body = RecordingBody(config, time_scale=0)
            picture = b"\xff\xd8\xff\xe0person"
            found = Found(pan=0.4, tilt=0.1, picture=picture, how="face")
            vision = VisionState("on-demand")
            runner = ToolRunner(config, body, FakeOut(), vision=vision, seeker=lambda: found)
            outcome = runner.run("find_person", {})
            self.assertEqual(
                (outcome.result["found"], outcome.result["pan"], outcome.result["tilt"], outcome.image), (True, 0.4, 0.1, picture)
            )
            nobody = ToolRunner(config, body, FakeOut(), vision=vision, seeker=lambda: None).run("find_person", {})
            self.assertEqual((nobody.result["found"], nobody.image), (False, None))
            self.assertFalse(ToolRunner(config, body, FakeOut(), vision=vision).run("find_person", {}).result["ok"])
            self.assertIn("find_person", [tool.name for tool in build_tools(config, True, True)])
            self.assertNotIn("find_person", [tool.name for tool in build_tools(config, True)])
            self.assertIn("call find_person", build_instructions(config, "on-demand", True))
            self.assertIn("fresh picture", build_instructions(config, "on-demand"))
            voice_only = ToolRunner(config, body, FakeOut(), seeker=lambda: self.fail("unexpected camera search"))
            self.assertFalse(voice_only.run("find_person", {}).result["ok"])

    def test_absolute_pan_directions_match_the_camera_profile(self):
        with temp_home():
            config = Config.load()
            for model, left, right in (("C210", "+1", "-1"), ("C200", "-1", "+1")):
                profile = dataclasses.replace(config, camera_model=model)
                look_at = next(tool for tool in build_tools(profile, True) if tool.name == "look_at")
                description = look_at.parameters["properties"]["pan"]["description"]
                self.assertIn(f"Far left is {left} and far right is {right}", description)

    def test_a_model_whose_calls_cannot_wait_gets_no_body_tools_and_may_talk_at_length(self):
        with temp_home():
            config = Config.load()
            names = [tool.name for tool in build_tools(config, True, True, body_language=False)]
            self.assertEqual(sorted(set(names) & {"express", "gesture", "move", "play_sound"}), [])
            self.assertIn("look_at", names)
            self.assertIn("find_person", names)
            text = build_instructions(config, "on-demand", True, body_language=False, web_search=True)
            self.assertIn("keep facing the person", text)
            self.assertNotIn("Use express", text)
            self.assertIn("search the web", text)
            self.assertIn("ask for a story", text)
            self.assertNotIn("search the web", build_instructions(config, "on-demand"))
            extended = GeminiLive(dataclasses.replace(config, gemini_api_key="k"), "gemini-3.8-live-extended-thinking")
            self.assertFalse(extended.body_language)
            live_one = dataclasses.replace(config, gemini_api_key="k", realtime_thinking="high")
            self.assertFalse(GeminiLive(live_one, "gemini-live-1").body_language)
            self.assertTrue(GeminiLive(dataclasses.replace(live_one, realtime_thinking="minimal"), "gemini-live-1").body_language)
            self.assertTrue(GeminiLive(dataclasses.replace(config, gemini_api_key="k")).body_language)

    def test_the_persona_voice_is_used_unless_one_is_given(self):
        with temp_home():
            config = dataclasses.replace(Config.load(), gemini_api_key="k", persona="guardian")
            self.assertEqual(create_provider(config, "gemini").voice, "Kore")
            self.assertEqual(create_provider(config, "gemini", voice="Puck").voice, "Puck")

    def test_declarations_use_closed_enums(self):
        with temp_home():
            config = Config.load()
            tools = {tool.name: tool for tool in build_tools(config, False)}
            self.assertNotIn("look", tools)
            self.assertNotIn("vision_settings", tools)
            self.assertIn("happy", tools["express"].parameters["properties"]["emotion"]["enum"])
            self.assertIn("yes", tools["gesture"].parameters["properties"]["name"]["enum"])
            self.assertEqual(tools["move"].parameters["properties"]["seconds"]["maximum"], 2.0)
            self.assertTrue(tools["express"].body_action)
            self.assertFalse(tools["end_conversation"].body_action)
            self.assertIn("look", {tool.name for tool in build_tools(config, True)})
            self.assertEqual(tools["remember"].parameters["properties"]["about"]["enum"], ["person", "place", "pet"])
            self.assertEqual(tools["recall"].parameters["required"], ["query"])
            text = build_instructions(config, "off")
            self.assertIn("Mochi", text)
            self.assertIn("remember keeps a fact, recall searches older ones", text)
            self.assertIn("vision=off", text)

    def test_runner_moves_the_recording_body_and_mixes_sounds(self):
        with temp_home():
            config = Config.load()
            body = RecordingBody(config, time_scale=0)
            out = FakeOut()
            runner = ToolRunner(config, body, out, dry_run=True)
            expressed = runner.run("express", {"emotion": "happy"})
            self.assertTrue(expressed.result["ok"])
            self.assertEqual(len(out.mixed), 1)  # the sound starts with the answer...
            self.assertEqual(body.actions, [])  # ...the head moves only when the session runs the motion
            expressed.motion()
            moved = runner.run("move", {"direction": "left", "seconds": 9})
            self.assertEqual(moved.result["seconds"], 2.0)
            self.assertEqual(moved.result["clamped_from"], 9)
            moved.motion()
            self.assertEqual(runner.run("gesture", {"name": "nope"}).result["ok"], False)
            self.assertFalse(runner.run("look", {}).result["ok"])  # vision is off
            self.assertFalse(runner.run("express", None).result["ok"])
            self.assertTrue(runner.run("play_sound", {"name": "chirp"}).result["ok"])
            fact = runner.run("remember", {"text": "likes tea", "about": "place"})
            self.assertEqual(fact.result["remembered"], "place-1")
            self.assertEqual(memory.active_facts("place", "home")[1], 0)  # dry run keeps memory read-only
            refused = runner.run("remember", {"text": "likes tea", "about": "person"}).result
            self.assertIn("do not recognize the one person", refused["error"])
            self.assertTrue(runner.run("end_conversation", {}).end)
            self.assertEqual([action["action"] for action in body.actions], ["gesture", "move"])
            self.assertEqual(body.actions[0]["gesture"], "happy-dance")
            self.assertEqual(len(out.mixed), 2)
            self.assertTrue(all(len(pcm) % 2 == 0 and pcm for pcm in out.mixed))

    def test_malformed_arguments_are_errors_for_the_model_not_crashes(self):
        with temp_home():
            config = Config.load()
            body = RecordingBody(config, time_scale=0)
            runner = ToolRunner(config, body, FakeOut())
            for seconds in (None, [1], "abc", True, math.nan, math.inf, 10**309):
                result = runner.run("move", {"direction": "left", "seconds": seconds}).result
                self.assertFalse(result["ok"])
                self.assertIn("'seconds' must be a number", result["error"])
            valid = runner.run("move", {"direction": "left", "seconds": 1})
            self.assertTrue(valid.result["ok"])
            valid.motion()
            for name, args in (
                ("remember", {"text": None}),
                ("remember", {"text": 123}),
                ("remember", {"text": ["a"]}),
                ("forget", {"fact_id": None}),
                ("express", {"emotion": None}),
                ("gesture", {"name": 7}),
                ("play_sound", {}),
                ("move", {"direction": None}),
            ):
                result = runner.run(name, args).result
                self.assertFalse(result["ok"], (name, args))
                self.assertIn("must be a string", result["error"])
            # Before, str(None) stored the fact "None" in long-term memory.
            self.assertEqual(memory.active_facts("place", "home")[1], 0)
            self.assertEqual([action["action"] for action in body.actions], ["move"])

    @unittest.skipIf(ONVIFError is None, "onvif-zeep is not installed")
    def test_onvif_failures_of_a_motion_become_runtime_errors(self):
        class UnreachableHead(RecordingBody):
            def gesture(self, name: str, speed_scale: float = 1.0) -> Dict[str, Any]:
                raise ONVIFError(Exception("HTTPConnectionPool(host='192.0.2.10', port=2020): Read timed out."))

            def move(self, direction: str, seconds: float, speed: float) -> Dict[str, Any]:
                raise Fault("Sender not authorized")

        with temp_home():
            config = Config.load()
            runner = ToolRunner(config, UnreachableHead(config, time_scale=0), FakeOut())
            gesture = runner.run("gesture", {"name": "yes"})
            self.assertTrue(gesture.result["ok"])  # checked and answered; the head moves afterwards
            with self.assertRaisesRegex(RuntimeError, "The head did not move: Unknown error: HTTPConnectionPool"):
                gesture.motion()
            with self.assertRaisesRegex(RuntimeError, "did not move"):
                runner.run("express", {"emotion": "happy"}).motion()
            with self.assertRaisesRegex(RuntimeError, "Sender not authorized"):
                runner.run("move", {"direction": "up"}).motion()


# ---------------------------------------------------------------------------
# Session with a fake provider


class FakeOut:
    def __init__(self, rate: int = OUT_RATE, speaking: bool = False, level: float = 0.0):
        self.sample_rate = rate
        self.speaking_flag = speaking
        self.level = level
        self.written: List[bytes] = []
        self.mixed: List[bytes] = []
        self.cleared = 0
        self.flushes = 0
        self.started = 0
        self.checks = 0
        self.playback_error: Optional[BaseException] = None

    def start_playback(self) -> None:
        self.started += 1

    def check_playback(self) -> None:
        self.checks += 1
        if self.playback_error is not None:
            raise self.playback_error

    def write(self, pcm: bytes) -> float:
        self.written.append(pcm)
        return time.monotonic()

    def mix(self, pcm: bytes) -> None:
        self.mixed.append(pcm)

    def clear(self) -> float:
        self.cleared += 1
        return 0.5

    def speaking(self) -> bool:
        return self.speaking_flag

    def recent_level(self, seconds: float) -> float:
        return self.level

    def flush(self, timeout: Optional[float] = None) -> bool:
        self.flushes += 1
        return True


class FakeMic:
    ended = False

    def __init__(self, items: List[Any], end: bool = True, rate: int = MIC_RATE):
        self.sample_rate = rate
        self.queue: "queue.Queue[Any]" = queue.Queue()
        for item in items:
            self.queue.put(item)
        if end:
            self.queue.put(None)

    def subscribe(self, maxsize: int = 200) -> "queue.Queue[Any]":
        return self.queue

    def unsubscribe(self, subscriber: Any) -> None:
        pass

    def level(self) -> float:
        return 0.0


class FakeAttention:
    def __init__(self, looking: bool, named: Optional[bool]):
        self._looking = looking
        self._named = named
        self.heard: List[bytes] = []

    def looking(self) -> bool:
        return self._looking

    def name_in(self, pcm: bytes, rate: int) -> Optional[bool]:
        self.heard.append(pcm)
        return self._named


class FakeProvider:
    context_updates = True
    name = "fake"
    model = "fake-1"
    input_rate = MIC_RATE
    output_rate = OUT_RATE
    supports_images = True
    delegated_utterance = None
    body_language = True
    web_search = False
    seeds_history = False
    silent_turns = False
    opening_audio_seconds = None

    def __init__(
        self,
        script: Optional[Callable[["FakeProvider"], Awaitable[None]]] = None,
        resumable: bool = False,
        out: Optional[FakeOut] = None,
    ):
        self.script = script
        self._resumable = resumable
        self.out = out
        self.started_at_connect: List[int] = []
        self.connected: List[Any] = []
        self.audio: List[bytes] = []
        self.log: List[str] = []
        self.results: List[Any] = []
        self.images: List[bytes] = []
        self.contexts: List[str] = []
        self.texts: List[str] = []
        self.histories: List[List[Any]] = []
        self.cancels: List[float] = []
        self.resumes = 0
        self.closed = False
        self._queue: Optional[asyncio.Queue] = None
        self._task: Optional[asyncio.Task] = None

    async def connect(self, instructions: str, tools: List[ToolSpec], history: Any = ()) -> None:
        if self.out is not None:
            self.started_at_connect.append(self.out.started)
        self.connected.append((instructions, [tool.name for tool in tools]))
        self.histories.append(list(history))
        self._queue = asyncio.Queue()
        if self.script is not None:
            self._task = asyncio.create_task(self.script(self))

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        self.audio.append(pcm)

    async def send_image(self, jpeg: bytes, *, context: str = "") -> None:
        self.images.append(jpeg)
        self.log.append("image")

    def discard_pending_images(self) -> int:
        return 0

    async def send_text(self, text: str) -> None:
        self.texts.append(text)
        self.log.append("text")

    async def send_context(self, text: str) -> None:
        self.contexts.append(text)

    async def send_tool_result(self, call_id: str, name: str, result: Dict[str, Any], silent: bool) -> None:
        self.results.append((call_id, name, result, silent))
        self.log.append(f"result:{name}")

    async def cancel(self, unplayed_seconds: float) -> None:
        self.cancels.append(unplayed_seconds)

    def emit(self, **fields: Any) -> None:
        assert self._queue is not None
        self._queue.put_nowait(RealtimeEvent(**fields))

    async def wait_results(self, count: int) -> None:
        while len(self.results) < count:
            await asyncio.sleep(0.01)

    async def events(self):
        assert self._queue is not None
        while True:
            event = await self._queue.get()
            if event is None:
                return
            yield event

    def resumable(self) -> bool:
        return self._resumable

    async def resume(self) -> None:
        self.resumes += 1

    async def close(self) -> None:
        self.closed = True
        if self._task is not None:
            self._task.cancel()
        if self._queue is not None:
            self._queue.put_nowait(None)


class FakeContinuousProvider(FakeProvider):
    continuous = seeds_history = supports_proactive_video = True
    context_updates = body_language = False

    def speech_started(self, turn):
        self.emit(kind="speech_started", turn=str(turn))

    def image_slot(self):
        return nullcontext(self.send_image)

    async def close(self, *, rotate=None):
        if rotate and self.resumable():
            await rotate()
        await super().close()

    def caption(self, identity, text, role="user"):
        self.emit(kind="transcript_start", role=role, turn=identity)
        self.emit(kind="transcript", role=role, turn=identity, text=text)
        self.emit(kind="transcript_stop", role=role, turn=identity)

    @staticmethod
    def reply_audio():
        # Advance the simulated capture clock across a pause, an answer and its trailing pause.
        captured = time.monotonic()
        for level, duration in [(0, 650), (0.1, 350), (0, 650)]:
            captured += duration / 1000
            yield captured, square(level, duration), level


def end_after(*steps: Callable[[FakeProvider], Awaitable[None]]) -> Callable[[FakeProvider], Awaitable[None]]:
    async def script(provider: FakeProvider) -> None:
        for step in steps:
            await step(provider)
        provider.emit(kind="tool_call", call_id="end", name="end_conversation", args={})

    return script


class SessionTests(unittest.TestCase):
    def test_speech_interrupts_a_local_phrase_before_the_provider_emits_an_interruption(self):
        from opticnerve.companion.audio import PhoneSpeaker
        from opticnerve.companion.remote import RemoteCamera
        from opticnerve.companion.tools import CompanionTools
        from tests.helpers import phone_audio_state

        out = PhoneSpeaker(OUT_RATE)
        companion = CompanionTools(
            RemoteCamera(None, can_record=False, can_track=False, can_settings=False),
            "Pocket",
            routed_speech=Mock(),
            audio_routes=phone_audio_state(),
        )

        async def script(provider):
            with out.pending_phrase() as epoch:
                session._vad.noise = 0.0001
                for _ in range(20):
                    session._chunks.put_nowait(mic_item(0.1))
                async with asyncio.timeout(2):
                    while out.epoch() == epoch:
                        await asyncio.sleep(0.01)
                self.assertFalse(out.phrase_active())
            session.request_stop()

        provider = FakeProvider(script)
        session = self.make(provider, FakeMic([], end=False), out, companion=companion, echo_cancelled=True)
        summary = self.run_session(session)
        self.assertEqual(summary["barge_ins"], 1)
        self.assertTrue(provider.cancels)
        self.assertTrue(provider.contexts)
        event = RealtimeEvent(kind="tool_call", name="voice_say", args={"text": "Secret seven.", "output": "earpiece"})
        self.assertEqual(session._summary_args(event), {"output": "earpiece"})

    def setUp(self):
        self.enterContext(patch.object(session_module, "END_GRACE_SECONDS", 0.0))
        self.enterContext(patch.object(session_module, "PUMP_POLL_SECONDS", 0.01))
        self.enterContext(patch.object(session_module, "TICK_SECONDS", 0.01))
        # Failures in a row are answered at once here (their growing delay has its own test).
        self.enterContext(patch.object(session_module, "RETRY_FIRST_SECONDS", 0.0))
        self.home = self.enterContext(temp_home())
        self.config = Config.load()
        self.logs: List[str] = []

    def make(self, provider: FakeProvider, mic: FakeMic, out: FakeOut, **options: Any) -> RealtimeSession:
        options.setdefault("gate", "always")
        options.setdefault("idle_timeout", 30.0)
        body = options.pop("body", None) or RecordingBody(self.config, time_scale=0)
        self.body = body
        return RealtimeSession(self.config, provider, body, mic, out, log=self.logs.append, **options)

    def run_session(self, session: RealtimeSession) -> Dict[str, Any]:
        return asyncio.run(asyncio.wait_for(session.run(), 20))

    def test_voice_gate_connects_only_after_voice_and_sends_the_preroll_first(self):
        quiet = [mic_item(0.0005) for _ in range(50)]
        loud = [mic_item(0.1) for _ in range(25)]
        provider = FakeProvider()
        summary = self.run_session(self.make(provider, FakeMic(quiet + loud), FakeOut(), gate="voice"))
        self.assertEqual(len(provider.connected), 1)
        self.assertEqual(provider.audio, [item[1] for item in quiet + loud])
        self.assertEqual(summary["reason"], "audio_ended")
        self.assertTrue(summary["connected"])
        self.assertEqual(usage.load_usage()[usage.today()]["sessions"], 1)
        self.assertEqual(memory.stats()["conversations"], 1)
        instructions, tools = provider.connected[0]
        self.assertIn("Speak English", instructions)
        self.assertIn("end_conversation", tools)
        self.assertNotIn("a TV or a film may be playing", instructions)

    def test_the_pet_cannot_open_itself_while_a_voice_is_being_judged_at_the_gate(self):
        quiet = [mic_item(0.0005) for _ in range(50)]
        loud = [mic_item(0.1) for _ in range(25)]
        provider = FakeProvider()
        opened: List[bool] = []
        session: Optional[RealtimeSession] = None

        def claim(seconds: float) -> Optional[str]:
            assert session is not None
            opened.append(session.open_now("[say hello]"))  # the mind calls just then, from its own thread
            return None  # this camera answers the voice

        session = self.make(provider, FakeMic(quiet + loud), FakeOut(), gate="voice", claim=claim)
        summary = self.run_session(session)
        self.assertEqual(opened, [False])
        self.assertEqual(provider.texts, [], "the model hears the voice, not also the pet's cue")
        self.assertTrue(summary["connected"])

    def test_a_conversation_opened_by_its_name_knows_most_of_what_it_hears_is_not_for_it(self):
        provider = FakeProvider()
        self.run_session(self.make(provider, FakeMic([mic_item(0.1)]), FakeOut(), name_only=True))
        instructions = provider.connected[0][0]
        self.assertIn("only your name opens a conversation", instructions)
        self.assertIn("When what you hear is the TV or people talking to each other, say nothing at all", instructions)

    def test_the_opening_knows_whom_it_talks_with_and_its_tools_keep_for_them(self):
        owner = enroll_owner("Jordi")
        memory.add_fact("jordi", "home", "Le gusta el té verde.", explicit=True, source=("jordi", "owner"), camera="")
        provider = FakeProvider()
        session = self.make(
            provider,
            FakeMic([mic_item(0.1)]),
            FakeOut(),
            audience=lambda: Audience("home", "", (owner,)),
            context=lambda audience: f"CONTEXT FOR {audience.speaker.name}",
        )
        self.run_session(session)
        instructions = provider.connected[0][0]
        self.assertIn("- [jordi-1] Le gusta el té verde. (Jordi asked you to keep it", instructions)
        self.assertIn("CONTEXT FOR Jordi", instructions)
        self.assertEqual(session.audience.speaker, owner)
        self.assertTrue(session.conversation_id)
        kept = session._runner.run("remember", {"text": "Tiene dos gatos.", "about": "person"}).result
        self.assertEqual(kept["remembered"], "jordi-2")
        self.assertEqual(memory.get_fact("jordi", "home", 2).conversation, session.conversation_id)
        # Every memory tool asks again who is in view: a guest who walks in closes the owner's facts.
        session._runner.meet(lambda: Audience("home", "", (owner,), 1), session.conversation_id, session.audience)
        self.assertEqual(session._runner.run("recall", {"query": "gatos"}).result["facts"], [])
        refused = session._runner.run("forget", {"fact_id": "jordi-2"}).result
        self.assertIn("not a fact you may talk about here", refused["error"])
        stranger = FakeProvider()
        self.run_session(self.make(stranger, FakeMic([mic_item(0.1)]), FakeOut(), audience=lambda: Audience("home", "", (), 1)))
        self.assertNotIn("té verde", stranger.connected[0][0], "a guest in view hears nothing about Jordi")

    def test_earlier_lines_reach_a_provider_that_seeds_history(self):
        provider = FakeProvider()
        provider.seeds_history = True
        lines = [("user", "hola"), ("assistant", "¡hola!")]
        self.run_session(self.make(provider, FakeMic([mic_item(0.1)]), FakeOut(), history=lambda audience: lines))
        self.assertEqual(provider.histories, [lines])
        plain = FakeProvider()
        self.run_session(self.make(plain, FakeMic([mic_item(0.1)]), FakeOut()))
        self.assertEqual(plain.histories, [[]])
        with self.assertRaisesRegex(ConfigError, "no seeded conversation history"):
            self.make(FakeProvider(), FakeMic([]), FakeOut(), history=lambda audience: lines)

    def test_failed_speaker_cancels_provider_setup_before_close(self):
        started = threading.Event()
        order = []

        class SlowProvider(FakeProvider):
            async def connect(self, instructions, tools, history=()):
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    order.append("canceled")

            async def close(self):
                order.append("closed")

        def prepare(start_output):
            if not started.wait(3):
                raise AssertionError("Provider setup did not start")
            raise RuntimeError("Speaker unavailable")

        with self.assertRaisesRegex(RuntimeError, "Speaker unavailable"):
            self.run_session(self.make(SlowProvider(), FakeMic([], end=False), FakeOut(), prepare=prepare))
        self.assertEqual(order, ["canceled", "closed"])

    def test_silence_only_never_opens_a_paid_session(self):
        provider = FakeProvider()
        out = FakeOut()
        with self.assertRaisesRegex(RuntimeError, "before anyone spoke"):
            self.run_session(self.make(provider, FakeMic([mic_item(0.0005) for _ in range(100)]), out, gate="voice"))
        self.assertEqual(provider.connected, [])
        self.assertNotIn(usage.today(), usage.load_usage())
        self.assertEqual(out.started, 0)  # the camera speaker was never taken

    def test_the_voice_plays_once_the_gate_opens_and_is_checked_at_each_checkpoint(self):
        self.enterContext(patch.object(session_module, "CHECKPOINT_SECONDS", 0.05))
        out = FakeOut()
        voice = [mic_item(0.0005) for _ in range(50)] + [mic_item(0.1) for _ in range(25)]

        async def talk(provider: FakeProvider) -> None:
            while out.checks < 2:
                await asyncio.sleep(0.01)

        provider = FakeProvider(end_after(talk), out=out)
        summary = self.run_session(self.make(provider, FakeMic(voice, end=False), out, gate="voice"))
        self.assertEqual(summary["reason"], "end_conversation")
        # The speaker is attached while the provider connects (in parallel), and only once.
        self.assertEqual(out.started, 1)

    def test_prepare_hands_over_the_body_before_the_voice_plays(self):
        events: List[str] = []
        out = FakeOut()

        def start_playback() -> None:
            events.append("playback")
            out.started += 1

        out.start_playback = start_playback  # type: ignore[method-assign]
        provider = FakeProvider()
        voice = [mic_item(0.0005) for _ in range(10)] + [mic_item(0.1) for _ in range(25)]
        session = self.make(
            provider, FakeMic(voice), out, gate="voice", prepare=lambda start: (events.append("prepare"), start())
        )
        self.run_session(session)
        self.assertEqual(events, ["prepare", "playback"])
        self.assertEqual(provider.audio, [item[1] for item in voice])

    def test_a_voice_nobody_faces_or_names_the_pet_opens_nothing(self):
        self.enterContext(patch.object(session_module, "NAME_LISTEN_SECONDS", 0.1))
        attention = FakeAttention(looking=False, named=False)
        provider = FakeProvider()
        loud = [mic_item(0.0005) for _ in range(10)] + [mic_item(0.1) for _ in range(60)]
        with self.assertRaisesRegex(RuntimeError, "before anyone spoke"):
            self.run_session(self.make(provider, FakeMic(loud), FakeOut(), gate="voice", attention=attention))
        self.assertEqual(provider.connected, [])
        self.assertGreater(len(attention.heard), 0, "the name check got the voice")
        self.assertTrue(any("nobody looks at me" in line for line in self.logs))

    def test_name_acknowledgment_does_not_wait_for_context_or_provider(self):
        self.enterContext(patch.object(session_module, "NAME_LISTEN_SECONDS", 0.1))
        acknowledged = threading.Event()

        class AcknowledgingOut(FakeOut):
            def mix(self, pcm):
                super().mix(pcm)
                acknowledged.set()

        def context(audience):
            if not acknowledged.wait(3):
                raise AssertionError("Local acknowledgment waited for conversation context")
            self.assertEqual(provider.connected, [], "the local sound needs no provider connection")
            return ""

        provider, out = FakeProvider(), AcknowledgingOut()
        voice = [mic_item(0.0005) for _ in range(10)] + [mic_item(0.1) for _ in range(60)]
        session = self.make(provider, FakeMic(voice), out, gate="voice", attention=FakeAttention(False, True), context=context)
        self.run_session(session)
        self.assertEqual(out.started, 1)
        self.assertEqual(len(out.mixed), 1, "the acknowledgment plays only once")

    def test_name_acknowledgment_precedes_a_busy_motor_and_provider_response(self):
        self.enterContext(patch.object(session_module, "NAME_LISTEN_SECONDS", 0.1))
        acknowledged, motor_ready = threading.Event(), threading.Event()

        class AcknowledgingOut(FakeOut):
            def mix(self, pcm):
                super().mix(pcm)
                acknowledged.set()

        class WaitingProvider(FakeProvider):
            async def connect(inner, instructions, tools, history=()):
                self.assertTrue(
                    await asyncio.to_thread(acknowledged.wait, 3), "the local sound waits for neither motor nor provider"
                )
                motor_ready.set()
                await super().connect(instructions, tools, history)

        def prepare(start_output):
            start_output()
            self.assertTrue(motor_ready.wait(3), "the motor is busy until after the acknowledgment")

        provider, out = WaitingProvider(), AcknowledgingOut()
        voice = [mic_item(0.0005) for _ in range(10)] + [mic_item(0.1) for _ in range(60)]
        self.run_session(
            self.make(
                provider,
                FakeMic(voice),
                out,
                gate="voice",
                attention=FakeAttention(False, True),
                prepare=prepare,
                context=lambda audience: "",
            )
        )
        self.assertEqual(len(out.mixed), 1)
        self.assertEqual(provider.texts, [])

    def test_a_voice_opens_when_someone_faces_the_pet_or_says_its_name(self):
        self.enterContext(patch.object(session_module, "NAME_LISTEN_SECONDS", 0.1))
        voice = [mic_item(0.0005) for _ in range(10)] + [mic_item(0.1) for _ in range(25)]
        provider = FakeProvider()
        summary = self.run_session(
            self.make(provider, FakeMic(voice), FakeOut(), gate="voice", attention=FakeAttention(looking=True, named=False))
        )
        self.assertEqual(summary["opened_because"], "looking")
        self.assertEqual(provider.audio, [item[1] for item in voice])
        self.assertEqual(provider.texts, [], "someone facing it already sees it turn to them")
        named = FakeAttention(looking=False, named=True)
        provider = FakeProvider()
        out = FakeOut()
        summary = self.run_session(self.make(provider, FakeMic(voice), out, gate="voice", attention=named))
        self.assertEqual(summary["opened_because"], "name")
        self.assertEqual(provider.audio, [item[1] for item in voice], "the audio heard for the name goes to the model too")
        # Called by its name: a sound at once and a first word before the head finds them.
        self.assertEqual(len(out.mixed), 1)
        self.assertEqual(provider.texts, [], "a name must not force the end of a question that continues")
        self.assertIn("They just called you by your name", provider.connected[0][0])
        self.assertNotIn("Your head will look for them", provider.connected[0][0], "there is no face search in this session")
        no_stt = FakeAttention(looking=False, named=None)
        with self.assertRaisesRegex(RuntimeError, "before anyone spoke"):
            self.run_session(self.make(FakeProvider(), FakeMic(voice), FakeOut(), gate="voice", attention=no_stt))
        self.assertTrue(any("no name check" in line for line in self.logs))

    def test_untrusted_audio_never_opens_the_gate(self):
        provider = FakeProvider()
        out = FakeOut()
        loud = [mic_item(0.1) for _ in range(60)]
        with self.assertRaisesRegex(RuntimeError, "before anyone spoke"):
            self.run_session(self.make(provider, FakeMic(loud), out, gate="voice", input_gate=lambda: "speaking"))
        self.assertEqual(provider.connected, [])
        self.assertEqual(out.started, 0)

    def test_muting_while_checking_attention_discards_the_utterance(self):
        quiet = threading.Event()
        attention = FakeAttention(looking=False, named=True)

        def look_as_quiet_hours_start():
            quiet.set()
            return False

        self.enterContext(patch.object(attention, "looking", side_effect=look_as_quiet_hours_start))
        mic = FakeMic([mic_item(0.001)] * 10 + [mic_item(0.1)] * 180)
        provider = FakeProvider()
        with self.assertRaisesRegex(RuntimeError, "before anyone spoke"):
            self.run_session(
                self.make(
                    provider,
                    mic,
                    FakeOut(),
                    gate="voice",
                    attention=attention,
                    input_gate=lambda: "quiet_hours" if quiet.is_set() else None,
                )
            )
        self.assertTrue(quiet.is_set())
        self.assertEqual(attention.heard, [])
        self.assertEqual(provider.connected, [])

    def test_request_stop_while_waiting_at_the_gate_never_connects(self):
        provider = FakeProvider()
        out = FakeOut()
        session = self.make(provider, FakeMic([mic_item(0.0005)], end=False), out, gate="voice")

        async def main() -> Dict[str, Any]:
            task = asyncio.create_task(session.run())
            await asyncio.sleep(0.05)
            stopper = threading.Thread(target=session.request_stop)
            stopper.start()
            stopper.join()
            return await asyncio.wait_for(task, 5)

        summary = asyncio.run(main())
        self.assertEqual(summary["reason"], "stopped")
        self.assertFalse(summary["connected"])
        self.assertEqual(provider.connected, [])
        self.assertEqual(out.started, 0)
        self.assertNotIn(usage.today(), usage.load_usage())

    def test_open_now_starts_a_waiting_session_without_a_voice_and_the_pet_speaks_first(self):
        provider = FakeProvider()
        out = FakeOut()
        session = self.make(provider, FakeMic([mic_item(0.0005)], end=False), out, gate="voice", idle_timeout=0.2)
        self.assertFalse(session.open_now("too early"))
        opened: List[bool] = []

        async def main() -> Dict[str, Any]:
            task = asyncio.create_task(session.run())
            while not session.waiting:
                await asyncio.sleep(0.01)
            opener = threading.Thread(target=lambda: opened.append(session.open_now("[say hello]")))
            opener.start()
            opener.join()
            return await asyncio.wait_for(task, 5)

        summary = asyncio.run(main())
        self.assertEqual(opened, [True])
        self.assertEqual(provider.texts, ["[say hello]"])
        self.assertEqual(provider.images, [])  # without vision it greets blind
        self.assertEqual(provider.audio, [])
        self.assertEqual((summary["opened_by"], summary["reason"]), ("pet", "idle_timeout"))
        self.assertIn("[realtime] the pet opens the conversation itself", self.logs)
        self.assertFalse(session.open_now("again"))

    def test_a_pet_opening_sees_first_and_a_voice_opening_gets_a_first_picture(self):
        def fake_snapshot(config: Config, out: str, stream: str, video_source: Optional[str] = None) -> Path:
            Path(out).write_bytes(b"\xff\xd8\xff\xe0" + b"jpeg" * 50)
            return Path(out)

        provider = FakeProvider()
        session = self.make(
            provider,
            FakeMic([mic_item(0.0005)], end=False),
            FakeOut(),
            gate="voice",
            idle_timeout=0.2,
            vision=VisionState("on-demand"),
            snapshot_fn=fake_snapshot,
            seeker=lambda: (None, None),
        )

        async def main() -> Dict[str, Any]:
            task = asyncio.create_task(session.run())
            while not session.waiting:
                await asyncio.sleep(0.01)
            session.open_now("[say hello]")
            return await asyncio.wait_for(task, 5)

        asyncio.run(main())
        self.assertEqual(provider.log[:2], ["image", "text"])
        self.assertIn("find_person", provider.connected[0][1])

        async def wait_for_picture(provider: FakeProvider) -> None:
            while not provider.images:
                await asyncio.sleep(0.01)

        voice = FakeProvider(end_after(wait_for_picture))
        speech = [mic_item(0.0005) for _ in range(10)] + [mic_item(0.1) for _ in range(25)]
        self.run_session(
            self.make(
                voice,
                FakeMic(speech, end=False),
                FakeOut(),
                gate="voice",
                vision=VisionState("on-demand"),
                snapshot_fn=fake_snapshot,
            )
        )
        self.assertEqual(len(voice.images), 1)
        self.assertEqual(voice.texts, [])

    def test_request_stop_before_run_is_not_lost(self):
        provider = FakeProvider()
        session = self.make(provider, FakeMic([], end=False), FakeOut(), gate="always")
        session.request_stop()
        summary = self.run_session(session)
        self.assertEqual(summary["reason"], "stopped")
        self.assertEqual(provider.connected, [])

    def test_a_lost_live_voice_ends_the_session(self):
        self.enterContext(patch.object(session_module, "CHECKPOINT_SECONDS", 0.05))
        out = FakeOut()
        out.playback_error = RuntimeError("The camera speaker stopped playing the live voice")
        provider = FakeProvider()
        with self.assertRaisesRegex(RuntimeError, "stopped playing the live voice"):
            self.run_session(self.make(provider, FakeMic([], end=False), out))
        self.assertTrue(provider.closed)
        self.assertEqual(out.checks, 1)

    def test_manual_gate_waits_for_enter(self):
        item = mic_item(0.1)
        mic = FakeMic([item])
        provider = FakeProvider()

        async def enter() -> None:
            subscribe.assert_not_called()
            self.assertEqual(provider.connected, [])

        with patch.object(mic, "subscribe", wraps=mic.subscribe) as subscribe:
            self.run_session(self.make(provider, mic, FakeOut(), gate="manual", enter_waiter=enter))
        self.assertEqual(provider.audio, [item[1]])

    def test_manual_gate_with_an_ended_source_never_connects(self):
        mic = FakeMic([])
        provider = FakeProvider()

        async def enter() -> None:
            mic.ended = True

        with self.assertRaisesRegex(RuntimeError, "ended before Enter"):
            self.run_session(self.make(provider, mic, FakeOut(), gate="manual", enter_waiter=enter))
        self.assertEqual(provider.connected, [])

    def test_half_duplex_sends_silence_while_the_pet_speaks(self):
        provider = FakeProvider()
        items = [mic_item(0.1) for _ in range(10)]
        self.run_session(self.make(provider, FakeMic(items), FakeOut(speaking=True)))
        self.assertEqual(provider.audio, [bytes(len(item[1])) for item in items])
        self.assertEqual(provider.cancels, [])

    def test_a_provider_with_a_burst_limit_gets_only_the_last_seconds_of_the_opening_voice(self):
        chunks = [bytes([index]) * 640 for index in range(10)]  # 20 ms each at 16 kHz
        self.assertEqual(session_module.last_seconds(chunks, 16000, 0.06), chunks[-3:])
        self.assertEqual(session_module.last_seconds(chunks, 16000, 1.0), chunks)

    def test_live_game_uses_the_announced_rounds_and_drains_the_last_voice_turn(self):
        requested = []

        async def talk(provider):
            provider.emit(kind="audio", pcm=bytes(480), rate=OUT_RATE, turn="t1")
            provider.emit(
                kind="tool_call", call_id="game", name="play_game", args={"game": "statues", "rounds": 3, "kids": True}, turn="t1"
            )
            await provider.wait_results(1)

        out = FakeOut()
        summary = self.run_session(
            self.make(
                FakeProvider(talk), FakeMic([], end=False), out, play_game=lambda game, options: requested.append((game, options))
            )
        )
        self.assertEqual(requested, [("statues", {"rounds": 3, "kids": True})])
        self.assertEqual(summary["reason"], "end_conversation")
        self.assertEqual(out.written, [bytes(480)])

    def test_a_second_goodbye_after_end_conversation_is_not_played(self):
        async def talk(provider):
            provider.emit(kind="audio", pcm=bytes(480), rate=OUT_RATE, turn="t1")  # "¡Hasta luego!"
            provider.emit(kind="tool_call", call_id="end", name="end_conversation", args={}, turn="t1")
            await provider.wait_results(1)
            # ElevenLabs answers the result with another goodbye in the same turn.
            provider.emit(kind="audio", pcm=b"\x01\x00" * 240, rate=OUT_RATE, turn="t1")

        out = FakeOut()
        summary = self.run_session(self.make(FakeProvider(talk), FakeMic([], end=False), out))
        self.assertEqual(summary["reason"], "end_conversation")
        self.assertEqual(out.written, [bytes(480)])

    def test_skip_turn_keeps_the_rest_of_that_turn_silent(self):
        async def talk(provider):
            provider.emit(kind="audio", pcm=bytes(480), rate=OUT_RATE, turn="t1")
            provider.emit(kind="interaction_active", turn="t1")
            # The previous segment is still queued. More audio arrives before the tool task can run.
            provider.emit(kind="tool_call", call_id="s", name="skip_turn", args={}, turn="t1b")
            provider.emit(kind="audio", pcm=b"\x01\x00" * 240, rate=OUT_RATE, turn="t1b")
            provider.emit(kind="interaction_active", turn="t1b")
            provider.emit(kind="audio", pcm=b"\x01\x00" * 240, rate=OUT_RATE, turn="t1c")
            provider.emit(kind="turn_complete", turn="t1c")
            provider.emit(kind="audio", pcm=b"\x02\x00" * 240, rate=OUT_RATE, turn="t2")
            await provider.wait_results(1)

        provider = FakeProvider(end_after(talk))
        provider.silent_turns = True
        out = FakeOut()
        self.run_session(self.make(provider, FakeMic([], end=False), out))
        self.assertIn("skip_turn", provider.connected[0][1])
        self.assertEqual(out.written, [bytes(480), b"\x02\x00" * 240])
        self.assertEqual(out.cleared, 1)
        self.assertTrue(provider.results[0][2]["ok"])
        plain = FakeProvider()
        self.run_session(self.make(plain, FakeMic([]), FakeOut()))
        self.assertNotIn("skip_turn", plain.connected[0][1])

    def test_an_echo_cancelled_microphone_reaches_the_model_while_the_pet_speaks(self):
        # A phone in communication mode removes the pet's voice: a soft "Mochi" over a loud reply still reaches
        # the model, whose own speech detection interrupts.
        provider = FakeProvider()
        items = [mic_item(0.03) for _ in range(10)]
        summary = self.run_session(self.make(provider, FakeMic(items), FakeOut(speaking=True, level=0.3), echo_cancelled=True))
        self.assertEqual(provider.audio, [item[1] for item in items])
        self.assertEqual((provider.cancels, summary["barge_ins"]), ([], 0))
        echo = EchoCalibration(0.4, 0.2, 0.002, 0.9, "2026-10-25T10:00:00", "camera")
        with self.assertRaisesRegex(ConfigError, "echo-cancelled"):
            self.make(FakeProvider(), FakeMic([]), FakeOut(), echo_cancelled=True, echo=echo)

    def test_barge_in_cuts_the_voice_cancels_and_replays_the_muted_audio(self):
        provider = FakeProvider()
        out = FakeOut(speaking=True, level=0.05)
        echo = EchoCalibration(0.4, 0.2, 0.002, 0.9, "2026-10-25T10:00:00", "camera")
        items = [mic_item(0.2) for _ in range(20)]
        summary = self.run_session(self.make(provider, FakeMic(items), out, echo=echo))
        chunk = items[0][1]
        self.assertEqual(provider.audio[:14], [bytes(len(chunk))] * 14)
        self.assertEqual(provider.audio[14:], [chunk] * 20)
        self.assertEqual(provider.cancels, [0.5])
        self.assertEqual(out.cleared, 1)
        self.assertEqual(summary["barge_ins"], 1)

    def test_budget_is_refused_before_connecting(self):
        usage.charge(usage.today(), 60.0)
        provider = FakeProvider()
        with self.assertRaisesRegex(ConfigError, "used up"):
            self.run_session(self.make(provider, FakeMic([]), FakeOut(), daily_budget_minutes=60))
        self.assertEqual(provider.connected, [])

    def test_session_limit_is_the_budget_left_today(self):
        usage.charge(usage.today(), 60.0 - 0.3 / 60)
        provider = FakeProvider()
        summary = self.run_session(self.make(provider, FakeMic([], end=False), FakeOut(), daily_budget_minutes=60))
        self.assertEqual(summary["reason"], "daily_budget")
        self.assertGreater(usage.minutes_used(usage.today()), 59.99)

    def test_a_concurrent_session_spending_the_budget_ends_this_one(self):
        self.enterContext(patch.object(session_module, "CHECKPOINT_SECONDS", 0.05))
        usage.charge(usage.today(), 50.0)

        async def other_session(provider: FakeProvider) -> None:
            usage.charge(usage.today(), 10.0)  # another process charges the last 10 minutes of today

        provider = FakeProvider(other_session)
        out = FakeOut()
        summary = self.run_session(self.make(provider, FakeMic([], end=False), out, daily_budget_minutes=60, max_minutes=10))
        # Before, the limit was read once at connect (10 minutes left) and this session ran on.
        self.assertEqual(summary["reason"], "daily_budget")
        self.assertLess(summary["seconds"], 5)
        self.assertEqual(out.flushes, 1)  # the farewell sound

    def test_tool_calls_run_on_the_body_and_report_back(self):
        async def calls(provider: FakeProvider) -> None:
            provider.emit(kind="tool_call", call_id="c1", name="gesture", args={"name": "yes"})
            provider.emit(kind="tool_call", call_id="c2", name="express", args={"emotion": "happy"})
            provider.emit(kind="tool_call", call_id="c3", name="play_sound", args={"name": "chirp"})
            await provider.wait_results(3)  # a third movement while two are pending would be refused as busy
            provider.emit(kind="tool_call", call_id="c4", name="express", args={"emotion": "nope"})
            await provider.wait_results(4)

        provider = FakeProvider(end_after(calls))
        out = FakeOut()
        summary = self.run_session(self.make(provider, FakeMic([], end=False), out))
        self.assertEqual(summary["reason"], "end_conversation")
        gestures = [action["gesture"] for action in self.body.actions if action["action"] == "gesture"]
        self.assertEqual(sorted(gestures), ["happy-dance", "yes"])
        silent = {call_id: flag for call_id, _, _, flag in provider.results}
        self.assertEqual(silent, {"c1": True, "c2": True, "c3": True, "c4": False, "end": False})
        failed = next(result for call_id, _, result, _ in provider.results if call_id == "c4")
        self.assertIn("Unknown emotion", failed["error"])
        self.assertEqual(len(out.mixed), 2)
        self.assertEqual(out.flushes, 0)  # no farewell after a goodbye of the model

    @unittest.skipIf(ONVIFError is None, "onvif-zeep is not installed")
    def test_a_failed_head_move_is_logged_and_the_session_goes_on(self):
        class UnreachableHead(RecordingBody):
            def gesture(self, name: str, speed_scale: float = 1.0) -> Dict[str, Any]:
                raise ONVIFError(Exception("HTTPConnectionPool(host='192.0.2.10', port=2020): Read timed out."))

        async def nod(provider: FakeProvider) -> None:
            provider.emit(kind="tool_call", call_id="c1", name="gesture", args={"name": "yes"})
            await provider.wait_results(1)

        provider = FakeProvider(end_after(nod))
        body = UnreachableHead(self.config, time_scale=0)
        summary = self.run_session(self.make(provider, FakeMic([], end=False), FakeOut(), body=body))
        self.assertEqual(summary["reason"], "end_conversation")
        # Answered before the head moved, so the model kept talking; the failure is logged instead.
        self.assertEqual((provider.results[0][2]["ok"], provider.results[0][3]), (True, True))
        self.assertEqual(summary["tool_calls"][0], {"name": "gesture", "args": {"name": "yes"}, "ok": False})
        self.assertIn("did not move", summary["errors"][0])
        self.assertTrue(any("failed after its answer" in line and "did not move" in line for line in self.logs))

    def test_a_body_action_is_answered_before_the_head_moves(self):
        moving = threading.Event()
        release = threading.Event()
        finished_gestures = []

        class SlowHead(RecordingBody):
            def gesture(self, name: str, speed_scale: float = 1.0) -> Dict[str, Any]:
                moving.set()
                if not release.wait(5):
                    raise AssertionError("the gesture was never released")
                return super().gesture(name, speed_scale)

        async def nod(provider: FakeProvider) -> None:
            provider.emit(kind="tool_call", call_id="c1", name="gesture", args={"name": "yes"})
            await provider.wait_results(1)
            # The model has its answer while the head is still moving.
            self.assertTrue(await asyncio.get_running_loop().run_in_executor(None, moving.wait, 2))
            self.assertEqual(body.actions, [])
            release.set()

        provider = FakeProvider(end_after(nod))
        body = SlowHead(self.config, time_scale=0)

        def on_tool(name, args):
            if name == "gesture":
                finished_gestures.extend(action["gesture"] for action in body.actions)

        summary = self.run_session(self.make(provider, FakeMic([], end=False), FakeOut(), body=body, on_tool=on_tool))
        self.assertEqual(summary["reason"], "end_conversation")
        self.assertEqual([action["gesture"] for action in body.actions], ["yes"])  # the goodbye waited for it
        self.assertEqual(finished_gestures, ["yes"], "the gaze controller is notified after the head finishes moving")
        self.assertTrue(summary["tool_calls"][0]["ok"])

    def test_a_flood_of_motion_and_look_calls_is_bounded(self):
        snapshots: List[str] = []

        def fake_snapshot(config: Config, out: str, stream: str, video_source: Optional[str] = None) -> Path:
            snapshots.append(out)
            Path(out).write_bytes(b"\xff\xd8\xff\xe0" + b"jpeg" * 50)
            return Path(out)

        async def flood(provider: FakeProvider) -> None:
            for index in range(20):
                provider.emit(kind="tool_call", call_id=f"m{index}", name="move", args={"direction": "left", "seconds": 2.0})
            for index in range(3):
                provider.emit(kind="tool_call", call_id=f"l{index}", name="look", args={})
            await provider.wait_results(23)

        provider = FakeProvider(end_after(flood))
        body = RecordingBody(self.config, time_scale=0.01)
        summary = self.run_session(
            self.make(
                provider, FakeMic([], end=False), FakeOut(), body=body, vision=VisionState("on-demand"), snapshot_fn=fake_snapshot
            )
        )
        results = {call_id: result for call_id, _, result, _ in provider.results}
        self.assertEqual([action["action"] for action in body.actions], ["move", "move"])
        # Which of the two accepted moves reports first is not fixed.
        self.assertEqual({call_id for call_id in results if call_id.startswith("m") and results[call_id]["ok"]}, {"m0", "m1"})
        self.assertTrue(all(results[f"m{index}"]["error"].startswith("busy") for index in range(2, 20)))
        self.assertEqual(len(snapshots), 3, "three looks fit in LOOK_LIMIT")
        self.assertEqual(sum(1 for call in summary["tool_calls"] if not call["ok"]), 18)

    def test_a_tool_that_keeps_failing_is_answered_later_each_time(self):
        from opticnerve.realtime.session import retry_delay

        self.assertEqual([retry_delay(n, 1.0, 8.0) for n in range(1, 6)], [1.0, 2.0, 4.0, 8.0, 8.0])
        with self.assertRaises(ValueError):
            retry_delay(0, 1.0, 8.0)
        clock = {"now": 100.0}
        self.enterContext(patch.object(session_module, "RETRY_FIRST_SECONDS", 1.0))
        session = self.make(FakeProvider(), FakeMic([]), FakeOut(), clock=lambda: clock["now"])
        delays = [session._failed_again("look_at") for _ in range(5)]
        self.assertEqual(delays, [0.0, 1.0, 2.0, 4.0, 8.0], "the first failure is answered at once")
        self.assertEqual(session._failed_again("gesture"), 0.0, "each tool counts its own")
        clock["now"] += session_module.RETRY_WINDOW_SECONDS
        self.assertEqual(session._failed_again("look_at"), 0.0, "failures far apart start again")

        async def keep_failing(provider: FakeProvider) -> None:
            for index in range(3):
                provider.emit(kind="tool_call", call_id=f"n{index}", name="nope", args={})
                await provider.wait_results(index + 1)

        self.enterContext(patch.object(session_module, "RETRY_FIRST_SECONDS", 0.01))
        provider = FakeProvider(end_after(keep_failing))
        self.run_session(self.make(provider, FakeMic([], end=False), FakeOut()))
        failed = [line for line in self.logs if "tool nope failed" in line]
        self.assertEqual(len(failed), 3)
        self.assertNotIn("answered after", failed[0])
        self.assertIn("answered after 0.01 s", failed[1])
        self.assertIn("answered after 0.02 s", failed[2])

    def test_a_look_they_ask_for_never_waits_behind_gestures(self):
        async def fidget_then_look(provider: FakeProvider) -> None:
            for index in range(3):
                provider.emit(kind="tool_call", call_id=f"g{index}", name="gesture", args={"name": "yes"})
            provider.emit(kind="tool_call", call_id="l0", name="look_at", args={"pan": -0.6, "tilt": -0.4, "stay": True})
            await provider.wait_results(4)

        provider = FakeProvider(end_after(fidget_then_look))
        body = RecordingBody(self.config, time_scale=0.01)
        self.run_session(self.make(provider, FakeMic([], end=False), FakeOut(), body=body))
        results = {call_id: result for call_id, _, result, _ in provider.results}
        self.assertEqual([results[f"g{index}"]["ok"] for index in range(3)], [True, True, False])
        self.assertIn("without saying anything about it", results["g2"]["error"])
        self.assertTrue(results["l0"]["ok"], "the gestures do not take the look's place")
        self.assertIn("look_at", [action["action"] for action in body.actions])

    def test_look_at_photos_share_the_look_budget_without_leaking_motion_slots(self):
        async def looks(provider):
            for index in range(session_module.LOOK_LIMIT + 1):
                provider.emit(kind="tool_call", call_id=str(index), name="look_at", args={"pan": 0, "tilt": 0})
                await provider.wait_results(index + 1)

        provider = FakeProvider(end_after(looks))
        session = self.make(provider, FakeMic([], end=False), FakeOut(), vision=VisionState("on-demand"), picture=lambda: b"jpeg")
        self.run_session(session)
        results = [result for _, name, result, _ in provider.results if name == "look_at"]
        self.assertEqual([result["ok"] for result in results], [True] * (session_module.LOOK_LIMIT + 1))
        self.assertTrue(results[-1]["arrived"], "an exhausted image budget must not refuse a directed turn")
        self.assertIn("image budget exhausted", results[-1]["image"])
        self.assertEqual(len(provider.images), session_module.LOOK_LIMIT)
        self.assertEqual(session._motions_pending, {"gesture": 0, "directed": 0})
        session.vision.set_enabled(False)
        self.assertIsNone(session._admit_tool("look_at"), "an audio-only head turn needs no photo budget")

    def test_the_voice_cannot_reopen_images_the_owner_turned_off(self):
        self.config = dataclasses.replace(self.config, share_images=False)

        async def script(provider):
            provider.emit(kind="tool_call", call_id="on", name="vision_settings", args={"action": "enable"})
            await provider.wait_results(1)
            self.assertFalse(provider.results[-1][2]["ok"])

        provider = FakeProvider(end_after(script))
        session = self.make(provider, FakeMic([], end=False), FakeOut(), vision=VisionState("off"))
        self.run_session(session)
        self.assertEqual(session.vision.mode, "off")

    def test_cached_preview_regions_use_no_photo_slot_and_vision_off_erases_them(self):
        from opticnerve.companion.tools import CompanionTools
        from tests.test_companion_scene import SceneCamera

        companion = CompanionTools(SceneCamera(), "Mochi")

        async def script(provider):
            async def call(identity, name, args):
                count = len(provider.results)
                provider.emit(kind="tool_call", call_id=identity, name=name, args=args)
                await provider.wait_results(count + 1)
                return provider.results[-1][2]

            frame = await call("frame", "camera_analyze_frame", {})
            self.assertTrue(frame["ok"], frame)
            while session._take_picture_slot():
                pass
            args = {"frame_id": frame["frame_id"], "region": [0.5, 0.5, 0.5, 0.5]}
            region = await call("region", "camera_analyze_frame", args)
            self.assertTrue(region["ok"], region)
            self.assertEqual(len(provider.images), 1)
            await call("off", "vision_settings", {"action": "disable"})
            await call("on", "vision_settings", {"action": "enable"})
            expired = await call("expired", "camera_analyze_frame", args)
            self.assertFalse(expired["ok"])
            self.assertIn("expired", expired["error"])

        provider = FakeProvider(end_after(script))
        session = self.make(provider, FakeMic([], end=False), FakeOut(), vision=VisionState("on-demand"), companion=companion)
        self.run_session(session)

    def test_companion_scene_tools_share_the_normal_image_budget_and_session_lifetime(self):
        from opticnerve.companion.tools import CompanionTools
        from tests.test_companion_scene import SceneCamera, labels

        camera = SceneCamera()
        companion = CompanionTools(camera, "Pocket")

        async def script(provider):
            provider.emit(kind="tool_call", call_id="scan", name="camera_scan", args={})
            await provider.wait_results(1)
            scanned = provider.results[-1][2]
            self.assertTrue(scanned["ok"], scanned)
            provider.emit(
                kind="tool_call", call_id="tag", name="camera_tag_places", args={"scan_id": scanned["scan_id"], "items": labels()}
            )
            await provider.wait_results(2)
            tagged = provider.results[-1][2]
            self.assertTrue(tagged["ok"], tagged)
            provider.emit(
                kind="tool_call",
                call_id="visit",
                name="camera_look_at_place",
                args={"scan_id": scanned["scan_id"], "place_id": tagged["places"][0]["place_id"]},
            )
            await provider.wait_results(3)
            self.assertTrue(provider.results[-1][2]["ok"], provider.results[-1])
            while session._take_picture_slot():
                pass
            provider.emit(kind="tool_call", call_id="limited", name="camera_scan", args={})
            await provider.wait_results(4)
            self.assertFalse(provider.results[-1][2]["ok"])
            provider.emit(kind="tool_call", call_id="vision", name="vision_settings", args={"action": "disable"})
            await provider.wait_results(5)
            provider.emit(kind="tool_call", call_id="clear", name="camera_places", args={"clear": True})
            await provider.wait_results(6)
            self.assertTrue(provider.results[-1][2]["cleared"])

        provider = FakeProvider(end_after(script))
        session = self.make(provider, FakeMic([], end=False), FakeOut(), vision=VisionState("on-demand"), companion=companion)
        summary = self.run_session(session)
        self.assertEqual(len(provider.images), 2)
        self.assertFalse(companion.scene._views)
        self.assertEqual(len([a for a in camera.actions if a != "stop"]), 8)
        tagged_call = next(call for call in summary["tool_calls"] if call["name"] == "camera_tag_places")
        self.assertEqual(tagged_call["args"], {"items_count": 2})

    def test_companion_queued_moves_leave_the_last_picture_slot_for_the_final_view(self):
        from opticnerve.companion.tools import CompanionTools

        release = threading.Event()
        moves, pictures = [], []

        def move(*args):
            moves.append(args)
            if not release.wait(2):
                raise RuntimeError("Test did not release the move")
            return {"stopped": True, "pan_degrees": 20}

        def picture():
            pictures.append(True)
            return b"jpeg"

        async def script(provider):
            while len(session._looks) < session_module.LOOK_LIMIT - 1:
                self.assertTrue(session._take_picture_slot())
            provider.emit(kind="tool_call", call_id="first", name="camera_move", args={"direction": "right"})
            provider.emit(kind="tool_call", call_id="last", name="camera_move", args={"direction": "right"})
            await asyncio.sleep(0.1)
            release.set()
            await provider.wait_results(2)

        camera = SimpleNamespace(
            can_record=False, can_track=False, can_settings=False, can_aim=False, routes_voice=False, move=move, picture=picture
        )
        provider = FakeProvider(end_after(script))
        session = self.make(
            provider,
            FakeMic([], end=False),
            FakeOut(),
            vision=VisionState("on-demand"),
            companion=CompanionTools(camera, "Pocket"),
            picture=picture,
        )
        self.run_session(session)
        results = {call_id: result for call_id, _, result, _ in provider.results}
        self.assertEqual(len(moves), 2)
        self.assertEqual(len(pictures), 1)
        self.assertIn("not seen", results["first"]["new_view"])
        self.assertIn("attached", results["last"]["new_view"])

    def test_selfie_setting_query_does_not_wait_for_a_move_or_suppress_its_picture(self):
        from opticnerve.companion.tools import CompanionTools

        release = threading.Event()

        def move(*args):
            if not release.wait(2):
                raise RuntimeError("The setting query did not complete during the move")
            return {"stopped": True, "pan_degrees": 20}

        async def script(provider):
            provider.emit(kind="tool_call", call_id="move", name="camera_move", args={"direction": "right"})
            provider.emit(kind="tool_call", call_id="setting", name="camera_selfie_tracking", args={})
            await provider.wait_results(1)
            self.assertEqual(provider.results[0][0], "setting")
            release.set()
            await provider.wait_results(2)

        camera = SimpleNamespace(
            can_record=False,
            can_settings=False,
            can_track=True,
            can_aim=False,
            routes_voice=False,
            move=move,
            selfie_tracking=lambda enabled: {"enabled": False, "changed": False},
            picture=lambda: b"jpeg",
        )
        provider = FakeProvider(end_after(script))
        session = self.make(
            provider,
            FakeMic([], end=False),
            FakeOut(),
            vision=VisionState("on-demand"),
            companion=CompanionTools(camera, "Pocket"),
            picture=lambda: b"jpeg",
        )
        self.run_session(session)
        results = {call_id: result for call_id, _, result, _ in provider.results}
        self.assertTrue(results["setting"]["ok"])
        self.assertTrue(results["move"]["ok"])
        self.assertIn("attached", results["move"]["new_view"])
        self.assertEqual(len(provider.images), 1)

    def test_queued_zoom_query_keeps_the_preceding_moves_picture(self):
        from opticnerve.companion.tools import CompanionTools

        release = threading.Event()

        def move(*args):
            if not release.wait(2):
                raise RuntimeError("The test move did not finish")
            return {"stopped": True, "pan_degrees": 20}

        async def script(provider):
            provider.emit(kind="tool_call", call_id="move", name="camera_move", args={"direction": "right"})
            provider.emit(kind="tool_call", call_id="query", name="camera_zoom", args={})
            await asyncio.sleep(0.04)
            release.set()
            await provider.wait_results(2)

        camera = SimpleNamespace(
            can_record=False,
            can_settings=False,
            can_track=False,
            can_aim=False,
            routes_voice=False,
            move=move,
            zoom=lambda factor: {"factor": 1, "changed": False},
            picture=lambda: b"jpeg",
        )
        provider = FakeProvider(end_after(script))
        session = self.make(
            provider,
            FakeMic([], end=False),
            FakeOut(),
            vision=VisionState("on-demand"),
            companion=CompanionTools(camera, "Pocket"),
            picture=lambda: b"jpeg",
        )
        self.run_session(session)
        results = {call_id: result for call_id, _, result, _ in provider.results}
        self.assertTrue(results["query"]["ok"])
        self.assertIn("attached", results["move"]["new_view"])
        self.assertEqual(len(provider.images), 1)
        self.assertEqual(session._heads_queued, 0)

    def test_companion_vision_changes_preserve_the_completed_move(self):
        from opticnerve.companion.tools import CompanionTools

        for during_capture in (False, True):
            with self.subTest(during_capture=during_capture):
                vision = VisionState("on-demand")
                pictures = []

                def move(*args):
                    if not during_capture:
                        vision.set_enabled(False)
                    return {"stopped": True, "pan_degrees": 20}

                def picture():
                    pictures.append(True)
                    vision.set_enabled(False)
                    return b"jpeg"

                async def script(provider):
                    provider.emit(kind="tool_call", call_id="move", name="camera_move", args={"direction": "right"})
                    await provider.wait_results(1)

                camera = SimpleNamespace(
                    can_record=False,
                    can_track=False,
                    can_settings=False,
                    can_aim=False,
                    routes_voice=False,
                    move=move,
                    picture=picture,
                )
                provider = FakeProvider(end_after(script))
                session = self.make(
                    provider,
                    FakeMic([], end=False),
                    FakeOut(),
                    vision=vision,
                    companion=CompanionTools(camera, "Pocket"),
                    picture=picture,
                )
                self.run_session(session)
                result = provider.results[0][2]
                self.assertTrue(result["ok"])
                self.assertEqual(result["pan_degrees"], 20)
                self.assertIn("not seen", result["new_view"])
                self.assertEqual(len(pictures), int(during_capture))
                self.assertFalse(provider.images)

    def test_companion_stop_cancels_queued_follow_but_allows_a_later_request(self):
        from opticnerve.companion.tools import CompanionTools

        from .test_companion_tracking import NativeCamera

        camera = NativeCamera()
        camera.can_aim = True
        started, release = threading.Event(), threading.Event()

        def aim(*args):
            started.set()
            if not release.wait(3):
                raise RuntimeError("The stop did not release the blocked aim")
            return {"pan_degrees": 0, "tilt_degrees": 0}

        camera.aim = aim
        tools = CompanionTools(camera, "Pocket")
        tools._subject = object()
        tools._matcher = SimpleNamespace(locate=lambda image, reference: (0.5, 0.5, 0.2, 0.2), verify_tracking=lambda *args: None)

        async def script(provider):
            provider.emit(
                kind="tool_call",
                call_id="aim",
                name="camera_aim",
                args={"pan_degrees": 0, "tilt_degrees": 0, "look_after": False},
            )
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            provider.emit(kind="tool_call", call_id="old_follow", name="camera_follow_subject", args={})
            provider.emit(kind="tool_call", call_id="stop", name="camera_stop_tracking", args={})
            await provider.wait_results(1)
            self.assertEqual(provider.results[0][0], "stop")
            self.assertFalse(camera.active)
            release.set()
            await provider.wait_results(3)
            results = {call_id: result for call_id, _, result, _ in provider.results}
            self.assertIn("canceled", results["old_follow"]["error"])
            self.assertFalse(camera.active)
            provider.emit(kind="tool_call", call_id="new_follow", name="camera_follow_subject", args={})
            await provider.wait_results(4)
            self.assertTrue(provider.results[-1][2]["ok"])
            self.assertTrue(camera.active)

        provider = FakeProvider(end_after(script))
        self.run_session(
            self.make(
                provider,
                FakeMic([], end=False),
                FakeOut(),
                vision=VisionState("on-demand"),
                companion=tools,
                picture=camera.picture,
            )
        )

    def test_voice_confirmation_is_grounded_in_new_speech_and_requires_a_fresh_image(self):
        from opticnerve.companion.tools import CompanionTools

        from .helpers import phone_audio_state

        camera = SimpleNamespace(
            can_record=False,
            can_settings=False,
            can_track=True,
            can_aim=False,
            routes_voice=True,
            object_view=Mock(return_value=(b"jpeg", "view", phone_audio_state())),
            voice_status=Mock(return_value=phone_audio_state()),
            command_audio=Mock(return_value=phone_audio_state()),
            start_tracking=Mock(return_value={"active": True, "subject_visible": True, "target_id": 7}),
        )
        tools = CompanionTools(camera, "Mochi")

        async def script(provider):
            async def call(name, args):
                count = len(provider.results) + 1
                provider.emit(kind="tool_call", call_id=str(count), name=name, args=args)
                await provider.wait_results(count)
                return provider.results[-1][2]

            provider.emit(kind="transcript", role="user", text="Track the white horse")
            provider.emit(kind="interaction_active")  # A progress update before the asynchronous request.
            request = await call("camera_tracking_view", {"target": "object", "description": "the white horse"})
            self.assertTrue(request["ok"], request)
            args = {"request_id": request["request_id"], "code": request["confirmation_code"]}
            provider.emit(kind="transcript", role="assistant", text="Follow the white horse? Repeat " + args["code"])
            provider.emit(kind="interaction_active")
            provider.emit(kind="transcript", role="user", text="yes, " + args["code"])
            self.assertFalse((await call("camera_confirm_command", args))["ok"], "Progress cannot authorize a new code")
            provider.emit(kind="speech_started")
            provider.emit(kind="transcript", role="user", text="yes, " + args["code"])
            self.assertTrue((await call("camera_confirm_command", args))["ok"])
            selection = {"view_id": "view", "request_id": args["request_id"], "box": [0.5, 0.5, 0.2, 0.4]}
            self.assertFalse((await call("camera_track", selection))["ok"], "A pre-confirmation picture is invalid")
            camera.start_tracking.assert_not_called()
            self.assertTrue(
                (
                    await call(
                        "camera_tracking_view",
                        {"target": "object", "description": "the white horse", "request_id": args["request_id"]},
                    )
                )["ok"]
            )
            self.assertTrue((await call("camera_track", selection))["ok"])
            provider.emit(kind="turn_complete")

        provider = FakeProvider(end_after(script))
        with patch.object(session_module, "TRANSCRIPT_WAIT_SECONDS", 0.05):
            self.run_session(
                self.make(provider, FakeMic([], end=False), FakeOut(), vision=VisionState("on-demand"), companion=tools)
            )
        self.assertEqual(camera.object_view.call_count, 2)
        self.assertEqual(camera.start_tracking.call_count, 1)
        self.assertEqual(camera.start_tracking.call_args.args, ("view", (0.5, 0.5, 0.2, 0.4)))
        self.assertTrue(camera.start_tracking.call_args.kwargs["object_target"])
        self.assertIn("expires_ns", camera.start_tracking.call_args.kwargs["voice_guard"])

    def test_duplex_uses_admitted_speech_for_new_commands_and_local_confirmation(self):
        from opticnerve.companion.recording_voice import RecordingState
        from opticnerve.companion.tools import CompanionTools

        from .helpers import phone_audio_state
        from .test_companion_settings import SettingsCamera

        camera = SimpleNamespace(
            can_record=True,
            can_settings=True,
            can_track=False,
            can_aim=False,
            routes_voice=True,
            settings=SettingsCamera().settings,
            command_audio=phone_audio_state,
            set_setting=Mock(return_value={"changed": True}),
        )
        attention = FakeAttention(looking=True, named=None)
        attention.transcribe = Mock()
        recording = RecordingState()
        recording.observe(False, time.monotonic())
        setting = {"setting": "white_balance", "value": "6000"}

        class Provider(FakeContinuousProvider):
            async def connect(self, *args):
                await super().connect(*args)
                self.emit(kind="audio", turn="early", pcm=square(0.2), rate=OUT_RATE)
                self.emit(kind="transcript_start", role="assistant", turn="early-caption")
                self.emit(kind="tool_call", call_id="old", name="camera_set_setting", args=setting)

            async def send_tool_result(self, call_id, name, result, silent):
                if result.get("confirmation_required"):
                    # The first caption arrives during delivery, not before the call.
                    self.caption("request", "Set the white balance to 6000")
                    await asyncio.sleep(0)
                await super().send_tool_result(call_id, name, result, silent)

        async def script(provider):
            await provider.wait_results(1)
            self.assertIn("fresh microphone", provider.results[0][2]["error"])
            provider.emit(kind="audio", turn="early", pcm=square(0.2), rate=OUT_RATE)
            provider.emit(kind="transcript", role="assistant", turn="early-caption", text="Old action")
            provider.emit(kind="transcript_stop", role="assistant", turn="early-caption")
            provider.emit(kind="audio", turn="new", pcm=square(0.1), rate=OUT_RATE)
            provider.emit(kind="interaction_active")
            provider.emit(kind="transcript_start", role="assistant", turn="model")
            provider.emit(kind="tool_call", call_id="request", name="camera_set_setting", args=setting)
            await provider.wait_results(2)
            provider.emit(kind="transcript", role="assistant", turn="model", text="Checking")
            provider.emit(kind="transcript_stop", role="assistant", turn="model")
            provider.emit(kind="interaction_idle")
            request = provider.results[-1][2]
            args = {"request_id": request["request_id"], "code": request["confirmation_code"]}
            provider.caption("model-code", args["code"], "assistant")
            provider.caption("late", args["code"])
            provider.emit(kind="tool_call", call_id="stale", name="camera_confirm_command", args=args)
            await provider.wait_results(3)
            self.assertFalse(provider.results[-1][2]["ok"])
            attention.transcribe.assert_not_called()
            # A clarification finishes. Stopping REC mid-narration cannot create a new answer.
            pause, speech, tail = provider.reply_audio()
            for item in (pause, speech, tail):
                await session._send_chunk(item)
            recording.observe(True, time.monotonic())
            await session._send_chunk((tail[0], square(0.22, 100), 0.22))
            recording.observe(False, time.monotonic())
            await session._send_chunk((tail[0], square(0.22, 100), 0.22))
            await session._send_chunk(tail)
            attention.transcribe.return_value = "Please repeat the code"
            provider.emit(kind="tool_call", call_id="clarify", name="camera_confirm_command", args=args)
            await provider.wait_results(4)
            self.assertFalse(provider.results[-1][2]["ok"])
            # Starting REC during an answer discards that fragment. Only fresh speech can confirm.
            await session._send_chunk((tail[0], square(0.14, 100), 0.14))
            recording.observe(True, time.monotonic())
            await session._send_chunk(tail)
            recording.observe(False, time.monotonic())
            attention.transcribe.return_value = "yes " + args["code"]
            session.out.speaking_flag = True  # The assistant talks over the answer's trailing pause.
            for item in (speech, tail):
                await session._send_chunk(item)
            session.out.speaking_flag = False
            provider.emit(kind="tool_call", call_id="reply", name="camera_confirm_command", args=args)
            await provider.wait_results(5)
            self.assertTrue(provider.results[-1][2]["ok"], provider.results[-1])
            for _ in range(2):
                provider.emit(
                    kind="tool_call", call_id="set", name="camera_set_setting", args={**setting, "request_id": args["request_id"]}
                )
            await provider.wait_results(6)

        mic = FakeMic([mic_item(0) for _ in range(50)] + [mic_item(0.1) for _ in range(25)], end=False)
        provider = Provider(end_after(script))
        session = self.make(
            provider,
            mic,
            FakeOut(),
            gate="voice",
            attention=attention,
            recording=recording,
            recording_standby=Mock(),
            next_provider=FakeContinuousProvider,
            companion=CompanionTools(camera, "Mochi"),
            history=lambda audience: [("user", "Set the white balance"), ("assistant", "Done.")],
        )
        self.run_session(session)
        camera.set_setting.assert_called_once()
        self.assertEqual(session.out.written, [square(0.1)])
        # Both the clarification and the answer contain exactly 350 ms of voice and 650 ms of quiet.
        self.assertEqual([len(call.args[0]) for call in attention.transcribe.call_args_list], [2 * MIC_RATE] * 2)
        self.assertEqual([line[2] for line in session.said()[:2]], ["Set the white balance to 6000", "Checking"])

    def test_speech_arriving_during_object_code_delivery_cannot_confirm_it(self):
        from opticnerve.companion.tools import CompanionTools

        from .helpers import phone_audio_state

        for stage in ("image", "result", "duplex", "revoked", "bidi-revoked"):
            with self.subTest(stage=stage):
                continuous = stage in ("duplex", "revoked")
                camera = SimpleNamespace(
                    can_record=False,
                    can_settings=False,
                    can_track=True,
                    can_aim=False,
                    routes_voice=True,
                    object_view=Mock(return_value=(b"jpeg", "view", phone_audio_state())),
                    voice_status=Mock(return_value=phone_audio_state()),
                    command_audio=Mock(return_value=phone_audio_state()),
                    start_tracking=Mock(),
                )
                tools = CompanionTools(camera, "Mochi")

                class InterleavingProvider(FakeContinuousProvider if continuous else FakeProvider):
                    if continuous or stage == "bidi-revoked":

                        def image_slot(self):
                            if stage in ("revoked", "bidi-revoked"):
                                session.vision.set_enabled(False)
                            return nullcontext(self.send_image)

                    async def send_image(self, jpeg, *, context=""):
                        await super().send_image(jpeg, context=context)
                        if stage == "image":
                            self.emit(kind="turn_complete")
                            self.emit(kind="transcript", role="user", text="77")
                            await asyncio.sleep(0.02)
                        elif stage == "duplex":
                            for item in self.reply_audio():
                                await session._send_chunk(item)

                    async def send_tool_result(self, call_id, name, result, silent):
                        if stage == "result" and result.get("confirmation_required"):
                            # ElevenLabs may deliver a new transcript without a turn_complete.
                            self.emit(kind="transcript", role="user", text="77")
                            await asyncio.sleep(0.02)
                        await super().send_tool_result(call_id, name, result, silent)

                async def script(provider):
                    if continuous:
                        await session._send_chunk(mic_item(0))
                        await session._send_chunk(mic_item(0.1))
                    else:
                        provider.emit(kind="transcript", role="user", text="Track the horse")
                    provider.emit(
                        kind="tool_call",
                        call_id="view",
                        name="camera_tracking_view",
                        args={"target": "object", "description": "the horse"},
                    )
                    await provider.wait_results(1)
                    await asyncio.sleep(0.02)
                    approvals.append(tools._approval)

                with patch.object(session_module, "TRANSCRIPT_WAIT_SECONDS", 0.05):
                    approvals = []
                    provider = InterleavingProvider(end_after(script))
                    session = self.make(
                        provider,
                        FakeMic([], end=False),
                        FakeOut(),
                        vision=VisionState("on-demand"),
                        companion=tools,
                        attention=SimpleNamespace(transcribe=Mock()) if continuous else None,
                    )
                    self.run_session(session)
                    if stage == "duplex":
                        self.assertTrue(provider.results[0][2].get("confirmation_required"), provider.results[0])
                    if stage in ("revoked", "bidi-revoked"):
                        self.assertIn("camera view changed", provider.results[0][2]["error"])
                        self.assertEqual(provider.images, [])
                    self.assertEqual(approvals, [None], "An utterance during delivery must invalidate the pending code")
                    camera.start_tracking.assert_not_called()

    def test_duplex_recording_keeps_one_admission_when_a_named_phrase_gets_louder(self):
        from opticnerve.companion.recording_voice import RecordingState
        from opticnerve.live import Attention

        recording = RecordingState()
        recording.observe(True, time.monotonic())
        # After the 1.5 s prefix the conversation VAD first hears moderate speech as its noise floor.
        items = [mic_item(0, 700), *[mic_item(0.1, 100) for _ in range(23)], mic_item(0.6, 100)]
        mic = FakeMic(items[:-1], end=False)

        async def script(provider):
            while len(provider.audio) < len(items) - 2:
                await asyncio.sleep(0.01)
            provider.emit(kind="interaction_active")
            provider.emit(kind="interaction_idle")  # A real Duplex trace went idle inside one WAV.
            while session.stats["turns"] < 1:
                await asyncio.sleep(0.01)
            mic.queue.put(items[-1])
            while items[-1][1] not in provider.audio:
                await asyncio.sleep(0.01)
            provider.emit(kind="interaction_active")
            provider.emit(kind="interaction_idle")  # Final answer arrives just before the local pause ends.
            while session.stats["turns"] < 2:
                await asyncio.sleep(0.01)
            mic.queue.put(mic_item(0, 600))
            mic.queue.put(mic_item(0.3, 100))  # Narration after the admitted phrase.

        async def standby():
            session.request_stop()

        admissions = []

        class Provider(FakeContinuousProvider):
            def speech_started(self, turn):
                admissions.append(len(self.audio))
                super().speech_started(turn)

        provider = Provider(script)
        session = self.make(
            provider,
            mic,
            FakeOut(),
            gate="voice",
            attention=Attention(None, "Mochi", lambda pcm, rate: "Mochi, track the horse"),
            recording=recording,
            recording_standby=standby,
            next_provider=FakeContinuousProvider,
        )
        session._awaiting_post_rec_speech = True  # REC restarted after a silent stop.
        result = asyncio.run(asyncio.wait_for(session.run(), 3))
        self.assertEqual(result["reason"], "stopped")
        self.assertTrue(provider.closed)
        self.assertEqual(admissions, [0])  # The named prefix authorizes the request before any PCM is sent.
        self.assertEqual(provider.audio, [item[1] for item in items[1:]] + [bytes(19200), bytes(3200)])

    def test_gemini_drops_a_person_view_replaced_while_waiting_to_send(self):
        from opticnerve.companion.tools import CompanionTools

        camera = SimpleNamespace(
            can_record=False,
            can_settings=False,
            can_track=True,
            can_aim=False,
            routes_voice=False,
            stop_tracking=Mock(),
            tracking_view=Mock(side_effect=[(b"old", "first"), (b"new", "second")] * 2),
        )

        def replace_view():
            tools.run("camera_tracking_view", {"target": "person"}, vision="on-demand")
            return nullcontext(provider.send_image)

        async def script(provider):
            provider.emit(kind="tool_call", call_id="view", name="camera_tracking_view", args={"target": "person"})
            await provider.wait_results(1)

        for provider_type in (FakeProvider, FakeContinuousProvider):
            with self.subTest(provider=provider_type), patch("opticnerve.companion.subject.SubjectMatcher"):
                tools = CompanionTools(camera, "Mochi")
                provider = provider_type(end_after(script))
                provider.image_slot = replace_view
                tools.run("camera_subject_challenge", {}, vision="on-demand")
                self.run_session(
                    self.make(provider, FakeMic([], end=False), FakeOut(), vision=VisionState("on-demand"), companion=tools)
                )
                self.assertIn("new tracking view", provider.results[0][2]["error"])
                self.assertEqual(provider.images, [])

    def test_audio_only_companion_models_cannot_select_visual_tracking_targets(self):
        from opticnerve.companion.tools import CompanionTools

        camera = SimpleNamespace(can_record=False, can_settings=False, can_track=True, can_aim=False, routes_voice=False)
        provider = FakeProvider()
        provider.supports_images = False
        self.run_session(self.make(provider, FakeMic([]), FakeOut(), companion=CompanionTools(camera, "Pocket")))
        names = provider.connected[0][1]
        for name in (
            "camera_track",
            "camera_tracking_view",
            "camera_subject_challenge",
            "camera_follow_subject",
            "look",
            "vision_settings",
        ):
            self.assertNotIn(name, names)
        self.assertIn("camera_tracking_status", names)
        self.assertIn("camera_stop_tracking", names)

    def test_companion_conversation_end_clears_the_temporary_subject(self):
        from opticnerve.companion.tools import CompanionTools

        camera = SimpleNamespace(can_record=False, can_settings=False, can_track=True, can_aim=False, routes_voice=False)
        tools = CompanionTools(camera, "Pocket")
        tools._subject = object()
        tools._view = ("view", b"temporary image", 0)
        self.run_session(self.make(FakeProvider(), FakeMic([]), FakeOut(), companion=tools))
        self.assertIsNone(tools._subject)
        self.assertIsNone(tools._view)
        with self.assertRaisesRegex(ConfigError, "canceled"):
            tools.run("camera_subject_challenge", {}, vision="on-demand")

    def test_transport_failure_stops_filler_and_a_late_capture_does_not_change_gaze(self):
        class BrokenProvider(FakeProvider):
            async def connect(self, instructions, tools, history=()):
                raise RuntimeError("Transport failed")

        ended = self.make(BrokenProvider(), FakeMic([], end=False), FakeOut())
        with self.assertRaisesRegex(RuntimeError, "Transport failed"):
            self.run_session(ended)
        self.assertTrue(ended._runner._stopped(), "filler must stop even when connection exits through an exception")

        notifications = []

        def picture():
            session._ended.set()
            return b"jpeg"

        session = self.make(
            FakeProvider(),
            FakeMic([]),
            FakeOut(),
            vision=VisionState("on-demand"),
            picture=picture,
            on_tool=lambda name, args: notifications.append(name),
        )
        outcome = session._run_head_tool("look_at", {"pan": 0.2, "tilt": 0, "stay": True}, session.vision.revision)
        self.assertTrue(outcome.result["ok"], "the old physical operation finished")
        self.assertEqual(notifications, [], "it must not update a gaze that can already belong to the next conversation")

    def test_look_at_keeps_tracking_still_through_capture_and_applies_stay_before_sending(self):
        from opticnerve.live import GazeKeeper
        from opticnerve.mind.camera_model import C210
        from opticnerve.pet.faces import Face, FaceWatch, Sighting

        body, watch = RecordingBody(self.config, time_scale=0), FaceWatch()
        keeper = GazeKeeper(body, watch, lambda record: None, model=C210)
        keeper.begin()
        watch.publish(Sighting(time.monotonic(), (Face(0.75, 0.4, 0.1, 0.2, 0.9, 0.0),), (0.0, 0.0)))

        def poll():
            with patch.object(keeper._stop, "wait", side_effect=[False, True]):
                keeper._run()
            self.assertEqual(body.position(), (0.4, -0.2), "tracking must not undo the directed look")

        def picture():
            poll()
            return b"jpeg"

        class CheckingProvider(FakeProvider):
            async def send_tool_result(inner, call_id, name, result, silent):
                if name == "look_at":
                    poll()
                await super().send_tool_result(call_id, name, result, silent)

        async def look(provider):
            provider.emit(kind="tool_call", call_id="look", name="look_at", args={"pan": 0.4, "tilt": -0.2, "stay": True})
            await provider.wait_results(1)

        provider = CheckingProvider(end_after(look))
        self.run_session(
            self.make(
                provider,
                FakeMic([], end=False),
                FakeOut(),
                body=body,
                vision=VisionState("on-demand"),
                picture=picture,
                hold_gaze=keeper.hold,
                on_tool=keeper.on_tool,
            )
        )
        self.assertTrue(provider.results[0][2]["ok"])

    def test_a_provider_without_search_gets_web_search_through_the_searcher(self):
        async def ask(provider: FakeProvider) -> None:
            provider.emit(kind="tool_call", call_id="w1", name="web_search", args={"query": "tiempo mañana"})
            await provider.wait_results(1)

        provider = FakeProvider(end_after(ask))
        session = self.make(provider, FakeMic([], end=False), FakeOut(), searcher=lambda q: f"soleado ({q})")
        self.run_session(session)
        results = {call_id: result for call_id, _, result, _ in provider.results}
        self.assertEqual(results["w1"]["answer"], "soleado (tiempo mañana)")
        instructions, tools = provider.connected[0]
        self.assertIn("web_search", tools)
        self.assertIn("search the web", instructions)

    def test_companion_brains_are_told_they_can_search_with_their_own_search_or_the_searcher(self):
        from opticnerve.companion.tools import CompanionTools
        from opticnerve.realtime.tools import WEB_SEARCH_GUIDANCE

        camera = SimpleNamespace(can_record=False, can_track=False, can_settings=False, can_aim=False, routes_voice=False)
        # (the provider searches on its own, a searcher exists, the function tool is offered)
        for own_search, searcher, tool in ((False, True, True), (True, True, False), (False, False, False)):
            with self.subTest(own_search=own_search, searcher=searcher):
                provider = FakeProvider(end_after())
                provider.web_search = own_search
                session = self.make(
                    provider,
                    FakeMic([], end=False),
                    FakeOut(),
                    searcher=(lambda q: "sunny") if searcher else None,
                    companion=CompanionTools(camera, "Pocket"),
                )
                self.run_session(session)
                instructions, tools = provider.connected[0]
                self.assertEqual("web_search" in tools, tool)
                self.assertEqual(WEB_SEARCH_GUIDANCE in instructions, own_search or searcher)

    def test_a_whisper_is_answered_softly_and_a_normal_voice_brings_the_volume_back(self):
        styles: List[int] = []
        whisper = {"now": True}

        def style(pcm: bytes, rate: int) -> Any:
            styles.append(len(pcm))
            return SimpleNamespace(whisper=whisper["now"])

        out = FakeOut()
        reply = square(0.5, 20, OUT_RATE)

        async def talk(provider: FakeProvider) -> None:
            while len(provider.audio) < 10:
                await asyncio.sleep(0.01)
            provider.emit(kind="audio", pcm=reply, rate=OUT_RATE, turn="t1")
            provider.emit(kind="audio", pcm=reply, rate=OUT_RATE, turn="t1")
            while len(out.written) < 2:
                await asyncio.sleep(0.01)
            whisper["now"] = False
            mic.queue.put(mic_item(0.1))
            while len(provider.audio) < 11:
                await asyncio.sleep(0.01)
            provider.emit(kind="audio", pcm=reply, rate=OUT_RATE, turn="t2")
            while len(out.written) < 3:
                await asyncio.sleep(0.01)

        mic = FakeMic([mic_item(0.1) for _ in range(10)], end=False)
        provider = FakeProvider(end_after(talk))
        summary = self.run_session(self.make(provider, mic, out, voice_style=style))
        level = [pcm16_rms(pcm) for pcm in out.written]
        self.assertAlmostEqual(level[0], pcm16_rms(reply) * session_module.WHISPER_REPLY_GAIN, places=3)
        self.assertEqual(level[1], level[0], "the whole reply plays softly")
        self.assertAlmostEqual(level[2], pcm16_rms(reply), places=3)
        self.assertEqual(len(styles), 2, "one look at the voice per reply")
        self.assertEqual(summary["whispered_replies"], 1)
        self.assertTrue(any("they whisper" in line for line in self.logs))

    def test_kept_recordings_are_listed_and_played_after_what_the_pet_is_saying(self):
        from datetime import datetime, timedelta

        from opticnerve.pet.hearing import SoundClips

        clips = SoundClips("")
        loud = array("h", [30000, -30000] * 4000)  # 1 s at 8 kHz, near full scale
        clips.keep(
            "loud_noise",
            loud.tobytes(),
            8000,
            at=datetime.now().astimezone() - timedelta(hours=2),
            details={"above_floor_db": 33.0},
        )
        clip_id = clips.entries()[0]["id"]
        owner = enroll_owner("Jordi")

        async def ask(provider: FakeProvider) -> None:
            provider.emit(kind="tool_call", call_id="h1", name="heard_sounds", args={})
            await provider.wait_results(1)
            provider.emit(kind="tool_call", call_id="h2", name="play_heard_sound", args={"id": clip_id})
            await provider.wait_results(2)
            provider.emit(kind="tool_call", call_id="h3", name="play_heard_sound", args={"id": "nope"})
            await provider.wait_results(3)

        out = FakeOut()
        provider = FakeProvider(end_after(ask))
        household = lambda: Audience("home", "", (owner,))  # noqa: E731
        self.run_session(self.make(provider, FakeMic([], end=False), out, heard=clips, audience=household))
        results = {call_id: result for call_id, _, result, _ in provider.results}
        self.assertEqual(results["h1"]["count"], 1)
        self.assertEqual(results["h1"]["sounds"][0]["above_floor_db"], 33.0)
        self.assertEqual(results["h2"], {"ok": True, "playing": clip_id, "seconds": 1.0})
        self.assertFalse(results["h3"]["ok"])
        played = out.written[-1]
        self.assertEqual(len(played), OUT_RATE * 2, "resampled to the voice rate")
        self.assertLessEqual(max(abs(sample) for sample in array("h", played)), int(32768 * 0.5) + 1)
        instructions, tools = provider.connected[0]
        self.assertIn("play_heard_sound", tools)
        self.assertIn("recordings of the loud noises", instructions)
        provider = FakeProvider()
        self.run_session(self.make(provider, FakeMic([]), FakeOut()))
        self.assertNotIn("heard_sounds", provider.connected[0][1])

    def test_who_is_in_view_is_looked_at_again_at_every_line_someone_says(self):
        owner = enroll_owner("Jordi")
        with_owner = Audience("home", "", (owner,))
        with_a_guest = Audience("home", "", (owner,), 1)
        seen = iter([with_owner, with_a_guest])
        last: Dict[str, Any] = {"audience": None}

        def audience() -> Audience:
            last["audience"] = next(seen, last["audience"])
            return last["audience"]

        async def talk(provider: FakeProvider) -> None:
            searching = threading.Event()
            session._io_executor.submit(searching.wait, 5)  # a slow tool (a web search) holds the tools' worker
            provider.emit(kind="transcript", role="user", text="hola")
            for _ in range(100):
                if with_a_guest in session.audiences:
                    break
                await asyncio.sleep(0.01)
            before_answer.append(with_a_guest in session.audiences)
            searching.set()
            provider.emit(kind="turn_complete")

        before_answer: List[bool] = []
        provider = FakeProvider(end_after(talk))
        session = self.make(provider, FakeMic([], end=False), FakeOut(), audience=audience)
        self.run_session(session)
        self.assertEqual(session.audiences[:2], [with_owner, with_a_guest])
        self.assertEqual(before_answer, [True], "looked at as the line comes in, not only once the answer ends")

    def test_the_conversation_opens_once_the_picture_shows_who_is_there(self):
        owner = enroll_owner("Jordi")
        turning = Audience("home", "", (), 1, looked=False)
        with_owner = Audience("home", "", (owner,))
        seen = iter([turning, with_owner])
        last: Dict[str, Any] = {"audience": None}

        def audience() -> Audience:
            last["audience"] = next(seen, last["audience"])
            return last["audience"]

        session = self.make(FakeProvider(), FakeMic([]), FakeOut(), audience=audience)
        self.run_session(session)
        self.assertEqual(session.audiences[:2], [turning, with_owner])
        self.assertEqual(session._runner._opened_with, with_owner, "its history and the owner's tools are the owner's")

    def test_a_stop_while_it_waits_to_see_who_is_there_connects_nothing(self):
        def turning() -> Audience:
            session.request_stop()
            return Audience("home", "", (), 1, looked=False)

        provider = FakeProvider()
        session = self.make(provider, FakeMic([]), FakeOut(), audience=turning)
        self.run_session(session)
        self.assertEqual(provider.connected, [])

    def test_the_night_is_added_to_the_opening_only_for_the_household(self):
        owner = enroll_owner("Jordi")
        # The owner was alone when the mind asked; when it opens, the owner is alone or a guest came.
        for audience, sent in (
            (Audience("home", "", (owner,)), "[say hello] [the night]"),
            (Audience("home", "", (owner,), 1), "[say hello]"),
        ):
            provider = FakeProvider()
            session = self.make(
                provider,
                FakeMic([mic_item(0.0005)], end=False),
                FakeOut(),
                gate="voice",
                idle_timeout=0.2,
                audience=lambda audience=audience: audience,
            )

            async def main(session: RealtimeSession = session) -> None:
                task = asyncio.create_task(session.run())
                while not session.waiting:
                    await asyncio.sleep(0.01)
                self.assertTrue(session.open_now("[say hello]", " [the night]"))
                await asyncio.wait_for(task, 5)

            asyncio.run(main())
            self.assertEqual(provider.texts, [sent], audience)

    def test_kept_recordings_and_the_diary_are_only_for_the_household(self):
        from datetime import datetime, timedelta

        from opticnerve.mind.house import HouseDiary
        from opticnerve.pet.hearing import SoundClips

        clips = SoundClips("")
        clips.keep(
            "loud_noise",
            array("h", [3000, -3000] * 4000).tobytes(),
            8000,
            at=datetime.now().astimezone() - timedelta(hours=2),
            details={"above_floor_db": 20.0},
        )
        clip_id = clips.entries()[0]["id"]
        now = datetime.now().astimezone()
        HouseDiary("").append("someone in view during a look", now - timedelta(hours=3), kind="presence")
        HouseDiary("").append("an old note", now - timedelta(hours=30))
        owner = enroll_owner("Jordi")

        async def ask(provider: FakeProvider) -> None:
            provider.emit(kind="tool_call", call_id="d1", name="house_diary", args={})
            await provider.wait_results(1)
            provider.emit(kind="tool_call", call_id="p1", name="play_heard_sound", args={"id": clip_id})
            await provider.wait_results(2)

        for audience, allowed in (
            (Audience("home", "", (owner,)), True),
            (Audience("home", "", (owner,), 1), False),  # a stranger in view too
            (Audience("home", "", (), 0, 1), False),  # a face the pet could not tell
            (Audience("home", ""), False),  # nobody recognized (recognition off)
        ):
            out = FakeOut()
            provider = FakeProvider(end_after(ask))
            self.run_session(
                self.make(provider, FakeMic([], end=False), out, heard=clips, audience=lambda audience=audience: audience)
            )
            results = {call_id: result for call_id, _, result, _ in provider.results}
            self.assertEqual(results["d1"]["ok"], allowed, audience)
            # Nor do the instructions carry the diary to anyone else.
            self.assertEqual("someone in view during a look" in provider.connected[0][0], allowed, audience)
            self.assertEqual(results["p1"]["ok"], allowed, audience)
            if allowed:
                self.assertEqual([note["text"] for note in results["d1"]["notes"]], ["someone in view during a look"])
                self.assertEqual(results["d1"]["notes"][0]["kind"], "presence")
            else:
                self.assertEqual(out.written, [], "nothing played")

    def test_tools_that_ran_are_heard_and_what_was_said_is_kept(self):
        heard: List[Tuple[str, Dict[str, Any]]] = []

        async def talk(provider: FakeProvider) -> None:
            provider.emit(kind="transcript", role="user", text="hola")
            provider.emit(kind="transcript", role="assistant", text="¡hola!")
            provider.emit(kind="tool_call", call_id="a1", name="look_at", args={"pan": 0.2, "tilt": 0.0, "stay": True})
            await provider.wait_results(1)

        provider = FakeProvider(end_after(talk))
        session = self.make(provider, FakeMic([], end=False), FakeOut(), on_tool=lambda name, args: heard.append((name, args)))
        self.run_session(session)
        self.assertIn(("look_at", {"pan": 0.2, "tilt": 0.0, "stay": True}), heard)
        self.assertEqual(provider.results[0][2], {"ok": True, "pan": 0.2, "tilt": 0.0, "stay": True, "arrived": True})
        self.assertEqual([(role, text) for _, role, text in session.transcript], [("user", "hola"), ("assistant", "¡hola!")])

    def test_a_final_transcript_fragment_stays_with_its_speaker_when_the_session_closes(self):
        class ClosingProvider(FakeProvider):
            async def close(self):
                self.emit(kind="transcript", role="user", text=" hang up.", turn="t1")
                self.emit(kind="turn_complete", turn="t1")
                await super().close()

        async def talk(provider):
            provider.emit(kind="transcript", role="user", text="You can", turn="t1")
            provider.emit(kind="transcript", role="assistant", text="Goodbye.", turn="t1")

        session = self.make(ClosingProvider(end_after(talk)), FakeMic([], end=False), FakeOut())
        self.run_session(session)
        self.assertEqual(
            [(role, text) for _, role, text in session.transcript],
            [("user", "You can hang up."), ("assistant", "Goodbye.")],
        )

    def test_vision_changes_follow_the_models_understanding_and_survive_the_next_conversation(self):
        vision = VisionState()

        async def talk(provider):
            async def call(name, args):
                count = len(provider.results) + 1
                provider.emit(kind="tool_call", call_id=str(count), name=name, args=args)
                await provider.wait_results(count)

            await call("vision_settings", {"action": "status"})
            await call("look", {})
            # No phrase is matched: the model understood "open your eyes" and asks for the change.
            provider.emit(kind="transcript", role="user", text="Abre los ojos, anda.")
            await call("vision_settings", {"action": "enable"})
            await call("look", {})
            provider.emit(kind="turn_complete")
            provider.emit(kind="transcript", role="user", text="Cierra los ojos un momento.")
            await call("vision_settings", {"action": "disable"})
            await call("vision_settings", {"action": "maybe"})
            await call("find_person", {})

        provider = FakeProvider(end_after(talk))
        session = self.make(
            provider,
            FakeMic([], end=False),
            FakeOut(),
            vision=vision,
            picture=lambda: b"picture",
            seeker=lambda: self.fail("a disabled search moved the head"),
        )
        summary = self.run_session(session)
        results = [result for _, _, result, _ in provider.results]
        self.assertEqual([result["ok"] for result in results[:7]], [True, False, True, True, True, False, False])
        self.assertEqual([results[i]["vision"] for i in (0, 2, 4, 5)], ["off", "on-demand", "off", "off"])
        self.assertEqual((summary["images_sent"], provider.images, len(provider.connected)), (1, [b"picture"], 1))
        next_provider = FakeProvider()
        self.run_session(self.make(next_provider, FakeMic([]), FakeOut(), vision=vision))
        self.assertIn("vision=off", next_provider.connected[0][0])
        self.assertEqual(next_provider.images, [])

    def test_gpt_live_backend_changes_vision_and_drops_a_buffered_picture(self):
        wire = OpenAILive(dataclasses.replace(self.config, openai_api_key="test"))
        vision = VisionState()

        async def talk(provider):
            def deliver(message):
                for event in wire._handle(message):
                    provider.emit(**vars(event))

            def speech(text, start, end):
                deliver({"type": "session.input_transcript.delta", "delta": text, "start_ms": start, "end_ms": end})

            def delegate(key, at):
                deliver({"type": "session.delegation.created", "delegation": {"id": key}, "offset_ms": at})

            def change(key, action):
                item = {
                    "type": "function_call",
                    "call_id": key,
                    "name": "vision_settings",
                    "arguments": json.dumps({"action": action}),
                }
                deliver(
                    {"type": "response.event", "delegation_id": key, "event": {"type": "response.output_item.done", "item": item}}
                )

            speech("Go ahead and let me show you.", 1000, 2300)
            provider.emit(kind="turn_complete", turn="spoken-ack")
            delegate("d1", 2600)
            change("d1", "enable")
            await provider.wait_results(1)
            self.assertTrue(await session._send_picture(b"waiting for the backend", vision.revision))
            speech("Close your eyes for a second.", 6000, 6800)
            delegate("d2", 7200)
            change("d2", "disable")
            await provider.wait_results(2)
            self.assertEqual(session.stats["images_sent"], 0)

        provider = FakeProvider(end_after(talk))
        provider.delegated_utterance = wire.delegated_utterance
        provider.send_image = wire.send_image
        provider.discard_pending_images = wire.discard_pending_images
        session = self.make(provider, FakeMic([], end=False), FakeOut(), vision=vision)
        self.run_session(session)
        results = [result for _, name, result, _ in provider.results if name == "vision_settings"]
        self.assertEqual([(r["ok"], r["vision"]) for r in results], [(True, "on-demand"), (True, "off")])

    def test_every_image_provider_can_change_vision_in_any_words(self):
        for mode in ("on-demand", "off"):
            with self.subTest(mode=mode):
                provider = FakeProvider()
                self.run_session(self.make(provider, FakeMic([]), FakeOut(), vision=VisionState(mode), picture=lambda: b"view"))
                instructions, tools = provider.connected[0]
                self.assertIn(f"vision={mode}", instructions)
                self.assertIn(VISION_GUIDANCE, instructions)
                self.assertIn("vision_settings", tools)
                self.assertIn("look", tools)

    def test_switching_vision_off_discards_an_opening_picture_even_if_enabled_again(self):
        entered, release = threading.Event(), threading.Event()

        def picture():
            entered.set()
            if not release.wait(4):
                raise AssertionError("the opening capture was not released")
            return b"stale picture"

        async def talk(provider):
            await asyncio.to_thread(entered.wait, 3)
            for index, (action, request) in enumerate((("disable", "Turn off images"), ("enable", "Turn them on again")), 1):
                provider.emit(kind="transcript", role="user", text=request)
                provider.emit(kind="tool_call", call_id=action, name="vision_settings", args={"action": action})
                await provider.wait_results(index)
                provider.emit(kind="turn_complete")
            release.set()

        provider = FakeProvider(end_after(talk))
        speech = [mic_item(0.0005) for _ in range(50)] + [mic_item(0.1) for _ in range(25)]
        session = self.make(
            provider, FakeMic(speech, end=False), FakeOut(), gate="voice", vision=VisionState("on-demand"), picture=picture
        )
        self.run_session(session)
        self.assertTrue(entered.is_set())
        self.assertTrue(all(result["ok"] for _, _, result, _ in provider.results))
        self.assertEqual(provider.images, [])

    def test_look_takes_its_picture_from_the_stream_when_live_gives_one(self):
        async def look(provider: FakeProvider) -> None:
            provider.emit(kind="tool_call", call_id="l1", name="look", args={})
            await provider.wait_results(1)

        provider = FakeProvider(end_after(look))
        self.run_session(
            self.make(
                provider,
                FakeMic([], end=False),
                FakeOut(),
                vision=VisionState("on-demand"),
                picture=lambda: b"\xff\xd8\xff stream",
            )
        )
        self.assertEqual(provider.images, [b"\xff\xd8\xff stream"])

    def test_look_sends_the_picture_before_the_result(self):
        def fake_snapshot(config: Config, out: str, stream: str, video_source: Optional[str] = None) -> Path:
            Path(out).write_bytes(b"\xff\xd8\xff\xe0" + b"jpeg" * 50)
            return Path(out)

        async def look(provider: FakeProvider) -> None:
            provider.emit(kind="tool_call", call_id="l1", name="look", args={})
            await provider.wait_results(1)

        provider = FakeProvider(end_after(look))
        self.run_session(
            self.make(provider, FakeMic([], end=False), FakeOut(), vision=VisionState("on-demand"), snapshot_fn=fake_snapshot)
        )
        self.assertEqual(provider.log[:2], ["image", "result:look"])
        self.assertTrue(provider.images[0].startswith(b"\xff\xd8\xff"))
        self.assertFalse(provider.results[0][3])
        self.assertIn("look", provider.connected[0][1])

    def test_audio_plays_and_interrupted_turns_are_dropped(self):
        out = FakeOut(speaking=True)

        async def talk(provider: FakeProvider) -> None:
            provider.emit(kind="audio", pcm=b"\x01\x00" * 240, rate=OUT_RATE, turn="t1")
            provider.emit(kind="transcript", text="Hello ", role="assistant", turn="t1")
            provider.emit(kind="transcript", text="there!", role="assistant", turn="t1")
            provider.emit(kind="interrupted", turn="t1")
            provider.emit(kind="audio", pcm=b"\x02\x00" * 240, rate=OUT_RATE, turn="t1")
            provider.emit(kind="audio", pcm=b"\x03\x00" * 240, rate=OUT_RATE, turn="t2")
            provider.emit(kind="usage", usage={"total_tokens": 7})
            provider.emit(kind="usage", usage={"total_tokens": 5})
            provider.emit(kind="error", message="minor", fatal=False)
            provider.emit(kind="turn_complete", turn="t2")
            await asyncio.sleep(0.05)
            out.speaking_flag = False

        provider = FakeProvider(end_after(talk))
        summary = self.run_session(self.make(provider, FakeMic([], end=False), out))
        self.assertEqual(out.written, [b"\x01\x00" * 240, b"\x03\x00" * 240])
        self.assertEqual(provider.cancels, [0.5])
        self.assertEqual(summary["interruptions"], 1)
        self.assertEqual(summary["usage"]["sum"], {"total_tokens": 12})
        self.assertEqual(summary["errors"], ["minor"])
        self.assertIn("Mochi: Hello there!", self.logs)

    def test_idle_timeout_ends_with_a_farewell_sound(self):
        provider = FakeProvider()
        out = FakeOut()
        summary = self.run_session(self.make(provider, FakeMic([], end=False), out, idle_timeout=0.08))
        self.assertEqual(summary["reason"], "idle_timeout")
        self.assertEqual(len(out.mixed), 1)
        self.assertEqual(out.flushes, 1)
        self.assertTrue(provider.closed)

    def test_fatal_provider_error_ends_the_session_with_it(self):
        async def fail(provider: FakeProvider) -> None:
            provider.emit(kind="error", message="quota exceeded", fatal=True)

        provider = FakeProvider(fail)
        with self.assertRaisesRegex(RuntimeError, "quota exceeded"):
            self.run_session(self.make(provider, FakeMic([], end=False), FakeOut()))
        self.assertTrue(provider.closed)
        self.assertEqual(usage.load_usage()[usage.today()]["sessions"], 1)

    def test_go_away_resumes_when_the_provider_can(self):
        async def rotate(provider: FakeProvider) -> None:
            provider.emit(kind="go_away", time_left=5.0)
            while provider.resumes < 1:
                await asyncio.sleep(0.01)

        provider = FakeProvider(end_after(rotate), resumable=True)
        summary = self.run_session(self.make(provider, FakeMic([], end=False), FakeOut()))
        self.assertEqual((provider.resumes, summary["resumed"], summary["reason"]), (1, 1, "end_conversation"))

        async def leave(provider: FakeProvider) -> None:
            provider.emit(kind="go_away", time_left=5.0)

        summary = self.run_session(self.make(FakeProvider(leave), FakeMic([], end=False), FakeOut()))
        self.assertEqual(summary["reason"], "provider_go_away")

    def test_mismatched_rates_and_bad_options_fail_fast(self):
        with self.assertRaisesRegex(ValueError, "microphone runs at 8000"):
            self.make(FakeProvider(), FakeMic([], rate=8000), FakeOut())
        with self.assertRaisesRegex(ValueError, "output runs at 8000"):
            self.make(FakeProvider(), FakeMic([]), FakeOut(rate=8000))
        with self.assertRaisesRegex(ConfigError, "gate"):
            self.make(FakeProvider(), FakeMic([]), FakeOut(), gate="sometimes")


# ---------------------------------------------------------------------------
# Provider adapters against a local fake WebSocket server


class FakeServer:
    """websockets server on 127.0.0.1 running one scripted handler per connection."""

    def __init__(self, handlers: List[Callable[[Any, "FakeServer"], Awaitable[None]]]):
        self.handlers = list(handlers)
        self.received: List[List[Dict[str, Any]]] = []
        self.requests: List[Any] = []
        self.port = 0
        self._server: Any = None

    async def __aenter__(self) -> "FakeServer":
        from websockets.asyncio.server import serve

        self._server = await serve(self._handle, "127.0.0.1", 0).__aenter__()
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        self._server.close()
        await self._server.wait_closed()

    async def _handle(self, websocket: Any) -> None:
        self.requests.append(websocket.request)
        self.received.append([])
        handler = self.handlers.pop(0)
        await handler(websocket, self)

    async def recv(self, websocket: Any) -> Dict[str, Any]:
        message = json.loads(await websocket.recv())
        self.received[-1].append(message)
        return message

    async def collect(self, websocket: Any) -> None:
        async for raw in websocket:
            self.received[-1].append(json.loads(raw))

    async def wait_for(self, predicate: Callable[[List[Dict[str, Any]]], bool]) -> None:
        for _ in range(300):
            if self.received and predicate(self.received[-1]):
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"the fake server never received the expected messages: {self.received}")


async def collect_until(provider: Any, kind: str) -> List[RealtimeEvent]:
    events: List[RealtimeEvent] = []
    async for event in provider.events():
        events.append(event)
        if event.kind == kind:
            return events
    return events


TOOLS = [
    ToolSpec("gesture", "Gesture.", {"type": "object", "properties": {"name": {"type": "string", "enum": ["yes"]}}}, True),
    ToolSpec("end_conversation", "End.", {"type": "object", "properties": {}}),
]


@unittest.skipUnless(HAS_WEBSOCKETS, "websockets is not installed (uv sync --extra realtime)")
class GeminiAdapterTests(unittest.TestCase):
    def test_a_send_the_old_socket_closed_under_goes_on_the_new_one_after_resume(self):
        from websockets.exceptions import ConnectionClosedOK

        from opticnerve.realtime.transport import WebSocketAdapter

        class Socket:
            def __init__(self, hold: bool):
                self.sent: List[str] = []
                self.closed = asyncio.Event()
                self.hold = hold

            async def send(self, text: str) -> None:
                if self.hold:
                    await self.closed.wait()
                    raise ConnectionClosedOK(None, None)
                self.sent.append(text)

            async def close(self) -> None:
                self.closed.set()

        async def scenario() -> List[str]:
            adapter = WebSocketAdapter("wss://example.invalid/ws", {})
            old, new = Socket(hold=True), Socket(hold=False)
            adapter._ws, adapter._ready = old, asyncio.Event()
            adapter._ready.set()
            sending = asyncio.ensure_future(adapter._send_json({"audio": 1}))
            await asyncio.sleep(0)
            await adapter._replace_socket()  # resume: ready cleared, the old socket closed
            adapter._ws = new
            adapter._ready.set()
            await asyncio.wait_for(sending, 5)
            return new.sent

        self.assertEqual(asyncio.run(scenario()), ['{"audio": 1}'])

    def test_gemini_four_fast_mode_and_proactive_video_are_explicit(self):
        setup = gemini_setup_message("gemini-4-live", "Coach", TOOLS, proactive_video=True)["setup"]
        self.assertEqual(setup["proactivity"], {"proactiveAudio": True, "proactiveVideo": True})
        local_vad = gemini_setup_message("gemini-4-live", "Home", TOOLS, manual_activity=True, proactive_video=True)["setup"]
        self.assertEqual(local_vad["realtimeInputConfig"]["automaticActivityDetection"], {"disabled": True})
        self.assertEqual(local_vad["realtimeInputConfig"]["turnCoverage"], "TURN_INCLUDES_AUDIO_ACTIVITY_AND_ALL_VIDEO")
        self.assertEqual(local_vad["proactivity"], setup["proactivity"])
        self.assertNotIn("thinkingConfig", setup["generationConfig"])
        self.assertEqual({tool["behavior"] for tool in setup["tools"][1]["functionDeclarations"]}, {"BLOCKING"})
        self.assertNotIn("proactivity", gemini_setup_message("gemini-4-live", "", [])["setup"])
        minimal = gemini_setup_message("gemini-4-live", "", [], thinking="minimal")["setup"]
        self.assertEqual(minimal["generationConfig"]["thinkingConfig"], {"thinkingLevel": "MINIMAL"})
        for level in ("low", "medium", "high", "xhigh"):
            with self.assertRaisesRegex(ConfigError, "fast mode"):
                gemini_setup_message("gemini-4-live", "", [], thinking=level)
        with self.assertRaisesRegex(ConfigError, "Gemini 4 Live"):
            gemini_setup_message("gemini-3.8-live", "", [], proactive_video=True)

    def test_live_one_history_is_silent_reference_text_only_on_the_first_socket(self):
        history = [("user", "Turn left."), ("assistant", "Done."), ("user", "Turn right.")]

        async def accept(websocket: Any, server: FakeServer) -> None:
            await server.recv(websocket)
            await websocket.send(json.dumps({"setupComplete": {}}))
            if len(server.received) == 1:
                await server.recv(websocket)  # History
                await server.recv(websocket)  # Fresh request
                await websocket.send(json.dumps({"sessionResumptionUpdate": {"newHandle": "resume", "resumable": True}}))
                await websocket.send(json.dumps({"goAway": {"timeLeft": "5s"}}))
            await server.collect(websocket)

        async def scenario(config: Config):
            async with FakeServer([accept, accept]) as server:
                provider = GeminiLive(config, "gemini-live-1", url=f"ws://127.0.0.1:{server.port}/ws")
                await provider.connect("Coach", TOOLS, history)
                await provider.send_text("Where are we?")
                await collect_until(provider, "go_away")
                await provider.resume()
                await provider.close()
            return server.received

        with temp_home(KEYS):
            config = Config.load()
            with self.assertRaisesRegex(ConfigError, "OPTICNERVE_REALTIME_THINKING"):
                GeminiLive(dataclasses.replace(config, realtime_thinking="xhigh"), "gemini-live-1")
            first, resumed = asyncio.run(asyncio.wait_for(scenario(dataclasses.replace(config, realtime_thinking="minimal")), 10))
        setup = first[0]["setup"]
        self.assertEqual(setup["model"], "models/gemini-live-1")
        self.assertEqual(setup["generationConfig"]["thinkingConfig"], {"thinkingLevel": "MINIMAL"})
        self.assertEqual({tool["behavior"] for tool in setup["tools"][1]["functionDeclarations"]}, {"BLOCKING"})
        self.assertNotIn("historyConfig", setup)
        self.assertNotIn("Turn left", str(setup))
        reference = first[1]["clientContent"]
        self.assertFalse(reference["turnComplete"])
        self.assertEqual([turn["role"] for turn in reference["turns"]], ["user"])
        text = reference["turns"][0]["parts"][0]["text"]
        self.assertIn("reference only", text)
        self.assertEqual(json.loads(text.split("\n", 1)[1]), [list(line) for line in history])
        self.assertTrue(first[2]["clientContent"]["turnComplete"])
        self.assertEqual(resumed, [{"setup": {**setup, "sessionResumption": {"handle": "resume"}}}])

    def test_live_one_reasoning_uses_async_tools_and_supports_proactive_video(self):
        for level in ("low", "medium", "high"):
            setup = gemini_setup_message("gemini-live-1", "", TOOLS, thinking=level, proactive_video=True)["setup"]
            self.assertEqual(setup["generationConfig"]["thinkingConfig"], {"thinkingLevel": level.upper()})
            self.assertEqual({tool["behavior"] for tool in setup["tools"][1]["functionDeclarations"]}, {"NON_BLOCKING"})
            self.assertEqual(setup["proactivity"], {"proactiveAudio": True, "proactiveVideo": True})
            self.assertEqual(setup["realtimeInputConfig"]["turnCoverage"], "TURN_INCLUDES_AUDIO_ACTIVITY_AND_ALL_VIDEO")

    def test_setup_message_shape(self):
        message = gemini_setup_message("gemini-3.8-live", "Be cute.", TOOLS, voice="Puck", resume_handle="h9")["setup"]
        self.assertEqual(message["model"], "models/gemini-3.8-live")
        self.assertEqual(message["generationConfig"]["responseModalities"], ["AUDIO"])
        self.assertEqual(message["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"], "Puck")
        self.assertEqual(message["sessionResumption"], {"handle": "h9"})
        self.assertEqual(message["contextWindowCompression"], {"slidingWindow": {}})
        # A pause mid-sentence does not end the turn ("no me cortes").
        detection = message["realtimeInputConfig"]["automaticActivityDetection"]
        self.assertEqual(detection, {"endOfSpeechSensitivity": "END_SENSITIVITY_LOW", "silenceDurationMs": 900})
        self.assertEqual(message["tools"][0], {"googleSearch": {}})
        gesture, end = message["tools"][1]["functionDeclarations"]
        # Blocking calls: non-blocking body actions made the model start extra turns after each result.
        self.assertEqual((gesture["behavior"], end["behavior"]), ("BLOCKING", "BLOCKING"))
        self.assertIn("parameters", gesture)
        self.assertNotIn("parameters", end)
        self.assertNotIn("thinkingConfig", message["generationConfig"])
        thinking = gemini_setup_message("gemini-3.8-live-extended-thinking", "Be cute.", TOOLS, thinking="medium")["setup"]
        self.assertEqual(thinking["generationConfig"]["thinkingConfig"], {"thinkingLevel": "medium"})
        # Google Search first, then the functions; extended thinking only takes non-blocking ones.
        self.assertEqual(thinking["tools"][0], {"googleSearch": {}})
        self.assertEqual({tool["behavior"] for tool in thinking["tools"][1]["functionDeclarations"]}, {"NON_BLOCKING"})
        with self.assertRaisesRegex(ConfigError, "extended-thinking model"):
            gemini_setup_message("gemini-3.8-live", "", TOOLS, thinking="low")
        with self.assertRaisesRegex(ConfigError, "one of low, medium, high"):
            gemini_setup_message("gemini-3.8-live-extended-thinking", "", TOOLS, thinking="minimal")
        self.assertEqual(parse_duration_seconds("12.5s"), 12.5)
        self.assertEqual(parse_duration_seconds({"seconds": 3, "nanos": 500000000}), 3.5)
        self.assertIsNone(parse_duration_seconds(None))

    def test_conversation_round_trip_and_resumption(self):
        pcm = square(0.2, 20, 24000)

        async def first(websocket: Any, server: FakeServer) -> None:
            setup = await server.recv(websocket)
            assert "setup" in setup
            await websocket.send(json.dumps({"setupComplete": {}}).encode("utf-8"))
            for message in (
                {"sessionResumptionUpdate": {"newHandle": "handle-1", "resumable": True}},
                {
                    "serverContent": {
                        "modelTurn": {"parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": b64(pcm)}}]},
                        "outputTranscription": {"text": "Hi!"},
                        "inputTranscription": {"text": "hello"},
                    }
                },
                {"toolCall": {"functionCalls": [{"id": "c1", "name": "gesture", "args": {"name": "yes"}}]}},
                {"toolCallCancellation": {"ids": ["c0"]}},
                {"serverContent": {"turnComplete": True}, "usageMetadata": {"promptTokenCount": 9, "totalTokenCount": 12}},
                {"serverContent": {"interrupted": True}},
                {"serverContent": {"turnComplete": True}},
                {"goAway": {"timeLeft": "5s"}},
            ):
                await websocket.send(json.dumps(message))
            await server.collect(websocket)

        async def second(websocket: Any, server: FakeServer) -> None:
            await server.recv(websocket)
            await websocket.send(json.dumps({"setupComplete": {}}))
            await websocket.send(
                json.dumps(
                    {
                        "serverContent": {
                            "modelTurn": {"parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": b64(pcm)}}]}
                        }
                    }
                )
            )
            await server.collect(websocket)

        async def scenario() -> Dict[str, Any]:
            async with FakeServer([first, second]) as server:
                provider = GeminiLive(self.config, url=f"ws://127.0.0.1:{server.port}/ws")
                provider.proactive_video = True
                history = [("user", "hola"), ("user", "¿me oyes?"), ("assistant", "¡Sí!")]
                await provider.connect("Be cute.", TOOLS, history)
                events = await collect_until(provider, "go_away")
                await provider.send_audio(square(0.1), 16000)
                await provider.send_image(b"\xff\xd8\xffjpeg")
                await provider.send_tool_result("c1", "gesture", {"ok": True}, silent=True)
                await provider.send_tool_result("c0", "gesture", {"ok": True}, silent=True)
                await server.wait_for(lambda messages: any("toolResponse" in m for m in messages))
                self.assertTrue(provider.resumable())
                await provider.resume()
                events += await collect_until(provider, "audio")
                await provider.close()
                return {"events": events, "server": server}

        with temp_home(KEYS):
            self.config = Config.load()
            result = asyncio.run(asyncio.wait_for(scenario(), 20))
        server, events = result["server"], result["events"]
        kinds = [event.kind for event in events]
        self.assertEqual(
            kinds,
            [
                "audio",
                "transcript",
                "transcript",
                "tool_call",
                "turn_complete",
                "usage",
                "interrupted",
                "turn_complete",
                "go_away",
                "audio",
            ],
        )
        self.assertEqual((events[0].pcm, events[0].rate, events[0].turn), (pcm, 24000, "gemini-1"))
        self.assertEqual({(e.role, e.text) for e in events if e.kind == "transcript"}, {("assistant", "Hi!"), ("user", "hello")})
        self.assertEqual((events[3].call_id, events[3].name, events[3].args), ("c1", "gesture", {"name": "yes"}))
        self.assertEqual(events[5].usage, {"input_tokens": 9, "output_tokens": 0, "total_tokens": 12})
        self.assertEqual(events[6].turn, "gemini-2")
        self.assertEqual(events[8].time_left, 5.0)
        self.assertEqual(events[9].turn, "gemini-3")
        self.assertEqual(server.requests[0].headers["x-goog-api-key"], "gemini-test-key")
        self.assertNotIn("key=", server.requests[0].path)
        first_messages, second_messages = server.received
        self.assertEqual(first_messages[0]["setup"]["model"], "models/gemini-4-live")
        for messages in server.received:
            self.assertTrue(messages[0]["setup"]["proactivity"]["proactiveVideo"])
        self.assertEqual(first_messages[0]["setup"]["sessionResumption"], {})
        # The earlier lines go right after setupComplete, as turns (same speaker in a row merged).
        self.assertEqual(first_messages[0]["setup"]["historyConfig"], {"initialHistoryInClientContent": True})
        self.assertEqual(
            first_messages[1],
            {
                "clientContent": {
                    "turns": [
                        {"role": "user", "parts": [{"text": "hola"}, {"text": "¿me oyes?"}]},
                        {"role": "model", "parts": [{"text": "¡Sí!"}]},
                    ],
                    "turnComplete": True,
                }
            },
        )
        audio = next(m for m in first_messages if "audio" in m.get("realtimeInput", {}))
        self.assertEqual(audio["realtimeInput"]["audio"]["mimeType"], "audio/pcm;rate=16000")
        video = next(m for m in first_messages if "video" in m.get("realtimeInput", {}))
        self.assertEqual(video["realtimeInput"]["video"]["mimeType"], "image/jpeg")
        responses = [m["toolResponse"]["functionResponses"] for m in first_messages if "toolResponse" in m]
        self.assertEqual(responses, [[{"id": "c1", "name": "gesture", "response": {"ok": True}}]])
        self.assertEqual(second_messages[0]["setup"]["sessionResumption"], {"handle": "handle-1"})
        # A resumed session already holds its history.
        self.assertNotIn("historyConfig", second_messages[0]["setup"])
        self.assertFalse(any("clientContent" in m for m in second_messages))
        self.assertNotIn("historyConfig", gemini_setup_message("gemini-3.8-live", "x", [])["setup"])
        with self.assertRaisesRegex(ValueError, "role"):
            history_turns([("system", "x")])

    def test_rejected_setup_and_unexpected_close_are_errors(self):
        client_closed = asyncio.Event()

        async def invalid(websocket: Any, server: FakeServer) -> None:
            await server.recv(websocket)
            await websocket.send(json.dumps({"error": {"message": "Invalid setup for gemini-test-key"}}))
            await websocket.wait_closed()
            client_closed.set()

        async def reject(websocket: Any, server: FakeServer) -> None:
            await server.recv(websocket)
            await websocket.close(1008, "API key not valid")

        async def drop(websocket: Any, server: FakeServer) -> None:
            await server.recv(websocket)
            await websocket.send(json.dumps({"setupComplete": {}}))
            await websocket.close(1011, "internal")

        async def scenario() -> List[RealtimeEvent]:
            async with FakeServer([invalid, reject, drop]) as server:
                url = f"ws://127.0.0.1:{server.port}/ws"
                with self.assertRaisesRegex(RuntimeError, r"Invalid setup for \*\*\*"):
                    await GeminiLive(self.config, "gemini-live-1", url=url).connect("x", [])
                await asyncio.wait_for(client_closed.wait(), 2)
                with self.assertRaisesRegex(RuntimeError, "API key not valid"):
                    await GeminiLive(self.config, url=url).connect("x", [])
                provider = GeminiLive(self.config, url=url)
                await provider.connect("x", [])
                events = [event async for event in provider.events()]
                await provider.close()
                return events

        with temp_home(KEYS):
            self.config = Config.load()
            events = asyncio.run(asyncio.wait_for(scenario(), 20))
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0].fatal)
        self.assertIn("1011", events[0].message)


@unittest.skipUnless(HAS_WEBSOCKETS, "websockets is not installed (uv sync --extra realtime)")
class OpenAICompatAdapterTests(unittest.TestCase):
    def test_two_tool_results_ask_for_one_response_at_a_time(self):
        async def scenario() -> List[str]:
            provider = OpenAICompatRealtime(self.config, "openai")
            sent: List[str] = []

            async def send(message: Dict[str, Any]) -> None:
                sent.append(message["type"])

            provider._send_json = send  # type: ignore[method-assign]
            await provider.send_tool_result("c1", "look", {"ok": True}, silent=False)
            await provider.send_tool_result("c2", "recall", {"ok": True}, silent=False)
            # A late answer to an earlier cancel does not stand for the response asked.
            provider._handle({"type": "error", "error": {"code": "response_cancel_not_active", "message": "late"}})
            await provider._after_handle()
            provider._handle({"type": "response.created", "response": {"id": "r1"}})
            await provider._after_handle()
            before_done = sent.count("response.create")
            provider._handle({"type": "response.done", "response": {"id": "r1"}})
            await provider._after_handle()  # the second result's answer, once the first response ended
            return before_done, sent

        with temp_home(KEYS):
            self.config = Config.load()
            before_done, sent = asyncio.run(scenario())
        self.assertEqual(before_done, 1, "one response at a time")
        self.assertEqual(sent.count("response.create"), 2)

    def test_session_update_shapes(self):
        from opticnerve.realtime.continuity import HISTORY_TOOL

        openai = session_update_message("openai", "Be cute.", TOOLS, voice="marin", telephone=True)["session"]
        self.assertEqual(openai["type"], "realtime")
        self.assertEqual(openai["audio"]["input"]["format"], {"type": "audio/pcma"})
        self.assertEqual(openai["audio"]["output"], {"format": {"type": "audio/pcma"}, "voice": "marin"})
        self.assertEqual(openai["audio"]["input"]["turn_detection"]["type"], "semantic_vad")
        self.assertEqual(
            openai["tools"][0],
            {"type": "function", "name": "gesture", "description": "Gesture.", "parameters": TOOLS[0].parameters},
        )
        wide = session_update_message("openai", "x", [], telephone=False)["session"]
        self.assertEqual(wide["audio"]["output"]["format"], {"type": "audio/pcm", "rate": 24000})
        self.assertNotIn("tools", wide)
        # Always the person's own words: the spoken PIN and the conversation memory need them.
        self.assertEqual(wide["audio"]["input"]["transcription"], {"model": "gpt-transcribe"})
        recording = session_update_message("openai", "x", [HISTORY_TOOL], telephone=False)["session"]
        self.assertEqual(recording["audio"]["input"]["transcription"], {"model": "gpt-transcribe"})
        xai = session_update_message("xai", "x", TOOLS, voice="eve")["session"]
        self.assertEqual(xai["tools"][0], {"type": "web_search"}, "Grok searches the web itself")
        self.assertNotIn({"type": "web_search"}, openai["tools"])
        self.assertEqual((xai["voice"], xai["turn_detection"]), ("eve", {"type": "server_vad"}))
        self.assertEqual(xai["audio"]["output"]["format"], {"type": "audio/pcma"})
        self.assertNotIn("type", xai)

    def test_conversation_round_trip_with_telephone_audio(self):
        pcm = sweep_pcm(8000, 0.1, 300, 3000, 0.5)
        alaw = alaw_encode(pcm)

        async def handler(websocket: Any, server: FakeServer) -> None:
            await websocket.send(json.dumps({"type": "session.created", "session": {}}))
            update = await server.recv(websocket)
            assert update["type"] == "session.update"
            await websocket.send(json.dumps({"type": "session.updated", "session": {}}))
            for message in (
                {"type": "response.created", "response": {"id": "r1"}},
                {
                    "type": "response.output_audio.delta",
                    "response_id": "r1",
                    "item_id": "i1",
                    "content_index": 0,
                    "delta": b64(alaw),
                },
                {"type": "response.output_audio_transcript.delta", "response_id": "r1", "delta": "Hi"},
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": "r1",
                    "call_id": "c1",
                    "name": "gesture",
                    "arguments": '{"name": "yes"}',
                },
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": "r1",
                    "call_id": "c2",
                    "name": "gesture",
                    "arguments": "{oops",
                },
                {
                    "type": "response.done",
                    "response": {
                        "id": "r1",
                        "status": "completed",
                        "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
                    },
                },
                {"type": "error", "error": {"code": "response_cancel_not_active", "message": "no response"}},
                {"type": "error", "error": {"code": "other", "message": "something odd"}},
                {"type": "response.created", "response": {"id": "r2"}},
                {
                    "type": "response.function_call_arguments.done",
                    "response_id": "r2",
                    "call_id": "c3",
                    "name": "end_conversation",
                    "arguments": "{}",
                },
                {"type": "input_audio_buffer.speech_started", "audio_start_ms": 10, "item_id": "u1"},
            ):
                await websocket.send(json.dumps(message))
            await server.collect(websocket)

        async def scenario() -> Dict[str, Any]:
            async with FakeServer([handler]) as server:
                provider = OpenAICompatRealtime(self.config, "openai", url=f"ws://127.0.0.1:{server.port}/v1/realtime")
                await provider.connect("Be cute.", TOOLS, [("user", "We were filming the lighthouse.")])
                events = await collect_until(provider, "interrupted")
                await provider.send_audio(square(0.1, 20, 8000), 8000)
                await provider.send_tool_result("c1", "gesture", {"ok": True}, silent=True)  # r1 had audio: no response
                await provider.send_tool_result("c3", "end_conversation", {"ok": True}, silent=False)  # r2 active: deferred
                await provider.cancel(0.05)
                await server.wait_for(lambda messages: any(m["type"] == "conversation.item.truncate" for m in messages))
                await provider.close()
                return {"events": events, "server": server}

        with temp_home(KEYS):
            self.config = Config.load()
            result = asyncio.run(asyncio.wait_for(scenario(), 20))
        events, server = result["events"], result["server"]
        self.assertEqual(
            [event.kind for event in events],
            ["audio", "transcript", "tool_call", "tool_call", "usage", "turn_complete", "error", "tool_call", "interrupted"],
        )
        self.assertEqual((events[0].rate, events[0].turn, events[0].pcm), (8000, "r1", alaw_decode(alaw)))
        self.assertEqual(events[2].args, {"name": "yes"})
        self.assertIsNone(events[3].args)
        self.assertEqual(events[4].usage, {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7})
        self.assertFalse(events[6].fatal)
        self.assertEqual(events[8].turn, "r2")
        request = server.requests[0]
        self.assertEqual(request.headers["Authorization"], "Bearer openai-test-key")
        self.assertEqual(request.path, "/v1/realtime?model=gpt-realtime-2.1-mini")
        sent = server.received[0]
        types = [message["type"] for message in sent]
        self.assertEqual(types[0], "session.update")
        append = next(m for m in sent if m["type"] == "input_audio_buffer.append")
        self.assertEqual(base64.b64decode(append["audio"]), alaw_encode(square(0.1, 20, 8000)))
        items = [m["item"] for m in sent if m["type"] == "conversation.item.create"]
        self.assertEqual(items[0]["role"], "user")
        self.assertIn("We were filming the lighthouse.", items[0]["content"][0]["text"])
        outputs = [item["call_id"] for item in items if item["type"] == "function_call_output"]
        self.assertEqual(outputs, ["c1", "c3"])
        # The server already cancels on speech_started, so no response.cancel; the deferred response.create is dropped.
        self.assertNotIn("response.cancel", types)
        self.assertNotIn("response.create", types)
        truncate = next(m for m in sent if m["type"] == "conversation.item.truncate")
        self.assertEqual((truncate["item_id"], truncate["content_index"], truncate["audio_end_ms"]), ("i1", 0, 50))

    def test_tool_results_create_responses_when_needed(self):
        async def handler(websocket: Any, server: FakeServer) -> None:
            await websocket.send(json.dumps({"type": "session.created"}))
            await server.recv(websocket)
            await websocket.send(json.dumps({"type": "session.updated"}))
            await websocket.send(json.dumps({"type": "response.created", "response": {"id": "r1"}}))
            await websocket.send(
                json.dumps(
                    {
                        "type": "response.function_call_arguments.done",
                        "response_id": "r1",
                        "call_id": "c1",
                        "name": "gesture",
                        "arguments": "{}",
                    }
                )
            )
            collector = asyncio.create_task(server.collect(websocket))
            await server.wait_for(lambda messages: any(m["type"] == "conversation.item.create" for m in messages))
            await websocket.send(json.dumps({"type": "response.done", "response": {"id": "r1", "status": "completed"}}))
            await collector

        async def scenario() -> FakeServer:
            async with FakeServer([handler]) as server:
                provider = OpenAICompatRealtime(
                    self.config, "xai", telephone=False, url=f"ws://127.0.0.1:{server.port}/v1/realtime"
                )
                await provider.connect("x", TOOLS)
                await collect_until(provider, "tool_call")
                # A silent action in a response without audio still needs a spoken reaction, after response.done.
                await provider.send_tool_result("c1", "gesture", {"ok": True}, silent=True)
                await server.wait_for(lambda messages: any(m["type"] == "response.create" for m in messages))
                await provider.close()
                return server

        with temp_home(KEYS):
            self.config = Config.load()
            server = asyncio.run(asyncio.wait_for(scenario(), 20))
        self.assertEqual(server.requests[0].headers["Authorization"], "Bearer xai-test-key")
        self.assertEqual(server.requests[0].path, "/v1/realtime?model=grok-voice-latest")
        self.assertEqual(
            [m["type"] for m in server.received[0]], ["session.update", "conversation.item.create", "response.create"]
        )
        self.assertEqual(server.received[0][0]["session"]["audio"]["input"]["format"], {"type": "audio/pcm", "rate": 24000})

    def test_rejected_session_update_fails_connect(self):
        async def handler(websocket: Any, server: FakeServer) -> None:
            await websocket.send(json.dumps({"type": "session.created"}))
            await server.recv(websocket)
            await websocket.send(json.dumps({"type": "error", "error": {"message": "Unknown parameter: session.audio.foo"}}))
            await server.collect(websocket)

        async def scenario() -> None:
            async with FakeServer([handler]) as server:
                provider = OpenAICompatRealtime(self.config, "openai", url=f"ws://127.0.0.1:{server.port}/v1/realtime")
                with self.assertRaisesRegex(RuntimeError, "rejected the session: Unknown parameter"):
                    await provider.connect("x", [])
                await provider.close()

        with temp_home(KEYS):
            self.config = Config.load()
            asyncio.run(asyncio.wait_for(scenario(), 20))


def speech_stretches(gate: SpeechGate, pcm: bytes, step: int) -> List[tuple]:
    """(turn, samples played, ended) per stretch, feeding ``pcm`` in ``step``-byte deltas."""
    played: Dict[str, int] = {}
    ended: List[str] = []
    for offset in range(0, len(pcm), step):
        for kind, turn, chunk in gate.feed(pcm[offset : offset + step]):
            if kind == "speech":
                played[turn] = played.get(turn, 0) + len(chunk) // 2
            else:
                ended.append(turn)
    return [(turn, samples, turn in ended) for turn, samples in played.items()]


class OpenAILiveAdapterTests(unittest.TestCase):
    def test_a_delegation_requires_recent_spoken_input_on_its_own_timeline(self):
        with temp_home(KEYS):
            provider = OpenAILive(Config.load())

        def transcript(start, end, **extra):
            provider._handle(
                {
                    "type": "session.input_transcript.delta",
                    "start_ms": start,
                    "end_ms": end,
                    "delta": "Turn on the images.",
                    **extra,
                }
            )

        def delegation(key, at):
            provider._handle({"type": "session.delegation.created", "delegation": {"id": key}, "offset_ms": at})
            return provider.delegated_utterance(key)

        transcript(1000, 1800)
        self.assertIsNone(delegation("unknown-time", None))
        self.assertIsNone(delegation("too-early", 800))
        self.assertIsNone(delegation("after-silence", 15000))
        transcript(16000, 16800)
        self.assertEqual(delegation("current", 17000), (16000, "Turn on the images."))
        self.assertIsNone(provider.delegated_utterance("after-silence"))
        transcript(17500, 17500, client_event_id="app-context")
        self.assertIsNone(provider.delegated_utterance("current"))

    def test_session_config_splits_voice_and_backend(self):
        session = live_session_config("gpt-live-1.2", "senda", "Be Mochi.", TOOLS, "gpt-6-luna", speech_eagerness="low")
        self.assertEqual(session["model"], "gpt-live-1.2")
        self.assertEqual(session["speech_eagerness"], "low")
        self.assertEqual(session["audio"], {"output": {"voice": "senda"}})
        # The voice gets the pet plus a delegation policy naming what the backend can do.
        self.assertTrue(session["instructions"].startswith("Be Mochi.\n\n"))
        self.assertIn("- gesture: Gesture.", session["instructions"])
        self.assertIn("- web search:", session["instructions"])
        self.assertIn("Backchannel policy: no backchannels", session["instructions"])
        self.assertIn("you cannot see unless the backend looks", session["instructions"])
        live_video_session = live_session_config("gpt-live-1.2", "senda", "Be Mochi.", TOOLS, "gpt-6-luna", live_video=True)
        self.assertIn("Live video policy:", live_video_session["instructions"])
        self.assertNotIn("you cannot see unless the backend looks", live_video_session["instructions"])
        backend = session["delegation"]["responses"]
        self.assertEqual(session["delegation"]["type"], "responses")
        self.assertEqual(
            (backend["model"], backend["reasoning"], backend["tool_choice"]), ("gpt-6-luna", {"effort": "low"}, "auto")
        )
        self.assertFalse(backend["parallel_tool_calls"])
        self.assertEqual(backend["instructions"], BACKEND_PREAMBLE + "\n\nBe Mochi.")
        self.assertEqual(backend["tools"][0], {"type": "web_search"})
        self.assertEqual([tool["name"] for tool in backend["tools"][1:]], ["gesture", "end_conversation"])
        wide = live_session_config("gpt-live-1.1", "", "x", [], "gpt-6-sol", web_search=False)
        self.assertEqual(wide["audio"], {"output": {}})
        self.assertNotIn("speech_eagerness", wide)
        self.assertNotIn("tools", wide["delegation"]["responses"])
        self.assertIn("- none", wide["instructions"])
        with self.assertRaisesRegex(ConfigError, "OPTICNERVE_REALTIME_SPEECH_EAGERNESS"):
            live_session_config("gpt-live-1.2", "", "x", [], "gpt-6-luna", speech_eagerness="instant")

    def test_speech_gate_cuts_the_continuous_stream_into_stretches(self):
        quiet = square(0.0005, 300, 8000)  # the stream's silence (RMS ~16 of 32768)
        voice = square(0.2, 400, 8000)
        breath = square(0.004, 200, 8000)  # quieter than the voice, still part of the stretch
        stream = quiet + voice + breath + voice + square(0.0005, 900, 8000) + voice + quiet
        gate = SpeechGate(8000)
        # Deltas that do not end on a 20 ms frame are buffered, not lost.
        stretches = speech_stretches(gate, stream, 333)
        self.assertEqual([turn for turn, *_ in stretches], ["speech-1", "speech-2"])
        first, second = stretches
        # The first stretch: 160 ms of pre-roll, voice, breath, voice and 500 ms of hangover, then its end.
        self.assertEqual(first[1:], (8 * (160 + 400 + 200 + 400 + 500), True))
        # The second one is still open: its pre-roll, the voice and the quiet frames after it so far.
        self.assertEqual(second[1:], (8 * (160 + 400 + 300), False))
        self.assertEqual(gate.turn, "speech-2")
        # Silence alone never opens a stretch.
        self.assertEqual(SpeechGate(8000).feed(quiet * 3), [])

    def test_round_trip_with_delegated_tools_and_pictures(self):
        silence = alaw_encode(square(0.0005, 400, 8000))
        voice = alaw_encode(square(0.2, 200, 8000))

        def backend(event: Dict[str, Any]) -> Dict[str, Any]:
            return {"type": "response.event", "delegation_id": "d1", "event": event}

        async def handler(websocket: Any, server: FakeServer) -> None:
            start = await server.recv(websocket)
            assert start["type"] == "session.start"
            await websocket.send(json.dumps({"type": "info", "message": "warming up"}))
            await websocket.send(
                json.dumps(
                    {"type": "session.started", "session": {"id": "live_1", "status": "active", "expires_at": time.time() + 7200}}
                )
            )
            for message in (
                {"type": "session.output_audio.delta", "delta": b64(silence)},
                {"type": "session.output_audio.delta", "delta": b64(voice)},
                {"type": "session.output_transcript.delta", "delta": " Hmm.", "start_ms": 0, "end_ms": 200},
                {"type": "session.input_transcript.delta", "delta": "¿Qué ves?", "start_ms": 0, "end_ms": 600},
                {"type": "session.output_audio.delta", "delta": b64(silence + silence)},
                {"type": "session.delegation.created", "delegation": {"id": "d1", "target": "responses"}},
                backend({"type": "response.output_item.added", "item": {"type": "function_call", "call_id": "c1"}}),
                backend(
                    {
                        "type": "response.output_item.done",
                        "item": {"type": "function_call", "call_id": "c1", "name": "look", "arguments": "{}"},
                    }
                ),
                backend(
                    {
                        "type": "response.output_item.done",
                        "item": {"type": "function_call", "call_id": "c2", "name": "gesture", "arguments": "{oops"},
                    }
                ),
                backend(
                    {
                        "type": "response.completed",
                        "response": {"id": "r1", "usage": {"input_tokens": 7, "output_tokens": 2, "total_tokens": 9}},
                    }
                ),
                {"type": "session.usage.updated", "usage": {"seconds": 12.0}},
                {"type": "session.usage.updated", "usage": {"seconds": 15.0}},
                {"type": "error", "error": {"code": "bad_append", "message": "something odd"}},
                backend({"type": "response.failed", "response": {"id": "r2", "error": {"message": "backend down"}}}),
            ):
                await websocket.send(json.dumps(message))
            async for raw in websocket:
                message = json.loads(raw)
                server.received[-1].append(message)
                if message["type"] == "session.close":
                    break
            await websocket.send(
                json.dumps(
                    {
                        "type": "session.closed",
                        "reason": "close_requested",
                        "usage": {"seconds": 16, "active_seconds": 16, "video_seconds": 8, "ignored": True},
                    }
                )
            )
            await server.collect(websocket)

        async def scenario() -> Dict[str, Any]:
            async with FakeServer([handler]) as server:
                provider = OpenAILive(self.config, url=f"ws://127.0.0.1:{server.port}/v1/live/sessions")
                await provider.connect("Be Mochi.", TOOLS)
                events = []
                async for event in provider.events():
                    events.append(event)
                    if event.kind == "error" and "backend down" in event.message:
                        break
                await provider.send_audio(square(0.1, 20, 8000), 8000)
                # The look of call c1: its picture goes inside the call result.
                await provider.send_image(b"jpeg-1")
                await provider.send_tool_result("c1", "look", {"ok": True}, silent=False)
                # A picture waiting for the backend must be revocable before another tool result transmits it.
                await provider.send_image(b"revoked")
                self.assertEqual(provider.discard_pending_images(), 1)
                await provider.send_tool_result("c2", "gesture", {"ok": False, "error": "bad args"}, silent=True)
                # No call waits now: a picture is queued for the backend on its own.
                await provider.send_image(b"jpeg-2")
                await provider.send_text("[Say hello first.]")
                await provider.cancel(0.3)
                self.assertEqual(await provider.close(), {"voice_seconds": 16.0, "active_seconds": 16.0, "video_seconds": 8.0})
                return {"events": events, "server": server, "provider": provider}

        with temp_home(KEYS):
            self.config = Config.load()
            result = asyncio.run(asyncio.wait_for(scenario(), 20))
        events, server, provider = result["events"], result["server"], result["provider"]
        self.assertEqual(
            [event.kind for event in events],
            [
                "audio",
                "transcript",
                "transcript",
                "audio",
                "turn_complete",
                "tool_call",
                "tool_call",
                "usage",
                "usage",
                "usage",
                "error",
                "error",
            ],
        )
        speech = events[0].pcm + events[3].pcm
        self.assertEqual(len(speech) // 2, 8 * (160 + 200 + 500))
        self.assertEqual({events[0].turn, events[1].turn, events[3].turn, events[4].turn}, {"speech-1"})
        self.assertEqual((events[1].role, events[1].text), ("assistant", " Hmm."))
        self.assertEqual((events[2].role, events[2].text), ("user", "¿Qué ves?"))
        self.assertEqual((events[5].name, events[5].call_id, events[5].args, events[5].turn), ("look", "c1", {}, "d1"))
        self.assertIsNone(events[6].args)
        self.assertEqual(events[7].usage, {"input_tokens": 7, "output_tokens": 2, "total_tokens": 9})
        # Voice seconds arrive as a running total: the session gets the increase.
        self.assertEqual((events[8].usage, events[9].usage), ({"voice_seconds": 12.0}, {"voice_seconds": 3.0}))
        self.assertFalse(events[10].fatal)
        self.assertIn("backend down", events[11].message)
        self.assertEqual(provider.close_reason, "close_requested")
        request = server.requests[0]
        self.assertEqual(request.headers["Authorization"], "Bearer openai-test-key")
        self.assertEqual(request.path, "/v1/live/sessions")
        sent = server.received[0]
        types = [m["type"] for m in sent]
        self.assertEqual((types[0], types[-1]), ("session.start", "session.close"))
        self.assertEqual(sent[0]["session"]["audio"]["format"], {"type": "audio/pcma", "rate": 8000})
        append = next(m for m in sent if m["type"] == "session.input_audio.append")
        self.assertEqual(base64.b64decode(append["audio"]), alaw_encode(square(0.1, 20, 8000)))
        look, gesture, queued = [m["item"] for m in sent if m["type"] == "response.item.create"]
        self.assertEqual((look["type"], look["call_id"]), ("function_call_output", "c1"))
        self.assertEqual(look["output"][0], {"type": "input_text", "text": '{"ok": true}'})
        self.assertEqual(look["output"][1]["image_url"], "data:image/jpeg;base64," + b64(b"jpeg-1"))
        self.assertEqual(gesture["output"], '{"ok": false, "error": "bad args"}')
        self.assertEqual((queued["type"], queued["role"]), ("message", "user"))
        self.assertEqual(queued["content"][1]["image_url"], "data:image/jpeg;base64," + b64(b"jpeg-2"))
        # Every answered call lets the backend go on, silent or not; the live voice has no response to cancel.
        self.assertEqual(types.count("response.create"), 2)
        self.assertNotIn("response.cancel", types)
        instructions = next(m for m in sent if m["type"] == "session.instructions.append")
        self.assertEqual((instructions["content"], instructions["delegation_id"]), ("[Say hello first.]", None))

    def test_server_ended_session_and_rejected_start(self):
        async def expire(websocket: Any, server: FakeServer) -> None:
            await server.recv(websocket)
            await websocket.send(
                json.dumps({"type": "session.started", "session": {"id": "live_2", "expires_at": time.time() + 7200}})
            )
            await websocket.send(json.dumps({"type": "session.closed", "reason": "expired"}))
            await websocket.close()

        async def reject(websocket: Any, server: FakeServer) -> None:
            await server.recv(websocket)
            error = {"code": "unknown_parameter", "message": "Unknown parameter: 'session.wake_policy'."}
            await websocket.send(json.dumps({"type": "error", "error": error}))
            await server.collect(websocket)

        async def scenario() -> List[RealtimeEvent]:
            async with FakeServer([expire, reject]) as server:
                url = f"ws://127.0.0.1:{server.port}/v1/live/sessions"
                provider = OpenAILive(self.config, url=url)
                await provider.connect("x", [])
                events = await collect_until(provider, "go_away")
                # The socket closed after session.closed: no fatal error follows, and close() needs no reply.
                await asyncio.sleep(0.1)
                await provider.close()
                events.extend([event async for event in provider.events()])
                rejected = OpenAILive(self.config, url=url)
                with self.assertRaisesRegex(RuntimeError, "rejected the session: Unknown parameter"):
                    await rejected.connect("x", [])
                self.assertIsNone(rejected._ws)
                await rejected.close()
                return events

        with temp_home(KEYS):
            self.config = Config.load()
            events = asyncio.run(asyncio.wait_for(scenario(), 20))
        self.assertEqual([event.kind for event in events], ["error", "go_away"])
        self.assertIn("ended the session (expired)", events[0].message)
        self.assertFalse(events[0].fatal)

    def test_connect_failure_after_session_started_closes_gracefully(self):
        async def handler(websocket: Any, server: FakeServer) -> None:
            await server.recv(websocket)
            await websocket.send(
                json.dumps({"type": "session.started", "session": {"id": "live_seed", "expires_at": time.time() + 7200}})
            )
            async for raw in websocket:
                message = json.loads(raw)
                server.received[-1].append(message)
                if message["type"] == "session.close":
                    await websocket.send(
                        json.dumps({"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 3}})
                    )
                    break
            await server.collect(websocket)

        async def scenario() -> tuple[OpenAILive, FakeServer]:
            async with FakeServer([handler]) as server:
                provider = OpenAILive(self.config, url=f"ws://127.0.0.1:{server.port}/v1/live/sessions")
                with patch.object(provider, "_seed_backend", side_effect=RuntimeError("seed failed")):
                    with self.assertRaisesRegex(RuntimeError, "seed failed"):
                        await provider.connect("x", [], history=[("user", "hi")])
                return provider, server

        with temp_home(KEYS):
            self.config = Config.load()
            provider, server = asyncio.run(asyncio.wait_for(scenario(), 20))
        self.assertEqual([m["type"] for m in server.received[0]], ["session.start", "session.close"])
        self.assertEqual(provider._final_usage, {"voice_seconds": 3.0})
        self.assertIsNone(provider._ws)


class ProviderFactoryTests(unittest.TestCase):
    def test_keys_vision_and_urls_are_checked_before_any_traffic(self):
        with temp_home({"XAI_API_KEY": ""}):
            config = Config.load()
            for name, variable in (("gemini", "GEMINI_API_KEY"), ("openai", "OPENAI_API_KEY"), ("xai", "XAI_API_KEY")):
                with self.assertRaisesRegex(ConfigError, variable):
                    create_provider(config, name)
        with temp_home(KEYS):
            config = Config.load()
            with self.assertRaisesRegex(ConfigError, "does not accept images"):
                create_provider(config, "xai", vision="on-demand")
            with self.assertRaisesRegex(ConfigError, "Unknown realtime provider"):
                create_provider(config, "claude")
            gemini = create_provider(config, "gemini", vision="on-demand")
            self.assertEqual((gemini.model, gemini.input_rate, gemini.output_rate), ("gemini-4-live", 16000, 24000))
            duplex = create_provider(config, "gemini", model="gemini-live-duplex-1", vision="on-demand")
            self.assertTrue(duplex.continuous)
            self.assertEqual((duplex.model, duplex.input_rate, duplex.output_rate), ("gemini-live-duplex-1", 16000, 24000))
            with self.assertRaisesRegex(ConfigError, "low, medium, or high"):
                create_provider(dataclasses.replace(config, realtime_thinking="minimal"), "gemini", model=duplex.model)
            openai = create_provider(config, "openai", model="gpt-realtime-2.1", telephone=True)
            self.assertEqual((openai.model, openai.input_rate, openai.output_rate), ("gpt-realtime-2.1", 8000, 8000))
            self.assertEqual(create_provider(config, "openai", telephone=False).input_rate, 24000)
            live = create_provider(config, "openai-live", vision="on-demand")
            self.assertEqual((live.model, live.input_rate, live.output_rate), ("gpt-live-1.2", 8000, 8000))
            self.assertEqual((live.backend_model, live.body_language, live.web_search), ("gpt-6-luna", False, True))
            self.assertEqual(create_provider(config, "openai-live", model="gpt-live-1.1").model, "gpt-live-1.1")
            eager = create_provider(config, "openai-live", speech_eagerness="high")
            self.assertEqual(eager.speech_eagerness, "high")
            self.assertEqual(eager.fresh().speech_eagerness, "high")
            with self.assertRaisesRegex(ConfigError, "requires --provider openai-live"):
                create_provider(config, "gemini", speech_eagerness="low")
            self.assertEqual(create_provider(config, "openai-live", telephone=False).output_rate, 24000)
            with self.assertRaisesRegex(ConfigError, "use --provider openai-live"):
                create_provider(config, "openai", model="gpt-live-1.2")
            with self.assertRaisesRegex(ConfigError, "use --provider openai"):
                create_provider(config, "openai-live", model="gpt-realtime-2.1")
        with temp_home({**KEYS, "OPTICNERVE_REALTIME_BACKEND_MODEL": "gpt-6-sol", "OPTICNERVE_REALTIME_SPEECH_EAGERNESS": "low"}):
            configured = Config.load()
            configured_live = create_provider(configured, "openai-live")
            self.assertEqual((configured_live.backend_model, configured_live.speech_eagerness), ("gpt-6-sol", "low"))
            with self.assertRaisesRegex(ConfigError, "requires --provider openai-live"):
                create_provider(configured, "gemini")
        with temp_home({"OPENAI_API_KEY": ""}):
            with self.assertRaisesRegex(ConfigError, "OPENAI_API_KEY"):
                create_provider(Config.load(), "openai-live")
        with self.assertRaisesRegex(ConfigError, "wss://"):
            validate_ws_url("ws://example.com/realtime")
        self.assertEqual(validate_ws_url("ws://127.0.0.1:9/x"), "ws://127.0.0.1:9/x")


class CommandTests(unittest.TestCase):
    def test_proactive_vision_checks_provider_before_opening_devices(self):
        from opticnerve import cli

        with temp_home(KEYS), patch("opticnerve.body.Body") as body, patch("sys.stderr", new_callable=io.StringIO) as stderr:
            self.assertEqual(
                cli.main(["realtime", "--provider", "gemini", "--model", "gemini-3.8-live", "--proactive-vision"]), 2
            )
            self.assertIn("Gemini 4 Live", stderr.getvalue())
            self.assertEqual(
                cli.main(["realtime", "--provider", "gemini", "--model", "gemini-live-duplex-1", "--no-barge-in"]), 2
            )
            self.assertIn("--no-barge-in", stderr.getvalue())
            body.assert_not_called()

    def test_proactive_realtime_reuses_the_body_stream(self):
        from opticnerve import cli

        captured: Dict[str, Any] = {}

        class Session:
            def __init__(self, config, provider, body, mic, out, **options):
                captured.update(options)
                captured["body"] = body

            async def run(self):
                return {"reason": "stopped"}

        with (
            temp_home(KEYS),
            patch("opticnerve.realtime.require_websockets_connect"),
            patch("opticnerve.realtime.session.RealtimeSession", Session),
            patch("opticnerve.realtime.audio.LocalSpeaker") as speaker,
            patch("opticnerve.body.AudioStream") as microphone,
            patch("opticnerve.realtime.processing.create_processor") as processor,
            patch("opticnerve.pet.senses.require_vision"),
            patch("opticnerve.pet.pictures.fresh_picture", return_value=b"shared frame") as picture,
            patch("sys.stdout", new_callable=io.StringIO),
            patch("sys.stderr", new_callable=io.StringIO),
        ):
            processor.return_value.stats.return_value = {}
            microphone.return_value.__enter__.return_value.stats.return_value = {}
            self.assertEqual(
                cli.main(
                    [
                        "realtime",
                        "--provider",
                        "gemini",
                        "--model",
                        "gemini-live-duplex-1",
                        "--audio-processing",
                        "aec-nvidia",
                        "--proactive-vision",
                        "--vision",
                        "on-demand",
                        "--local-audio",
                        "--dry-run-body",
                    ]
                ),
                0,
            )
            self.assertTrue(captured["local_activity"])
            self.assertIs(microphone.call_args.kwargs["processor"], processor.return_value)
            speaker.assert_called_once_with(24000, on_render=processor.return_value.render)
            self.assertTrue(captured["proactive_vision"])
            self.assertEqual(captured["picture"](), b"shared frame")
            picture.assert_called_once_with(captured["body"])

    def test_duplex_realtime_skips_probe_echo_hint_without_calibration(self):
        from opticnerve import cli

        class Session:
            def __init__(self, *args, **kwargs):
                pass

            async def run(self):
                return {"reason": "stopped"}

        with (
            temp_home(KEYS),
            patch("opticnerve.realtime.require_websockets_connect"),
            patch("opticnerve.realtime.session.RealtimeSession", Session),
            patch("opticnerve.body.body_lease"),
            patch("opticnerve.body.AudioStream"),
            patch("opticnerve.realtime.audio.VoiceBus"),
            patch("sys.stdout", new_callable=io.StringIO),
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            self.assertEqual(
                cli.main(
                    [
                        "realtime",
                        "--provider",
                        "gemini",
                        "--model",
                        "gemini-live-duplex-1",
                        "--audio-processing",
                        "off",
                        "--dry-run-body",
                    ]
                ),
                0,
            )
            self.assertNotIn("probe-echo", stderr.getvalue())

    def test_local_audio_does_not_open_the_real_camera_speaker(self):
        from opticnerve import cli

        class Session:
            def __init__(self, *args, **kwargs):
                pass

            async def run(self):
                return {"reason": "stopped"}

        with (
            temp_home(KEYS),
            patch("opticnerve.realtime.require_websockets_connect"),
            patch("opticnerve.realtime.session.RealtimeSession", Session),
            patch("opticnerve.body.Body") as body,
            patch("opticnerve.body.body_lease"),
            patch("opticnerve.body.AudioStream"),
            patch("opticnerve.realtime.audio.LocalSpeaker"),
            patch("sys.stdout", new_callable=io.StringIO),
            patch("sys.stderr", new_callable=io.StringIO),
        ):
            self.assertEqual(cli.main(["realtime", "--provider", "gemini", "--local-audio", "--gate", "manual"]), 0)
        self.assertTrue(body.call_args.kwargs["muted"])
        self.assertIsNone(body.call_args.args[1])

    def test_realtime_refuses_before_opening_devices(self):
        from opticnerve import cli

        with temp_home({**KEYS, "OPTICNERVE_SHARE_IMAGES": "false"}):
            usage.charge(usage.today(), 999.0)
            with (
                patch("opticnerve.realtime.require_websockets_connect"),
                patch("opticnerve.realtime.audio.VoiceBus") as bus,
                patch("opticnerve.body.AudioStream") as mic,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                self.assertEqual(cli.main(["realtime"]), 2)
                self.assertIn("used up", stderr.getvalue())
                self.assertEqual(cli.main(["realtime", "--vision", "on-demand"]), 2)
                self.assertIn("owner turned image sharing off", stderr.getvalue())
                bus.assert_not_called()
                mic.assert_not_called()

    def test_realtime_wires_a_local_session(self):
        from opticnerve import cli

        captured: Dict[str, Any] = {}

        class FakeSession:
            def __init__(self, config: Config, provider: Any, body: Any, mic: Any, out: Any, **options: Any):
                captured.update(provider=provider, body=body, mic=mic, out=out, options=options)

            async def run(self) -> Dict[str, Any]:
                return {"reason": "idle_timeout"}

        with temp_home(KEYS):
            with (
                patch("opticnerve.realtime.require_websockets_connect"),
                patch("opticnerve.realtime.session.RealtimeSession", FakeSession),
                patch("opticnerve.realtime.audio.LocalSpeaker") as speaker,
                patch("opticnerve.body.AudioStream") as mic,
                patch("sys.stdout", new_callable=io.StringIO) as stdout,
                patch("sys.stderr", new_callable=io.StringIO),
            ):
                code = cli.main(["realtime", "--provider", "openai", "--local-audio", "--gate", "manual", "--dry-run-body"])
        self.assertEqual(code, 0)
        speaker.assert_called_once_with(24000, on_render=None)
        self.assertEqual(mic.call_args.kwargs["sample_rate"], 24000)
        self.assertTrue(mic.call_args.args[1].startswith("mic:"))
        self.assertIsInstance(captured["body"], RecordingBody)
        self.assertEqual(captured["options"]["gate"], "manual")
        self.assertIsNone(captured["options"]["echo"])
        self.assertEqual(json.loads(stdout.getvalue())["body_actions"], [])


if __name__ == "__main__":
    unittest.main()
