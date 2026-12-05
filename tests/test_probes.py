import io
import json
import queue
import unittest
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

from opticnerve import probes
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.probes import (
    ECHO_GAP_SECONDS,
    ECHO_LEAD_IN_SECONDS,
    ECHO_OUTPUT_RATE,
    ECHO_RATE,
    SWEEP_AMPLITUDE,
    SWEEP_END_HZ,
    SWEEP_SECONDS,
    SWEEP_START_HZ,
    EchoCalibration,
    analyze_echo,
    echo_probe,
    format_echo,
    format_latency,
    latency_probe,
    load_echo_calibration,
    save_echo_calibration,
)
from opticnerve.realtime.audio import DEFAULT_VOICE_TAIL_SECONDS, sweep_pcm

from .helpers import CAMERA_ENV, temp_home

try:
    import numpy as np
except ImportError:
    np = None

CHUNK = 320  # 20 ms at 16 kHz
START = 100.0


def reference() -> bytes:
    return sweep_pcm(ECHO_RATE, SWEEP_SECONDS, SWEEP_START_HZ, SWEEP_END_HZ, SWEEP_AMPLITUDE)


def synthetic_mic(
    played_at: List[float], delay: float, gain: float, seconds: float = 12.0, noise: float = 0.002, jitter: float = 0.01
) -> List[Tuple[float, bytes]]:
    """Mic chunks starting at START: room noise plus the sweep echoed ``delay`` s after each play, at ``gain``."""
    rng = np.random.default_rng(7)
    signal = rng.normal(0.0, noise, int(seconds * ECHO_RATE))
    ref = np.frombuffer(reference(), dtype="<i2").astype(np.float64) / 32768.0
    for played in played_at:
        index = int(round((played - START + delay) * ECHO_RATE))
        signal[index : index + len(ref)] += gain * ref
    pcm = (np.clip(signal, -1, 1) * 32767).astype("<i2").tobytes()
    chunks = []
    for offset in range(0, len(pcm), CHUNK * 2):
        data = pcm[offset : offset + CHUNK * 2]
        end_sample = (offset + len(data)) // 2
        chunks.append((START + end_sample / ECHO_RATE + float(rng.uniform(0, jitter)), data))
    return chunks


@unittest.skipIf(np is None, "numpy is not installed (uv sync --extra vision)")
class EchoAnalysisTests(unittest.TestCase):
    def test_known_delay_and_gain_are_recovered(self):
        played = [101.0, 104.6, 108.2]
        result = analyze_echo(reference(), synthetic_mic(played, delay=0.437, gain=0.3), played)
        # Chunk timestamps carry up to 10 ms of read jitter; the median offset adds about half of it.
        self.assertAlmostEqual(result["latency_seconds"], 0.442, delta=0.01)
        self.assertAlmostEqual(result["echo_gain"], 0.3, delta=0.02)
        self.assertGreater(result["correlation"], 0.9)
        self.assertAlmostEqual(result["noise_rms"], 0.002, delta=0.0005)
        self.assertEqual(len(result["sweeps"]), 3)
        for sweep in result["sweeps"]:
            self.assertAlmostEqual(sweep["latency_seconds"], 0.442, delta=0.012)

    def test_a_missing_echo_has_a_low_correlation(self):
        played = [101.0]
        result = analyze_echo(reference(), synthetic_mic(played, delay=0.5, gain=0.0, noise=0.01), played)
        self.assertLess(result["correlation"], probes.MIN_ECHO_CORRELATION)

    def test_empty_inputs_fail(self):
        with self.assertRaisesRegex(RuntimeError, "no audio"):
            analyze_echo(reference(), [], [1.0])
        with self.assertRaisesRegex(ConfigError, "at least one"):
            analyze_echo(reference(), [(1.0, b"\x00\x00")], [])


class FakeVoiceOut:
    tail_seconds = DEFAULT_VOICE_TAIL_SECONDS

    def __init__(self, times: List[float], plays: bool = True):
        self.times = list(times)
        self.plays = plays
        self.written: List[bytes] = []
        self.started = False
        self.checked = False
        self.closed = False

    def start_playback(self) -> None:
        self.started = True

    def check_playback(self) -> None:
        self.checked = True

    def write(self, pcm: bytes) -> float:
        assert self.started, "a sweep was written before the voice played on the camera"
        self.written.append(pcm)
        return self.times.pop(0)

    def flush(self, timeout: Optional[float] = None) -> bool:
        return self.plays

    def close(self) -> None:
        self.closed = True


class FakeEchoMic:
    """Delivers its chunks into each subscriber like AudioStream: a full queue loses its oldest entries."""

    def __init__(self, chunks: List[Tuple[float, bytes]], end: bool = False):
        self.items: List[Any] = [(timestamp, data, 0.0) for timestamp, data in chunks] + ([None] if end else [])
        self.maxsizes: List[int] = []
        self.closed = False

    def subscribe(self, maxsize: int = 200) -> "queue.Queue[Any]":
        self.maxsizes.append(maxsize)
        subscriber: "queue.Queue[Any]" = queue.Queue(maxsize=maxsize)
        for item in self.items:
            if subscriber.full():
                subscriber.get_nowait()
            subscriber.put_nowait(item)
        return subscriber

    def stats(self) -> Dict[str, Any]:
        return {"source": "rtsp://camera-user:camera-pass@192.0.2.10:554/stream1"}

    def close(self) -> None:
        self.closed = True


@unittest.skipIf(np is None, "numpy is not installed (uv sync --extra vision)")
class EchoProbeTests(unittest.TestCase):
    def test_probe_saves_a_calibration_the_session_can_load(self):
        played = [101.0, 104.6, 108.2]
        out = FakeVoiceOut(played)
        mic = FakeEchoMic(synthetic_mic(played, delay=0.6, gain=0.25))
        with temp_home(CAMERA_ENV):
            config = Config.load()
            self.assertIsNone(load_echo_calibration(""))
            result = echo_probe(config, mic_factory=lambda: mic, out_factory=lambda rate: out, sleep=lambda _: None)
            calibration = load_echo_calibration("")
        self.assertEqual(len(out.written), 3)
        self.assertEqual(
            out.written[0], sweep_pcm(ECHO_OUTPUT_RATE, SWEEP_SECONDS, SWEEP_START_HZ, SWEEP_END_HZ, SWEEP_AMPLITUDE)
        )
        self.assertTrue(out.started and out.checked and out.closed and mic.closed)
        self.assertAlmostEqual(result["latency_seconds"], 0.605, delta=0.01)
        self.assertAlmostEqual(calibration.latency_seconds, result["latency_seconds"])
        self.assertAlmostEqual(calibration.echo_gain, 0.25, delta=0.02)
        self.assertNotIn("camera-pass", calibration.source)
        self.assertIn("round trip", format_echo(result))

    def test_probe_waits_for_microphone_audio_before_playing_a_sweep(self):
        played = [101.0]
        mic = FakeEchoMic(synthetic_mic(played, delay=0.5, gain=0.3, seconds=6.0))
        out = FakeVoiceOut(played)
        ready = False
        subscribe = mic.subscribe
        write = out.write

        def observed_subscribe(maxsize):
            subscriber = subscribe(maxsize)
            get = subscriber.get

            def observed_get(*args, **kwargs):
                nonlocal ready
                item = get(*args, **kwargs)
                ready = True
                return item

            subscriber.get = observed_get
            return subscriber

        def observed_write(pcm):
            self.assertTrue(ready, "the first sweep must be captured")
            return write(pcm)

        with (
            temp_home(CAMERA_ENV),
            patch.object(mic, "subscribe", observed_subscribe),
            patch.object(out, "write", observed_write),
        ):
            echo_probe(Config.load(), repeats=1, mic_factory=lambda: mic, out_factory=lambda rate: out, sleep=lambda _: None)

    def test_microphone_start_timeout_does_not_play_or_save_a_calibration(self):
        mic = FakeEchoMic([])
        out = FakeVoiceOut([101.0])
        with temp_home(CAMERA_ENV), patch.object(probes, "FIRST_DATA_TIMEOUT_SECONDS", 0.01):
            with self.assertRaisesRegex(TimeoutError, "No microphone audio"):
                echo_probe(Config.load(), repeats=1, mic_factory=lambda: mic, out_factory=lambda rate: out, sleep=lambda _: None)
            self.assertIsNone(load_echo_calibration(""))
        self.assertEqual(out.written, [])
        self.assertTrue(out.closed and mic.closed)

    def test_probe_refuses_to_save_when_no_echo_is_heard(self):
        played = [101.0]
        mic = FakeEchoMic(synthetic_mic(played, delay=0.5, gain=0.0, seconds=6.0, noise=0.01))
        with temp_home(CAMERA_ENV):
            config = Config.load()
            with self.assertRaisesRegex(RuntimeError, "not found clearly"):
                echo_probe(
                    config,
                    repeats=1,
                    mic_factory=lambda: mic,
                    out_factory=lambda rate: FakeVoiceOut(played),
                    sleep=lambda _: None,
                )
            self.assertIsNone(load_echo_calibration(""))

    def test_ten_sweeps_fit_in_the_microphone_queue(self):
        # The real schedule from the moment the probe subscribes: lead-in, then per sweep its
        # 0.8 s of audio, the 0.8 s output tail, one chunk and the gap.
        played = [START + ECHO_LEAD_IN_SECONDS + index * (SWEEP_SECONDS + 0.8 + 0.02 + ECHO_GAP_SECONDS) for index in range(10)]
        mic = FakeEchoMic(synthetic_mic(played, delay=0.45, gain=0.3, seconds=played[-1] - START + 4.3))
        with temp_home(CAMERA_ENV):
            result = echo_probe(
                Config.load(),
                repeats=10,
                mic_factory=lambda: mic,
                out_factory=lambda rate: FakeVoiceOut(played),
                sleep=lambda _: None,
            )
        # Before, the queue held 41 s of this 43 s recording: the lead-in and the first sweep were lost.
        self.assertAlmostEqual(result["latency_seconds"], 0.455, delta=0.01)
        self.assertGreater(result["correlation"], 0.9)
        self.assertGreater(result["noise_rms"], 0.001)

    def test_a_queue_that_filled_up_fails_instead_of_guessing(self):
        played = [101.0]
        mic = FakeEchoMic(synthetic_mic(played, delay=0.5, gain=0.3, seconds=30.0))
        with temp_home(CAMERA_ENV):
            with self.assertRaisesRegex(RuntimeError, "lost microphone audio"):
                echo_probe(
                    Config.load(),
                    repeats=1,
                    mic_factory=lambda: mic,
                    out_factory=lambda rate: FakeVoiceOut(played),
                    sleep=lambda _: None,
                )
            self.assertIsNone(load_echo_calibration(""))
        self.assertEqual(mic.maxsizes, [probes.echo_capture_chunks(1, DEFAULT_VOICE_TAIL_SECONDS)])

    def test_a_sweep_that_never_finishes_playing_fails(self):
        mic = FakeEchoMic(synthetic_mic([101.0], delay=0.5, gain=0.3))
        out = FakeVoiceOut([101.0], plays=False)
        with temp_home(CAMERA_ENV):
            with self.assertRaisesRegex(RuntimeError, "did not play the 0.8s sweep"):
                echo_probe(Config.load(), repeats=1, mic_factory=lambda: mic, out_factory=lambda rate: out, sleep=lambda _: None)
        self.assertTrue(out.closed and mic.closed)

    def test_mic_ending_mid_probe_fails(self):
        mic = FakeEchoMic([(101.0, b"\x00\x00" * CHUNK)], end=True)
        with temp_home(CAMERA_ENV):
            config = Config.load()
            with self.assertRaisesRegex(RuntimeError, "ended during the echo probe"):
                echo_probe(
                    config,
                    repeats=1,
                    mic_factory=lambda: mic,
                    out_factory=lambda rate: FakeVoiceOut([101.0]),
                    sleep=lambda _: None,
                )
            with self.assertRaisesRegex(ConfigError, "repeats"):
                echo_probe(config, repeats=0)


class EchoFileTests(unittest.TestCase):
    def test_each_camera_keeps_its_own_echo(self):
        with temp_home() as home:
            path = save_echo_calibration("", EchoCalibration(0.5, 0.2, 0.001, 0.9, "2026-10-25T10:00:00", "camera"))
            self.assertEqual(path, home / "echo.json")
            self.assertIsNone(load_echo_calibration("office"), "another camera, another speaker and room")
            path = save_echo_calibration("office", EchoCalibration(0.3, 0.1, 0.001, 0.9, "2026-10-25T11:00:00", "camera"))
            self.assertEqual(path, home / "cameras" / "office" / "echo.json")
            self.assertEqual(load_echo_calibration("").latency_seconds, 0.5)

    def test_invalid_files_fail_with_a_hint(self):
        with temp_home():
            path = save_echo_calibration("", EchoCalibration(0.5, 0.2, 0.001, 0.9, "2026-10-25T10:00:00", "camera"))
            self.assertEqual(load_echo_calibration("").latency_seconds, 0.5)
            path.write_text("{nope", encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "probe-echo"):
                load_echo_calibration("")
            path.write_text(json.dumps({"version": 99}), encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "probe-echo"):
                load_echo_calibration("")
            path.write_text(json.dumps({"version": 1, "latency_seconds": 0.2}), encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "Incomplete"):
                load_echo_calibration("")
            data = {
                "version": 1,
                "latency_seconds": 30,
                "echo_gain": 0.1,
                "noise_rms": 0,
                "correlation": 1,
                "measured_at": "x",
                "source": "y",
            }
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "Implausible"):
                load_echo_calibration("")


class StepClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class FakeFrames:
    def __init__(self, clock: StepClock):
        self.clock = clock
        self.closed = False

    def latest(self, timeout: float = 2.0) -> Tuple[float, Any]:
        self.clock.now += 1.2
        return self.clock.now, object()

    def stats(self) -> Dict[str, Any]:
        return {"source": "camera"}

    def close(self) -> None:
        self.closed = True


class FakeAudio:
    def __init__(self, clock: StepClock):
        clock.now += 0.8
        self.closed = False

    def subscribe(self, maxsize: int = 200) -> "queue.Queue[Any]":
        subscriber: "queue.Queue[Any]" = queue.Queue()
        subscriber.put((1.0, b"\x00\x00", 0.0))
        return subscriber

    def level(self) -> float:
        return 0.0

    def stats(self) -> Dict[str, Any]:
        return {"source": "camera"}

    def close(self) -> None:
        self.closed = True


class FakePtz:
    def __init__(self, clock: StepClock):
        self.clock = clock
        self.calls: List[Any] = []

    def stop(self) -> None:
        self.clock.now += 0.1
        self.calls.append("stop")

    def move_velocity(self, pan: float, tilt: float, seconds: float) -> None:
        self.clock.now += seconds + 0.15
        self.calls.append((pan, tilt, seconds))


class LatencyProbeTests(unittest.TestCase):
    def probe(self, **overrides: Any) -> Tuple[Dict[str, Any], StepClock, FakePtz]:
        clock = StepClock()
        ptz = FakePtz(clock)
        snapshots: List[Any] = []

        def snapshot(config: Config, out: str, stream: str) -> None:
            clock.now += 0.5
            snapshots.append(stream)

        def play(config: Config, path: str, stream: Optional[str]) -> Dict[str, Any]:
            clock.now += 0.3
            self.assertTrue(path.endswith("tick.wav"))
            return {}

        options: Dict[str, Any] = {
            "clock": clock,
            "snapshot_fn": snapshot,
            "frame_stream_factory": lambda config, source: FakeFrames(clock),
            "audio_stream_factory": lambda config, source: FakeAudio(clock),
            "ptz_factory": lambda config: ptz,
            "play_fn": play,
        }
        options.update(overrides)
        with temp_home(CAMERA_ENV):
            results = latency_probe(Config.load(), repeats=3, **options)
        self.snapshots = snapshots
        return results, clock, ptz

    def test_every_path_is_timed(self):
        results, _, ptz = self.probe()
        self.assertEqual(results["failed"], [])
        self.assertEqual(results["snapshot"]["seconds"], [0.5, 0.5, 0.5])
        self.assertEqual(self.snapshots, ["stream2"] * 3)
        self.assertEqual(results["first_frame"]["seconds"], 1.2)
        self.assertEqual(results["first_audio"]["seconds"], 0.8)
        self.assertEqual(
            results["ptz"],
            {"connect_and_stop_seconds": 0.1, "move_seconds": 0.2, "move_overhead_seconds": 0.15, "stop_seconds": 0.1},
        )
        self.assertEqual(ptz.calls, ["stop", (0.3, 0.0, 0.2), (-0.3, 0.0, 0.2), "stop"])
        self.assertEqual(results["speaker_start"]["post_seconds"], 0.3)
        text = format_latency(results)
        self.assertIn("first video frame", text)
        self.assertIn("pan/tilt move overhead", text)

    def test_a_failing_step_is_reported_and_the_others_still_run(self):
        def broken(config: Config, out: str, stream: str) -> None:
            raise RuntimeError("Command failed: rtsp://camera-user:camera-pass@192.0.2.10:554/stream2")

        results, _, _ = self.probe(snapshot_fn=broken)
        self.assertEqual(results["failed"], ["snapshot"])
        self.assertNotIn("camera-pass", results["snapshot"]["error"])
        self.assertEqual(results["speaker_start"]["post_seconds"], 0.3)
        self.assertIn("Command failed", format_latency(results))

    def test_config_errors_are_not_swallowed(self):
        def misconfigured(config: Config, out: str, stream: str) -> None:
            raise ConfigError("Missing required camera config: OPTICNERVE_HOST")

        with self.assertRaisesRegex(ConfigError, "OPTICNERVE_HOST"):
            self.probe(snapshot_fn=misconfigured)
        with temp_home(), self.assertRaisesRegex(ConfigError, "repeats"):
            latency_probe(Config.load(), repeats=11)


class ProbeCommandTests(unittest.TestCase):
    def test_probe_latency_exit_code_follows_failures(self):
        from opticnerve import cli

        with temp_home(CAMERA_ENV):
            for failed, code in (([], 0), (["ptz"], 1)):
                results = {"failed": failed, "snapshot": {"median_seconds": 0.1}}
                with (
                    patch("opticnerve.probes.latency_probe", return_value=results) as probe,
                    patch("sys.stdout", new_callable=io.StringIO) as stdout,
                ):
                    self.assertEqual(cli.main(["probe-latency", "--json", "--repeats", "2"]), code)
                self.assertEqual(json.loads(stdout.getvalue())["failed"], failed)
                self.assertEqual(probe.call_args.kwargs["repeats"], 2)


if __name__ == "__main__":
    unittest.main()
