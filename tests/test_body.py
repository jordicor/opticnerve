import math
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

from opticnerve.body import (
    AudioStream,
    Body,
    DiscreetBody,
    FrameStream,
    SpeakerQueue,
    _offer,
    clip_duration_seconds,
    ffmpeg_stream_command,
    pcm16_rms,
)
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.expressions import resolve_emotion
from opticnerve.media import parse_media_source

from .helpers import CAMERA_ENV, temp_home

HAS_FFMPEG = shutil.which("ffmpeg") is not None
SINE_RMS = 0.125 / math.sqrt(2)  # lavfi sine has amplitude 1/8


def write_silent_wav(path: Path, seconds: float, rate: int = 16000) -> Path:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * int(seconds * rate))
    return path


class AutoClock:
    """Fake monotonic clock whose sleep advances time instantly."""

    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class VirtualClock:
    """Fake monotonic clock that only the test advances; sleepers wake on every advance."""

    def __init__(self):
        self.now = 0.0
        self.cond = threading.Condition()

    def __call__(self) -> float:
        with self.cond:
            return self.now

    def advance(self, seconds: float) -> None:
        with self.cond:
            self.now += seconds
            self.cond.notify_all()

    def sleep(self, seconds: float) -> None:
        with self.cond:
            start = self.now
            if not self.cond.wait_for(lambda: self.now > start, timeout=10):
                raise AssertionError("virtual sleep was never woken up")


def wait_until(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class SpeakerQueueTests(unittest.TestCase):
    def setUp(self):
        self.home = self.enterContext(temp_home())
        self.config = Config.load()
        self.send = self.enterContext(patch("opticnerve.body.send_audio_go2rtc", return_value={"ok": True}))
        self.stop = self.enterContext(patch("opticnerve.body.stop_audio_go2rtc"))

    def make_queue(self, **kwargs) -> SpeakerQueue:
        speaker = SpeakerQueue(self.config, **kwargs)
        self.addCleanup(speaker.close)
        return speaker

    def clip(self, name: str, seconds: float) -> Path:
        return write_silent_wav(self.home / name, seconds)

    def test_plays_in_order_waiting_for_each_duration_plus_tail(self):
        clock = AutoClock()
        sent = []
        self.send.side_effect = lambda config, path, stream: sent.append((clock(), Path(path).name, stream))
        speaker = self.make_queue(stream_name="cam", tail_seconds=0.35, clock=clock, sleep=clock.sleep)
        for name, seconds in (("a.wav", 0.2), ("b.wav", 0.5), ("c.wav", 0.1)):
            speaker.play(self.clip(name, seconds))
        self.assertTrue(speaker.wait(timeout=5))
        self.assertEqual([item[1] for item in sent], ["a.wav", "b.wav", "c.wav"])
        self.assertEqual({item[2] for item in sent}, {"cam"})
        for (started, _, _), expected in zip(sent, (0.0, 0.55, 1.4)):
            self.assertAlmostEqual(started, expected, places=6)
        self.assertAlmostEqual(clock(), 1.85, places=6)
        self.assertFalse(speaker.speaking())

    def test_speaking_covers_the_clip_and_its_tail(self):
        clock = VirtualClock()
        started = threading.Event()
        self.send.side_effect = lambda *args: started.set()
        speaker = self.make_queue(tail_seconds=0.35, clock=clock, sleep=clock.sleep)
        self.assertFalse(speaker.speaking())
        speaker.play(self.clip("one.wav", 1.0))
        self.assertTrue(speaker.speaking())
        self.assertTrue(started.wait(5))
        self.assertAlmostEqual(speaker.busy_until(), 1.35, places=6)
        clock.advance(1.1)
        self.assertTrue(speaker.speaking(), "the tail still mutes the microphone")
        self.assertFalse(speaker.wait(timeout=0.05))
        clock.advance(0.3)
        self.assertTrue(speaker.wait(timeout=5))
        self.assertFalse(speaker.speaking())

    def test_busy_until_adds_queued_clips(self):
        clock = VirtualClock()
        started = threading.Event()
        self.send.side_effect = lambda *args: started.set()
        # Frozen time with the default (interruptible) sleep: close() still ends the worker.
        speaker = self.make_queue(tail_seconds=0.5, clock=clock)
        speaker.play(self.clip("one.wav", 1.0))
        self.assertTrue(started.wait(5))
        result = speaker.play(self.clip("two.wav", 2.0))
        self.assertAlmostEqual(result["starts_in_seconds"], 1.5)
        self.assertAlmostEqual(speaker.busy_until(), 1.5 + 2.5, places=6)

    def test_interrupt_stops_playback_drops_the_queue_and_wakes_the_worker(self):
        started = threading.Event()
        self.send.side_effect = lambda *args: started.set()
        speaker = self.make_queue(stream_name="cam")
        for name in ("a.wav", "b.wav", "c.wav"):
            speaker.play(self.clip(name, 5.0))
        self.assertTrue(started.wait(5))
        began = time.monotonic()
        speaker.interrupt()
        self.stop.assert_called_once_with(self.config, "cam")
        self.assertTrue(speaker.wait(timeout=2))
        self.assertLess(time.monotonic() - began, 1.0)
        self.assertEqual(self.send.call_count, 1)
        self.assertFalse(speaker.speaking())

    def test_worker_error_reaches_the_next_caller_once_and_drops_the_queue(self):
        release = threading.Event()

        def failing_send(*args):
            release.wait(5)
            raise RuntimeError("go2rtc exploded")

        self.send.side_effect = failing_send
        clock = AutoClock()
        speaker = self.make_queue(clock=clock, sleep=clock.sleep)
        speaker.play(self.clip("a.wav", 0.1))
        speaker.play(self.clip("b.wav", 0.1))
        release.set()
        with self.assertRaisesRegex(RuntimeError, "exploded"):
            speaker.wait(timeout=5)
        self.assertEqual(self.send.call_count, 1)
        self.assertTrue(speaker.wait(timeout=1))

    def test_worker_error_is_raised_by_the_next_play(self):
        self.send.side_effect = RuntimeError("go2rtc is down")
        speaker = self.make_queue()
        clip = self.clip("a.wav", 0.1)
        with self.assertRaisesRegex(RuntimeError, "down"):
            speaker.play(clip, wait=True)
        speaker.play(clip)
        self.assertTrue(wait_until(lambda: not speaker.speaking()))
        with self.assertRaisesRegex(RuntimeError, "down"):
            speaker.play(clip)

    def test_missing_file_fails_in_the_caller(self):
        speaker = self.make_queue()
        with self.assertRaisesRegex(RuntimeError, "does not exist"):
            speaker.play(self.home / "missing.wav")
        self.send.assert_not_called()

    def test_negative_tail_is_rejected(self):
        with self.assertRaises(ConfigError):
            SpeakerQueue(self.config, tail_seconds=-0.1)


class ClipDurationTests(unittest.TestCase):
    def test_wav_duration_comes_from_the_header(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_silent_wav(Path(directory) / "half.wav", 0.5)
            with patch("opticnerve.body.audio_duration_seconds") as probe:
                self.assertAlmostEqual(clip_duration_seconds(path), 0.5)
            probe.assert_not_called()

    def test_other_formats_use_ffprobe_once_per_file_version(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "line.mp3"
            path.write_bytes(b"not really an mp3")
            with patch("opticnerve.body.audio_duration_seconds", return_value=2.5) as probe:
                self.assertEqual(clip_duration_seconds(path), 2.5)
                self.assertEqual(clip_duration_seconds(path), 2.5)
            probe.assert_called_once_with(str(path))


class PcmHelpersTests(unittest.TestCase):
    def test_rms_of_silence_and_full_scale(self):
        self.assertEqual(pcm16_rms(b"\x00\x00" * 100), 0.0)
        full = (32767).to_bytes(2, "little", signed=True) + (-32768).to_bytes(2, "little", signed=True)
        self.assertAlmostEqual(pcm16_rms(full * 50), 1.0, places=3)
        self.assertEqual(pcm16_rms(b""), 0.0)

    def test_full_subscriber_loses_its_oldest_entry(self):
        subscriber = queue.Queue(maxsize=2)
        for item in (1, 2, 3):
            _offer(subscriber, item)
        self.assertEqual([subscriber.get_nowait(), subscriber.get_nowait()], [2, 3])


class StreamCommandTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(temp_home(CAMERA_ENV))
        self.config = Config.load()

    def test_network_sources_get_low_latency_flags(self):
        cmd = ffmpeg_stream_command(self.config, parse_media_source("camera", "video"), "stream2")
        self.assertIn("nobuffer", cmd)
        self.assertIn("low_delay", cmd)
        self.assertIn("tcp", cmd)
        self.assertTrue(cmd[-1].endswith("/stream2"))
        restream = parse_media_source("url:rtsp://127.0.0.1:8554/tapo_cam_sub", "video")
        self.assertIn("nobuffer", ffmpeg_stream_command(self.config, restream, None))

    def test_file_sources_are_read_at_native_speed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.mp4"
            path.write_bytes(b"x")
            cmd = ffmpeg_stream_command(self.config, parse_media_source(f"loop-file:{path}", "video"), None)
        self.assertIn("-re", cmd)
        self.assertNotIn("nobuffer", cmd)

    def test_camera_video_uses_sensor_stream_and_audio_uses_main_stream(self):
        streams = []

        def fake_command(config, source, stream, input_args=()):
            streams.append(stream)
            return [sys.executable, "-c", "pass"]

        with patch("opticnerve.body.ffmpeg_stream_command", side_effect=fake_command):
            FrameStream(self.config, "camera").close()
            AudioStream(self.config, "camera").close()
        self.assertEqual(streams, ["stream2", "stream1"])

    def test_a_keyframe_stream_decodes_only_keyframes_and_keeps_the_last_ones(self):
        inputs = []
        # Three 2x2 frames, then the "camera" goes on sending nothing.
        script = "import sys, time; sys.stdout.buffer.write(bytes([1]) * 12 + bytes([2]) * 12 + bytes([3]) * 12); sys.stdout.flush(); time.sleep(30)"

        def fake_command(config, source, stream, input_args=()):
            inputs.append((stream, list(input_args)))
            return [sys.executable, "-c", script]

        with patch("opticnerve.body.ffmpeg_stream_command", side_effect=fake_command):
            stream = FrameStream(self.config, "camera", width=2, height=2, camera_stream="stream1", keyframes=True, keep=2)
        self.addCleanup(stream.close)
        self.assertEqual(inputs, [("stream1", ["-skip_frame", "nokey"])])
        output = stream._process.args[3:]
        self.assertIn("passthrough", output)
        self.assertNotIn("fps=", " ".join(output), "every keyframe as it comes")
        stream.wait_for_new(2, timeout=10)
        self.assertEqual([int(frame[0, 0, 0]) for _, frame in stream.recent(60)], [2, 3], "the last two")
        self.assertEqual(stream.recent(-1), [], "none that recent")
        with self.assertRaisesRegex(ConfigError, "keeps at least one frame"):
            FrameStream(self.config, "camera", keep=0)

    def test_ffmpeg_death_is_reported_with_masked_credentials(self):
        script = (
            "import sys; sys.stderr.write('rtsp://camera-user:camera-pass@192.0.2.10:554/stream2: 401 Unauthorized\\n');"
            " sys.exit(1)"
        )
        with patch("opticnerve.body.ffmpeg_stream_command", return_value=[sys.executable, "-c", script]):
            stream = FrameStream(self.config, "camera")
        self.addCleanup(stream.close)
        with self.assertRaises(RuntimeError) as caught:
            stream.latest(timeout=5)
        message = str(caught.exception)
        self.assertIn("exited with code 1", message)
        self.assertIn("401 Unauthorized", message)
        self.assertNotIn("camera-pass", message)
        self.assertFalse(stream.stats()["running"])

    def test_invalid_sizes_are_rejected_before_starting_ffmpeg(self):
        with self.assertRaises(ConfigError):
            FrameStream(self.config, "camera", fps=0)
        with self.assertRaises(ConfigError):
            FrameStream(self.config, "camera", width=0)
        with self.assertRaises(ConfigError):
            AudioStream(self.config, "camera", chunk_ms=1)


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg is required")
class MediaFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._directory = tempfile.TemporaryDirectory()
        cls.media_dir = Path(cls._directory.name)

        def ffmpeg(*args: str) -> None:
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True, timeout=30)

        cls.video = cls.media_dir / "testsrc.mp4"
        ffmpeg("-f", "lavfi", "-i", "testsrc=size=640x480:rate=15", "-t", "1", "-c:v", "mpeg4", "-q:v", "5", str(cls.video))
        cls.sine = cls.media_dir / "sine.wav"
        ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=1", str(cls.sine))
        cls.silence = cls.media_dir / "silence.wav"
        ffmpeg("-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "1", str(cls.silence))
        cls.invalid = cls.media_dir / "invalid.mp4"
        cls.invalid.write_bytes(b"this is not a video" * 50)

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def setUp(self):
        self.enterContext(temp_home())
        self.config = Config.load()


class FrameStreamTests(MediaFixture):
    def open(self, source: str, **kwargs) -> FrameStream:
        stream = FrameStream(self.config, source, **kwargs)
        self.addCleanup(stream.close)
        return stream

    def test_a_keyframe_stream_gives_each_keyframe_once_with_a_real_ffmpeg(self):
        clip = self.media_dir / "keyframes.mp4"
        # 15 frames with a keyframe every 5: frames 0, 5 and 10 are keyframes.
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=15",
             "-t", "1", "-c:v", "mpeg4", "-g", "5", "-bf", "0", str(clip)],
            check=True,
            timeout=30,
        )  # fmt: skip
        stream = self.open(f"file:{clip}", width=64, height=48, keyframes=True, keep=10)
        deadline = time.monotonic() + 10
        while not stream.ended and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(stream.ended)
        self.assertEqual(len(stream.recent(60)), 3, "the keyframes only, none repeated")

    def test_frames_are_scaled_and_padded_to_the_exact_size(self):
        stream = self.open(f"loop-file:{self.video}")
        _, frame = stream.latest(timeout=5)
        self.assertEqual(frame.shape, (180, 320, 3))
        self.assertEqual(str(frame.dtype), "uint8")
        # 4:3 scaled to 240x180 leaves 40 black columns on each side.
        self.assertLessEqual(int(frame[:, :38].max()), 8)
        self.assertLessEqual(int(frame[:, -38:].max()), 8)
        self.assertGreater(int(frame[:, 60:260].max()), 100)
        with self.assertRaises(ValueError):
            frame[0, 0, 0] = 1
        first, _, _ = stream.wait_for_new(0, timeout=5)
        second, _, _ = stream.wait_for_new(first, timeout=5)
        self.assertGreater(second, first)
        stats = stream.stats()
        self.assertGreaterEqual(stats["frames"], second)
        self.assertTrue(stats["running"])
        self.assertFalse(stream.ended)

    def test_gray_frames_have_two_dimensions(self):
        stream = self.open(f"loop-file:{self.video}", gray=True, width=160, height=90)
        _, frame = stream.latest(timeout=5)
        self.assertEqual(frame.shape, (90, 160))

    def test_non_looping_file_ends_cleanly(self):
        stream = self.open(f"file:{self.video}", fps=10)
        counter = 0
        with self.assertRaises(EOFError):
            while True:
                counter, _, _ = stream.wait_for_new(counter, timeout=5)
        self.assertTrue(stream.ended)
        self.assertGreaterEqual(counter, 5)
        _, frame = stream.latest()
        self.assertEqual(frame.shape, (180, 320, 3))
        self.assertIsNone(stream.stats()["error"])

    def test_invalid_file_fails_fast(self):
        stream = self.open(f"file:{self.invalid}")
        with self.assertRaisesRegex(RuntimeError, "exited with code"):
            stream.latest(timeout=5)
        with self.assertRaisesRegex(RuntimeError, "exited with code"):
            stream.wait_for_new(0, timeout=1)
        self.assertFalse(stream.ended)


class AudioStreamTests(MediaFixture):
    def test_processor_cleans_pcm_before_levels_recent_audio_and_subscribers(self):
        processor = types.SimpleNamespace(capture=lambda pcm, at: bytes(len(pcm)))
        stream = self.open(f"loop-file:{self.sine}", chunk_ms=20, processor=processor)
        subscriber = stream.subscribe()
        _, chunk, rms = subscriber.get(timeout=5)
        self.assertEqual(chunk, bytes(640))
        self.assertEqual(rms, 0)
        self.assertEqual(stream.level(), 0)
        self.assertFalse(any(stream.recent(0.1)))

    def open(self, source: str, **kwargs) -> AudioStream:
        stream = AudioStream(self.config, source, **kwargs)
        self.addCleanup(stream.close)
        return stream

    def test_sine_has_level_recent_audio_and_feeds_subscribers(self):
        stream = self.open(f"loop-file:{self.sine}")
        subscriber = stream.subscribe()
        timestamp, chunk, rms = subscriber.get(timeout=5)
        self.assertEqual(len(chunk), 960)
        self.assertAlmostEqual(rms, SINE_RMS, delta=0.01)
        self.assertGreater(timestamp, 0.0)
        self.assertTrue(wait_until(lambda: stream.stats()["chunks"] >= 20))
        self.assertAlmostEqual(stream.level(), SINE_RMS, delta=0.01)
        recent = stream.recent(0.5)
        self.assertEqual(len(recent), 16000)
        self.assertAlmostEqual(pcm16_rms(recent), SINE_RMS, delta=0.01)
        stream.unsubscribe(subscriber)
        with self.assertRaises(RuntimeError):
            stream.unsubscribe(subscriber)
        with self.assertRaises(ConfigError):
            stream.recent(60)

    def test_silence_reads_zero_and_the_end_is_signalled(self):
        stream = self.open(f"file:{self.silence}")
        subscriber = stream.subscribe()
        levels = []
        while True:
            item = subscriber.get(timeout=5)
            if item is None:
                break
            levels.append(item[2])
            self.assertEqual(len(item[1]), 960, "every chunk is whole, the last one too")
        self.assertGreaterEqual(len(levels), 30)
        self.assertLess(max(levels), 1e-3)
        self.assertTrue(stream.ended)
        self.assertLess(stream.level(), 1e-3)
        self.assertEqual(len(stream.recent(0.5)), 16000)
        self.assertIsNone(stream.subscribe().get(timeout=1))


class BodyTests(unittest.TestCase):
    def setUp(self):
        self.home = self.enterContext(temp_home(CAMERA_ENV))
        self.config = Config.load()
        self.clip = write_silent_wav(self.home / "sound.wav", 0.1)
        self.events = []
        speaker_class = self.enterContext(patch("opticnerve.body.SpeakerQueue"))
        self.speaker = speaker_class.return_value
        self.speaker.play.side_effect = lambda path, wait=False: (
            self.events.append(("play", Path(path).name)) or {"audio": str(path)}
        )
        self.fake_sounds = types.ModuleType("opticnerve.sounds")
        self.fake_sounds.sound_path = MagicMock(return_value=self.clip)
        self.fake_sounds.require_sound = MagicMock()
        self.enterContext(patch.dict(sys.modules, {"opticnerve.sounds": self.fake_sounds}))

    def make_body(self) -> Body:
        body = Body(self.config)
        self.addCleanup(body.close)
        return body

    def test_express_queues_the_sound_then_moves_with_the_shared_session(self):
        body = self.make_body()

        def fake_gesture(config, name, dry_run, speed_scale, session):
            self.events.append(("gesture", name, session, body.moving()))
            return {"gesture": name}

        with patch("opticnerve.body.play_gesture", side_effect=fake_gesture):
            result = body.express("happy")
        spec = resolve_emotion(self.config, "happy")
        self.assertEqual(self.events, [("play", "sound.wav"), ("gesture", spec.gesture, body.ptz, True)])
        self.fake_sounds.sound_path.assert_called_once_with(self.config, spec.sound)
        self.assertEqual(result["emotion"], "happy")
        self.assertEqual(result["gesture_result"], {"gesture": spec.gesture})
        self.assertFalse(body.moving())

    def test_unknown_emotion_fails_before_any_sound(self):
        body = self.make_body()
        with self.assertRaises(ConfigError):
            body.express("ecstatic")
        self.speaker.play.assert_not_called()

    def test_gestures_never_overlap(self):
        body = self.make_body()
        self.assertEqual(body.seconds_since_motion(), math.inf)
        active = []
        overlaps = []

        def slow_gesture(config, name, dry_run, speed_scale, session):
            active.append(name)
            overlaps.append(len(active))
            time.sleep(0.05)
            active.remove(name)
            return {"gesture": name}

        with patch("opticnerve.body.play_gesture", side_effect=slow_gesture):
            threads = [threading.Thread(target=body.gesture, args=(name,)) for name in ("yes", "no", "tilt")]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(5)
        self.assertEqual(overlaps, [1, 1, 1])
        self.assertFalse(body.moving())
        self.assertLess(body.seconds_since_motion(), 5.0)

    def test_say_sound_and_phrase_go_through_the_queue(self):
        body = self.make_body()
        with (
            patch("opticnerve.body.speech_audio", return_value=self.clip) as speech,
            patch("opticnerve.body.phrase_audio", return_value=self.clip) as phrase,
        ):
            body.say("hello there")
            body.sound("happy")
            body.phrase("greeting")
        speech.assert_called_once_with(self.config, "hello there", None)
        phrase.assert_called_once_with(self.config, "greeting")
        self.assertEqual([event[0] for event in self.events], ["play", "play", "play"])

    def test_streams_are_created_once_and_closed_with_the_body(self):
        with patch("opticnerve.body.FrameStream") as frame_class, patch("opticnerve.body.AudioStream") as audio_class:
            body = Body(self.config, video_source="loop-file:clip.mp4")
            self.assertIs(body.frames(), body.frames())
            self.assertIs(body.audio(), body.audio())
            body.close()
        frame_class.assert_called_once_with(self.config, "loop-file:clip.mp4", fps=5.0, width=320, height=180, gray=False, keep=5)
        audio_class.assert_called_once_with(self.config, None, sample_rate=16000, chunk_ms=30)
        frame_class.return_value.close.assert_called_once()
        audio_class.return_value.close.assert_called_once()
        self.speaker.close.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            body.frames()


class MutedBodyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(temp_home(CAMERA_ENV))
        self.config = Config.load()
        self.queue = self.enterContext(patch("opticnerve.body.SpeakerQueue"))
        self.speech = self.enterContext(patch("opticnerve.body.speech_audio"))
        self.phrase = self.enterContext(patch("opticnerve.body.phrase_audio"))
        self.body = Body(self.config, muted=True)
        self.addCleanup(self.body.close)

    def test_a_muted_body_has_no_speaker_and_renders_nothing_but_checks_every_name(self):
        from opticnerve.phrases import load_phrases

        self.queue.assert_not_called()
        self.assertEqual(self.body.say("Hola, soy Mochi"), {"speech": self.config.speech, "muted": True})
        self.assertEqual(self.body.sound("hello"), {"sound": "hello", "muted": True})
        phrase = next(iter(load_phrases(self.config)))
        self.assertEqual(self.body.phrase(phrase), {"phrase": phrase, "speech": self.config.speech, "muted": True})
        # A line could cost a TTS call: nothing is rendered for a body that plays nothing.
        self.speech.assert_not_called()
        self.phrase.assert_not_called()
        with self.assertRaisesRegex(ConfigError, "must contain words"):
            self.body.say("*sonríe*")
        with self.assertRaisesRegex(ConfigError, "Unknown sound: roar"):
            self.body.sound("roar")
        with self.assertRaisesRegex(ConfigError, "Unknown phrase: nope"):
            self.body.phrase("nope")
        self.assertFalse(self.body.speaking())
        self.assertTrue(self.body.speaker.wait())
        with patch("opticnerve.body.play_gesture", return_value={"gesture": "done"}) as gesture:
            result = self.body.express("happy")
        self.assertEqual((result["sound_result"], result["gesture_result"]), ({"muted": True}, {"gesture": "done"}))
        gesture.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "plays no sound"):
            self.body.speaker.play("hello.wav")
        with self.assertRaisesRegex(ConfigError, "no speaker"):
            Body(self.config, "tapo_c210", muted=True)


class DiscreetBodyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(temp_home(CAMERA_ENV))
        self.config = Config.load()
        self.speaker = MagicMock()
        self.speaker.speaking.return_value = True
        self.enterContext(patch("opticnerve.body.SpeakerQueue"))
        self.speech = self.enterContext(patch("opticnerve.body.speech_audio"))
        self.phrase = self.enterContext(patch("opticnerve.body.phrase_audio"))
        self.body = Body(self.config, speaker=self.speaker)
        self.addCleanup(self.body.close)
        self.discreet = DiscreetBody(self.body)

    def test_its_own_sounds_are_left_out_while_the_speaker_stays_for_the_conversations(self):
        from opticnerve.phrases import load_phrases

        self.assertTrue(self.discreet.muted, "the pet engine renders nothing for it")
        self.assertEqual(self.discreet.say("Hola, soy Mochi"), {"speech": self.config.speech, "muted": True})
        self.assertEqual(self.discreet.sound("hello"), {"sound": "hello", "muted": True})
        phrase = next(iter(load_phrases(self.config)))
        self.assertEqual(self.discreet.phrase(phrase), {"phrase": phrase, "speech": self.config.speech, "muted": True})
        with patch("opticnerve.body.play_gesture", return_value={"gesture": "done"}) as gesture:
            result = self.discreet.express("happy")
        self.assertEqual((result["sound_result"], result["gesture_result"]), ({"muted": True}, {"gesture": "done"}))
        gesture.assert_called_once()
        self.speaker.play.assert_not_called()
        self.speech.assert_not_called()
        self.phrase.assert_not_called()
        # Names are still checked, as for a muted body.
        with self.assertRaisesRegex(ConfigError, "Unknown sound: roar"):
            self.discreet.sound("roar")
        with self.assertRaisesRegex(ConfigError, "Unknown phrase: nope"):
            self.discreet.phrase("nope")
        # Everything else is the real body: its speaker (busy with a conversation) and its head.
        self.assertTrue(self.discreet.speaking())
        self.assertIs(self.discreet.ptz, self.body.ptz)
        with patch("opticnerve.body.play_gesture", return_value={"gesture": "nod"}):
            self.assertEqual(self.discreet.gesture("yes"), {"gesture": "nod"})
        # The real body still plays for whoever holds it (a conversation's sounds).
        with patch("opticnerve.sounds.sound_path", return_value="hello.wav"):
            self.body.sound("hello")
        self.speaker.play.assert_called_once()


if __name__ == "__main__":
    unittest.main()
