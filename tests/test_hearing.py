from __future__ import annotations

import argparse
import io
import json
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np

from opticnerve.body import RecordingBody
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.live import conversation_context
from opticnerve.mind.loop import InnerMind
from opticnerve.pet.hearing import (
    CLIP_POST_SECONDS,
    CLIP_PRE_SECONDS,
    KEEP_DAYS,
    SILENCE_DB,
    SOUNDS_INDEX,
    ClipKeeper,
    SoundClips,
    SoundLevels,
    db,
    voice_style,
)
from opticnerve.pet.senses import AudioSense, Event
from tests.helpers import temp_home
from tests.test_mind import FakeBrain, FakeEngine, jpeg

NIGHT = datetime(2026, 11, 19, 3, 12, 5, tzinfo=timezone.utc)


def pcm(signal: np.ndarray) -> bytes:
    return (np.clip(signal, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def voiced(rate: int, seconds: float = 1.5, amplitude: float = 0.15) -> np.ndarray:
    """A sung vowel: harmonics of a pitch around 140 Hz that wobbles a little."""
    t = np.arange(int(seconds * rate)) / rate
    phase = 2 * np.pi * np.cumsum(140 * (1 + 0.03 * np.sin(2 * np.pi * 3 * t))) / rate
    harmonics = sum(np.sin(k * phase) / k for k in range(1, min(20, int(rate / 2 / 160))))
    return harmonics * amplitude + np.random.default_rng(1).normal(0, 0.002, len(t))


def whispered(rate: int, seconds: float = 1.5, amplitude: float = 0.08) -> np.ndarray:
    """Breath: noise in the speech band, no pitch."""
    noise = np.random.default_rng(2).normal(0, 1, int(seconds * rate))
    spectrum = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(len(noise), 1 / rate)
    spectrum[(freqs < 300) | (freqs > 3400)] = 0
    breath = np.fft.irfft(spectrum, n=len(noise))
    return breath / np.abs(breath).max() * amplitude


def room(rate: int, seconds: float) -> np.ndarray:
    return np.random.default_rng(3).normal(0, 0.001, int(seconds * rate))


class LevelTests(unittest.TestCase):
    def test_db_of_levels(self):
        self.assertEqual(db(1.0), 0.0)
        self.assertAlmostEqual(db(0.1), -20.0)
        self.assertEqual(db(0.0), SILENCE_DB)

    def test_peaks_by_window_and_the_floor(self):
        now = {"t": 4000.0}
        levels = SoundLevels(clock=lambda: now["t"])
        self.assertIsNone(levels.summary())
        levels.add(4000.0 - 1800, 0.5, 0.001)  # half an hour ago: a bang
        levels.add(4000.0 - 300, 0.1, 0.001)
        levels.add(4000.0 - 20, 0.01, 0.002)
        self.assertEqual(levels.summary(), {"floor_db": -54, "peak_db": {"1m": -40, "10m": -20, "1h": -6}})
        now["t"] += 3000  # the bang is now more than an hour old; the -20 dB moment is not
        self.assertEqual(levels.summary()["peak_db"], {"1m": None, "10m": None, "1h": -20})

    def test_the_hearing_sense_feeds_the_levels_but_not_with_its_own_voice(self):
        levels = SoundLevels(clock=lambda: 10.0)
        sense = AudioSense(levels=levels)
        sense.process(1.0, 0.001)  # the first chunk sets the floor
        sense.process(1.1, 0.3, gate_reason="speaking")
        sense.process(2.0, 0.02)
        self.assertEqual(levels.summary()["peak_db"]["1m"], round(db(0.02)))


class VoiceStyleTests(unittest.TestCase):
    def test_a_whisper_is_told_from_a_voice_and_silence_is_no_voice(self):
        for rate in (16000, 8000):
            quiet = room(rate, 1.0)
            voice = voice_style(pcm(np.concatenate([quiet, voiced(rate), quiet])), rate)
            whisper = voice_style(pcm(np.concatenate([quiet, whispered(rate), quiet])), rate)
            self.assertFalse(voice.whisper, rate)
            self.assertGreater(voice.voiced, 0.8)
            self.assertTrue(whisper.whisper, rate)
            self.assertLess(whisper.voiced, 0.1)
            self.assertLess(whisper.level_db, voice.level_db)
            self.assertIsNone(voice_style(pcm(room(rate, 3.0)), rate), "steady room noise is no voice")
        self.assertIsNone(voice_style(b"\x00\x00" * 100, 16000), "too short")


class FakeAudio:
    """An audio ring of known content: sample i holds i % 30000."""

    sample_rate = 8000
    buffer_seconds = 10.0

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.asked: List[float] = []

    def recent(self, seconds: float) -> bytes:
        if self.fail:
            raise RuntimeError("the stream ended")
        self.asked.append(seconds)
        return np.arange(int(seconds * self.sample_rate), dtype="<i2").tobytes()


class ClipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(temp_home({"OPTICNERVE_LANGUAGE": "es"}))
        # The clips of these tests are this old, not older: a clip past its days is neither listed nor played.
        self.now = self.enterContext(patch("opticnerve.pet.hearing.utc_now", return_value=NIGHT + timedelta(hours=1)))
        self.clips = SoundClips("")

    def keeper(self, audio: FakeAudio, allowed: bool = True):
        clock = {"t": 100.0}
        records: List[Dict[str, Any]] = []
        keeper = ClipKeeper(
            self.clips,
            lambda: audio,
            allowed=lambda start: allowed,
            log=records.append,
            clock=lambda: clock["t"],
            wall_clock=lambda: NIGHT + timedelta(seconds=clock["t"] - 100.0),
            sleep=lambda seconds: clock.__setitem__("t", clock["t"] + max(seconds, 0.01)),
        )
        return keeper, records, clock

    def test_a_loud_noise_keeps_seconds_before_and_after_it(self):
        audio = FakeAudio()
        keeper, records, _ = self.keeper(audio)
        keeper.observe(Event("voice_activity", 100.0, {"rms": 0.05, "floor": 0.001}))
        keeper.observe(Event("loud_noise", 100.0, {"rms": 0.5, "floor": 0.005}))
        keeper.observe(Event("loud_noise", 101.0, {"rms": 0.6, "floor": 0.005}))  # inside the clip being kept
        keeper.join(5)
        self.assertEqual(keeper.kept, 1)
        entry = self.clips.entries()[0]
        self.assertEqual(entry["id"], "20261119-031205")
        self.assertEqual(entry["at"], "2026-11-19T03:12:05+00:00")
        self.assertEqual(entry["seconds"], CLIP_PRE_SECONDS + CLIP_POST_SECONDS)
        self.assertEqual((entry["peak_db"], entry["above_floor_db"]), (-6.0, 40.0))
        samples, rate = self.clips.pcm(entry)
        self.assertEqual(rate, 8000)
        self.assertEqual(len(samples), int((CLIP_PRE_SECONDS + CLIP_POST_SECONDS) * 8000) * 2)
        self.assertEqual(records[0]["type"], "heard_kept")

    def test_nothing_is_kept_during_a_conversation_and_a_failure_stops_the_keeper(self):
        keeper, _, _ = self.keeper(FakeAudio(), allowed=False)
        keeper.observe(Event("loud_noise", 100.0, {"rms": 0.5, "floor": 0.005}))
        keeper.join(5)
        self.assertEqual(self.clips.entries(), [])
        keeper, records, _ = self.keeper(FakeAudio(fail=True))
        keeper.observe(Event("loud_noise", 100.0, {"rms": 0.5, "floor": 0.005}))
        keeper.join(5)
        self.assertIsNotNone(keeper.error)
        self.assertEqual(records[0]["type"], "heard_error")
        keeper.observe(Event("loud_noise", 200.0, {"rms": 0.5, "floor": 0.005}))
        keeper.join(5)
        self.assertEqual(len(records), 1, "after a failure no more clips are tried")
        self.assertEqual(self.clips.entries(), [])

    def test_old_clips_go_and_the_store_lists_finds_and_clears(self):
        tone = b"\x01\x00" * 8000
        old = self.clips.keep("loud_noise", tone, 8000, at=NIGHT - timedelta(days=KEEP_DAYS + 1), details={})
        old_file = self.clips.folder / old["file"]
        self.clips.keep("loud_noise", tone, 8000, at=NIGHT, details={"above_floor_db": 30.0})
        self.assertEqual([entry["id"] for entry in self.clips.entries()], ["20261119-031205"])
        self.assertFalse(old_file.exists())
        self.assertEqual(self.clips.entries(since=NIGHT + timedelta(minutes=1)), [])
        self.assertEqual(self.clips.get("20261119-031205")["seconds"], 1.0)
        with self.assertRaisesRegex(ConfigError, "heard list"):
            self.clips.get("nope")
        # The documented clear command must also work if the index itself is damaged.
        (self.clips.folder / SOUNDS_INDEX).write_text("incomplete", encoding="utf-8")
        self.assertEqual(self.clips.clear(), 1)
        self.assertEqual(self.clips.entries(), [])

    def test_a_reader_hides_a_clip_past_its_days_and_only_expire_erases_it(self):
        clip = self.clips.keep("loud_noise", b"\x01\x00" * 800, 8000, at=NIGHT, details={})
        index = (self.clips.folder / SOUNDS_INDEX).read_bytes()
        self.now.return_value = NIGHT + timedelta(days=KEEP_DAYS + 1)
        self.assertEqual(self.clips.entries(), [])
        with self.assertRaisesRegex(ConfigError, "heard list"):
            self.clips.get(clip["id"])
        self.assertEqual((self.clips.folder / SOUNDS_INDEX).read_bytes(), index, "a reader (heard list) never rewrites it")
        self.assertTrue(self.clips.path(clip).exists())
        self.clips.expire()
        self.assertFalse(self.clips.path(clip).exists())
        self.assertEqual((self.clips.folder / SOUNDS_INDEX).read_text(encoding="utf-8"), "")

    def test_two_noises_at_the_same_local_time_when_the_clocks_go_back_are_both_kept(self):
        summer = datetime(2026, 10, 25, 2, 12, 5, tzinfo=timezone(timedelta(hours=2)))
        winter = datetime(2026, 10, 25, 2, 12, 5, tzinfo=timezone(timedelta(hours=1)))
        self.now.return_value = winter + timedelta(hours=1)
        for at in (summer, winter):
            self.clips.keep("loud_noise", b"\x01\x00" * 800, 8000, at=at, details={})
        entries = self.clips.entries()
        self.assertEqual([entry["id"] for entry in entries], ["20261025-001205", "20261025-011205"], "ids in UTC")
        self.assertEqual([entry["at"] for entry in entries], ["2026-10-25T02:12:05+02:00", "2026-10-25T02:12:05+01:00"])
        self.assertTrue(all(self.clips.path(entry).exists() for entry in entries))
        self.assertEqual([entry["id"] for entry in self.clips.entries(since=summer + timedelta(minutes=30))], ["20261025-011205"])

    def test_heard_list_and_clear_commands(self):
        from opticnerve.commands.heard import cmd_heard_clear, cmd_heard_list

        self.clips.keep("loud_noise", b"\x01\x00" * 800, 8000, at=NIGHT, details={"above_floor_db": 31.5})
        output = io.StringIO()
        with redirect_stdout(output):
            cmd_heard_list(Config.load(), argparse.Namespace(json=False))
        self.assertIn("20261119-031205  2026-11-19 03:12:05   0.1 s  31.5 dB above the quiet room", output.getvalue())
        output = io.StringIO()
        with redirect_stdout(output):
            cmd_heard_list(Config.load(), argparse.Namespace(json=True))
        self.assertEqual(json.loads(output.getvalue())["sounds"][0]["id"], "20261119-031205")
        with self.assertRaisesRegex(ConfigError, "--yes"):
            cmd_heard_clear(Config.load(), argparse.Namespace(yes=False))
        with redirect_stdout(io.StringIO()):
            cmd_heard_clear(Config.load(), argparse.Namespace(yes=True))
        self.assertEqual(self.clips.entries(), [])


class MindHearingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(temp_home({"OPTICNERVE_QUIET_HOURS": "22:30-09:00", "OPTICNERVE_LANGUAGE": "es"}))
        self.config = Config.load()

    def test_the_mind_hears_how_loud_the_house_is_and_how_far_a_noise_stood_out(self):
        body = RecordingBody(self.config, time_scale=0.0)
        levels = SoundLevels(clock=lambda: 100.0)
        levels.add(95.0, 0.2, 0.002)
        brain = FakeBrain([{"see": "", "action": {"type": "rest"}, "why": ""}])
        frame = jpeg(np.full((90, 160, 3), 110, np.uint8))
        mind = InnerMind(
            self.config,
            body=body,
            brain=brain,
            frame=lambda: frame,
            log=lambda record: None,
            wall_clock=lambda: NIGHT,
            sound=levels,
        )
        mind.attach(FakeEngine(body))
        mind.observe_event(Event("loud_noise", 95.0, {"rms": 0.2, "floor": 0.002}))
        mind.turn("event:loud_noise")
        situation = brain.situations[0]
        self.assertEqual(situation["sound"], {"floor_db": -54, "peak_db": {"1m": -14, "10m": -14, "1h": -14}})
        self.assertEqual(situation["recent_events"], [{"at": "03:12", "event": "loud_noise", "above_floor_db": 40}])


class ConversationContextTests(unittest.TestCase):
    def test_a_conversation_hears_about_the_recordings_kept(self):
        engine = SimpleNamespace(mood=lambda: {})
        heard = [{"id": "20261119-031205", "at": "2026-11-19T03:12:05", "above_floor_db": 31.5}]
        text = conversation_context(engine, now=NIGHT, heard=heard)
        self.assertIn("You kept 1 recording(s) of loud noises lately (time: dB above the quiet room): 03:12: 31.5.", text)
        self.assertIn("play_heard_sound", text)
        self.assertNotIn("recording", conversation_context(engine, now=NIGHT))


if __name__ == "__main__":
    unittest.main()
