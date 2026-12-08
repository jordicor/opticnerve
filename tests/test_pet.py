import dataclasses
import io
import json
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

from opticnerve import paths
from opticnerve.body import RecordingBody
from opticnerve.cli import main
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.personas import Emotion, load_persona
from opticnerve.pet.engine import (
    AMBIENT_MOTION_SHARE,
    MotionBudget,
    PetEngine,
    StreamInput,
    hatch,
    load_state,
    request_wake,
    run_sequence,
    wake_request_file,
)
from opticnerve.pet.faces import Face, FaceWatch
from opticnerve.pet.mood import AROUSAL_AWAKE, Mood, MoodState, decay, impulse
from opticnerve.pet.rules import Arbiter, RuleSet, Situation, Step, build_ruleset, load_rules, rule_applies, time_in_window
from opticnerve.pet.senses import AudioSense, Debounce, Event, SelfGate, VisionSense, VisionSettings, frame_features

from .helpers import CAMERA_ENV, ctrl_c_while_main_waits, enroll_owner, temp_home

try:
    import cv2
    import numpy as np
except ImportError:  # the vision extra is optional; the vision tests are skipped without it
    cv2 = None
    np = None

HAS_FFMPEG = shutil.which("ffmpeg") is not None
HAS_VISION = cv2 is not None
DAY = datetime(2026, 10, 25, 15, 0, tzinfo=timezone.utc)
NIGHT = datetime(2026, 10, 25, 23, 30, tzinfo=timezone.utc)
QUIET = (23 * 60, 7 * 60)
KAWAII_EMOTIONS = {
    "happy": Emotion("happy", "happy-dance", "happy", ""),
    "annoyed": Emotion("annoyed", "no", "grumble", ""),
    "sleepy": Emotion("sleepy", "bored", "yawn", ""),
}
KAWAII_PHRASES = {"hello", "bye"}


class FakeClock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeWall:
    def __init__(self, value: datetime):
        self.value = value

    def __call__(self) -> datetime:
        return self.value


class FakeBody:
    def __init__(self, moving: bool = False, since: float = float("inf"), speaking: bool = False):
        self._moving = moving
        self._since = since
        self._speaking = speaking

    def moving(self) -> bool:
        return self._moving

    def seconds_since_motion(self) -> float:
        return self._since

    def speaking(self) -> bool:
        return self._speaking


class FakeSense:
    """A scripted sense: emits its events, then waits to be stopped (or reports the end of its input)."""

    def __init__(self, name: str = "vision", events: Tuple[Event, ...] = (), owns_stream: bool = True, ends: bool = False):
        self.name = name
        self.owns_stream = owns_stream
        self.events = list(events)
        self.ends = ends
        self.runs = 0
        self.released = 0

    def run(self, stop: threading.Event, emit: Any) -> str:
        self.runs += 1
        for event in self.events:
            emit(event)
            time.sleep(0.3)
        self.events = []
        if self.ends:
            return "ended"
        stop.wait()
        return "stopped"

    def release(self) -> None:
        self.released += 1


class BlockingGestureBody(RecordingBody):
    """Holds one gesture until the test releases it, like a long move on the camera."""

    def __init__(self, config: Config, gesture: str):
        super().__init__(config, time_scale=0.0)
        self.blocking = gesture
        self.started = threading.Event()
        self.release = threading.Event()

    def gesture(self, name: str, speed_scale: float = 1.0) -> Dict[str, Any]:
        if name == self.blocking:
            self.started.set()
            if not self.release.wait(10):
                raise RuntimeError("the test never released the gesture")
        return super().gesture(name, speed_scale)


def body_actions(body: RecordingBody) -> List[Tuple[str, str]]:
    keys = {"express": "emotion", "gesture": "gesture", "sound": "sound", "phrase": "phrase", "say": "text"}
    return [(action["action"], action[keys[action["action"]]]) for action in body.actions]


def only_rules(rules: RuleSet, names: set) -> RuleSet:
    return dataclasses.replace(rules, rules=tuple(rule for rule in rules.rules if rule.name in names))


def build(rules: List[Dict[str, Any]], **options: Any) -> RuleSet:
    defaults: Dict[str, Any] = {"persona": "kawaii", "lively": True, "emotions": KAWAII_EMOTIONS, "phrases": KAWAII_PHRASES}
    defaults.update(options)
    sequences = defaults.pop("sequences", {})
    return build_ruleset({"rules": rules, "sequences": sequences}, **defaults)


NAP_RULES = [
    {"name": "nap", "on": "motion_start", "actions": [{"gesture": "fall-asleep"}, {"sleep": True}]},
    {
        "name": "wake-requested",
        "on": "wake_request",
        "states": ["sleeping"],
        "priority": 99,
        "actions": [{"wake": True}, {"gesture": "wake-up"}, {"phrase": "hello"}],
    },
]


class PetTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.home = self.enterContext(temp_home())

    def config(self, **changes: Any) -> Config:
        return dataclasses.replace(Config.load(), **changes)

    def engine(
        self,
        config: Optional[Config] = None,
        rules: Optional[RuleSet] = None,
        names: Optional[set] = None,
        wall: datetime = DAY,
        **options: Any,
    ) -> Tuple[PetEngine, RecordingBody, FakeClock, FakeWall, List[Dict[str, Any]]]:
        config = config or self.config()
        rules = rules or load_rules(config)
        if names is not None:
            rules = only_rules(rules, names)
        body = options.pop("body", None) or RecordingBody(config, time_scale=0.0)
        clock = FakeClock()
        wall_clock = FakeWall(wall)
        records: List[Dict[str, Any]] = []
        engine = PetEngine(
            config,
            body,
            rules,
            seed=options.pop("seed", 7),
            clock=clock,
            wall_clock=wall_clock,
            log=records.append,
            time_scale=options.pop("time_scale", 0.0),
            **options,
        )
        self.addCleanup(engine.close)
        return engine, body, clock, wall_clock, records

    def fire(self, engine: PetEngine, clock: FakeClock, kind: str, **data: Any) -> None:
        engine.handle(Event(kind, clock(), data))
        self.assertTrue(engine.wait_until_idle(5))

    def tick(self, engine: PetEngine) -> None:
        engine.tick()
        self.assertTrue(engine.wait_until_idle(5))

    def wait_for(self, predicate: Callable[[], bool], timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() >= deadline:
                self.fail("timed out waiting for the engine")
            time.sleep(0.01)


def behaviors(records: List[Dict[str, Any]]) -> List[str]:
    return [record["rule"] for record in records if record["type"] == "behavior"]


def skips(records: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    return [(next(iter(record["step"])), record["reason"]) for record in records if record["type"] == "skip"]


# ---------------------------------------------------------------------------
# Senses


def checker(colors: Tuple[Tuple[int, int, int], Tuple[int, int, int]] = ((40, 120, 200), (200, 60, 30)), scale: float = 1.0):
    ys, xs = np.indices((180, 320))
    mask = ((ys // 20 + xs // 20) % 2).astype(bool)
    frame = np.empty((180, 320, 3), np.uint8)
    frame[~mask] = [int(value * scale) for value in colors[0]]
    frame[mask] = [int(value * scale) for value in colors[1]]
    return frame


def with_patch(frame: Any, x0: int, x1: int, y0: int = 60, y1: int = 120):
    changed = frame.copy()
    changed[y0:y1, x0:x1] = 255
    return changed


def feed(sense: VisionSense, frames: List[Tuple[float, Any]], gate: Optional[Dict[float, str]] = None) -> List[Event]:
    events: List[Event] = []
    for ts, frame in frames:
        events.extend(sense.process(ts, frame, (gate or {}).get(ts)))
    return events


def timeline(start: float, end: float, frame: Any, step: float = 0.25) -> List[Tuple[float, Any]]:
    count = int(round((end - start) / step))
    return [(start + index * step, frame) for index in range(count)]


def alternating(start: float, end: float, a: Any, b: Any, step: float = 0.25) -> List[Tuple[float, Any]]:
    return [(ts, a if index % 2 else b) for index, (ts, _) in enumerate(timeline(start, end, a, step))]


@unittest.skipUnless(HAS_VISION, "needs the vision extra: uv sync --extra vision")
class FrameFeatureTests(unittest.TestCase):
    def features(self, frame: Any, previous: Any = None):
        return frame_features(frame, previous, VisionSettings(), cv2, np)[0]

    def test_textured_frame_is_neither_blocked_nor_dark(self):
        features = self.features(checker())
        self.assertGreater(features.edge_density, 0.05)
        self.assertGreater(features.saturation, 0.3)
        self.assertFalse(features.blocked)
        self.assertFalse(features.dark)

    def test_covered_lens_is_blocked_whether_black_uniform_or_ir_saturated(self):
        rng = np.random.default_rng(0)
        white = (250 + rng.integers(-1, 2, (180, 320, 3))).astype(np.uint8)
        for frame in (np.zeros((180, 320, 3), np.uint8), np.full((180, 320, 3), 128, np.uint8), white):
            features = self.features(frame)
            self.assertTrue(features.blocked)
            self.assertFalse(features.dark, "a covered lens is not darkness")

    def test_ir_night_image_is_gray_textured_and_dark(self):
        features = self.features(checker(((60, 60, 60), (180, 180, 180))))
        self.assertLess(features.saturation, 0.01)
        self.assertFalse(features.blocked)
        self.assertTrue(features.dark)

    def test_motion_on_the_left_reports_energy_and_side(self):
        base = checker()
        _, _, blurred = frame_features(base, None, VisionSettings(), cv2, np)
        features = self.features(with_patch(base, 10, 60), blurred)
        self.assertGreater(features.motion, 0.04)
        self.assertLess(features.motion, 0.1)
        self.assertEqual(features.motion_side, "left")
        self.assertIsNone(self.features(base).motion, "no previous frame, no motion")


class DebounceTests(unittest.TestCase):
    def test_flips_only_after_the_full_time_and_resets_on_a_glitch(self):
        debounce = Debounce(1.0, 0.5)
        self.assertIsNone(debounce.update(True, 0.0))
        self.assertIsNone(debounce.update(False, 0.5))
        self.assertIsNone(debounce.update(True, 0.6))
        self.assertIsNone(debounce.update(True, 1.5))
        self.assertTrue(debounce.update(True, 1.6))
        self.assertIsNone(debounce.update(False, 1.8))
        self.assertFalse(debounce.update(False, 2.3))


class SelfGateTests(unittest.TestCase):
    def test_reasons_in_order(self):
        self.assertEqual(SelfGate(FakeBody(moving=True, since=0.0)).reason(), "moving")
        self.assertEqual(SelfGate(FakeBody(since=0.3)).reason(), "settling")
        self.assertEqual(SelfGate(FakeBody(since=0.7, speaking=True)).reason(), "speaking")
        self.assertIsNone(SelfGate(FakeBody(since=0.7, speaking=True), include_speaking=False).reason())
        self.assertIsNone(SelfGate(FakeBody()).reason())


@unittest.skipUnless(HAS_VISION, "needs the vision extra: uv sync --extra vision")
class VisionSenseTests(unittest.TestCase):
    def kinds(self, events: List[Event]) -> List[Tuple[str, float]]:
        return [(event.kind, event.ts) for event in events]

    def test_lens_blocked_after_one_and_a_half_seconds_and_clear_after_more_than_half_a_second(self):
        sense = VisionSense()
        frames = timeline(0.0, 1.0, checker()) + timeline(1.0, 3.0, np.zeros((180, 320, 3), np.uint8))
        frames += timeline(3.0, 4.5, checker())
        lens = [(kind, ts) for kind, ts in self.kinds(feed(sense, frames)) if kind.startswith("lens")]
        self.assertEqual(lens, [("lens_blocked", 2.5), ("lens_clear", 3.75)])

    def test_self_motion_restarts_the_debounce_and_the_motion_baseline(self):
        sense = VisionSense()
        frames = timeline(0.0, 1.0, checker()) + timeline(1.0, 4.0, np.zeros((180, 320, 3), np.uint8))
        events = feed(sense, frames, gate={1.5: "moving"})
        self.assertEqual([(e.kind, e.ts) for e in events if e.kind == "lens_blocked"], [("lens_blocked", 3.25)])

        base = checker()
        moved = with_patch(base, 120, 200)
        gated = VisionSense()
        frames = alternating(0.0, 3.0, base, moved)
        self.assertEqual(feed(gated, frames, gate={ts: "moving" for ts, _ in frames}), [])
        self.assertEqual(feed(gated, timeline(3.0, 5.0, moved)), [], "the first frame after moving is a new baseline")
        ungated = VisionSense()
        self.assertIn("motion_start", [event.kind for event in feed(ungated, frames)])

    def test_motion_start_stop_and_edge_peek(self):
        sense = VisionSense()
        base = checker()
        frames = timeline(0.0, 1.0, base) + alternating(1.0, 2.5, base, with_patch(base, 2, 30, 80, 110))
        frames += timeline(2.5, 5.0, base)
        events = feed(sense, frames)
        kinds = [event.kind for event in events]
        self.assertIn("motion_start", kinds)
        self.assertIn("motion_stop", kinds)
        edge = [event for event in events if event.kind == "motion_edge"]
        self.assertEqual(len(edge), 1, "the edge peek has a refractory time")
        self.assertEqual(edge[0].data["side"], "left")
        self.assertLess(kinds.index("motion_start"), kinds.index("motion_stop"))

    def test_presence_needs_stillness_before_an_arrival(self):
        settings = VisionSettings(arrive_still_seconds=5.0, empty_seconds=3.0, motion_stop_seconds=1.0)
        sense = VisionSense(settings)
        base = checker()
        moved = with_patch(base, 120, 200)
        frames = timeline(0.0, 4.0, base) + alternating(4.0, 6.0, base, moved) + timeline(6.0, 10.0, base)
        frames += alternating(10.0, 11.0, base, moved) + timeline(11.0, 20.0, base) + alternating(20.0, 21.0, base, moved)
        presence = [(e.kind, e.ts) for e in feed(sense, frames) if e.kind in ("person_arrived", "room_empty")]
        kinds = [kind for kind, _ in presence]
        self.assertEqual(kinds, ["person_arrived", "room_empty", "room_empty", "person_arrived"])
        self.assertTrue(4.0 < presence[0][1] < 5.0)
        self.assertTrue(presence[3][1] > 20.0, "a quick return (4 s of stillness) is not a new arrival")

    def test_dark_and_light_are_sustained_and_a_flash_is_sudden(self):
        sense = VisionSense()
        frames = timeline(0.0, 10.5, checker(((60, 60, 60), (180, 180, 180)))) + timeline(10.5, 16.0, checker())
        events = [(e.kind, e.ts) for e in feed(sense, frames) if e.kind in ("dark", "light")]
        self.assertEqual(events, [("dark", 10.0), ("light", 15.5)])

        flash = VisionSense()
        frames = timeline(0.0, 2.0, checker(scale=0.4)) + timeline(2.0, 3.0, checker())
        self.assertEqual([(e.kind, e.ts) for e in feed(flash, frames) if e.kind == "light_flash"], [("light_flash", 2.0)])

    def test_close_face_needs_recent_motion_and_fires_once_per_visit(self):
        faces = [Face(x=0.625, y=0.22, width=0.34, height=0.61, score=0.9, yaw_ratio=0.0)]
        watch = FaceWatch()
        sense = VisionSense(face_detector=lambda frame: list(faces), watch=watch, head=lambda: (0.1, 0.0))
        base = checker()
        self.assertEqual(feed(sense, timeline(0.0, 2.0, base)), [], "no motion yet: a face is no event")
        seen = watch.last_seen()
        self.assertIsNotNone(seen, "every face check is published, motion or not")
        self.assertEqual(seen.head, (0.1, 0.0))
        frames = alternating(2.0, 3.0, base, with_patch(base, 120, 200)) + timeline(3.0, 5.0, base)
        faces = [event for event in feed(sense, frames) if event.kind == "face_close"]
        self.assertEqual(len(faces), 1)
        self.assertEqual(faces[0].data["side"], "right")
        self.assertGreater(faces[0].data["width"], 0.25)

    def test_a_blank_wall_still_answers_a_search_with_nobody(self):
        watch = FaceWatch(clock=lambda: 1.0)
        sense = VisionSense(face_detector=lambda frame: (_ for _ in ()).throw(AssertionError("detected")), watch=watch)
        feed(sense, timeline(0.0, 1.0, np.full((180, 320, 3), 128, np.uint8)))
        sighting = watch.latest(10.0)
        self.assertIsNotNone(sighting, "a search turned to a blank wall hears that nobody is there")
        self.assertEqual(sighting.faces, ())

    def test_a_face_in_a_picture_that_still_moves_has_no_head_position(self):
        # The camera reports where the head was sent; a long turn still moves in the frames after it "ended".
        faces = [Face(x=0.6, y=0.3, width=0.2, height=0.3, score=0.9, yaw_ratio=0.0)]
        watch = FaceWatch(clock=lambda: 4.0)
        sense = VisionSense(face_detector=lambda frame: list(faces), watch=watch, head=lambda: (-0.5, 0.0))
        base = checker()
        rng = np.random.default_rng(3)
        base = np.clip(base.astype(int) + rng.integers(-30, 30, base.shape), 0, 255).astype(np.uint8)
        heads = []
        panning = [(index * 0.25, np.roll(base, 6 * index, axis=1)) for index in range(8)]
        for ts, frame in panning:
            sense.process(ts, frame)
            heads.append(watch.latest(10.0).head)
        self.assertTrue(all(head is None for head in heads), "every face of the turning picture: direction unknown")
        for ts, frame in timeline(2.0, 4.0, panning[-1][1]):
            sense.process(ts, frame)
        self.assertEqual(watch.latest(10.0).head, (-0.5, 0.0), "once the picture is still, the face counts")


class AudioSenseTests(unittest.TestCase):
    def run_chunks(self, sense: AudioSense, levels: List[float], start: float = 0.0, gate: Optional[str] = None):
        events: List[Event] = []
        for index, rms in enumerate(levels):
            events.extend(sense.process(start + index * 0.03, rms, gate))
        return events

    def test_loud_noise_needs_two_chunks_well_above_the_floor(self):
        sense = AudioSense()
        self.assertEqual(self.run_chunks(sense, [0.001] * 30 + [0.5] + [0.001] * 5), [])
        events = self.run_chunks(sense, [0.5, 0.5, 0.001], start=2.0)
        self.assertEqual([event.kind for event in events], ["loud_noise"])
        self.assertAlmostEqual(events[0].ts, 2.03)

    def test_voice_activity_after_300_ms_of_sustained_energy_once(self):
        sense = AudioSense()
        self.run_chunks(sense, [0.001] * 30)
        events = self.run_chunks(sense, [0.02] * 30, start=1.0)
        self.assertEqual([event.kind for event in events], ["voice_activity"])
        self.assertTrue(1.3 <= events[0].ts <= 1.35)

    def test_own_speech_and_its_echo_tail_are_ignored(self):
        sense = AudioSense()
        self.run_chunks(sense, [0.001] * 30)
        self.assertEqual(self.run_chunks(sense, [0.5] * 20, start=1.0, gate="speaking"), [])
        self.assertEqual(self.run_chunks(sense, [0.5] * 5, start=1.6), [], "echo tail")
        self.assertEqual([e.kind for e in self.run_chunks(sense, [0.5] * 3, start=2.0)], ["loud_noise"])
        sense.reset_baseline()
        self.assertIsNone(sense.floor)
        self.assertEqual(self.run_chunks(sense, [0.5] * 3, start=5.0), [], "the first chunk after a reset is the new floor")


# ---------------------------------------------------------------------------
# Mood


class MoodTests(unittest.TestCase):
    def test_decay_moves_toward_the_baselines(self):
        calm = decay(MoodState(arousal=1.0), AROUSAL_AWAKE[1], sleeping=False, night=False)
        self.assertAlmostEqual(calm.arousal, 0.1 + 0.9 / 2.718281828, places=3)
        bored = decay(MoodState(boredom=0.0), 1200.0, sleeping=False, night=False)
        self.assertAlmostEqual(bored.boredom, 1 - 1 / 2.718281828, places=3)
        rested = decay(MoodState(energy=0.2, boredom=0.9), 3600.0, sleeping=True, night=True)
        self.assertGreater(rested.energy, 0.65)
        self.assertLess(rested.boredom, 0.1)
        night = decay(MoodState(energy=0.8), 3600.0, sleeping=False, night=True)
        day = decay(MoodState(energy=0.8), 3600.0, sleeping=False, night=False)
        self.assertLess(night.energy, day.energy)

    def test_impulses_are_clamped_and_unknown_events_change_nothing(self):
        state = impulse(MoodState(social=0.9, boredom=0.1), "person_arrived")
        self.assertEqual((state.social, state.boredom), (1.0, 0.0))
        self.assertEqual(impulse(state, "motion_stop"), state)

    def test_mood_uses_the_injected_time(self):
        mood = Mood(100.0, MoodState(arousal=1.0))
        self.assertEqual(mood.advance(90.0, sleeping=False, night=False).arousal, 1.0)
        self.assertLess(mood.advance(120.0, sleeping=False, night=False).arousal, 0.5)
        self.assertEqual(mood.spend(5.0).energy, 0.0)


# ---------------------------------------------------------------------------
# Rules


class RuleValidationTests(PetTestCase):
    def test_packaged_rules_load_for_every_persona_and_language(self):
        for persona in ("kawaii", "buddy", "serious"):
            for language in ("en", "es"):
                rules = load_rules(self.config(persona=persona, language=language))
                self.assertTrue(rules.rules)
                self.assertIn("hatch", rules.sequences)

    def test_without_idle_life_a_lively_persona_reacts_but_does_not_fidget(self):
        full = load_rules(self.config(persona="kawaii"))
        still = load_rules(self.config(persona="kawaii"), idle_life=False)
        self.assertTrue(any(rule.kind == "ambient" for rule in full.rules))
        self.assertEqual([rule.name for rule in still.rules if rule.kind == "ambient"], [])
        self.assertIn("idle-chirp", still.disabled)
        self.assertNotIn("idle-chirp", full.disabled)
        # Its reactions and its own style stay.
        self.assertTrue(still.lively)
        self.assertEqual(still.rule("startle").kind, "lively")
        self.assertEqual(still.rule("greet").actions, full.rule("greet").actions)

    def test_errors_name_the_rule_and_the_problem(self):
        cases = [
            ({"name": "x", "on": "lens_blocked", "actions": [{"sound": "chirp"}], "colour": 1}, "'x' has unknown keys: colour"),
            ({"name": "x", "on": "lens_bloked", "actions": [{"sound": "chirp"}]}, "'x': unknown trigger lens_bloked"),
            ({"name": "x", "on": "tick", "actions": [{"gesture": "moonwalk"}]}, "unknown gesture 'moonwalk'"),
            ({"name": "x", "on": "tick", "actions": [{"gesture": "look-behind"}]}, "does not return the head home"),
            ({"name": "x", "on": "tick", "actions": [{"sound": "moo"}]}, "unknown sound 'moo'"),
            ({"name": "x", "on": "tick", "actions": [{"express": "grumpy"}]}, "emotion 'grumpy' does not exist for persona"),
            ({"name": "x", "on": "tick", "actions": [{"phrase": "nope"}]}, "phrase 'nope' does not exist"),
            ({"name": "x", "on": "tick", "actions": [{"sleep": True}, {"sound": "snore"}]}, "sleep must be the last step"),
            ({"name": "x", "on": "tick", "actions": [{"wake": True}]}, "a wake step needs states"),
            (
                {
                    "name": "x",
                    "on": "tick",
                    "states": ["sleeping"],
                    "actions": [{"wake": True, "only": "lively"}, {"set_state": "idle"}],
                },
                "a wake step cannot have 'only'",
            ),
            (
                {"name": "x", "on": "tick", "actions": [{"sound": "yawn"}, {"sleep": True, "only": "calm"}]},
                "a sleep step cannot have 'only'",
            ),
            ({"name": "x", "on": "tick", "actions": [{"say": "Hi {master}"}]}, "unknown placeholder {master}"),
            ({"name": "x", "on": "tick", "actions": [{"wait": 0}]}, "wait must be a number in \\(0"),
            # json.loads accepts NaN; it would pass every range check and busy-loop the worker.
            ({"name": "x", "on": "tick", "actions": [{"wait": json.loads("NaN")}]}, "wait must be a number in \\(0"),
            (
                {"name": "x", "on": "tick", "actions": [{"wait_until_not": "dark", "timeout": float("nan")}]},
                "timeout must be a number",
            ),
            ({"name": "x", "on": "tick", "cooldown_s": float("nan"), "actions": [{"sound": "chirp"}]}, "cooldown_s"),
            ({"name": "x", "on": "tick", "actions": [{"sound": "chirp", "phrase": "hello"}]}, "exactly one action"),
            ({"name": "x", "on": "tick", "when": {"match": {"side": "left"}}, "actions": [{"sound": "chirp"}]}, "tick rules"),
            ({"name": "x", "on": "tick", "when": {"time": "25:00-07:00"}, "actions": [{"sound": "chirp"}]}, "07:00-11:00"),
            ({"name": "x", "on": "tick", "when": {"min": {"joy": 1}}, "actions": [{"sound": "chirp"}]}, "unknown keys: joy"),
            ({"name": "x", "on": "tick", "priority": 101, "actions": [{"sound": "chirp"}]}, "priority must be an integer"),
            ({"name": "Bad Name", "on": "tick", "actions": [{"sound": "chirp"}]}, "lowercase words joined by dashes"),
        ]
        for raw, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ConfigError, message):
                    build([raw])

    def test_duplicates_and_unknown_persona_settings_are_rejected(self):
        rule = {"name": "x", "on": "tick", "actions": [{"sound": "chirp"}]}
        with self.assertRaisesRegex(ConfigError, "duplicated: x"):
            build([rule, rule])
        with self.assertRaisesRegex(ConfigError, "behaviors.disabled names unknown rules: y"):
            build([rule], disabled=["y"])
        with self.assertRaisesRegex(ConfigError, "behaviors.weights names unknown rules: y"):
            build([rule], weights={"y": 2.0})

    def test_style_tags_select_steps_and_calm_personas_drop_lively_rules(self):
        rules = [
            {"name": "grumble", "on": "lens_blocked", "actions": [{"express": "annoyed", "only": "lively"}, {"phrase": "hello"}]},
            {"name": "jump", "on": "loud_noise", "kind": "lively", "actions": [{"express": "annoyed"}]},
            {"name": "idle", "on": "tick", "kind": "ambient", "actions": [{"sound": "chirp"}]},
        ]
        calm = build(rules, lively=False, emotions={"agree": Emotion("agree", "yes", "ack", "")})
        self.assertEqual([rule.name for rule in calm.rules], ["grumble"])
        self.assertEqual([step.as_dict() for step in calm.rule("grumble").actions], [{"phrase": "hello"}])
        self.assertEqual(calm.disabled, ("idle", "jump"))
        with self.assertRaisesRegex(ConfigError, "no actions left for persona"):
            build([{"name": "only-lively", "on": "tick", "actions": [{"sound": "chirp", "only": "lively"}]}], lively=False)

    def test_express_steps_check_the_gesture_and_sound_of_the_emotion(self):
        rule = [{"name": "x", "on": "tick", "actions": [{"express": "annoyed"}]}]
        cases = [
            (("nooo", "grumble"), "uses unknown gesture 'nooo'"),
            (("no", "phew"), "uses unknown sound 'phew'"),
            (("fall-asleep", "yawn"), "uses 'fall-asleep', which leaves the head displaced"),
            (("look-behind", "grumble"), "uses gesture 'look-behind', which does not return the head home"),
        ]
        for (gesture, sound), message in cases:
            emotions = {**KAWAII_EMOTIONS, "annoyed": Emotion("annoyed", gesture, sound, "")}
            with self.subTest(message=message):
                with self.assertRaisesRegex(ConfigError, "rule 'x': emotion 'annoyed' of persona 'kawaii' " + message):
                    build(rule, emotions=emotions)
        emotions = {**KAWAII_EMOTIONS, "happy": Emotion("happy", "wake-up", "happy", "")}
        with self.assertRaisesRegex(ConfigError, "sequence 'hatch': emotion 'happy' .* leaves the head displaced"):
            build([], sequences={"hatch": [{"express": "happy"}]}, emotions=emotions)

    def test_a_retuned_gesture_that_no_longer_returns_home_is_rejected_in_emotions_too(self):
        gestures = {"shy": {"steps": [{"pan": 0.25, "tilt": -0.2, "seconds": 1.0}]}}
        (self.home / "gestures.json").write_text(json.dumps(gestures), encoding="utf-8")
        with self.assertRaisesRegex(
            ConfigError, "'shy-face': emotion 'shy' of persona 'kawaii' uses gesture 'shy', which does not"
        ):
            load_rules(self.config())

    def test_sequences_must_bring_the_head_home(self):
        cases = [
            ([{"gesture": "fall-asleep"}, {"sound": "chirp"}], True, "ends with the head down"),
            ([{"gesture": "wake-up"}, {"sound": "chirp"}], True, "has a wake-up without a fall-asleep before it"),
            ([{"gesture": "fall-asleep"}, {"gesture": "fall-asleep"}, {"gesture": "wake-up"}], True, "has a second fall-asleep"),
            ([{"gesture": "fall-asleep"}, {"gesture": "wake-up", "only": "lively"}], False, "ends with the head down"),
        ]
        for steps, lively, message in cases:
            with self.subTest(message=message, lively=lively):
                with self.assertRaisesRegex(ConfigError, f"sequence 'hatch' \\(persona 'kawaii'\\) {message}"):
                    build([], sequences={"hatch": steps}, lively=lively)
        balanced = build([], sequences={"hatch": [{"gesture": "fall-asleep"}, {"wait": 1}, {"gesture": "wake-up"}]})
        self.assertEqual(len(balanced.sequence("hatch")), 3)

    def test_the_behaviors_readme_names_real_commands(self):
        readme = json.loads(paths.data_file("behaviors.json").read_text(encoding="utf-8"))["_README"]
        self.assertEqual(re.findall(r"'people ([a-z-]+) NAME --role owner'", readme), ["add"])
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            main(["people", "add", "--help"])
        self.assertEqual(raised.exception.code, 0)

    def test_serious_persona_keeps_only_responsive_rules(self):
        rules = load_rules(self.config(persona="serious"))
        self.assertTrue(all(rule.kind == "responsive" for rule in rules.rules))
        self.assertEqual([step.as_dict() for step in rules.rule("lens-blocked").actions], [{"phrase": "cant-see"}])
        self.assertIn("greet", [rule.name for rule in rules.rules])
        self.assertNotIn("startle", [rule.name for rule in rules.rules])

    def test_persona_behaviors_disable_rules_and_weight_probabilities(self):
        self.assertAlmostEqual(load_rules(self.config(persona="buddy")).rule("idle-chirp").when.probability, 0.2)
        folder = self.home / "personas" / "kawaii"
        shutil.copytree(load_persona("kawaii").folder, folder)
        meta = json.loads((folder / "persona.json").read_text(encoding="utf-8"))
        meta["behaviors"] = {"disabled": ["startle"], "weights": {"idle-chirp": 3.0, "idle-listen": 10.0}}
        (folder / "persona.json").write_text(json.dumps(meta), encoding="utf-8")
        rules = load_rules(self.config())
        names = [rule.name for rule in rules.rules]
        self.assertNotIn("startle", names)
        self.assertIn("startle", rules.disabled)
        self.assertAlmostEqual(rules.rule("idle-chirp").when.probability, 0.3)
        self.assertEqual(rules.rule("idle-listen").when.probability, 1.0, "weights are capped at probability 1")
        meta["behaviors"] = {"disabled": ["startle"], "mute": True}
        (folder / "persona.json").write_text(json.dumps(meta), encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "unknown keys: mute"):
            load_rules(self.config())

    def test_a_behaviors_file_in_the_home_replaces_rules_by_name(self):
        override = {
            "rules": [
                {"name": "greet", "on": "person_arrived", "priority": 70, "actions": [{"sound": "hello"}]},
                {"name": "purr", "on": "face_close", "actions": [{"sound": "love"}]},
            ]
        }
        (self.home / "behaviors.json").write_text(json.dumps(override), encoding="utf-8")
        rules = load_rules(self.config())
        self.assertEqual([step.as_dict() for step in rules.rule("greet").actions], [{"sound": "hello"}])
        self.assertIn("purr", [rule.name for rule in rules.rules])
        self.assertEqual(rules.sources[-1], str(self.home / "behaviors.json"))


class TimeWindowTests(unittest.TestCase):
    def test_windows_may_wrap_midnight(self):
        self.assertTrue(time_in_window(23 * 60 + 30, QUIET))
        self.assertTrue(time_in_window(0, QUIET))
        self.assertTrue(time_in_window(6 * 60 + 59, QUIET))
        self.assertFalse(time_in_window(7 * 60, QUIET))
        self.assertFalse(time_in_window(12 * 60, QUIET))
        self.assertTrue(time_in_window(9 * 60, (9 * 60, 17 * 60)))
        self.assertFalse(time_in_window(17 * 60, (9 * 60, 17 * 60)))
        self.assertFalse(time_in_window(9 * 60, None))


class ArbiterTests(PetTestCase):
    def situation(self, now: float = 100.0, **changes: Any) -> Situation:
        values: Dict[str, Any] = {
            "now": now,
            "state": "idle",
            "state_since": 0.0,
            "conditions": {},
            "condition_since": {},
            "mood": MoodState(),
            "minute_of_day": 15 * 60,
            "quiet": False,
        }
        values.update(changes)
        return Situation(**values)

    def test_priority_then_cooldown(self):
        rules = build(
            [
                {"name": "high", "on": "loud_noise", "priority": 80, "cooldown_s": 10, "actions": [{"sound": "surprised"}]},
                {"name": "low", "on": "loud_noise", "priority": 50, "actions": [{"sound": "curious"}]},
            ]
        )
        arbiter = Arbiter(rules.rules, __import__("random").Random(1))
        first = arbiter.choose("loud_noise", self.situation(100.0))
        self.assertEqual(first.name, "high")
        self.assertEqual(arbiter.arm(first, 100.0), 10.0)
        self.assertEqual(arbiter.choose("loud_noise", self.situation(105.0)).name, "low")
        self.assertEqual(arbiter.choose("loud_noise", self.situation(110.0)).name, "high")
        self.assertIsNone(arbiter.choose("loud_noise", self.situation(110.0), above_priority=80))
        self.assertIsNone(arbiter.choose("voice_activity", self.situation(110.0)))

    def test_probability_rolls_are_reproducible_with_a_seed(self):
        import random

        rules = build([{"name": "maybe", "on": "tick", "when": {"probability": 0.5}, "actions": [{"sound": "chirp"}]}])

        def rolls(seed: int) -> List[bool]:
            arbiter = Arbiter(rules.rules, random.Random(seed))
            return [arbiter.choose("tick", self.situation()) is not None for _ in range(60)]

        self.assertEqual(rolls(42), rolls(42))
        self.assertTrue(10 < sum(rolls(42)) < 50)
        self.assertNotEqual(rolls(42), rolls(43))

    def test_cooldown_ranges_and_shared_groups(self):
        import random

        rules = build(
            [
                {"name": "a", "on": "tick", "cooldown_s": [30, 120], "cooldown_group": "idle", "actions": [{"sound": "chirp"}]},
                {"name": "b", "on": "tick", "cooldown_group": "idle", "actions": [{"sound": "tick"}]},
            ]
        )
        arbiter = Arbiter(rules.rules, random.Random(3))
        rule = arbiter.choose("tick", self.situation())
        duration = arbiter.arm(rules.rule("a"), 100.0)
        self.assertIsNotNone(rule)
        self.assertTrue(30 <= duration <= 120)
        self.assertIsNone(arbiter.choose("tick", self.situation(100.0 + duration - 1)), "the group shares one cooldown")

    def test_guards(self):
        rules = build(
            [
                {
                    "name": "nap",
                    "on": "tick",
                    "kind": "ambient",
                    "when": {"min": {"boredom": 0.9}, "conditions": {"dark": True}, "min_duration": 60, "time": "13:00-17:00"},
                    "actions": [{"sound": "yawn"}],
                },
                {"name": "peek", "on": "motion_edge", "when": {"match": {"side": "left"}}, "actions": [{"sound": "curious"}]},
            ]
        )
        nap, peek = rules.rule("nap"), rules.rule("peek")
        good = {"mood": MoodState(boredom=0.95), "conditions": {"dark": True}, "condition_since": {"dark": 30.0}}
        self.assertTrue(rule_applies(nap, self.situation(100.0, **good)))
        self.assertFalse(rule_applies(nap, self.situation(80.0, **good)), "dark for only 50 s")
        self.assertFalse(rule_applies(nap, self.situation(100.0, **{**good, "mood": MoodState(boredom=0.5)})))
        self.assertFalse(rule_applies(nap, self.situation(100.0, **{**good, "minute_of_day": 18 * 60})))
        self.assertFalse(rule_applies(nap, self.situation(100.0, **{**good, "quiet": True})), "no idle life in quiet hours")
        self.assertFalse(rule_applies(nap, self.situation(100.0, **{**good, "state": "sleeping"})))
        left = Event("motion_edge", 1.0, {"side": "left"})
        self.assertTrue(rule_applies(peek, self.situation(event=left)))
        self.assertFalse(rule_applies(peek, self.situation(event=Event("motion_edge", 1.0, {"side": "right"}))))


# ---------------------------------------------------------------------------
# Engine


class MotionBudgetTests(unittest.TestCase):
    def test_rolling_hour_and_a_smaller_share_for_idle_life(self):
        budget = MotionBudget(2)
        self.assertTrue(budget.take(0.0))
        self.assertTrue(budget.take(10.0))
        self.assertFalse(budget.take(20.0))
        self.assertTrue(budget.take(3600.0))
        self.assertEqual(budget.used(3600.0), 2)
        shared = MotionBudget(3)
        limit = int(3 * AMBIENT_MOTION_SHARE)
        self.assertTrue(shared.take(0.0, limit) and shared.take(1.0, limit))
        self.assertFalse(shared.take(2.0, limit))
        self.assertTrue(shared.take(2.0))
        with self.assertRaisesRegex(ConfigError, "OPTICNERVE_PET_MAX_MOVES_PER_HOUR"):
            MotionBudget(-1)

    def test_the_moves_left_and_when_the_next_one_comes_back(self):
        budget = MotionBudget(3)
        self.assertEqual(budget.left(0.0), (3, None))
        for at in (0.0, 100.0, 200.0):
            budget.take(at)
        self.assertEqual(budget.left(300.0), (0, 3300.0), "the oldest move leaves the hour at 3600 s")
        self.assertEqual(budget.left(3650.0), (1, None))
        # Idle life's share (2 of 3) is spent by two moves: one comes back when the oldest leaves the hour.
        shared = MotionBudget(3)
        for at in (0.0, 100.0):
            shared.take(at)
        self.assertEqual(shared.left(200.0, 2), (0, 3400.0))
        self.assertEqual(shared.left(200.0), (1, None))
        shared.take(200.0)  # a reaction may still move: the share now waits for the second oldest
        self.assertEqual(shared.left(300.0, 2), (0, 3400.0))
        self.assertEqual(MotionBudget(0).left(0.0), (0, None), "no budget: never")


class EngineTests(PetTestCase):
    def test_a_day_in_the_life(self):
        names = {
            "lens-blocked",
            "lens-cleared",
            "greet",
            "greet-morning",
            "startle",
            "sleep-dark",
            "wake-event",
            "wake-requested",
        }
        engine, body, clock, _, records = self.engine(names=names)
        self.fire(engine, clock, "lens_blocked")
        self.assertEqual(
            body_actions(body), [("express", "annoyed"), ("phrase", "cant-see"), ("sound", "hmph"), ("gesture", "sulk")]
        )
        del body.actions[:]
        self.fire(engine, clock, "lens_clear")
        self.assertEqual(body_actions(body), [("express", "relieved"), ("phrase", "finally")])
        del body.actions[:]

        enroll_owner("Ada")
        clock.advance(10)
        self.fire(engine, clock, "person_arrived")
        self.assertEqual(body_actions(body), [("gesture", "greet"), ("phrase", "hello"), ("say", "Ada!")])
        self.assertEqual(engine.state, "attentive")
        clock.advance(91)
        self.tick(engine)
        self.assertEqual(engine.state, "idle")
        del body.actions[:]

        self.fire(engine, clock, "dark")
        clock.advance(299)
        self.tick(engine)
        self.assertEqual(engine.state, "idle", "dark for 299 s is not long enough")
        clock.advance(1)
        self.tick(engine)
        self.assertEqual(body_actions(body), [("sound", "yawn"), ("phrase", "good-night"), ("gesture", "fall-asleep")])
        self.assertEqual((engine.state, engine.head_down), ("sleeping", True))
        del body.actions[:]

        self.fire(engine, clock, "loud_noise")
        self.assertEqual(body_actions(body), [("gesture", "wake-up"), ("gesture", "stretch"), ("phrase", "hello")])
        self.assertEqual((engine.state, engine.head_down), ("idle", False))
        states = [record["state"] for record in records if record["type"] == "state"]
        self.assertEqual(states, ["attentive", "idle", "sleeping", "idle"])
        self.assertEqual(
            behaviors(records), ["lens-blocked", "lens-cleared", "greet", "sleep-dark", "wake-event"], "startle never fired"
        )

    def test_morning_greeting_and_calm_persona(self):
        engine, body, clock, _, records = self.engine(
            names={"greet", "greet-morning"}, wall=datetime(2026, 10, 25, 8, 0, tzinfo=timezone.utc)
        )
        self.fire(engine, clock, "person_arrived")
        self.assertEqual(body_actions(body), [("gesture", "greet"), ("phrase", "good-morning")])
        self.assertIn(("say", "owner_name_unknown"), skips(records))

        serious = self.config(persona="serious")
        engine, body, clock, _, _ = self.engine(serious, names={"lens-blocked", "greet"})
        self.fire(engine, clock, "lens_blocked")
        self.fire(engine, clock, "person_arrived")
        self.assertEqual(body_actions(body), [("phrase", "cant-see"), ("express", "attentive"), ("phrase", "hello")])

    def test_quiet_hours_mute_sounds_skip_idle_life_and_prefer_sleep(self):
        engine, body, clock, wall, records = self.engine(self.config(quiet_hours=QUIET), wall=NIGHT)
        self.fire(engine, clock, "person_arrived")
        self.assertEqual(body_actions(body), [("gesture", "greet")])
        self.assertIn(("phrase", "quiet_hours"), skips(records))
        for _ in range(300):
            clock.advance(1.0)
            self.tick(engine)
        self.assertEqual(engine.state, "sleeping")
        self.assertEqual(body_actions(body), [("gesture", "greet"), ("gesture", "fall-asleep")])
        self.assertEqual(behaviors(records), ["greet", "sleep-quiet-hours"])
        wall.value = datetime(2026, 10, 26, 6, 59, tzinfo=timezone.utc)
        self.fire(engine, clock, "loud_noise")
        self.assertEqual(engine.state, "sleeping", "no waking by noise during quiet hours")

    def test_motion_budget_skips_moves_but_keeps_sounds(self):
        engine, body, clock, _, records = self.engine(self.config(pet_max_moves_per_hour=1), names={"lens-blocked"})
        self.fire(engine, clock, "lens_blocked")
        self.assertEqual(body_actions(body), [("express", "annoyed"), ("phrase", "cant-see"), ("sound", "hmph")])
        self.assertIn(("gesture", "motion_budget"), skips(records))
        del body.actions[:]
        clock.advance(20)
        self.fire(engine, clock, "lens_blocked")
        self.assertEqual(body_actions(body), [("sound", "grumble"), ("phrase", "cant-see"), ("sound", "hmph")])
        clock.advance(3600)
        del body.actions[:]
        self.fire(engine, clock, "lens_blocked")
        self.assertEqual(body_actions(body)[0], ("express", "annoyed"))
        self.assertEqual(engine.moves_last_hour(), 1)

    def test_wake_cooldown_and_head_posture(self):
        rules = build(
            NAP_RULES[:1]
            + [
                {
                    "name": "wake-event",
                    "on": "loud_noise",
                    "states": ["sleeping"],
                    "cooldown_s": 600,
                    "actions": [{"wake": True}, {"gesture": "wake-up"}],
                }
            ]
        )
        engine, body, clock, _, _ = self.engine(rules=rules)
        self.fire(engine, clock, "motion_start")
        self.fire(engine, clock, "loud_noise")
        self.assertEqual(engine.state, "idle")
        self.fire(engine, clock, "motion_start")
        clock.advance(300)
        self.fire(engine, clock, "loud_noise")
        self.assertEqual(engine.state, "sleeping", "never woken twice within the cooldown")
        clock.advance(300)
        self.fire(engine, clock, "loud_noise")
        self.assertEqual(engine.state, "idle")
        self.assertEqual([name for kind, name in body_actions(body)].count("wake-up"), 2)
        self.assertFalse(engine.head_down)

    def test_a_higher_priority_rule_preempts_between_steps(self):
        rules = build(
            [
                {
                    "name": "slow",
                    "on": "motion_start",
                    "priority": 50,
                    "actions": [{"sound": "chirp"}, {"wait": 5}, {"sound": "tick"}],
                },
                {"name": "minor", "on": "voice_activity", "priority": 10, "actions": [{"sound": "listening"}]},
                {"name": "urgent", "on": "loud_noise", "priority": 80, "actions": [{"sound": "surprised"}]},
            ]
        )
        engine, body, clock, _, records = self.engine(rules=rules, time_scale=1.0)
        engine.handle(Event("motion_start", clock(), {}))
        deadline = time.monotonic() + 5
        while not body.actions and time.monotonic() < deadline:
            time.sleep(0.01)
        engine.handle(Event("voice_activity", clock(), {}))
        engine.handle(Event("loud_noise", clock(), {}))
        self.assertTrue(engine.wait_until_idle(5))
        self.assertEqual(body_actions(body), [("sound", "chirp"), ("sound", "surprised")])
        ends = {record["rule"]: record["outcome"] for record in records if record["type"] == "behavior_end"}
        self.assertEqual(ends, {"slow": "preempted", "urgent": "done"})

    def test_pause_raises_the_head_and_blocks_rules_until_resume(self):
        engine, body, clock, _, _ = self.engine(
            rules=build(NAP_RULES + [{"name": "jump", "on": "loud_noise", "actions": [{"sound": "surprised"}]}])
        )
        self.fire(engine, clock, "motion_start")
        self.assertTrue(engine.head_down)
        acknowledged = []
        engine.pause(on_paused=lambda: acknowledged.append((engine.state, engine.head_down)))
        self.assertEqual(acknowledged, [("paused", True)], "audio can start before the sleeping head rises")
        self.assertEqual((engine.state, engine.head_down), ("paused", False))
        self.assertFalse(engine.unpaused_since(clock() - 4))
        self.fire(engine, clock, "loud_noise")
        self.assertNotIn(("sound", "surprised"), body_actions(body))
        engine.resume()
        self.assertEqual(engine.state, "idle")
        self.assertFalse(engine.unpaused_since(clock() - 4))
        self.assertTrue(engine.unpaused_since(clock()))
        self.fire(engine, clock, "loud_noise")
        self.assertEqual(body_actions(body)[-1], ("sound", "surprised"))
        with self.assertRaisesRegex(RuntimeError, "not paused"):
            engine.resume()

    def test_someone_talking_during_the_good_night_line_keeps_the_pet_paused_not_asleep(self):
        config = self.config()
        line = threading.Event()
        waiting = threading.Event()

        class GoodNight(RecordingBody):
            def speaking(self) -> bool:
                waiting.set()  # only the sleep step asks: it waits for the good-night line
                return not line.is_set()

        engine, _, clock, _, _ = self.engine(config, rules=build(NAP_RULES), body=GoodNight(config, time_scale=0.0))
        engine.handle(Event("motion_start", clock(), {}))
        self.assertTrue(waiting.wait(5), "the sleep step reached the good-night line")
        talking = threading.Thread(target=engine.pause)
        talking.start()
        self.wait_for(lambda: engine.state == "paused")
        line.set()  # pause() stops the speaker: the good-night line ends
        talking.join(5)
        self.assertEqual(engine.state, "paused", "the sleep step no longer overwrites the conversation's pause")
        engine.resume()
        self.assertEqual(engine.state, "idle")

    def test_idle_life_is_reproducible_with_a_seed(self):
        def run(seed: int) -> List[Tuple[str, str]]:
            engine, body, clock, _, records = self.engine(seed=seed)
            for _ in range(900):
                clock.advance(1.0)
                self.tick(engine)
            fired = behaviors(records)
            self.assertTrue(fired)
            self.assertTrue(
                set(fired) <= {"idle-listen", "idle-chirp", "idle-bored", "idle-periscope", "idle-look-around", "sneeze"}
            )
            self.assertTrue(len(fired) <= 900 / 30 + 1, "idle life waits 30-120 s between moments")
            return body_actions(body)

        self.assertEqual(run(11), run(11))

    def test_privacy_sleep_releases_the_camera_and_wakes_only_on_request_or_morning(self):
        calls: List[bool] = []
        sense = FakeSense(owns_stream=True)
        config = self.config(quiet_hours=QUIET)
        engine, body, clock, wall, records = self.engine(
            config, rules=build(NAP_RULES), wall=NIGHT, senses=[sense], privacy_sleep=True, set_privacy=calls.append
        )
        self.fire(engine, clock, "motion_start")
        self.assertEqual((engine.state, engine.privacy_on, calls, sense.released), ("sleeping", True, [True], 1))
        self.fire(engine, clock, "wake_request", source="test")
        self.assertEqual((engine.state, engine.privacy_on, calls), ("idle", False, [True, False]))
        deadline = time.monotonic() + 5
        while sense.runs == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(sense.runs, 1, "the senses restart after privacy mode")
        self.assertEqual(body_actions(body), [("gesture", "fall-asleep"), ("gesture", "wake-up")])

        self.fire(engine, clock, "motion_start")
        self.assertTrue(engine.privacy_on)
        wall.value = datetime(2026, 10, 26, 7, 5, tzinfo=timezone.utc)
        self.tick(engine)
        self.assertEqual((engine.state, engine.privacy_on, calls[-1]), ("sleeping", False, False))
        self.assertIn("privacy_schedule", [record["type"] for record in records])

    def test_waking_from_privacy_sleep_is_not_undone_while_the_camera_resumes(self):
        calls: List[bool] = []
        sense = FakeSense(owns_stream=True)
        engine, body, clock, _, records = self.engine(
            self.config(quiet_hours=QUIET),
            rules=build(NAP_RULES),
            wall=NIGHT,
            senses=[sense],
            privacy_sleep=True,
            set_privacy=calls.append,
            time_scale=0.5,
        )
        self.fire(engine, clock, "motion_start")
        self.assertEqual((engine.state, calls), ("sleeping", [True]))
        engine.handle(Event("wake_request", clock(), {"source": "test"}))
        # Privacy mode is off and the wake step now waits for the camera to stream again: a tick meanwhile
        # must not see a sleeping pet without privacy (and switch it back on).
        self.wait_for(lambda: any(record["type"] == "privacy" and not record["enabled"] for record in records))
        engine.tick()
        self.assertTrue(engine.wait_until_idle(5))
        self.assertEqual((engine.state, engine.privacy_on, calls), ("idle", False, [True, False]))
        self.wait_for(lambda: sense.runs == 1)
        self.assertEqual(body_actions(body), [("gesture", "fall-asleep"), ("gesture", "wake-up")])

    @unittest.skipUnless(signal.getsignal(signal.SIGINT) is signal.default_int_handler, "needs Python's Ctrl-C handler")
    def test_ctrl_c_during_shutdown_lets_the_move_finish_and_still_restores(self):
        calls: List[bool] = []
        config = self.config(quiet_hours=QUIET)
        body = BlockingGestureBody(config, "yes")
        dream = {"name": "dream", "on": "loud_noise", "states": ["sleeping"], "actions": [{"gesture": "yes"}]}
        engine, _, clock, _, records = self.engine(
            config,
            rules=build(NAP_RULES[:1] + [dream]),
            wall=NIGHT,
            body=body,
            senses=[FakeSense()],
            privacy_sleep=True,
            set_privacy=calls.append,
        )
        self.fire(engine, clock, "motion_start")
        self.assertEqual((engine.state, engine.privacy_on, engine.head_down), ("sleeping", True, True))
        engine.handle(Event("loud_noise", clock(), {}))
        self.assertTrue(body.started.wait(5))
        workers = [thread for thread in threading.enumerate() if thread.name == "tapo-pet-worker"]
        self.assertTrue(workers and not any(thread.daemon for thread in workers), "process exit must wait for a move")

        def stopping() -> bool:
            return any(record["type"] == "stopping" for record in records)

        with ctrl_c_while_main_waits(stopping) as pressed:

            def finish_the_move_later() -> None:
                deadline = time.monotonic() + 5
                while not pressed and time.monotonic() < deadline:
                    time.sleep(0.01)
                time.sleep(0.3)  # the move goes on after the press; an unshielded close() would be gone by now
                body.release.set()

            releaser = threading.Thread(target=finish_the_move_later)
            releaser.start()
            try:
                engine.close()
            except KeyboardInterrupt:
                self.fail("a second Ctrl-C escaped close()")
            finally:
                body.release.set()
                releaser.join()
        self.assertEqual(len(pressed), 1, "Ctrl-C was pressed while close() waited")
        self.assertEqual([record["rule"] for record in records if record["type"] == "stopping"], ["dream"])
        self.assertEqual(body_actions(body)[-2:], [("gesture", "yes"), ("gesture", "wake-up")])
        self.assertEqual((engine.privacy_on, engine.head_down, calls), (False, False, [True, False]))

    def test_shutdown_raises_the_head_even_when_privacy_mode_cannot_be_switched_off(self):
        def set_privacy(enabled: bool) -> None:
            if not enabled:
                raise RuntimeError("camera unreachable")

        engine, body, clock, _, _ = self.engine(
            self.config(quiet_hours=QUIET),
            rules=build(NAP_RULES),
            wall=NIGHT,
            senses=[FakeSense()],
            privacy_sleep=True,
            set_privacy=set_privacy,
        )
        self.fire(engine, clock, "motion_start")
        self.assertEqual((engine.privacy_on, engine.head_down), (True, True))
        with self.assertRaisesRegex(RuntimeError, "camera unreachable"):
            engine.close()
        self.assertEqual((body_actions(body)[-1], engine.head_down), (("gesture", "wake-up"), False))

    def test_people_moving_keep_the_pet_awake_in_quiet_hours(self):
        engine, _, clock, _, records = self.engine(
            self.config(quiet_hours=QUIET), names={"greet", "sleep-quiet-hours"}, wall=NIGHT
        )
        self.fire(engine, clock, "person_arrived")
        self.fire(engine, clock, "motion_start")
        for _ in range(300):
            clock.advance(1.0)
            self.tick(engine)
        self.assertEqual(engine.state, "idle", "awake while someone moves around")
        self.fire(engine, clock, "motion_stop")
        for _ in range(119):
            clock.advance(1.0)
            self.tick(engine)
        self.assertEqual(engine.state, "idle")
        clock.advance(1.0)
        self.tick(engine)
        self.assertEqual(engine.state, "sleeping", "two minutes without motion")
        self.assertEqual(behaviors(records), ["greet", "sleep-quiet-hours"])

    def test_privacy_sleep_logs_in_once_at_startup(self):
        class FakeTapo:
            def __init__(self) -> None:
                self.calls: List[Any] = []

            def getPrivacyMode(self) -> Dict[str, str]:
                self.calls.append("get")
                return {"enabled": "off"}

            def setPrivacyMode(self, enabled: bool) -> None:
                self.calls.append(("set", enabled))

        def failed_login(config: Config, auth: str) -> Any:
            raise RuntimeError(f"Tapo native login failed with auth '{auth}': wrong password")

        tapo = FakeTapo()
        logins: List[str] = []
        with temp_home({**CAMERA_ENV, "OPTICNERVE_CLOUD_PASSWORD": "cloud-pass"}):
            config = self.config(quiet_hours=QUIET)
            rules = load_rules(config)
            with patch("opticnerve.tapo_native.native_client", lambda _, auth: logins.append(auth) or tapo):
                PetEngine(config, RecordingBody(config), rules, privacy_sleep=True).close()
            self.assertEqual((logins, tapo.calls), (["admin-cloud"], ["get"]), "one read-only login, privacy untouched")
            with patch("opticnerve.tapo_native.native_client", failed_login):
                with self.assertRaisesRegex(RuntimeError, "Tapo native login failed with auth 'admin-cloud'"):
                    PetEngine(config, RecordingBody(config), rules, privacy_sleep=True)

    def test_voice_mode_renders_say_lines_at_startup(self):
        config = self.config(speech="voice")
        rules = build([{"name": "hi", "on": "person_arrived", "actions": [{"say": "{pet}!"}, {"say": "{owner}."}]}])
        rendered: List[str] = []
        with patch("opticnerve.voice.speech_audio", lambda _, text, voice=None: rendered.append(text)):
            self.engine(config, rules=rules)
            self.assertEqual(rendered, ["Mochi!"], "the {owner} line waits for an owner name")
            enroll_owner("Ada")
            self.engine(config, rules=rules)
            self.assertEqual(rendered, ["Mochi!", "Ada.", "Mochi!"])

        def out_of_quota(_: Config, text: str, voice: Optional[str] = None) -> Any:
            raise RuntimeError("ElevenLabs error 401: quota exceeded")

        with patch("opticnerve.voice.speech_audio", out_of_quota):
            with self.assertRaisesRegex(RuntimeError, "ElevenLabs error 401"):
                self.engine(config, rules=rules)

    def test_a_muted_body_needs_no_line_rendered(self):
        config = self.config(speech="voice")
        rules = build([{"name": "hi", "on": "person_arrived", "actions": [{"say": "{pet}!"}, {"phrase": "hello"}]}])
        with patch("opticnerve.voice.speech_audio", side_effect=AssertionError("rendered")):
            PetEngine(config, RecordingBody(config, muted=True), rules).close()

    def test_privacy_sleep_preconditions_fail_fast(self):
        with self.assertRaisesRegex(ConfigError, "Privacy sleep needs OPTICNERVE_QUIET_HOURS"):
            PetEngine(
                self.config(), RecordingBody(self.config()), load_rules(self.config()), privacy_sleep=True, set_privacy=print
            )
        config = self.config(quiet_hours=QUIET)
        with self.assertRaisesRegex(ConfigError, "own their streams; shared: audio"):
            PetEngine(
                config,
                RecordingBody(config),
                load_rules(config),
                privacy_sleep=True,
                set_privacy=print,
                senses=[FakeSense("audio", owns_stream=False)],
            )
        with temp_home(CAMERA_ENV):
            config = self.config(quiet_hours=QUIET)
            with self.assertRaisesRegex(ConfigError, "OPTICNERVE_CLOUD_PASSWORD"):
                PetEngine(config, RecordingBody(config), load_rules(config), privacy_sleep=True)

    def test_a_wake_request_file_reaches_the_engine(self):
        path = wake_request_file("")
        engine, body, clock, _, _ = self.engine(rules=build(NAP_RULES), wake_request_file=path)
        self.fire(engine, clock, "motion_start")
        path.write_text("{}", encoding="utf-8")
        self.tick(engine)
        self.assertFalse(path.exists())
        self.assertEqual(engine.state, "idle")
        self.assertEqual(body_actions(body)[-2:], [("gesture", "wake-up"), ("phrase", "hello")])

    def test_run_with_scripted_senses_until_the_inputs_end(self):
        events = (Event("lens_blocked", 0.0, {}), Event("lens_clear", 0.0, {}))
        config = self.config()
        body = RecordingBody(config, time_scale=0.0)
        records: List[Dict[str, Any]] = []
        engine = PetEngine(
            config,
            body,
            only_rules(load_rules(config), {"lens-blocked", "lens-cleared"}),
            seed=1,
            senses=[FakeSense("vision", events, ends=True)],
            log=records.append,
            time_scale=0.0,
            tick_seconds=0.05,
        )
        summary = engine.run(duration=10)
        self.assertEqual(summary["reason"], "inputs_ended")
        self.assertEqual(summary["events"], {"lens_blocked": 1, "lens_clear": 1})
        self.assertEqual(summary["behaviors"], {"lens-blocked": 1, "lens-cleared": 1})
        self.assertEqual([record["type"] for record in records][0], "start")
        self.assertEqual(records[-1]["type"], "summary")

    def test_hatch_plays_once_and_records_it(self):
        config = self.config()
        rules = load_rules(config)
        body = RecordingBody(config, time_scale=0.0)
        result = hatch(config, body, rules, time_scale=0.0, wall_clock=lambda: DAY)
        self.assertEqual(
            body_actions(body),
            [
                ("gesture", "fall-asleep"),
                ("gesture", "wake-up"),
                ("gesture", "look-around"),
                ("sound", "chirp"),
                ("phrase", "hello"),
                ("express", "happy"),
            ],
        )
        self.assertEqual(load_state()["hatched_at"], "2026-10-25T15:00:00+00:00")
        self.assertEqual(result["state_file"], str(paths.home() / "state.json"))
        with self.assertRaisesRegex(ConfigError, "Already hatched at 2026-10-25T15:00:00"):
            hatch(config, body, rules, time_scale=0.0)
        rehearsal = hatch(config, body, rules, record=False, time_scale=0.0)
        self.assertTrue(rehearsal["dry_run"])
        again = hatch(config, body, rules, again=True, time_scale=0.0, wall_clock=lambda: NIGHT)
        self.assertEqual(again["previously_hatched_at"], "2026-10-25T15:00:00+00:00")
        calm = RecordingBody(self.config(persona="serious"), time_scale=0.0)
        hatch(self.config(persona="serious"), calm, load_rules(self.config(persona="serious")), again=True, time_scale=0.0)
        self.assertEqual(body_actions(calm)[-1], ("express", "agree"))

    def test_a_sequence_cut_short_still_raises_the_head(self):
        class BrokenSpeaker(RecordingBody):
            def sound(self, name: str, wait: bool = False) -> Dict[str, Any]:
                raise RuntimeError("speaker unreachable")

        config = self.config()
        body = BrokenSpeaker(config, time_scale=0.0)
        steps = [Step("gesture", "fall-asleep"), Step("wait", 1.5), Step("sound", "chirp"), Step("gesture", "wake-up")]
        with self.assertRaisesRegex(RuntimeError, "speaker unreachable"):
            run_sequence(config, body, steps, time_scale=0.0)
        self.assertEqual(body_actions(body), [("gesture", "fall-asleep"), ("gesture", "wake-up")])


class WakeRequestTests(PetTestCase):
    def test_request_is_taken_by_a_running_engine(self):
        path = wake_request_file("")

        def engine_side() -> None:
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                if path.exists():
                    path.unlink()
                    return
                time.sleep(0.02)

        thread = threading.Thread(target=engine_side)
        thread.start()
        result = request_wake("", timeout=3)
        thread.join()
        self.assertTrue(result["wake_requested"])

    def test_nobody_listening_fails_and_withdraws_the_request(self):
        with self.assertRaisesRegex(RuntimeError, "No running pet engine"):
            request_wake("", timeout=0.2)
        self.assertFalse(wake_request_file("").exists())

    def test_each_camera_profile_has_its_own_request(self):
        kids, living = wake_request_file("kids"), wake_request_file("living room")
        self.assertEqual(len({kids, living, wake_request_file("")}), 3)
        self.assertEqual(living.name, "pet-wake-living%20room.request")
        engine, _, clock, _, _ = self.engine(rules=build(NAP_RULES), wake_request_file=living)
        kids.write_text("{}", encoding="utf-8")
        engine.start()
        self.fire(engine, clock, "motion_start")
        self.tick(engine)
        self.assertTrue(kids.exists(), "the living-room pet leaves the kids' request alone")
        self.assertEqual(engine.state, "sleeping")
        with self.assertRaisesRegex(RuntimeError, "and --camera kids\\?"):
            request_wake("kids", timeout=0.2)
        self.assertFalse(kids.exists())


# ---------------------------------------------------------------------------
# CLI and an offline end-to-end run with a real decoder


def run_cli(*argv: str) -> Tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class PetCliTests(PetTestCase):
    def test_behavior_list_shows_rules_and_triggers(self):
        code, out, _ = run_cli("--persona", "serious", "behavior-list")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual((data["persona"], data["style"]), ("serious", "calm"))
        self.assertIn(
            {"name": "lens-blocked", "on": ["lens_blocked"]}, [{k: r[k] for k in ("name", "on")} for r in data["rules"]]
        )

    def test_dry_run_without_senses_logs_json_lines(self):
        code, out, err = run_cli("pet", "--dry-run", "--no-video", "--no-audio", "--duration", "0.3", "--seed", "5")
        self.assertEqual(code, 0, err)
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(lines[0]["type"], "start")
        self.assertEqual(lines[0]["senses"], [])
        self.assertEqual((lines[-1]["type"], lines[-1]["reason"]), ("summary", "duration"))

    def test_pet_fails_fast_on_bad_input(self):
        code, _, err = run_cli("pet", "--dry-run", "--video-source", "loop-file:missing.mp4", "--no-audio", "--duration", "1")
        self.assertEqual(code, 2)
        self.assertIn("Source file does not exist", err)
        code, _, err = run_cli("pet", "--dry-run", "--no-video", "--no-audio", "--privacy-sleep", "--duration", "1")
        self.assertEqual(code, 2)
        self.assertIn("OPTICNERVE_QUIET_HOURS", err)
        code, _, err = run_cli("pet", "--no-video", "--no-audio", "--duration", "1")
        self.assertEqual(code, 2)
        self.assertIn("Missing required camera config", err)

    def test_hatch_refuses_to_repeat_and_pet_wake_needs_a_running_engine(self):
        with temp_home(CAMERA_ENV) as home:
            (home / "state.json").write_text(json.dumps({"hatched_at": "2026-01-01T10:00:00"}), encoding="utf-8")
            code, _, err = run_cli("hatch")
            self.assertEqual(code, 2)
            self.assertIn("Already hatched", err)
            code, _, err = run_cli("pet-wake", "--timeout", "0.2")
            self.assertEqual(code, 1)
            self.assertIn("No running pet engine", err)
            (home / "cameras.json").write_text(json.dumps({"kids": {"host": "192.0.2.11"}}), encoding="utf-8")
            code, _, err = run_cli("--camera", "kids", "pet-wake", "--timeout", "0.2")
            self.assertEqual(code, 1)
            self.assertIn("and --camera kids?", err)
            code, _, err = run_cli("--camera", "attic", "pet-wake", "--timeout", "0.2")
            self.assertEqual(code, 2)
            self.assertIn("Unknown camera profile: attic", err)

    def test_sigterm_stops_the_pet_cleanly_and_restores_the_handler(self):
        original = signal.getsignal(signal.SIGTERM)

        def service_manager_stop() -> None:
            # Calls the installed handler the way the interpreter would, without killing the test process.
            deadline = time.monotonic() + 5
            while signal.getsignal(signal.SIGTERM) is original and time.monotonic() < deadline:
                time.sleep(0.01)
            handler = signal.getsignal(signal.SIGTERM)
            if handler is not original and callable(handler):
                handler(signal.SIGTERM, None)

        stopper = threading.Thread(target=service_manager_stop)
        stopper.start()
        code, out, err = run_cli("pet", "--dry-run", "--no-video", "--no-audio", "--duration", "10")
        stopper.join()
        self.assertEqual(code, 0, err)
        lines = [json.loads(line) for line in out.splitlines()]
        self.assertIn("SIGTERM", [line["signal"] for line in lines if line["type"] == "signal"])
        self.assertEqual((lines[-1]["type"], lines[-1]["reason"]), ("summary", "stopped"))
        self.assertLess(lines[-1]["seconds"], 5)
        self.assertIs(signal.getsignal(signal.SIGTERM), original, "the previous handler is back")

    def test_a_signal_the_parent_ignores_stays_ignored(self):
        # nohup starts the pet with SIGHUP ignored; installing a stop handler would undo that.
        from opticnerve.commands.pet import stop_on_signals

        original = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            with stop_on_signals(MagicMock()):
                self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)
            self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)
        finally:
            signal.signal(signal.SIGTERM, original)


@unittest.skipUnless(HAS_FFMPEG and HAS_VISION, "needs ffmpeg and the vision extra")
class OfflineIntegrationTests(PetTestCase):
    def test_a_black_segment_in_a_looping_clip_blocks_the_lens(self):
        clip = Path(self.enterContext(tempfile.TemporaryDirectory())) / "clip.mp4"
        # Static color bars, covered by black from 1 s to 3 s. A 25 fps source keeps ffmpeg's
        # real-time pacing smooth (very low frame rates are delivered in bursts).
        bars = "smptebars=size=320x180:rate=25,drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='between(t,1,3)'"
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                bars,
                "-t",
                "6",
                "-c:v",
                "mpeg4",
                "-q:v",
                "2",
                str(clip),
            ],
            check=True,
            timeout=30,
        )
        config = self.config()
        body = RecordingBody(config, video_source=f"loop-file:{clip}", time_scale=0.0)
        self.addCleanup(body.close)
        rules = load_rules(config)
        rules = dataclasses.replace(rules, rules=tuple(rule for rule in rules.rules if rule.kind != "ambient"))
        records: List[Dict[str, Any]] = []

        def log(record: Dict[str, Any]) -> None:
            records.append(record)
            if record["type"] == "behavior_end" and record["rule"] == "lens-cleared":
                engine.stop()

        sense = StreamInput("vision", VisionSense(), SelfGate(body), body.frames)
        engine = PetEngine(config, body, rules, seed=3, senses=[sense], log=log, time_scale=0.0, wall_clock=lambda: DAY)
        summary = engine.run(duration=15.0)
        self.assertEqual(summary["reason"], "stopped", records)
        self.assertEqual(summary["events"].get("lens_blocked"), 1, records)
        self.assertEqual(summary["events"].get("lens_clear"), 1, records)
        self.assertEqual(summary["behaviors"].get("lens-blocked"), 1)
        self.assertEqual(summary["behaviors"].get("lens-cleared"), 1)
        self.assertIn(("express", "annoyed"), body_actions(body))
        self.assertIn(("phrase", "finally"), body_actions(body))


if __name__ == "__main__":
    unittest.main()
