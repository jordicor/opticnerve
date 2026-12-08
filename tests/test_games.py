import importlib.util
import io
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import patch

from opticnerve import cli, memory, paths
from opticnerve.body import RecordingBody
from opticnerve.config import Config
from opticnerve.errors import ConfigError

from .helpers import ctrl_c_while_main_waits, temp_home

HAS_VISION = importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("numpy") is not None
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

if HAS_VISION:
    import cv2
    import numpy as np

    from opticnerve.games.engine import (
        TURN_THREAD_NAME,
        EventLog,
        GameOptions,
        draw_round_timing,
    )
    from opticnerve.games.red_light import PanTurn, PresetTurn, RedLightGame, TiltTurn, parse_turn
    from opticnerve.games.statues import ExternalMusic, MusicTrack, SpeakerMusic, StatuesGame
    from opticnerve.games.vision import (
        Box,
        BoxRegions,
        HogPersonDetector,
        IouTracker,
        JudgeSettings,
        LensCoverDetector,
        MotionJudge,
        MotionMeter,
        NoiseCalibrator,
        SettleDetector,
        non_max_suppression,
        position_label,
        select_players,
    )

WIDTH, HEIGHT = 320, 180
FPS = 10.0
# Frames still showing the old view after a turn returned (stream latency).
LATENCY_FRAMES = 2
LEFT = (30, 20, 60, 150)
CENTER = (130, 20, 60, 150)
RIGHT = (230, 20, 60, 150)


def texture(seed: int) -> Any:
    """A still, detailed BGR scene (blocky noise: plenty of edges, no motion between copies)."""
    rng = np.random.default_rng(seed)
    small = rng.integers(40, 216, (18, 32), dtype=np.uint8)
    gray = cv2.resize(small, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def draw_dancer(frame: Any, box: Tuple[int, int, int, int], index: int) -> None:
    """A white block jumping 15 px every frame inside the box: about 12% of it changes."""
    x, y, _, _ = box
    left = x + 10 + (15 if index % 2 else 0)
    cv2.rectangle(frame, (left, y + 40), (left + 23, y + 89), (255, 255, 255), -1)


def mask_with(boxes: Dict[str, Tuple[int, int, int, int, float]], noise: float = 0.0, seed: int = 0) -> Any:
    """Boolean change mask with ``share`` of each box's pixels set, plus uniform noise elsewhere."""
    rng = np.random.default_rng(seed)
    mask = rng.random((HEIGHT, WIDTH)) < noise
    for x, y, width, height, share in boxes.values():
        region = np.zeros(width * height, dtype=bool)
        region[: int(round(share * width * height))] = True
        mask[y : y + height, x : x + width] = region.reshape(height, width)
    return mask


class VirtualClock:
    """Video and game time of the fake world: frames and sleeps advance it, nothing waits."""

    def __init__(self) -> None:
        self.now = 1000.0
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self.now

    def advance(self, seconds: float) -> None:
        with self._lock:
            self.now += seconds

    def sleep(self, seconds: float) -> None:
        self.advance(max(0.0, seconds))


Hook = Callable[["World"], None]


class World:
    """Scripted room seen by a fake camera. Hooks keyed by (event, round) change the scene
    when the game emits that event, so frames react to the game's own state machine."""

    def __init__(self, clock: VirtualClock, hooks: Optional[Dict[Tuple[str, Any], Hook]] = None, wall_seed: int = 9):
        self.clock = clock
        self.hooks = hooks or {}
        self.players: Dict[str, Tuple[int, int, int, int]] = {"left": LEFT, "right": RIGHT}
        self.movers: set = set()
        self.away = False
        self.covered = False
        self.arrive_in: Optional[int] = None
        self.latency_frames = LATENCY_FRAMES
        # Delayed frames of a head still on its way, shown before anything else.
        self.trip: List[Any] = []
        self.motion_ended: Optional[float] = None
        self.index = 0
        self.home = texture(3)
        self.wall = texture(wall_seed) if wall_seed >= 0 else np.full((HEIGHT, WIDTH, 3), 128, np.uint8)
        self.events: List[Dict[str, Any]] = []

    def on_event(self, line: str) -> None:
        record = json.loads(line)
        self.events.append(record)
        hook = self.hooks.get((record["event"], record.get("round")))
        if hook is not None:
            hook(self)

    def events_named(self, name: str) -> List[Dict[str, Any]]:
        return [record for record in self.events if record["event"] == name]

    def render(self) -> Any:
        self.index += 1
        if self.trip:
            return self.trip.pop(0)
        if self.arrive_in is not None:
            self.arrive_in -= 1
            if self.arrive_in <= 0:
                self.arrive_in = None
                self.away = False
        if self.covered:
            return np.full((HEIGHT, WIDTH, 3), 25, np.uint8)
        frame = (self.wall if self.away else self.home).copy()
        if not self.away:
            for position in sorted(self.movers):
                draw_dancer(frame, self.players[position], self.index)
        return frame


class FakeFrames:
    """FrameStream stand-in: every call returns a new frame 1/FPS later in virtual time."""

    def __init__(self, world: World):
        self.world = world
        self.counter = 0
        self.ended = False

    def wait_for_new(self, after_counter: int, timeout: float = 2.0) -> Tuple[int, float, Any]:
        # A real stream keeps delivering while the head turns; here the instant turn finishes first.
        for thread in threading.enumerate():
            if thread.name == TURN_THREAD_NAME and thread is not threading.current_thread():
                thread.join(timeout=5)
        self.world.clock.advance(1.0 / FPS)
        self.counter += 1
        frame = self.world.render()
        frame.flags.writeable = False
        return self.counter, self.world.clock(), frame

    def close(self) -> None:
        return None


class FakePtz:
    def __init__(self, world: World, arrive_frames: int = 6, trip_frames: int = 0):
        self.world = world
        self.arrive_frames = arrive_frames
        self.trip_frames = trip_frames
        self.calls: List[str] = []

    def presets(self) -> List[Dict[str, str]]:
        return [{"name": "Wall", "token": "1"}, {"name": "Players", "token": "2"}]

    def goto_preset(self, name: str) -> str:
        self.calls.append(name)
        if name.lower() == "wall":
            self.world.away = True
            # The video still shows the head on its way to the wall for a few frames.
            self.world.trip = [texture(100 + index) for index in range(self.trip_frames)]
            return "1"
        # GotoPreset returns at once; the view arrives a few frames later.
        self.world.arrive_in = self.arrive_frames
        return "2"


class SceneBody(RecordingBody):
    """RecordingBody whose camera is the scripted world and whose time is virtual."""

    def __init__(self, config: Config, world: World):
        super().__init__(config, time_scale=0.0)
        self.world = world
        self._scene_frames = FakeFrames(world)
        self.ptz = FakePtz(world)

    def frames(self) -> FakeFrames:
        return self._scene_frames

    def _hold(self, seconds: float) -> None:
        self._moving.set()
        try:
            self.world.clock.advance(0.0)
        finally:
            self.world.motion_ended = self.world.clock()
            self._moving.clear()

    def move(self, direction: str, seconds: float, speed: float) -> Dict[str, Any]:
        entry = super().move(direction, seconds, speed)
        if direction == "right":
            self.world.away = True
        elif direction == "left":
            self.world.arrive_in = self.world.latency_frames
        return entry

    def gesture(self, name: str, speed_scale: float = 1.0) -> Dict[str, Any]:
        entry = super().gesture(name, speed_scale)
        if name == "fall-asleep":
            self.world.away = True
        elif name == "wake-up":
            self.world.arrive_in = self.world.latency_frames
        return entry

    def seconds_since_motion(self) -> float:
        if self.moving():
            return 0.0
        ended = self.world.motion_ended
        return math.inf if ended is None else self.world.clock() - ended

    def actions_of(self, kind: str, key: str) -> List[Any]:
        return [action[key] for action in self.actions if action["action"] == kind]


class FailingBody(SceneBody):
    """The tick sound fails once the head turned away a second time (a pending speaker
    error); with ``broken_turn_back`` the turn back after that fails too."""

    broken_turn_back = False

    def turned_away_twice(self) -> bool:
        return self.actions_of("move", "direction").count("right") >= 2

    def sound(self, name: str, wait: bool = False) -> Dict[str, Any]:
        if name == "tick" and self.turned_away_twice():
            raise RuntimeError("speaker failed")
        return super().sound(name, wait)

    def move(self, direction: str, seconds: float, speed: float) -> Dict[str, Any]:
        if self.broken_turn_back and direction == "left" and self.turned_away_twice():
            raise RuntimeError("PTZ failed")
        return super().move(direction, seconds, speed)


class TimedSceneBody(SceneBody):
    """Phrases played with wait=True take their duration of virtual time; ``spoken_until``
    keeps when each phrase ends."""

    def __init__(self, config: Config, world: World):
        super().__init__(config, world)
        self.spoken_until: Dict[str, float] = {}

    def phrase(self, name: str, wait: bool = False) -> Dict[str, Any]:
        entry = super().phrase(name, wait)
        start = self.world.clock()
        if wait:
            self.world.clock.advance(entry["duration"])
        self.spoken_until[name] = start + entry["duration"]
        return entry


class WorldDetector:
    """Fake person detector: the players standing in the world, when the head faces them."""

    def __init__(self, world: World):
        self.world = world

    def detect(self, frame: Any) -> List["Box"]:
        if self.world.away or self.world.covered:
            return []
        return [Box(*box, score=1.0) for box in self.world.players.values()]


def game_options(**overrides: Any) -> "GameOptions":
    values: Dict[str, Any] = {
        "rounds": 3,
        "seed": 11,
        "setup_seconds": 0.5,
        "calibrate_seconds": 0.5,
        "min_observe": 1.0,
        "max_observe": 1.5,
        "between_seconds": 0.3,
    }
    values.update(overrides)
    return GameOptions(**values)


def remove_player(position: str) -> Hook:
    def hook(world: World) -> None:
        world.movers.discard(position)
        world.players.pop(position, None)

    return hook


@unittest.skipUnless(HAS_VISION, "OpenCV and numpy are required (uv sync --extra vision)")
class GeometryAndTrackerTests(unittest.TestCase):
    def test_iou_of_identical_disjoint_and_partial_boxes(self):
        box = Box(0, 0, 10, 10)
        self.assertEqual(box.iou(Box(0, 0, 10, 10)), 1.0)
        self.assertEqual(box.iou(Box(20, 20, 10, 10)), 0.0)
        self.assertAlmostEqual(box.iou(Box(5, 0, 10, 10)), 50 / 150)
        with self.assertRaises(ValueError):
            Box(0, 0, 0, 10)

    def test_non_max_suppression_keeps_the_best_box_of_each_group(self):
        kept = non_max_suppression([Box(0, 0, 10, 20, 0.5), Box(1, 1, 10, 20, 0.9), Box(50, 0, 10, 20, 0.4)])
        self.assertEqual([(box.x, box.score) for box in kept], [(1, 0.9), (50, 0.4)])

    def test_tracker_keeps_ids_stable_and_never_reuses_them(self):
        tracker = IouTracker(max_missed=1)
        first = tracker.update([Box(200, 10, 40, 100), Box(10, 10, 40, 100)])
        self.assertEqual({key: box.x for key, box in first.items()}, {1: 10, 2: 200})
        moved = tracker.update([Box(204, 12, 40, 100), Box(13, 10, 40, 100)])
        self.assertEqual({key: box.x for key, box in moved.items()}, {1: 13, 2: 204})
        newcomer = tracker.update([Box(15, 10, 40, 100), Box(205, 12, 40, 100), Box(110, 10, 40, 100)])
        self.assertEqual(sorted(newcomer), [1, 2, 3])
        tracker.update([Box(15, 10, 40, 100), Box(205, 12, 40, 100)])
        gone = tracker.update([Box(15, 10, 40, 100), Box(205, 12, 40, 100)])
        self.assertEqual(sorted(gone), [1, 2])
        back = tracker.update([Box(15, 10, 40, 100), Box(205, 12, 40, 100), Box(110, 10, 40, 100)])
        self.assertEqual(sorted(back), [1, 2, 4])

    def test_select_players_needs_steady_tracks_and_orders_them_left_to_right(self):
        tracker = IouTracker()
        for index in range(6):
            boxes = [Box(200, 10, 40, 100), Box(10, 10, 40, 100)]
            if index == 5:
                boxes.append(Box(110, 10, 40, 100))
            tracker.update(boxes)
        self.assertEqual([box.x for box in select_players(tracker.tracks, 6, 6)], [10, 200])
        self.assertEqual(len(select_players(tracker.tracks, 6, 1)), 1)

    def test_positions_are_thirds_of_the_image(self):
        self.assertEqual(position_label(Box(*LEFT), WIDTH), "left")
        self.assertEqual(position_label(Box(130, 0, 60, 100), WIDTH), "center")
        self.assertEqual(position_label(Box(*RIGHT), WIDTH), "right")

    def test_hog_detector_finds_nobody_in_a_blank_frame_and_validates_options(self):
        self.assertEqual(HogPersonDetector().detect(np.zeros((HEIGHT, WIDTH, 3), np.uint8)), [])
        with self.assertRaises(ConfigError):
            HogPersonDetector(nms_iou=1.5)
        with self.assertRaises(ConfigError):
            HogPersonDetector(scale=1.0)


@unittest.skipUnless(HAS_VISION, "OpenCV and numpy are required (uv sync --extra vision)")
class SettleAndLensTests(unittest.TestCase):
    def test_settle_needs_stable_frames_and_a_still_head(self):
        home, wall = texture(3), texture(9)
        detector = SettleDetector(stable_frames=3, min_still_seconds=0.4)
        results = [detector.update(frame, 1.0) for frame in (wall, home, home, home)]
        self.assertEqual(results, [False, False, False, False])
        self.assertTrue(detector.saw_motion)
        self.assertTrue(detector.update(home, 1.0))
        self.assertFalse(detector.update(home, 0.3), "the head moved 0.3 s ago: not settled yet")
        self.assertTrue(detector.update(home, 0.5))

    def test_settle_with_required_motion_ignores_a_stale_still_view(self):
        home, wall = texture(3), texture(9)
        detector = SettleDetector(require_motion=True)
        self.assertFalse(any(detector.update(wall, 5.0) for _ in range(6)))
        self.assertFalse(detector.saw_motion)
        results = [detector.update(frame, 5.0) for frame in (home, home, home, home)]
        self.assertEqual(results, [False, False, False, True])

    def test_settle_ignores_players_walking_in_a_few_cells(self):
        home = texture(3)
        detector = SettleDetector(stable_frames=3, min_still_seconds=0.0)
        frames = []
        for index in range(5):
            frame = home.copy()
            draw_dancer(frame, LEFT, index)
            frames.append(frame)
        self.assertEqual([detector.update(frame, 1.0) for frame in frames], [False, False, False, True, True])

    def test_covered_lens_is_detected_on_the_third_still_dark_frame(self):
        home = texture(3)
        lens = LensCoverDetector.from_frames([home, home])
        self.assertFalse(any(lens.update(home) for _ in range(5)))
        dark = np.full((HEIGHT, WIDTH, 3), 25, np.uint8)
        self.assertEqual([lens.update(dark) for _ in range(4)], [False, False, False, True])
        lens.reset()
        self.assertFalse(lens.update(dark), "after a reset the streak starts again")

    def test_a_view_without_edges_cannot_judge_a_covered_lens(self):
        with self.assertRaises(RuntimeError) as caught:
            LensCoverDetector.from_frames([np.full((HEIGHT, WIDTH, 3), 128, np.uint8)])
        self.assertIn("too few edges", str(caught.exception))


@unittest.skipUnless(HAS_VISION, "OpenCV and numpy are required (uv sync --extra vision)")
class MotionJudgeTests(unittest.TestCase):
    def setUp(self):
        self.players = {1: Box(*LEFT), 2: Box(*RIGHT)}
        self.shape = (HEIGHT, WIDTH, 3)

    def calibration(self, masks: List[Any]):
        calibrator = NoiseCalibrator(self.players, self.shape)
        for mask in masks:
            calibrator.add(mask)
        return calibrator.result(cap=0.04)

    def test_moving_rectangle_in_one_box_eliminates_only_that_player_after_three_frames(self):
        home = texture(3)
        meter = MotionMeter()
        calibration_masks = [mask for mask in (meter.update(home) for _ in range(5)) if mask is not None]
        judge = MotionJudge(self.players, self.calibration(calibration_masks), JudgeSettings(), self.shape)
        meter.reset()
        meter.update(home)
        eliminated: List[List[int]] = []
        for index in range(5):
            frame = home.copy()
            draw_dancer(frame, RIGHT, index)
            eliminated.append(judge.update(meter.update(frame)))
        self.assertEqual(eliminated, [[], [], [2], [], []])
        self.assertGreater(judge.out[2], 0.08)
        self.assertEqual(judge.peaks[1], 0.0)

    def test_a_short_burst_is_forgiven(self):
        judge = MotionJudge(self.players, self.calibration([mask_with({})] * 3), JudgeSettings(), self.shape)
        burst = mask_with({"right": (*RIGHT, 0.2)})
        still = mask_with({})
        self.assertEqual([judge.update(mask) for mask in (burst, burst, still, burst, burst)], [[]] * 5)
        self.assertEqual(judge.out, {})

    def test_calibration_noise_raises_only_that_players_limit(self):
        noisy = [mask_with({"left": (*LEFT, 0.02)}, seed=seed) for seed in range(6)]
        calibration = self.calibration(noisy)
        self.assertAlmostEqual(calibration.floor, 0.02 * 9000 / (WIDTH * HEIGHT))
        self.assertAlmostEqual(calibration.player_noise[1], 0.02 - calibration.floor)
        self.assertEqual(calibration.player_noise[2], 0.0)
        judge = MotionJudge(self.players, calibration, JudgeSettings(), self.shape)
        self.assertAlmostEqual(judge.limits[1], 3.0 * (0.02 - calibration.floor))
        self.assertAlmostEqual(judge.limits[2], 0.04)
        wiggle = mask_with({"left": (*LEFT, 0.05), "right": (*RIGHT, 0.05)})
        eliminated = [judge.update(wiggle) for _ in range(3)]
        self.assertEqual(eliminated[-1], [2])
        self.assertNotIn(1, judge.out)

    def test_global_noise_floor_is_subtracted(self):
        calibration = self.calibration([mask_with({}, noise=0.03, seed=seed) for seed in range(5)])
        self.assertAlmostEqual(calibration.floor, 0.03, places=2)
        judge = MotionJudge(self.players, calibration, JudgeSettings(), self.shape)
        grainy = mask_with({}, noise=0.06, seed=9)
        self.assertEqual([judge.update(grainy) for _ in range(4)], [[]] * 4)

    def test_kids_mode_scales_the_limits(self):
        calibration = self.calibration([mask_with({})] * 3)
        wiggle = mask_with({"right": (*RIGHT, 0.05)})
        adult = MotionJudge(self.players, calibration, JudgeSettings(), self.shape)
        kids = MotionJudge(self.players, calibration, JudgeSettings(kids=True), self.shape)
        self.assertEqual([adult.update(wiggle) for _ in range(3)][-1], [2])
        self.assertEqual([kids.update(wiggle) for _ in range(3)], [[], [], []])
        self.assertAlmostEqual(kids.limits[2], 0.06)

    def test_pixels_shared_by_two_boxes_count_for_neither(self):
        boxes = {1: Box(0, 0, 100, 100), 2: Box(60, 0, 100, 100)}
        regions = BoxRegions(boxes, self.shape)
        mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        mask[0:100, 60:100] = True
        self.assertEqual(regions.fractions(mask), {1: 0.0, 2: 0.0})
        mask[0:100, 0:60] = True
        self.assertEqual(regions.fractions(mask)[1], 1.0)


@unittest.skipUnless(HAS_VISION, "OpenCV and numpy are required (uv sync --extra vision)")
class EngineTests(unittest.TestCase):
    def test_round_timings_are_seeded_and_in_range(self):
        options = game_options(min_wait=2.0, max_wait=5.0, min_observe=2.0, max_observe=4.0)
        first = [draw_round_timing(random.Random(5), options) for _ in range(1)]
        rng_a, rng_b = random.Random(42), random.Random(42)
        plan_a = [draw_round_timing(rng_a, options) for _ in range(20)]
        plan_b = [draw_round_timing(rng_b, options) for _ in range(20)]
        self.assertEqual(plan_a, plan_b)
        self.assertNotEqual(first[0], plan_a[0])
        self.assertTrue(all(2.0 <= item.wait <= 5.0 and 2.0 <= item.observe <= 4.0 for item in plan_a))

    def test_options_fail_fast(self):
        for bad in (
            {"rounds": 0},
            {"min_wait": 3.0, "max_wait": 2.0},
            {"max_players": 0},
            {"grace_seconds": -1.0},
            {"threshold": 1.5},
            {"seed": -1},
        ):
            with self.subTest(bad=bad), self.assertRaises(ConfigError):
                game_options(**bad).validate()
        self.assertEqual(game_options().grace, 0.5)
        self.assertEqual(game_options(kids=True).grace, 1.0)

    def test_event_log_writes_one_json_object_per_line(self):
        clock = VirtualClock()
        lines: List[str] = []
        log = EventLog("red-light", clock=clock, write=lines.append)
        clock.advance(1.5)
        log.emit("state", state="setup")
        self.assertEqual(json.loads(lines[0]), {"game": "red-light", "event": "state", "t": 1.5, "state": "setup"})


@unittest.skipUnless(HAS_VISION, "OpenCV and numpy are required (uv sync --extra vision)")
class RedLightGameTests(unittest.TestCase):
    def build(
        self,
        hooks: Dict[Tuple[str, Any], Hook],
        turn: Any = None,
        wall_seed: int = 9,
        *,
        body_class: type = SceneBody,
        latency_frames: int = LATENCY_FRAMES,
        trip_frames: int = 0,
        **overrides: Any,
    ):
        clock = VirtualClock()
        world = World(clock, hooks, wall_seed=wall_seed)
        world.latency_frames = latency_frames
        config = Config.load()
        body = body_class(config, world)
        body.ptz.trip_frames = trip_frames
        events = EventLog("red-light", clock=clock, write=world.on_event)
        game = RedLightGame(
            body,
            WorldDetector(world),
            game_options(**overrides),
            turn or PanTurn(),
            events=events,
            clock=clock,
            sleep=clock.sleep,
        )
        return game, body, world

    def play(self, hooks: Dict[Tuple[str, Any], Hook], turn: Any = None, wall_seed: int = 9, **options: Any):
        game, body, world = self.build(hooks, turn, wall_seed, **options)
        return game.run(), body, world

    def test_full_game_nobody_then_a_mover_then_a_covered_lens(self):
        hooks = {
            ("observe", 2): lambda world: world.movers.add("right"),
            ("eliminated", 2): remove_player("right"),
            ("observe", 3): lambda world: setattr(world, "covered", True),
        }
        with temp_home():
            result, body, world = self.play(hooks)
        self.assertEqual(result.players, 2)
        self.assertEqual(result.rounds_played, 3)
        self.assertEqual(result.remaining, 1)
        self.assertFalse(result.interrupted)
        self.assertEqual([(item["round"], item["player"], item["position"]) for item in result.eliminations], [(2, 2, "right")])
        self.assertEqual(result.winner, {"round": 3, "reason": "lens-covered"})
        self.assertIsNone(result.replay)
        phrases = body.actions_of("phrase", "phrase")
        self.assertEqual(
            phrases,
            ["game-count", "game-intro", "game-calibrate", "game-ready"]
            + ["green-light", "red-light", "nobody-moved"]
            + ["green-light", "red-light", "caught", "game-right", "game-step-out"]
            + ["green-light", "red-light", "winner", "game-over"],
        )
        self.assertEqual(body.actions_of("move", "direction"), ["right", "left"] * 3)
        self.assertEqual(body.actions_of("gesture", "gesture"), ["peek-right", "happy-dance"])
        sounds = body.actions_of("sound", "sound")
        self.assertIn("tick", sounds)
        self.assertEqual([sound for sound in sounds if sound != "tick"], ["caught", "win"])
        caught_at = [action.get("sound") or action.get("phrase") or action.get("gesture") for action in body.actions]
        start = caught_at.index("caught")
        self.assertEqual(caught_at[start : start + 4], ["caught", "caught", "peek-right", "game-right"])
        self.assertEqual(world.events_named("lens_covered")[0]["phase"], "observe")
        self.assertEqual(world.events_named("winner")[0]["reason"], "lens-covered")
        states = [record["state"] for record in world.events_named("state")]
        self.assertEqual(states, ["setup", "intro", "calibrate", "round", "round", "round", "finish"])
        self.assertEqual(world.events_named("result")[0]["winner"]["reason"], "lens-covered")

    def test_green_light_times_follow_the_seed(self):
        with temp_home():
            _, _, world = self.play({}, rounds=3, seed=7)
        rng = random.Random(7)
        planned = [round(draw_round_timing(rng, game_options()).wait, 3) for _ in range(3)]
        self.assertEqual([record["seconds"] for record in world.events_named("green_light")], planned)
        self.assertEqual(world.events_named("start")[0]["seed"], 7)
        self.assertEqual(len(world.events_named("nobody_moved")), 3)

    def test_game_ends_when_everybody_is_caught(self):
        def everybody_dances(world: World) -> None:
            world.movers.update({"left", "right"})

        def everybody_leaves(world: World) -> None:
            remove_player("left")(world)
            remove_player("right")(world)

        hooks = {("observe", 1): everybody_dances, ("judged", 1): everybody_leaves}
        with temp_home():
            result, body, world = self.play(hooks, rounds=4)
        self.assertEqual(result.rounds_played, 1)
        self.assertEqual(result.remaining, 0)
        self.assertIsNone(result.winner)
        self.assertEqual([item["position"] for item in result.eliminations], ["left", "right"])
        self.assertEqual(len(world.events_named("nobody_left")), 1)
        self.assertEqual(body.actions_of("gesture", "gesture"), ["peek-left", "peek-right"])
        self.assertEqual(body.actions_of("phrase", "phrase")[-5:], ["caught", "game-left", "caught", "game-right", "game-over"])

    def test_no_players_says_so_and_fails(self):
        clock = VirtualClock()
        world = World(clock)
        world.players.clear()
        with temp_home():
            body = SceneBody(Config.load(), world)
            game = RedLightGame(
                body,
                WorldDetector(world),
                game_options(),
                PanTurn(),
                events=EventLog("red-light", clock=clock, write=world.on_event),
                clock=clock,
                sleep=clock.sleep,
            )
            with self.assertRaises(RuntimeError) as caught:
                game.run()
        self.assertIn("No players detected", str(caught.exception))
        self.assertEqual(body.actions_of("phrase", "phrase"), ["game-no-players"])
        self.assertEqual([record["event"] for record in world.events][-3:], ["no_players", "error", "replay"])
        self.assertIn("No players detected", world.events_named("error")[0]["message"])
        self.assertEqual(body.actions_of("move", "direction"), [])

    def test_ctrl_c_ends_cleanly_without_the_game_over_line(self):
        def interrupt(world: World) -> None:
            raise KeyboardInterrupt

        with temp_home():
            result, body, world = self.play({("green_light", 2): interrupt})
        self.assertTrue(result.interrupted)
        self.assertEqual(result.rounds_played, 2)
        self.assertNotIn("game-over", body.actions_of("phrase", "phrase"))
        self.assertEqual(world.events_named("interrupted")[0]["phase"], "green-light")
        self.assertTrue(world.events_named("result")[0]["interrupted"])
        self.assertEqual(body.actions_of("move", "direction"), ["right", "left"] * 2, "the head turns back to the players")
        cleanup = [record for record in world.events_named("turn") if record.get("cleanup")]
        self.assertEqual([(record["view"], record["direction"]) for record in cleanup], [("players", "left")])

    def test_ctrl_c_while_looking_down_wakes_up_again(self):
        def interrupt(world: World) -> None:
            raise KeyboardInterrupt

        with temp_home():
            result, body, _ = self.play({("green_light", 1): interrupt}, turn=TiltTurn())
        self.assertTrue(result.interrupted)
        self.assertEqual(body.actions_of("gesture", "gesture"), ["fall-asleep", "wake-up"])

    def test_ctrl_c_during_the_away_turn_lets_it_finish_and_turns_back(self):
        finished: List[str] = []
        second_turn: List[float] = []

        class SlowSecondTurnBody(SceneBody):
            def move(self, direction: str, seconds: float, speed: float) -> Dict[str, Any]:
                entry = super().move(direction, seconds, speed)
                if direction == "right" and self.actions_of("move", "direction").count("right") == 2:
                    second_turn.append(time.monotonic())
                    time.sleep(0.3)  # Ctrl-C arrives while the game waits for this turn
                finished.append(direction)
                return entry

        def game_is_waiting_for_the_turn() -> bool:
            return bool(second_turn) and time.monotonic() - second_turn[0] > 0.1

        with temp_home(), ctrl_c_while_main_waits(game_is_waiting_for_the_turn) as pressed:
            result, body, _ = self.play({}, body_class=SlowSecondTurnBody)
        self.assertEqual(len(pressed), 1)
        for thread in threading.enumerate():
            if thread.name == TURN_THREAD_NAME:
                thread.join(timeout=5)
        self.assertTrue(result.interrupted)
        self.assertEqual(result.rounds_played, 2)
        self.assertEqual(body.actions_of("move", "direction"), ["right", "left"] * 2)
        self.assertEqual(finished.count("right"), 2, "the interrupted turn still ran to its end")

    def test_error_while_looking_away_turns_back_and_stays_the_error(self):
        with temp_home():
            game, body, world = self.build({}, body_class=FailingBody)
            with self.assertRaises(RuntimeError) as caught:
                game.run()
        self.assertEqual(str(caught.exception), "speaker failed")
        self.assertEqual(world.events_named("error")[0]["phase"], "green-light")
        self.assertEqual(body.actions_of("move", "direction"), ["right", "left"] * 2)

    def test_a_failed_turn_back_after_an_error_is_a_note_on_that_error(self):
        class BrokenBody(FailingBody):
            broken_turn_back = True

        with temp_home():
            game, _, world = self.build({}, body_class=BrokenBody)
            with self.assertRaises(RuntimeError) as caught:
                game.run()
        self.assertEqual(str(caught.exception), "speaker failed", "the game's own error stays the one raised")
        self.assertIn("PTZ failed", "\n".join(caught.exception.__notes__))
        failures = [(record["step"], record["message"]) for record in world.events_named("cleanup_error")]
        self.assertEqual(failures, [("cleanup", "PTZ failed")])
        self.assertEqual(len(world.events_named("replay")), 1, "the replay is still closed")

    def test_a_second_ctrl_c_while_ending_still_closes_the_replay(self):
        def interrupted() -> None:
            raise KeyboardInterrupt

        with temp_home():
            game, _, world = self.build({})
            game.cleanup = interrupted
            with self.assertRaises(KeyboardInterrupt):
                game.wind_down(None)
        self.assertEqual(len(world.events_named("replay")), 1)

    def test_replay_is_saved_only_when_asked(self):
        hooks = {("observe", 1): lambda world: world.movers.add("left"), ("eliminated", 1): remove_player("left")}
        with temp_home():
            result, _, _ = self.play(dict(hooks), rounds=1)
            self.assertIsNone(result.replay)
            self.assertFalse((paths.runtime_dir() / "games").exists() and any((paths.runtime_dir() / "games").iterdir()))
            saved, _, world = self.play(dict(hooks), rounds=1, save_replay=True)
            folder = Path(saved.replay)
            self.assertEqual(folder.parent, paths.runtime_dir() / "games")
            manifest = json.loads((folder / "replay.json").read_text(encoding="utf-8"))
            self.assertEqual([(item["round"], item["player"]) for item in manifest], [(1, 1)])
            for kind in ("reference", "caught"):
                image = cv2.imread(str(folder / manifest[0][kind]))
                self.assertEqual(image.shape, (HEIGHT, WIDTH, 3))
        self.assertEqual(world.events_named("replay")[0]["entries"], 1)

    def test_replay_is_saved_under_a_bridge_home_with_non_ascii_characters(self):
        # cv2.imwrite cannot open such paths on Windows (C:\Users\José\...).
        hooks = {("observe", 1): lambda world: world.movers.add("left"), ("eliminated", 1): remove_player("left")}
        with temp_home() as home, patch.dict(os.environ, {paths.HOME_ENV: str(home / "José 田中")}):
            paths.set_home(None)
            saved, _, _ = self.play(hooks, rounds=1, save_replay=True)
            folder = Path(saved.replay)
            self.assertEqual(folder.parent, paths.runtime_dir() / "games")
            self.assertIn("José 田中", str(folder))
            manifest = json.loads((folder / "replay.json").read_text(encoding="utf-8"))
            for kind in ("reference", "caught"):
                image = cv2.imdecode(np.fromfile(folder / manifest[0][kind], dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(image.shape, (HEIGHT, WIDTH, 3))

    def test_tilt_turn_looks_down_and_back_up(self):
        with temp_home():
            result, body, _ = self.play({}, turn=TiltTurn(), rounds=1)
        self.assertEqual(result.rounds_played, 1)
        self.assertEqual(body.actions_of("gesture", "gesture"), ["fall-asleep", "wake-up"])
        self.assertEqual(body.actions_of("move", "direction"), [])

    def test_preset_turn_waits_for_the_view_and_ignores_a_plain_wall(self):
        with temp_home():
            result, body, world = self.play({}, turn=PresetTurn("Wall", "Players"), wall_seed=-1, rounds=2)
        self.assertIsNone(result.winner, "a still plain wall seen before the head returns is not a covered lens")
        self.assertEqual(body.ptz.calls, ["Players", "Wall", "Players", "Wall", "Players"])
        self.assertEqual(len(world.events_named("nobody_moved")), 2)
        turn_back = [record for record in world.events_named("settled") if record["phase"] == "turn-back"]
        self.assertEqual(len(turn_back), 2)
        self.assertTrue(all(record["motion_seen"] for record in turn_back))

    def test_preset_turn_waits_for_the_away_view_before_the_green_light(self):
        # The delayed video of the trip to the wall must not be taken for the turn back.
        with temp_home():
            result, _, world = self.play({}, turn=PresetTurn("Wall", "Players"), wall_seed=-1, trip_frames=3, rounds=2)
        self.assertIsNone(result.winner, "the still plain wall after the away trip is not a covered lens")
        self.assertEqual(len(world.events_named("nobody_moved")), 2)
        away = [record for record in world.events_named("settled") if record["phase"] == "away"]
        self.assertEqual([record["motion_seen"] for record in away], [True, True])
        order = [record["event"] for record in world.events if record["event"] in ("settled", "green_light")]
        self.assertEqual(order[1:], ["settled", "green_light", "settled"] * 2, "away view settled, then green light")

    def test_a_stale_plain_wall_after_a_short_pan_is_not_a_covered_lens(self):
        # Stream latency longer than the turn: the head is back while the video still shows the wall.
        with temp_home():
            result, _, world = self.play({}, wall_seed=-1, latency_frames=5, rounds=2)
        self.assertIsNone(result.winner)
        self.assertEqual(world.events_named("lens_covered"), [])
        self.assertEqual(len(world.events_named("nobody_moved")), 2)

    def test_lens_covered_during_the_whole_preset_turn_wins(self):
        def cover(world: World) -> None:
            world.covered = True

        with temp_home():
            result, _, world = self.play({("red_light", 1): cover}, turn=PresetTurn("Wall", "Players"), rounds=2)
        self.assertEqual(result.winner, {"round": 1, "reason": "lens-covered"})
        self.assertEqual(world.events_named("lens_covered")[0]["phase"], "turn-back")

    def test_parse_turn(self):
        self.assertEqual(parse_turn("pan").seconds, 2.5)
        self.assertEqual(parse_turn("pan", 4.0).seconds, 4.0)
        self.assertIsInstance(parse_turn("tilt"), TiltTurn)
        preset = parse_turn("preset:Wall/Players")
        self.assertEqual((preset.wall, preset.players, preset.head_blocks), ("Wall", "Players", False))
        for bad in ("spin", "preset:Wall", "preset:Wall/wall", "preset:/Players"):
            with self.subTest(bad=bad), self.assertRaises(ConfigError):
                parse_turn(bad)
        with self.assertRaises(ConfigError):
            parse_turn("tilt", 3.0)
        with self.assertRaises(ConfigError):
            parse_turn("pan", 20.0)

    def test_a_pan_turn_must_fit_the_settle_timeout(self):
        # A 9 s turn back cannot end and settle within the 8 s settle timeout: every round
        # failed with a misleading "the image did not settle".
        self.assertEqual(parse_turn("pan", 6.0).seconds, 6.0)
        for seconds in (6.5, 9.0, 15.0, 0.0):
            with self.subTest(seconds=seconds), self.assertRaisesRegex(ConfigError, r"--turn-seconds must be in \(0, 6\]"):
                parse_turn("pan", seconds)

    def test_missing_presets_fail_fast(self):
        world = World(VirtualClock())
        with temp_home():
            body = SceneBody(Config.load(), world)
            with self.assertRaises(ConfigError) as caught:
                PresetTurn("Door", "Players").prepare(body)
        self.assertIn("Door", str(caught.exception))
        self.assertIn("Saved presets: Players, Wall", str(caught.exception))


class FakeSpeaker:
    def __init__(self) -> None:
        self.calls: List[Tuple[str, Any]] = []

    def play(self, path: Any, wait: bool = False) -> Dict[str, Any]:
        self.calls.append(("play", str(path)))
        return {}

    def interrupt(self) -> None:
        self.calls.append(("interrupt", None))


class FakeTrack:
    duration = 30.0

    def __init__(self) -> None:
        self.segments: List[Tuple[float, float]] = []
        self.closed = False

    def segment(self, offset: float, seconds: float) -> Tuple[Path, float]:
        self.segments.append((round(offset, 6), round(seconds, 6)))
        start = offset % self.duration
        return Path(f"segment-{len(self.segments)}.wav"), start if self.duration - start >= seconds else 0.0

    def close(self) -> None:
        self.closed = True


@unittest.skipUnless(HAS_VISION, "OpenCV and numpy are required (uv sync --extra vision)")
class StatuesGameTests(unittest.TestCase):
    def play(
        self,
        hooks: Dict[Tuple[str, Any], Hook],
        music_factory: Callable[[VirtualClock], Any],
        *,
        body_class: type = SceneBody,
        players: Optional[Dict[str, Tuple[int, int, int, int]]] = None,
        **overrides: Any,
    ):
        clock = VirtualClock()
        world = World(clock, hooks)
        if players is not None:
            world.players = dict(players)
        body = body_class(Config.load(), world)
        music = music_factory(clock)
        options = game_options(min_wait=4.0, max_wait=10.0, **overrides)
        game = StatuesGame(
            body,
            WorldDetector(world),
            options,
            music,
            video_latency=1.0,
            events=EventLog("statues", clock=clock, write=world.on_event),
            clock=clock,
            sleep=clock.sleep,
        )
        return game.run(), body, world, music

    def test_music_stops_a_dancer_is_caught_and_the_last_one_standing_wins(self):
        speaker, track = FakeSpeaker(), FakeTrack()

        def dance(world: World) -> None:
            world.movers.update(world.players)

        def freeze_but_right(world: World) -> None:
            world.movers.intersection_update({"right"})

        hooks = {("dance", 1): dance, ("freeze", 1): freeze_but_right, ("eliminated", 1): remove_player("right")}
        with temp_home():
            result, body, world, music = self.play(hooks, lambda clock: SpeakerMusic(speaker, track, clock=clock))
        self.assertEqual(result.rounds_played, 1)
        self.assertEqual([(item["player"], item["position"]) for item in result.eliminations], [(2, "right")])
        self.assertEqual(result.winner, {"round": 1, "reason": "last-standing"})
        self.assertEqual([call[0] for call in speaker.calls], ["play", "interrupt"])
        self.assertTrue(track.closed)
        self.assertEqual(body.actions_of("sound", "sound"), ["freeze", "caught", "win"])
        self.assertEqual(
            body.actions_of("phrase", "phrase"),
            ["game-count", "statues-intro", "game-calibrate", "game-ready", "caught", "game-right", "winner", "game-over"],
        )
        freeze = world.events_named("freeze")[0]
        self.assertEqual(freeze["video_latency"], 1.0)
        detections = world.events_named("detections")[0]
        self.assertGreaterEqual(detections["t"] - freeze["t"], 1.5, "judging starts after the latency plus the grace")

    def test_music_resumes_where_the_freeze_cut_it(self):
        speaker, track = FakeSpeaker(), FakeTrack()
        with temp_home():
            result, _, world, _ = self.play({}, lambda clock: SpeakerMusic(speaker, track, clock=clock), rounds=3, seed=3)
        dances = [record["seconds"] for record in world.events_named("dance")]
        self.assertEqual(len(track.segments), 3)
        for (_, seconds), wanted in zip(track.segments, dances):
            self.assertAlmostEqual(seconds, wanted, places=2)
        expected, start = [], 0.0
        for seconds in dances:
            expected.append(start)
            begin = start if FakeTrack.duration - start >= seconds else 0.0
            start = (begin + seconds) % FakeTrack.duration
        for offset, wanted in zip((segment[0] for segment in track.segments), expected):
            self.assertAlmostEqual(offset, wanted, places=2)
        self.assertGreater(track.segments[1][0], 0.0, "the second dance resumes where the first freeze cut it")
        self.assertEqual([call[0] for call in speaker.calls], ["play", "interrupt"] * 3)
        self.assertEqual(result.winner, {"round": 3, "reason": "survived", "players": 2})

    def test_external_music_only_calls_the_dance_and_the_freeze(self):
        with temp_home():
            result, body, _, _ = self.play({}, lambda clock: ExternalMusic(), rounds=1)
        phrases = body.actions_of("phrase", "phrase")
        self.assertEqual(phrases[4:6], ["statues-dance", "statues-freeze"])
        self.assertEqual(body.actions_of("sound", "sound")[0], "freeze")
        self.assertEqual(result.winner["reason"], "survived")

    def test_external_music_freezes_only_once_the_call_was_played(self):
        freeze_at: List[float] = []
        hooks = {("freeze", 1): lambda world: freeze_at.append(world.clock())}
        with temp_home():
            _, body, _, _ = self.play(hooks, lambda clock: ExternalMusic(), body_class=TimedSceneBody, rounds=1)
        self.assertGreater(body.spoken_until["statues-freeze"], 0.0)
        self.assertGreaterEqual(freeze_at[0], body.spoken_until["statues-freeze"])

    def test_a_caught_player_who_stays_in_view_stops_the_judging_until_they_leave(self):
        def dance(world: World) -> None:
            world.movers.update(world.players)

        def left_keeps_dancing(world: World) -> None:
            world.movers.intersection_update({"left"})

        hooks = {
            ("dance", 1): dance,
            ("freeze", 1): left_keeps_dancing,
            # The caught player stays and dances on; they only leave once told so again.
            ("extra_players", 2): remove_player("left"),
        }
        three = {"left": LEFT, "center": CENTER, "right": RIGHT}
        speaker, track = FakeSpeaker(), FakeTrack()
        with temp_home():
            result, body, world, _ = self.play(
                hooks, lambda clock: SpeakerMusic(speaker, track, clock=clock), players=three, rounds=3
            )
        self.assertEqual([(item["round"], item["position"]) for item in result.eliminations], [(1, "left")])
        self.assertEqual(
            [(record["round"], record["visible"], record["remaining"]) for record in world.events_named("extra_players")],
            [(2, 3, 2)],
        )
        self.assertEqual(result.remaining, 2)
        self.assertEqual(result.winner, {"round": 3, "reason": "survived", "players": 2})
        phrases = body.actions_of("phrase", "phrase")
        self.assertEqual(
            phrases[4:10], ["caught", "game-left", "game-step-out", "game-too-many", "game-step-out", "nobody-moved"]
        )

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg is required")
    def test_music_track_cuts_dance_segments_and_starts_over_near_the_end(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "song.wav"
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=6"]
                + ["-ac", "1", "-ar", "16000", str(source)],
                check=True,
                timeout=30,
            )
            with self.assertRaises(ConfigError):
                MusicTrack(source, folder, longest_dance=10.0)
            track = MusicTrack(source, folder, longest_dance=4.0)
            first, start = track.segment(0.0, 3.0)
            self.assertEqual(start, 0.0)
            self.assertAlmostEqual(wav_seconds(first), 4.0, places=1)
            middle, start = track.segment(2.5, 3.0)
            self.assertEqual(start, 2.5)
            self.assertAlmostEqual(wav_seconds(middle), 3.5, places=1)
            _, start = track.segment(5.0, 3.0)
            self.assertEqual(start, 0.0)
            work = track.work_dir
            track.close()
            self.assertFalse(work.exists())

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg is required")
    def test_music_track_reads_a_song_whose_path_contains_a_hash(self):
        # Only local ffmpeg reads the song; go2rtc plays the segments of the work folder.
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            plain = folder / "song.wav"
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=6"]
                + ["-ac", "1", "-ar", "16000", str(plain)],
                check=True,
                timeout=30,
            )
            source = folder / "party#mix" / "Party Mix #2.wav"
            source.parent.mkdir()
            shutil.copyfile(plain, source)
            track = MusicTrack(source, folder, longest_dance=4.0)
            try:
                segment, start = track.segment(1.0, 3.0)
                self.assertEqual(start, 1.0)
                self.assertNotIn("#", str(segment))
                self.assertAlmostEqual(wav_seconds(segment), 4.0, places=1)
            finally:
                track.close()


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / float(handle.getframerate())


class FixedDetector:
    """One player standing in the middle of the dry-run clip."""

    def detect(self, frame: Any) -> List["Box"]:
        return [Box(130, 20, 60, 140, 1.0)]


def run_cli(argv: List[str]) -> Tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = cli.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


@unittest.skipUnless(HAS_VISION and HAS_FFMPEG, "OpenCV, numpy and ffmpeg are required")
class GamesCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        folder = Path(cls._tmp.name)
        cls.clip = folder / "room.mkv"
        cls.song = folder / "song.wav"

        def ffmpeg(*args: str) -> None:
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True, timeout=30)

        still = folder / "room.png"
        ffmpeg("-f", "lavfi", "-i", "testsrc=size=320x180:rate=1", "-frames:v", "1", str(still))
        ffmpeg("-loop", "1", "-framerate", "10", "-i", str(still), "-t", "6", "-c:v", "ffv1", str(cls.clip))
        ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=4", "-ac", "1", "-ar", "16000", str(cls.song))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def fast_args(self) -> List[str]:
        return [
            "--dry-run",
            "--video-source",
            f"loop-file:{self.clip}",
            "--rounds",
            "1",
            "--min-wait",
            "0.1",
            "--max-wait",
            "0.1",
            "--observe-min",
            "0.3",
            "--observe-max",
            "0.3",
            "--setup-seconds",
            "0.3",
            "--calibrate-seconds",
            "0.3",
            "--grace",
            "0.2",
            "--time-scale",
            "0",
            "--fps",
            "10",
            "--width",
            "320",
            "--seed",
            "5",
        ]

    def events(self, stdout: str) -> List[Dict[str, Any]]:
        return [json.loads(line) for line in stdout.splitlines() if line.strip()]

    def test_game_list(self):
        with temp_home():
            code, stdout, _ = run_cli(["game", "list"])
        self.assertEqual(code, 0)
        self.assertEqual([item["name"] for item in json.loads(stdout)], ["red-light", "statues"])

    def test_red_light_dry_run_plays_a_recorded_clip(self):
        with temp_home(), patch("opticnerve.commands.games.build_detector", return_value=FixedDetector()):
            code, stdout, stderr = run_cli(["game", "red-light", *self.fast_args()])
            stats = memory.stats()
        self.assertEqual(code, 0, stderr)
        events = self.events(stdout)
        result = [record for record in events if record["event"] == "result"][0]
        self.assertEqual((result["players"], result["rounds_played"], result["remaining"]), (1, 1, 1))
        self.assertEqual(result["seed"], 5)
        actions = [record for record in events if record["event"] == "action"]
        self.assertTrue(all(record["dry_run"] for record in actions))
        self.assertEqual([record["direction"] for record in actions if record["action"] == "move"], ["right", "left"])
        self.assertIn("nobody_moved", [record["event"] for record in events])
        self.assertEqual(stats["games_played"], 0, "dry runs do not count as games played")

    def test_statues_dry_run_with_a_local_song(self):
        args = self.fast_args()
        with temp_home(), patch("opticnerve.commands.games.build_detector", return_value=FixedDetector()):
            code, stdout, stderr = run_cli(["game", "statues", *args, "--music", str(self.song), "--video-latency", "0"])
        self.assertEqual(code, 0, stderr)
        events = self.events(stdout)
        music = [record["action"] for record in events if record["event"] == "action" and "music" in record["action"]]
        self.assertEqual(music, ["music-play", "music-stop"])
        self.assertEqual([record for record in events if record["event"] == "winner"][0]["reason"], "survived")

    def test_bad_flags_fail_before_any_body_opens(self):
        with (
            temp_home(),
            patch("opticnerve.commands.games.Body") as body_class,
            patch("opticnerve.commands.games.generated_music") as generated,
        ):
            code, _, stderr = run_cli(["game", "red-light", "--turn", "tilt", "--turn-seconds", "3"])
            self.assertEqual(code, 2, stderr)
            self.assertIn("--turn-seconds", stderr)
            code, _, stderr = run_cli(["game", "red-light", "--time-scale", "0"])
            self.assertEqual(code, 2, stderr)
            code, _, stderr = run_cli(["game", "statues", "--music-generate", "--music-seconds", "5", "--max-wait", "8"])
            self.assertEqual(code, 2, stderr)
            for latency in ("12", "-1"):
                with self.subTest(latency=latency):
                    code, _, stderr = run_cli(["game", "statues", "--music-generate", "--video-latency", latency])
                    self.assertEqual(code, 2, stderr)
                    self.assertIn("--video-latency", stderr)
            # Paid music without its key fails before the camera is reserved.
            code, _, stderr = run_cli(["game", "statues", "--music-generate", "--video-latency", "0"])
            self.assertEqual(code, 2, stderr)
            self.assertIn("ELEVENLABS_API_KEY", stderr)
            generated.assert_not_called()
            body_class.assert_not_called()

    def test_generated_music_waits_for_the_camera(self):
        with (
            temp_home({"ELEVENLABS_API_KEY": "fixture-key"}),
            patch("opticnerve.commands.games.build_detector", return_value=FixedDetector()),
            patch("opticnerve.commands.games.body_lease", side_effect=RuntimeError("the camera is busy")),
            patch("opticnerve.commands.games.generated_music") as generated,
        ):
            code, _, stderr = run_cli(["game", "statues", "--music-generate", "--video-latency", "0"])
        self.assertEqual(code, 1, stderr)
        self.assertIn("busy", stderr)
        generated.assert_not_called()

    def test_live_game_counts_in_memory(self):
        from opticnerve.commands import games as games_command

        class Done:
            rounds_played = 2
            interrupted = False

        class Game:
            def run(self):
                return Done()

        with temp_home():
            config = Config.load()
            self.assertEqual(games_command.play(config, Game(), dry_run=False), 0)
            self.assertEqual(games_command.play(config, Game(), dry_run=True), 0)
            self.assertEqual(memory.stats()["games_played"], 1)


if __name__ == "__main__":
    unittest.main()
