from __future__ import annotations

import dataclasses
import itertools
import json
import threading
import time
import unittest
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import numpy as np

from opticnerve import ptz as ptz_module
from opticnerve.body import RecordingBody
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.live import WATCH_SLEEP_RULES, live_rules
from opticnerve.mind import house
from opticnerve.mind.arrival import arrive
from opticnerve.mind.camera_model import C210
from opticnerve.mind.house import HouseDiary, HouseMap, zone_of
from opticnerve.mind.loop import (
    DAY_LOOK_SPEED,
    MIND_PRIORITY,
    MUTED_NOTE,
    SEEK_PRIORITY,
    Catalog,
    DecisionError,
    InnerMind,
    check_talk,
    frame_light,
    parse_decision,
    plan_action,
)
from opticnerve.mind.seek import SEEK_PANS, SeekError, look_around, parse_seek, sweep_order
from opticnerve.pet.engine import PetEngine
from opticnerve.pet.faces import Face, Sighting
from opticnerve.pet.rules import Step, load_rules
from opticnerve.pet.senses import Event
from opticnerve.ptz import MoveInterrupted, PtzSession, position_degrees
from opticnerve.realtime import VisionState
from opticnerve.voice import spoken_text
from tests.helpers import CAMERA_ENV, temp_home

NIGHT = datetime(2026, 11, 19, 3, 0, tzinfo=timezone.utc)
MORNING = datetime(2026, 11, 19, 9, 30, tzinfo=timezone.utc)
CATALOG = Catalog(gestures=("curious", "stretch"), emotions=("happy",), sounds=("chirp",))


class FakeOnvif:
    """An ONVIF PTZ service whose head reaches the target after a few status polls."""

    def __init__(self, start=(0.0, 0.0), polls_to_arrive=2, reach=None):
        self.position = start
        self.target = start
        self.polls_left = 0
        self.polls_to_arrive = polls_to_arrive
        self.reach = reach
        self.calls: List[str] = []
        self.moves: List[Any] = []

    def create_type(self, name):
        return MagicMock(name=name)

    def AbsoluteMove(self, request):
        self.calls.append("absolute")
        self.moves.append(request.Position["PanTilt"])
        self.target = self.reach or (request.Position["PanTilt"]["x"], request.Position["PanTilt"]["y"])
        self.polls_left = self.polls_to_arrive

    def GetStatus(self, request):
        if self.polls_left > 0:
            self.polls_left -= 1
            step = 1.0 / (self.polls_left + 1)
            x = self.position[0] + (self.target[0] - self.position[0]) * step
            y = self.position[1] + (self.target[1] - self.position[1]) * step
            self.position = (x, y)
        else:
            self.position = self.target
        return {"Position": {"PanTilt": {"x": self.position[0], "y": self.position[1]}}}

    def Stop(self, request):
        self.calls.append("stop")


def wobble(fake):
    """A head that keeps moving between two positions: it never settles."""
    positions = itertools.cycle([(0.1, 0.0), (0.3, 0.0)])
    fake.GetStatus = lambda request: {"Position": {"PanTilt": dict(zip("xy", next(positions)))}}


def fast_polls():
    return patch.multiple(ptz_module, LOOK_AT_POLL_SECONDS=0.01, LOOK_AT_MIN_SECONDS=0.05, STOP_POLL_SECONDS=0.005)


class PtzLookAtTests(unittest.TestCase):
    def session(self, fake):
        with temp_home(CAMERA_ENV):
            session = PtzSession(Config.load())
        session._ptz = fake
        session._profile = MagicMock(token="profile-1")
        return session

    def test_look_at_moves_to_the_absolute_position_and_reports_where_it_settled(self):
        fake = FakeOnvif(start=(0.1, -0.1))
        session = self.session(fake)
        with fast_polls():
            settled = session.look_at(-0.5, 0.2, 0.3)
        self.assertEqual(fake.moves, [{"x": -0.5, "y": 0.2}])
        self.assertAlmostEqual(settled[0], -0.5)
        self.assertAlmostEqual(settled[1], 0.2)
        self.assertNotIn("stop", fake.calls)

    def test_a_head_stopped_short_of_the_target_counts_as_settled_where_it_is(self):
        fake = FakeOnvif(reach=(0.9, 0.0))
        session = self.session(fake)
        with fast_polls():
            self.assertEqual(session.look_at(1.0, 0.0, 0.5), (0.9, 0.0))

    def test_positions_outside_the_range_are_refused_before_moving(self):
        fake = FakeOnvif()
        session = self.session(fake)
        for pan, tilt in ((1.2, 0.0), (0.0, -1.5), (True, 0.0)):
            with self.assertRaises(ConfigError):
                session.look_at(pan, tilt, 0.3)
        with self.assertRaises(ConfigError):
            session.look_at(0.0, 0.0, 0.0)
        self.assertEqual(fake.calls, [])

    def test_stop_from_another_thread_interrupts_the_look_and_stops_the_motor(self):
        fake = FakeOnvif()
        wobble(fake)
        session = self.session(fake)
        moving = threading.Event()
        original = fake.AbsoluteMove

        def absolute(request):
            original(request)
            moving.set()

        fake.AbsoluteMove = absolute
        threading.Thread(target=lambda: moving.wait(5) and session.stop(), daemon=True).start()
        with fast_polls():
            with self.assertRaises(MoveInterrupted):
                session.look_at(0.8, 0.0, 0.3)
        self.assertGreaterEqual(fake.calls.count("stop"), 1)

    def test_a_head_that_never_settles_is_stopped_and_reported(self):
        fake = FakeOnvif()
        wobble(fake)
        session = self.session(fake)
        with (
            fast_polls(),
            patch.object(ptz_module, "LOOK_AT_TIMEOUT_SECONDS", 0.1),
            patch.object(ptz_module, "LOOK_AT_SECONDS_PER_UNIT", 0.0),
        ):
            with self.assertRaisesRegex(RuntimeError, "did not settle"):
                session.look_at(0.8, 0.0, 0.3)
        self.assertEqual(fake.calls[-1], "stop")

    def test_the_position_answers_while_another_thread_is_moving(self):
        fake = FakeOnvif(start=(0.2, 0.1))
        session = self.session(fake)
        holding, release = threading.Event(), threading.Event()

        def long_move():
            with session._lock:
                holding.set()
                release.wait(5)

        mover = threading.Thread(target=long_move, daemon=True)
        mover.start()
        self.assertTrue(holding.wait(5))
        result: List[Any] = []
        reader = threading.Thread(target=lambda: result.append(session.position()), daemon=True)
        reader.start()
        reader.join(2)
        release.set()
        mover.join(5)
        self.assertEqual(result, [(0.2, 0.1)])

    def test_a_camera_without_a_position_fails_clearly(self):
        fake = FakeOnvif()
        fake.GetStatus = lambda request: {"MoveStatus": "IDLE"}
        session = self.session(fake)
        with self.assertRaisesRegex(RuntimeError, "did not report its head position"):
            session.position()

    def test_degrees_are_approximate_from_the_center(self):
        self.assertEqual(position_degrees(0.0, 0.0), (0, 0))
        self.assertEqual(position_degrees(-1.0, 1.0), (-170, 35))


class MindTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.home = self.enterContext(temp_home({"OPTICNERVE_QUIET_HOURS": "22:30-09:00", "OPTICNERVE_LANGUAGE": "es"}))
        self.config = Config.load()


class RecordingBodyLookTests(MindTestCase):
    def test_look_at_is_recorded_and_moves_the_simulated_head(self):
        body = RecordingBody(self.config, time_scale=0.0, position=(0.1, 0.0))
        entry = body.look_at(-0.6, 0.3, 0.3)
        self.assertEqual(body.position(), (-0.6, 0.3))
        self.assertEqual((entry["action"], entry["pan"], entry["tilt"]), ("look_at", -0.6, 0.3))
        with self.assertRaises(ConfigError):
            body.look_at(2.0, 0.0)


class EnginePerformTests(MindTestCase):
    def engine(self, body: Optional[RecordingBody] = None, **changes: Any):
        config = dataclasses.replace(self.config, **changes)
        body = body or RecordingBody(config, time_scale=0.0)
        records: List[Dict[str, Any]] = []
        engine = PetEngine(config, body, load_rules(config), seed=1, log=records.append, time_scale=0.0)
        self.addCleanup(engine.close)
        return engine, body, records

    def test_a_performed_look_runs_and_reports_where_the_head_went(self):
        engine, body, _ = self.engine(quiet_hours=None)
        handle = engine.perform("mind-look", [Step("look", {"pan": 0.4, "tilt": 0.0, "speed": 0.3})], MIND_PRIORITY)
        outcome = handle.wait(5)
        self.assertEqual(outcome["outcome"], "done")
        self.assertEqual(outcome["steps"][0]["result"]["action"], "look_at")
        self.assertEqual(body.position(), (0.4, 0.0))

    def test_speech_is_skipped_in_quiet_hours_even_when_performed(self):
        engine, body, _ = self.engine(quiet_hours=(0, 24 * 60 - 1))
        outcome = engine.perform("mind-say", [Step("say", "hola")], MIND_PRIORITY).wait(5)
        self.assertEqual(outcome["steps"], [{"step": {"say": "hola"}, "skipped": "quiet_hours"}])
        self.assertEqual(body.actions, [])

    def test_the_motion_budget_also_limits_the_mind(self):
        engine, body, _ = self.engine(quiet_hours=None, pet_max_moves_per_hour=0)
        outcome = engine.perform("mind-look", [Step("look", {"pan": 0.4, "tilt": 0.0, "speed": 0.3})], MIND_PRIORITY).wait(5)
        self.assertEqual(outcome["steps"][0]["skipped"], "motion_budget")
        self.assertEqual(body.position(), (0.0, 0.0))

    def test_the_mind_is_told_the_moves_it_has_left_and_when_the_next_comes_back(self):
        engine, _, _ = self.engine(quiet_hours=None, pet_max_moves_per_hour=3)
        mind = InnerMind(self.config, body=engine.body, brain=None, frame=lambda: b"", log=lambda record: None)
        mind.attach(engine)

        def situation():
            return mind.situation("timer", MORNING, False, (0.0, 0.0), "lit", 0.5)

        self.assertEqual((situation()["moves_left"], "next_move_in_minutes" in situation()), (2, False))
        for pan in (0.2, 0.4):
            self.assertTrue(engine.wait_until_idle(5))
            look = Step("look", {"pan": pan, "tilt": 0.0, "speed": 0.3})
            self.assertEqual(engine.perform("mind-look", [look], MIND_PRIORITY).wait(5)["outcome"], "done")
        spent = situation()
        self.assertEqual((spent["moves_left"], spent["next_move_in_minutes"]), (0, 60), "idle life's 2 of 3 are spent")
        self.assertEqual(engine.moves_left("responsive"), (1, None), "the reserve for reacting is still there")
        with self.assertRaisesRegex(ValueError, "ambient"):
            engine.moves_left("survey")
        # An emotion without a move left is only its sound, and in a muted run nothing at all: the mind hears so.
        self.assertTrue(engine.wait_until_idle(5))
        outcome = engine.perform("mind-emotion", [Step("express", "happy")], MIND_PRIORITY).wait(5)
        self.assertEqual(mind._outcome_text(outcome, Step("express", "happy")), ("only its sound: motion_budget", False))
        muted = InnerMind(self.config, body=engine.body, brain=None, frame=lambda: b"", log=lambda record: None, muted=True)
        self.assertEqual(muted._outcome_text(outcome, Step("express", "happy")), ("refused: motion_budget", False))

    def test_a_post_asked_in_a_conversation_stays_in_the_situation_until_another_ends_it(self):
        engine, _, _ = self.engine(quiet_hours=None)
        mind = InnerMind(self.config, body=engine.body, brain=None, frame=lambda: b"", log=lambda record: None)
        mind.attach(engine)

        def situation():
            return mind.situation("timer", MORNING, False, (0.0, 0.0), "lit", 0.5)

        self.assertNotIn("asked_to_stay", situation())
        mind.keep_post((-0.391, -0.806))
        post = situation()["asked_to_stay"]
        self.assertEqual((post["pan"], post["tilt"]), (-0.39, -0.81))
        self.assertRegex(post["since"], r"^\d\d:\d\d$")
        mind.keep_post(None)
        self.assertNotIn("asked_to_stay", situation())

    def test_after_step_runs_between_steps_and_can_end_the_behavior(self):
        engine, body, _ = self.engine(quiet_hours=None)
        seen: List[Any] = []

        def after(index: int) -> bool:
            seen.append((index, body.position()))
            return index < 1

        steps = [Step("look", {"pan": pan, "tilt": 0.0, "speed": 0.5}) for pan in (0.4, -0.4, 0.8)]
        outcome = engine.perform("mind-seek", steps, MIND_PRIORITY, kind="responsive", after_step=after).wait(5)
        self.assertEqual(outcome["outcome"], "aborted")
        self.assertEqual(seen, [(0, (0.4, 0.0)), (1, (-0.4, 0.0))])
        self.assertEqual(body.position(), (-0.4, 0.0))

    def test_responsive_moves_use_the_whole_motion_budget(self):
        engine, body, _ = self.engine(quiet_hours=None, pet_max_moves_per_hour=1)
        look = [Step("look", {"pan": 0.4, "tilt": 0.0, "speed": 0.3})]
        self.assertEqual(engine.perform("mind-look", look, MIND_PRIORITY).wait(5)["steps"][0]["skipped"], "motion_budget")
        outcome = engine.perform("mind-face", look, MIND_PRIORITY, kind="responsive").wait(5)
        self.assertEqual(outcome["outcome"], "done")
        self.assertEqual(body.position(), (0.4, 0.0))
        with self.assertRaises(ValueError):
            engine.perform("mind-look", look, MIND_PRIORITY, kind="lively")

    def test_a_survey_maps_the_house_outside_the_motion_budget(self):
        engine, body, _ = self.engine(quiet_hours=None, pet_max_moves_per_hour=1)
        steps = [Step("look", {"pan": pan, "tilt": 0.0, "speed": 0.5}) for pan in (-0.4, 0.2, 0.8)]
        outcome = engine.perform("mind-scan", steps, MIND_PRIORITY, kind="survey").wait(5)
        self.assertEqual(outcome["outcome"], "done")
        self.assertFalse(any("skipped" in entry for entry in outcome["steps"]))
        self.assertEqual(body.position(), (0.8, 0.0))
        self.assertEqual(engine.moves_last_hour(), 0, "the pet's own moves are still all there")

    def test_a_busy_or_paused_pet_refuses(self):
        engine, _, _ = self.engine(quiet_hours=None)
        engine.pause()
        self.assertEqual(engine.perform("mind-look", [Step("gesture", "curious")], MIND_PRIORITY), "paused")
        engine.resume()
        first = engine.perform("mind-wait", [Step("wait", 0.0)], MIND_PRIORITY)
        self.assertIsNotNone(first.wait(5))


class HouseTests(MindTestCase):
    def test_the_house_prompt_speaks_in_the_degrees_of_its_own_head(self):
        from opticnerve.mind.camera_model import C200
        from opticnerve.mind.house import house_prompt

        # A C200's +pan looks the other way: its degrees have the sign the mind's situation gives them.
        self.assertIn("about -85 and 0 degrees", house_prompt((0.5, 0.0), C200, HouseMap(""), HouseDiary("")))
        self.assertIn("about 85 and 0 degrees", house_prompt((0.5, 0.0), C210, HouseMap(""), HouseDiary("")))

    def test_the_map_keeps_notes_and_interest_by_zone_and_only_eye_level_is_unexplored(self):
        house_map = HouseMap("")
        self.assertEqual(len(house_map.unexplored()), house.PAN_ZONES)
        self.assertTrue(all(zone["tilt"] == 0.0 for zone in house_map.unexplored()))
        self.assertEqual(house_map.unexplored()[0], {"pan": -0.8, "tilt": 0.0})
        house_map.record(-0.85, 0.05, "window with curtains", "night-vision", NIGHT, interest=2)
        house_map.record(-0.75, -0.1, "window, sun\ncoming in", "lit", MORNING)
        zones = HouseMap("").known()
        self.assertEqual(len(zones), 1)
        self.assertEqual(zones[0]["interest"], 2, "a note without interest keeps the one known")
        with self.assertRaises(ValueError):
            house_map.record(0.0, 0.0, "a door", "lit", MORNING, interest=4)
        self.assertEqual(zones[0]["note"], "window, sun coming in")
        self.assertEqual(zones[0]["night_vision_note"], "window with curtains")
        self.assertEqual(zones[0]["visits"], 2)
        self.assertNotIn({"pan": -0.8, "tilt": 0.0}, HouseMap("").unexplored())
        self.assertEqual(zone_of(1.0, 1.0), (house.PAN_ZONES - 1, house.TILT_BANDS - 1))

    def test_a_broken_map_fails_with_a_way_out(self):
        path = self.home / house.HOUSE_DIR / house.MAP_FILE
        path.parent.mkdir(parents=True)
        path.write_text("{not json", encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "delete it to start a new map"):
            HouseMap("")

    def test_the_diary_appends_and_trims(self):
        diary = HouseDiary("")
        with patch.multiple(house, DIARY_KEEP=3, DIARY_TRIM_AT=4):
            for number in range(6):
                diary.append(f"note {number}", NIGHT, pan=0.1, tilt=0.0)
        # Trimmed to 3 when the fifth note made it 5 (> 4); the sixth makes it 4 again.
        self.assertEqual([entry["text"] for entry in diary.entries()], ["note 2", "note 3", "note 4", "note 5"])
        self.assertEqual(diary.recent(1)[0]["pan"], 0.1)
        with self.assertRaises(ValueError):
            diary.append("  ", NIGHT)


class DecisionTests(unittest.TestCase):
    def test_the_json_object_is_found_inside_extra_text(self):
        decision = parse_decision(
            'Claro: {"mode": "night", "see": "una ventana", "action": {"type": "look", "pan": -0.5, "tilt": 0}, "diary": null, "why": "explorar"} ¡listo!'
        )
        self.assertEqual(
            (decision.mode, decision.see, decision.action["type"], decision.diary), ("night", "una ventana", "look", None)
        )

    def test_a_missing_action_is_a_rest_and_an_unknown_one_is_refused(self):
        self.assertEqual(parse_decision('{"see": "x"}').action, {"type": "rest"})
        with self.assertRaises(DecisionError):
            parse_decision('{"action": {"type": "dance"}}')
        with self.assertRaises(DecisionError):
            parse_decision("no json here")

    def test_looks_are_clamped_and_slower_at_night(self):
        steps, refused = plan_action(
            {"type": "look", "pan": -3, "tilt": 0.3}, catalog=CATALOG, quiet=True, can_speak=False, position=(0, 0)
        )
        self.assertIsNone(refused)
        self.assertEqual(steps[0].value, {"pan": -1.0, "tilt": 0.3, "speed": 0.15})
        steps, refused = plan_action(
            {"type": "look", "pan": 0.02, "tilt": 0.0}, catalog=CATALOG, quiet=False, can_speak=True, position=(0, 0)
        )
        self.assertEqual((steps, refused), ([], "the head is already there"))
        self.assertEqual(
            plan_action({"type": "look", "pan": "left"}, catalog=CATALOG, quiet=False, can_speak=True, position=(0, 0))[1],
            "look needs numeric pan and tilt",
        )

    def test_the_ceiling_is_looked_at_only_after_an_event(self):
        look = {"type": "look", "pan": 0.2, "tilt": 0.6}
        steps, refused = plan_action(look, catalog=CATALOG, quiet=False, can_speak=True, position=(0, 0))
        self.assertEqual(steps, [])
        self.assertIn("ceiling", refused)
        steps, refused = plan_action(look, catalog=CATALOG, quiet=False, can_speak=True, position=(0, 0), allow_up=True)
        self.assertIsNone(refused)
        self.assertEqual(steps[0].value["tilt"], 0.6)
        self.assertEqual(parse_decision('{"action": {"type": "rest"}, "interest": 3}').interest, 3)
        for bad in ("9", "true", '"high"'):
            self.assertIsNone(parse_decision('{"action": {"type": "rest"}, "interest": ' + bad + "}").interest)

    def test_a_place_is_looked_at_by_name_even_up_high(self):
        places = [{"name": "window 2", "pan": -0.6, "tilt": 0.5, "interest": 2}]
        steps, refused = plan_action(
            {"type": "look", "place": " Window  2"}, catalog=CATALOG, quiet=False, can_speak=True, position=(0, 0), places=places
        )
        self.assertIsNone(refused)
        self.assertEqual((steps[0].value["pan"], steps[0].value["tilt"]), (-0.6, 0.5))
        steps, refused = plan_action(
            {"type": "look", "place": "fridge"}, catalog=CATALOG, quiet=False, can_speak=True, position=(0, 0), places=places
        )
        self.assertEqual(steps, [])
        self.assertIn("unknown place", refused)

    def test_quiet_hours_allow_only_slow_looks(self):
        for action in (
            {"type": "gesture", "name": "curious"},
            {"type": "emotion", "name": "happy"},
            {"type": "sound", "name": "chirp"},
            {"type": "say", "text": "hola"},
        ):
            steps, refused = plan_action(action, catalog=CATALOG, quiet=True, can_speak=True, position=(0, 0))
            self.assertEqual(steps, [])
            self.assertIn("quiet hours", refused)

    def test_a_muted_run_refuses_sounds_but_keeps_emotions(self):
        sound = {"type": "sound", "name": "chirp"}
        self.assertEqual(
            plan_action(sound, catalog=CATALOG, quiet=False, can_speak=False, position=(0, 0), muted=True), ([], MUTED_NOTE)
        )
        self.assertEqual(
            plan_action(
                {"type": "emotion", "name": "happy"}, catalog=CATALOG, quiet=False, can_speak=False, position=(0, 0), muted=True
            )[0],
            [Step("express", "happy")],
        )

    def test_only_known_names_and_clean_short_speech(self):
        self.assertEqual(
            plan_action({"type": "gesture", "name": "moonwalk"}, catalog=CATALOG, quiet=False, can_speak=True, position=(0, 0))[
                1
            ],
            "unknown gesture 'moonwalk'",
        )
        self.assertEqual(
            plan_action({"type": "emotion", "name": "happy"}, catalog=CATALOG, quiet=False, can_speak=True, position=(0, 0))[0],
            [Step("express", "happy")],
        )
        steps, _ = plan_action(
            {"type": "say", "text": "*pita* ¡Buenos días! {owner}"}, catalog=CATALOG, quiet=False, can_speak=True, position=(0, 0)
        )
        self.assertEqual(steps, [Step("say", "¡Buenos días! owner")])
        self.assertIn(
            "not possible",
            plan_action({"type": "say", "text": "hola"}, catalog=CATALOG, quiet=False, can_speak=False, position=(0, 0))[1],
        )
        self.assertIn(
            "too long",
            plan_action({"type": "say", "text": "a" * 200}, catalog=CATALOG, quiet=False, can_speak=True, position=(0, 0))[1],
        )

    def test_talk_needs_words_and_is_refused_at_night_or_when_not_possible(self):
        self.assertEqual(
            check_talk({"about": "Buenos días *sonríe* \U0001f305"}, quiet=False, can_talk=True), ("Buenos días", None)
        )
        self.assertEqual(check_talk({"about": "hola"}, quiet=True, can_talk=True), (None, "quiet hours: no voice"))
        self.assertIn("can_talk", check_talk({"about": "hola"}, quiet=False, can_talk=False)[1])
        self.assertIn("about", check_talk({"type": "talk"}, quiet=False, can_talk=True)[1])
        self.assertEqual(parse_decision('{"action": {"type": "talk", "about": "hola"}}').action["type"], "talk")

    def test_spoken_text_drops_stage_directions_and_emoji(self):
        self.assertEqual(spoken_text("*beeps* Hi! \U0001f60a\U0001f44d\U0001f3fd [pause] ok ❤️"), "Hi! ok")


def jpeg(image: np.ndarray) -> bytes:
    import cv2

    ok, data = cv2.imencode(".jpg", image)
    assert ok
    return data.tobytes()


class LightTests(unittest.TestCase):
    def test_infrared_gray_color_and_darkness_are_told_apart(self):
        gray = np.full((90, 160, 3), 110, np.uint8)
        color = np.zeros((90, 160, 3), np.uint8)
        color[:, :80] = (30, 90, 200)
        color[:, 80:] = (180, 140, 40)
        self.assertEqual(frame_light(jpeg(gray))[0], "night-vision")
        self.assertEqual(frame_light(jpeg(color))[0], "lit")
        self.assertEqual(frame_light(jpeg(np.full((90, 160, 3), 5, np.uint8))), ("dark", 0.02))


class FakeBrain:
    name = "fake"
    model = "fake-1"

    def __init__(self, answers: List[Dict[str, Any]]):
        self.answers = list(answers)
        self.situations: List[Dict[str, Any]] = []

    def think(self, instructions: str, prompt: str, images: Any = ()) -> str:
        self.situations.append(json.loads(prompt))
        self.instructions = instructions
        self.images = list(images)
        return json.dumps(self.answers.pop(0))


CENTERED_FACE = Face(x=0.45, y=0.4, width=0.1, height=0.2, score=0.9, yaw_ratio=0.0)


class FakeWatch:
    """Face checks as the vision sense publishes them: a centered face when the head points at ``faces_at``."""

    def __init__(self, body, faces_at=(), in_view=False, last_seen=None):
        self.body = body
        self.faces_at = tuple(faces_at)
        self.in_view = in_view
        self._last_seen = last_seen
        self.checks = 0

    def _sighting(self, at):
        pan = self.body.position()[0]
        faces = (CENTERED_FACE,) if any(abs(pan - stop) < 1e-6 for stop in self.faces_at) else ()
        return Sighting(at, faces, self.body.position())

    def latest(self, max_age):
        return Sighting(time.monotonic(), (CENTERED_FACE,) if self.in_view else (), self.body.position())

    def last_seen(self):
        return self._last_seen

    def age(self, sighting):
        return 1.0

    def wait_newer(self, after, timeout):
        self.checks += 1
        return self._sighting(after + 1.0)


class FakeHandle:
    def __init__(self, outcome):
        self.outcome = outcome

    def wait(self, timeout=None):
        return self.outcome


class FakeEngine:
    def __init__(self, body, state="idle", present=False):
        self.body = body
        self.state = state
        self.present = present
        self.performed: List[Any] = []
        self.kinds: List[str] = []
        self.stopped = False

    def stop(self):
        self.stopped = True

    def conditions(self):
        return {"present": self.present}

    def moves_left(self, kind="ambient"):
        return 20, None

    def perform(self, name, steps, priority, kind="ambient", after_step=None):
        self.performed.append((name, steps, priority))
        self.kinds.append(kind)
        results = []
        for index, step in enumerate(steps):
            if step.action == "look":
                entry = self.body.look_at(step.value["pan"], step.value["tilt"], step.value["speed"])
                results.append({"step": step.as_dict(), "result": entry})
            else:
                results.append({"step": step.as_dict(), "result": {}})
            if after_step is not None and not after_step(index):
                return FakeHandle({"outcome": "aborted", "steps": results})
        return FakeHandle({"outcome": "done", "steps": results})


class InnerMindTests(MindTestCase):
    def mind(
        self,
        answers,
        frames,
        wall,
        present=False,
        state="idle",
        call=None,
        greet=False,
        faces_at=(),
        in_view=False,
        muted=False,
        vision=None,
        household=lambda: True,
    ):
        body = RecordingBody(self.config, time_scale=0.0)
        watch = FakeWatch(body, faces_at, in_view)
        brain = FakeBrain(answers)
        records: List[Dict[str, Any]] = []
        frame_iter = iter(frames)
        clock = {"now": wall}
        mind = InnerMind(
            self.config,
            body=body,
            brain=brain,
            frame=lambda: next(frame_iter),
            log=records.append,
            wall_clock=lambda: clock["now"],
            greet=greet,
            watch=watch,
            muted=muted,
            vision=vision,
        )
        engine = FakeEngine(body, state=state, present=present)
        mind.attach(engine, call=call, household=household)
        return mind, brain, engine, body, records, clock

    def test_a_muted_mind_never_speaks_nor_plays_a_sound_and_hears_that_it_was_called(self):
        frame = jpeg(np.full((90, 160, 3), 110, np.uint8))
        say = {"see": "", "action": {"type": "say", "text": "Buenos días"}, "why": ""}
        sound = {"see": "", "action": {"type": "sound", "name": "hello"}, "why": ""}
        emotion = {"see": "", "action": {"type": "emotion", "name": "happy"}, "why": ""}
        mind, brain, engine, _, records, _ = self.mind([say, sound, emotion], [frame] * 3, MORNING, present=True, muted=True)
        mind.observe_event(Event("called", 0.0, {"by": "name"}))
        for _ in range(3):
            mind.turn("timer")
        situation = brain.situations[0]
        self.assertEqual((situation["can_speak"], situation["can_talk"]), (False, False))
        self.assertEqual(situation["speech_note"], MUTED_NOTE)
        self.assertEqual([event["event"] for event in situation["recent_events"]], ["called"])
        results = [record["result"] for record in records if record["type"] == "mind"]
        self.assertEqual(results[:2], ["refused: speaking is not possible now (see can_speak)", f"refused: {MUTED_NOTE}"])
        # An emotion is only its gesture there: the muted body leaves its sound out.
        self.assertEqual(engine.performed[-1][1], [Step("express", "happy")])

    def test_a_detail_inspection_holds_the_head_with_the_speed_of_a_look(self):
        pocket = {"usb_video_device": "cam", "video_source": "webcam:cam", "audio_source": "mic:cam"}
        self.config = dataclasses.replace(self.config, camera_model="POCKET3", **pocket)
        frame = jpeg(np.full((90, 160, 3), 110, np.uint8))
        detail = {"see": "", "action": {"type": "inspect_detail", "factor": 2}, "why": ""}
        mind, _, engine, body, records, _ = self.mind([detail], [frame], MORNING)
        body.inspect_detail = lambda factor: b"detail"  # no USB camera here
        mind.turn("timer")
        self.assertEqual(engine.performed[-1][1][0].value["speed"], DAY_LOOK_SPEED)
        self.assertEqual([record["result"] for record in records if record["type"] == "mind"], ["done"])

    def test_image_sharing_off_keeps_the_mind_from_looking(self):
        frame = jpeg(np.full((90, 160, 3), 110, np.uint8))
        closed = VisionState("off")
        mind, brain, _, _, records, _ = self.mind([], [frame], MORNING, vision=closed)
        self.assertFalse(mind.turn("timer"))
        self.assertEqual((brain.situations, records[-1]["vision"]), ([], "off"))

        closing = VisionState("on-demand")

        def frames():
            closing.set_enabled(False)  # "close your eyes" while the frame is taken
            yield frame

        mind, brain, _, _, records, _ = self.mind([], frames(), MORNING, vision=closing)
        self.assertFalse(mind.turn("timer"))
        self.assertEqual((brain.situations, records[-1]["vision"]), ([], "turned off"))
        # Nor does it look for anyone to greet.
        cues, call = self.caller()
        mind, _, engine, _, records, _ = self.mind([], [], MORNING, vision=VisionState("off"), call=call, greet=True)
        mind.greet()
        self.assertEqual((cues, engine.performed), ([], []))
        self.assertIn("image sharing is off", records[-1]["result"])
        # Eyes closed after the turn looked: a talk that would look for someone first does not.
        talking = VisionState("on-demand")

        def think(*_: Any) -> str:
            talking.set_enabled(False)
            return json.dumps({"see": "", "action": {"type": "talk", "about": "Hola"}, "why": ""})

        mind, brain, engine, _, records, _ = self.mind([], [frame], MORNING, vision=talking, call=call, present=True)
        brain.think = think
        mind.turn("timer")
        self.assertEqual((cues, engine.performed), ([], []))
        self.assertIn("image sharing was turned off", [r for r in records if r["type"] == "mind"][0]["result"])

    def caller(self, status: str = "opening"):
        cues: List[str] = []

        def call(cue: str, household: str = "") -> str:
            # What only the household may hear comes apart: the conversation adds it if they still are.
            cues.append(cue + (f" HOUSEHOLD:{household}" if household else ""))
            return status

        return cues, call

    def test_talk_opens_a_conversation_where_the_pet_speaks_first(self):
        frame = jpeg(np.full((90, 160, 3), 110, np.uint8))
        talk = {"see": "", "action": {"type": "talk", "about": "Amaneció a las 06:34.", "in_view": True}, "why": ""}
        rest = {"see": "", "action": {"type": "rest"}, "why": ""}
        cues, call = self.caller()
        mind, brain, engine, _, records, _ = self.mind([talk, rest], [frame, frame], MORNING, present=True, call=call)
        mind.turn("timer")
        self.assertTrue(brain.situations[0]["can_talk"])
        self.assertEqual(len(cues), 1)
        self.assertIn("you open this conversation yourself", cues[0])
        self.assertIn("Amaneció a las 06:34.", cues[0])
        self.assertEqual(engine.performed, [])  # in view: no need to look for them
        self.assertEqual(mind.diary.recent(1)[0]["kind"], "morning")
        record = [r for r in records if r["type"] == "mind"][0]
        self.assertTrue(record["result"].startswith("done"))
        mind.turn("timer")  # the conversation is taking the body: no turn in between
        self.assertEqual((records[-1]["type"], records[-1]["pet_state"]), ("mind_skip", "talking"))
        self.assertEqual(len(brain.situations), 1)
        mind._quiet_until = 0.0
        mind.turn("timer")
        self.assertFalse(brain.situations[1]["can_talk"])
        self.assertNotIn("night_summary", brain.situations[1])

    def test_talk_looks_for_a_face_first_and_turns_to_it_without_asking_the_brain(self):
        frame = jpeg(np.full((90, 160, 3), 110, np.uint8))
        talk = {"see": "", "action": {"type": "talk", "about": "Hola", "in_view": False}, "why": ""}
        cues, call = self.caller()
        mind, brain, engine, body, records, _ = self.mind(
            [talk], [frame] * 6, MORNING, present=True, call=call, faces_at=[SEEK_PANS[3]]
        )
        mind.turn("timer")
        self.assertEqual([name for name, _, _ in engine.performed], ["mind-seek", "mind-face"])
        self.assertEqual([step.value["pan"] for step in engine.performed[0][1]], list(SEEK_PANS))
        self.assertEqual(engine.kinds, ["responsive", "responsive"])
        self.assertEqual([priority for _, _, priority in engine.performed], [SEEK_PRIORITY, SEEK_PRIORITY])
        self.assertEqual(len(brain.situations), 1, "a face answers: no question to the brain")
        np.testing.assert_allclose(body.position(), (SEEK_PANS[3], 0.0), atol=0.02)  # the lens center is a bit off
        self.assertEqual(len(cues), 1)
        seek = [r for r in records if r["type"] == "mind_seek"][0]
        self.assertEqual((seek["found_by"], seek["result"]), ("face", "facing them"))
        self.assertEqual(seek["stops"], list(SEEK_PANS[:3]), "the sweep ends at the stop with the face")

    def test_without_a_face_the_brain_finds_the_person_in_the_stop_pictures(self):
        frame = jpeg(np.full((90, 160, 3), 110, np.uint8))
        talk = {"see": "", "action": {"type": "talk", "about": "Hola", "in_view": False}, "why": ""}
        cues, call = self.caller()
        mind, brain, engine, body, records, _ = self.mind([talk, {"person": 3}], [frame] * 6, MORNING, present=True, call=call)
        mind.turn("timer")
        self.assertEqual(len(brain.images), 5)
        self.assertIn("Do not describe anyone", brain.instructions)
        self.assertEqual(body.position(), (SEEK_PANS[3], 0.0))
        seek = [r for r in records if r["type"] == "mind_seek"][0]
        self.assertEqual(seek["found_by"], "brain")
        self.assertEqual(len(cues), 1)

    def test_nobody_found_means_no_conversation(self):
        frame = jpeg(np.full((90, 160, 3), 110, np.uint8))
        talk = {"see": "", "action": {"type": "talk", "about": "Hola"}, "why": ""}
        cues, call = self.caller()
        mind, _, engine, _, records, _ = self.mind([talk, {"person": None}], [frame] * 6, MORNING, present=True, call=call)
        mind.turn("timer")
        self.assertEqual(cues, [])
        self.assertEqual([name for name, _, _ in engine.performed], ["mind-seek"])
        record = [r for r in records if r["type"] == "mind"][0]
        self.assertIn("nobody in sight", record["result"])

    def test_greet_faces_someone_in_view_and_tells_the_night(self):
        frame = jpeg(np.full((90, 160, 3), 110, np.uint8))
        cues, call = self.caller()
        mind, _, engine, _, records, _ = self.mind([], [frame], MORNING, call=call, greet=True, in_view=True)
        mind.greet()
        self.assertEqual([name for name, _, _ in engine.performed], ["mind-face"], "in view: no sweep")
        self.assertIn("Greet them", cues[0])
        self.assertIn("HOUSEHOLD: [Then tell them in one or two sentences what you noticed during the night", cues[0])
        self.assertEqual(records[-1]["type"], "mind_greet")
        self.assertTrue(records[-1]["result"].startswith("done"))
        self.assertEqual(mind.diary.recent(1)[0]["kind"], "morning")

    def test_the_night_is_told_only_to_people_of_the_house(self):
        frame = jpeg(np.full((90, 160, 3), 110, np.uint8))
        cues, call = self.caller()
        mind, _, _, _, _, _ = self.mind([], [frame], MORNING, call=call, greet=True, in_view=True, household=lambda: False)
        mind.greet()
        self.assertIn("Greet them", cues[0])
        self.assertNotIn("during the night", cues[0])
        self.assertEqual([entry for entry in mind.diary.entries() if entry["kind"] == "morning"], [])
        rest = {"see": "", "action": {"type": "rest"}, "why": ""}
        mind, brain, _, _, _, _ = self.mind([rest], [frame], MORNING, present=True, household=lambda: False)
        mind.turn("timer")
        self.assertNotIn("night_summary", brain.situations[0])
        # Someone of the house was in view when the turn began, a guest is when the conversation would open.
        answers = iter([True, False])
        talk = {"see": "", "action": {"type": "talk", "about": "Cuéntale la noche", "in_view": True}, "why": ""}
        cues, call = self.caller()
        mind, brain, _, _, records, _ = self.mind(
            [talk], [frame], MORNING, call=call, present=True, household=lambda: next(answers)
        )
        mind.turn("timer")
        self.assertIn("night_summary", brain.situations[0])
        self.assertEqual(cues, [])
        self.assertIn("nobody of the house is in view", [r for r in records if r["type"] == "mind"][0]["result"])
        answers = iter([True, False])
        say = {"see": "", "action": {"type": "say", "text": "Esta noche se encendió la luz"}, "why": ""}
        mind, _, engine, _, records, _ = self.mind([say], [frame], MORNING, present=True, household=lambda: next(answers))
        mind.turn("timer")
        self.assertEqual(engine.performed, [], "not said aloud to a guest")
        self.assertIn("nobody of the house is in view", [r for r in records if r["type"] == "mind"][0]["result"])

    def test_greet_needs_conversations_and_stays_silent_at_night(self):
        mind, _, _, _, records, _ = self.mind([], [], NIGHT, greet=True)
        with self.assertRaises(ConfigError):
            mind.start()
        cues, call = self.caller()
        mind.attach(mind._engine, call=call)
        mind.greet()
        self.assertEqual(cues, [])
        self.assertIn("quiet hours", records[-1]["result"])

    def test_a_busy_conversation_refuses_the_talk(self):
        frame = jpeg(np.full((90, 160, 3), 110, np.uint8))
        talk = {"see": "", "action": {"type": "talk", "about": "Hola", "in_view": True}, "why": ""}
        _, call = self.caller("busy")
        mind, brain, _, _, records, _ = self.mind([talk], [frame], MORNING, present=True, call=call)
        mind.turn("timer")
        record = [r for r in records if r["type"] == "mind"][0]
        self.assertEqual(record["result"], "refused: the conversation could not open (busy)")

    def test_a_turn_sees_decides_moves_and_writes_the_map_and_the_diary(self):
        gray = jpeg(np.full((90, 160, 3), 110, np.uint8))
        answer = {
            "mode": "night",
            "see": "una ventana con cortinas",
            "action": {"type": "look", "pan": -0.6, "tilt": 0.0},
            "diary": "pan 0: ventana; aún de noche",
            "why": "explorar",
        }
        mind, brain, engine, body, records, _ = self.mind([answer], [gray], NIGHT)
        self.assertTrue(mind.turn("timer"))
        situation = brain.situations[0]
        self.assertTrue(situation["quiet_hours"])
        self.assertEqual(situation["light"], "night-vision")
        self.assertFalse(situation["can_speak"])
        self.assertFalse(situation["can_scan"])
        self.assertEqual(situation["head"], {"pan": 0.0, "tilt": 0.0, "degrees": {"pan": 0, "tilt": 0}})
        self.assertIn("Responde SOLO con un objeto JSON", brain.instructions)
        self.assertEqual(engine.performed[0][1], [Step("look", {"pan": -0.6, "tilt": 0.0, "speed": 0.15})])
        self.assertEqual(mind.map.known()[0]["note"], "una ventana con cortinas")
        self.assertEqual(mind.diary.recent(1)[0]["text"], "pan 0: ventana; aún de noche")
        record = [r for r in records if r["type"] == "mind"][0]
        self.assertTrue(record["result"].startswith("done"))

    def test_quiet_hours_refusals_are_fed_back_to_the_next_turn(self):
        gray = jpeg(np.full((90, 160, 3), 110, np.uint8))
        answers = [
            {"see": "", "action": {"type": "sound", "name": "chirp"}, "why": "hola"},
            {"see": "", "action": {"type": "rest"}, "why": "descanso"},
        ]
        mind, brain, engine, _, _, _ = self.mind(answers, [gray, gray], NIGHT)
        self.assertFalse(mind.turn("timer"))
        mind.turn("timer")
        self.assertEqual(engine.performed, [])
        self.assertIn("quiet hours", brain.situations[1]["recent_actions"][0]["result"])

    def test_the_dawn_is_written_by_the_code_and_told_once_in_the_morning(self):
        gray = jpeg(np.full((90, 160, 3), 110, np.uint8))
        color = np.zeros((90, 160, 3), np.uint8)
        color[:, :80] = (30, 90, 200)
        color[:, 80:] = (180, 140, 40)
        rest = {"see": "", "action": {"type": "rest"}, "why": ""}
        say = {"see": "", "action": {"type": "say", "text": "Buenos días. Amaneció a las 7."}, "why": ""}
        mind, brain, engine, _, records, clock = self.mind(
            [rest, rest, say, rest], [gray, jpeg(color), jpeg(color), jpeg(color)], NIGHT, present=True
        )
        mind.turn("timer")
        clock["now"] = datetime(2026, 11, 19, 7, 0, tzinfo=timezone.utc)
        mind.turn("timer")
        light = [entry for entry in mind.diary.entries() if entry["kind"] == "light"]
        self.assertEqual(len(light), 1)
        self.assertIn("night-vision to lit", light[0]["text"])
        self.assertEqual(brain.situations[1]["light_changes"][0]["to"], "lit")
        clock["now"] = MORNING
        mind.turn("timer")
        self.assertIn("night_summary", brain.situations[2])
        self.assertEqual(brain.situations[2]["night_summary"]["light_changes"][0]["at"], "07:00")
        self.assertEqual(engine.performed[-1][1], [Step("say", "Buenos días. Amaneció a las 7.")])
        mind.turn("timer")
        self.assertNotIn("night_summary", brain.situations[3])
        self.assertFalse(brain.situations[3]["can_speak"])

    def test_the_night_summary_covers_the_whole_night_and_who_was_in_view(self):
        mind, _, _, _, _, _ = self.mind([], [], MORNING)
        yesterday = datetime(2026, 11, 18, 22, 0, tzinfo=timezone.utc)
        mind.diary.append("before quiet hours", yesterday, kind="note")
        mind.diary.append("someone in view during a look", datetime(2026, 11, 18, 23, 40, tzinfo=timezone.utc), kind="presence")
        mind.diary.append("a door opened", datetime(2026, 11, 19, 3, 12, tzinfo=timezone.utc), kind="note")
        summary = mind._night_summary(MORNING)
        self.assertEqual(summary["in_view"], [{"at": "23:40", "text": "someone in view during a look"}])
        self.assertEqual(summary["times_in_view"], 1)
        self.assertEqual(summary["notes"], [{"at": "03:12", "text": "a door opened"}], "the evening before is not the night")

    def test_a_sleeping_or_paused_pet_skips_the_turn_without_asking_the_brain(self):
        mind, brain, _, _, records, _ = self.mind([], [], NIGHT, state="sleeping")
        self.assertFalse(mind.turn("timer"))
        self.assertEqual(brain.situations, [])
        self.assertEqual(records[-1]["type"], "mind_skip")

    def test_events_bring_the_next_turn_forward_and_are_listed(self):
        mind, _, _, _, _, _ = self.mind([], [], NIGHT)
        mind.observe_event(Event("loud_noise", 0.0, {}))
        mind.observe_event(Event("tick", 0.0, {}))
        self.assertEqual(mind._urgent, "loud_noise")
        self.assertEqual([event["event"] for event in mind._events], ["loud_noise"])

    def test_a_light_change_right_after_its_own_move_is_not_news(self):
        mind, _, _, body, _, _ = self.mind([], [], NIGHT)
        body.look_at(0.5, 0.0, 0.3)
        mind.observe_event(Event("dark", 0.0, {}))
        self.assertIsNone(mind._urgent)
        with patch.object(body, "seconds_since_motion", return_value=60.0):
            mind.observe_event(Event("light", 0.0, {}))
        self.assertEqual(mind._urgent, "light")

    def test_repeated_failures_stop_the_whole_run(self):
        mind, _, engine, _, records, _ = self.mind([], [], NIGHT)
        mind._frame = lambda: (_ for _ in ()).throw(RuntimeError("camera unreachable"))
        with (
            patch("opticnerve.mind.loop.NIGHT_INTERVAL_SECONDS", 0),
            patch.object(mind, "_night_interval", 0.0),
            patch("opticnerve.mind.loop.MIN_GAP_SECONDS", 0.0),
        ):
            mind.start()
            with self.assertRaisesRegex(RuntimeError, "failed 3 times in a row"):
                mind.join(10)
        self.assertEqual([r["type"] for r in records].count("mind_error"), 3)
        self.assertEqual(records[-1]["type"], "mind_stopped")
        self.assertTrue(engine.stopped, "a guardian that no longer looks ends the run")


class SeekTests(unittest.TestCase):
    def test_the_sweep_starts_at_the_nearest_end_and_the_answer_is_a_picture_number(self):
        self.assertEqual(sweep_order(0.5), tuple(reversed(SEEK_PANS)))
        self.assertEqual(sweep_order(-0.1), SEEK_PANS)
        self.assertEqual(parse_seek('ok {"person": 2}', 5), 2)
        self.assertIsNone(parse_seek('{"person": null}', 5))
        for raw in ('{"person": 5}', '{"person": true}', '{"who": 1}', "nobody"):
            with self.assertRaises(SeekError):
                parse_seek(raw, 5)

    def test_the_sweep_starts_where_someone_was_last_seen(self):
        self.assertEqual(sweep_order(0.0, last_seen=0.35), (0.4, 0.8, 0.0, -0.4, -0.8))
        self.assertEqual(sweep_order(0.9, last_seen=-0.75), (-0.8, -0.4, 0.0, 0.4, 0.8))

    def test_looking_around_with_a_held_body_stops_at_the_first_face(self):
        with temp_home():
            config = Config.load()
        body = RecordingBody(config, time_scale=0.0, position=(0.6, 0.2))
        pictures = iter([b"f0", b"f1", b"f2"])
        found = look_around(body, FakeWatch(body, faces_at=[0.4]), C210, FakeBrain([]), snapshot=lambda: next(pictures))
        self.assertEqual((found.picture, found.how), (b"f1", "face"))
        np.testing.assert_allclose((found.pan, found.tilt), (0.4, 0.0), atol=0.02)  # the lens center is a bit off
        # For the log: the frame the face showed in, seen from where, and how sure the detector was.
        self.assertIsNotNone(found.seen_from)
        self.assertRegex(found.describe(), r"^by a face at \(\d\.\d\d, \d\.\d\d\) of the frame seen from pan -?\d\.\d{3}, tilt")
        np.testing.assert_allclose([entry["pan"] for entry in body.actions], [0.8, 0.4, 0.4], atol=0.02)

    def test_looking_around_asks_the_brain_only_when_no_face_showed(self):
        with temp_home():
            config = Config.load()
        body = RecordingBody(config, time_scale=0.0, position=(0.6, 0.2))
        pictures = iter([b"f0", b"f1", b"f2", b"f3", b"f4"])
        brain = FakeBrain([{"person": 1}])
        found = look_around(body, FakeWatch(body), C210, brain, snapshot=lambda: next(pictures))
        self.assertEqual((found.pan, found.picture, found.how), (0.4, b"f1", "brain"))
        self.assertEqual([entry["pan"] for entry in body.actions], [0.8, 0.4, 0.0, -0.4, -0.8, 0.4])
        self.assertEqual(len(brain.images), 5)
        self.assertIsNone(look_around(body, FakeWatch(body), C210, None, snapshot=lambda: b"x"), "no brain, no face: nobody")
        in_view = RecordingBody(config, time_scale=0.0, position=(0.2, 0.0))
        found = look_around(in_view, FakeWatch(in_view, in_view=True), C210, None, snapshot=lambda: b"here")
        self.assertEqual(found.how, "face")
        self.assertAlmostEqual(found.pan, 0.2, delta=0.02)
        np.testing.assert_allclose(
            [entry["pan"] for entry in in_view.actions], [0.2], atol=0.02, err_msg="a face in view: it only centers it"
        )

    def test_revoking_vision_stops_a_search_before_another_move_or_a_brain_request(self):
        from opticnerve.realtime import VisionState

        with temp_home():
            body = RecordingBody(Config.load(), time_scale=0.0)
        vision = VisionState("on-demand")
        revision = vision.revision
        brain = FakeBrain([])

        def first_picture():
            vision.set_enabled(False)
            return b"old picture"

        with self.assertRaisesRegex(ConfigError, "Image sharing is off"):
            look_around(body, FakeWatch(body), C210, brain, first_picture, check_vision=lambda: vision.require(revision))
        self.assertEqual(len(body.actions), 1)
        self.assertEqual(brain.situations, [])


class ArrivalTests(MindTestCase):
    def test_a_ritual_in_quiet_hours_is_a_silent_slow_stretch(self):
        body = RecordingBody(self.config, time_scale=0.0, position=(0.1, -0.1))
        result = arrive(body, "ritual", quiet=True)
        self.assertEqual([action["action"] for action in body.actions], ["look_at", "look_at", "look_at"])
        self.assertEqual(result["pan_range"], [-1.0, 1.0])
        self.assertEqual(body.position(), (0.1, -0.1))
        self.assertTrue(all(action["speed"] == 0.15 for action in body.actions))

    def test_a_daytime_ritual_sounds_and_ends_happy(self):
        body = RecordingBody(self.config, time_scale=0.0)
        arrive(body, "ritual", quiet=False)
        kinds = [action["action"] for action in body.actions]
        self.assertEqual(kinds[0], "sound")
        self.assertEqual(body.actions[0]["sound"], "arrive")
        self.assertEqual(kinds[-1], "express")

    def test_a_persona_without_a_happy_face_arrives_and_keeps_its_calm(self):
        body = RecordingBody(dataclasses.replace(self.config, persona="serious"), time_scale=0.0)
        arrive(body, "ritual", quiet=False)
        kinds = [action["action"] for action in body.actions]
        self.assertEqual(kinds, ["sound", "look_at", "look_at", "look_at"])

    def test_none_does_nothing(self):
        body = RecordingBody(self.config, time_scale=0.0)
        self.assertEqual(arrive(body, "none", quiet=False)["mode"], "none")
        self.assertEqual(body.actions, [])
        with self.assertRaises(ConfigError):
            arrive(body, "dance", quiet=False)


class LiveRulesTests(MindTestCase):
    def test_keeping_watch_drops_every_sleep_rule(self):
        rules = load_rules(self.config)
        kept, replaced = live_rules(rules, keep_watch=True)
        # Named here, not read from the constant: a sleep rule dropped from it fails this test.
        self.assertEqual(set(WATCH_SLEEP_RULES), {"sleep-quiet-hours", "sleep-dark", "sleep-tired", "sleep-bored"})
        self.assertTrue(set(WATCH_SLEEP_RULES) <= set(replaced))
        self.assertFalse({rule.name for rule in kept.rules} & set(WATCH_SLEEP_RULES))
        self.assertTrue({rule.name for rule in live_rules(rules)[0].rules} >= set(WATCH_SLEEP_RULES))


class BrainTests(MindTestCase):
    def test_the_openai_compatible_brain_sends_the_frame_and_reads_the_text(self):
        from opticnerve.mind.brain import create_mind_brain

        brain = create_mind_brain(self.config, "openai", "vision-model", "none", "http://192.0.2.5:1234/v1/")
        reply = MagicMock(status_code=200)
        reply.json.return_value = {"choices": [{"message": {"content": ' {"action": {"type": "rest"}} '}}]}
        with (
            patch.dict("os.environ", {"OPTICNERVE_MIND_API_KEY": ""}),
            patch("opticnerve.mind.brain.requests.post", return_value=reply) as post,
        ):
            self.assertEqual(brain.think("be a pet", "situation", ["aGVsbG8="]), '{"action": {"type": "rest"}}')
        url, body = post.call_args.args[0], post.call_args.kwargs["json"]
        self.assertEqual(url, "http://192.0.2.5:1234/v1/chat/completions")
        self.assertEqual(body["reasoning_effort"], "none")
        self.assertEqual(body["messages"][1]["content"][1]["image_url"]["url"], "data:image/jpeg;base64,aGVsbG8=")
        self.assertNotIn("response_format", body)

    def test_server_errors_and_empty_answers_fail_clearly(self):
        from opticnerve.mind.brain import OpenAICompatibleMind

        brain = OpenAICompatibleMind("http://192.0.2.5:1234/v1", "vision-model")
        with patch("opticnerve.mind.brain.requests.post", return_value=MagicMock(status_code=502, text="bad gateway")):
            with self.assertRaisesRegex(RuntimeError, "answered 502"):
                brain.think("x", "y")
        empty = MagicMock(status_code=200)
        empty.json.return_value = {"choices": [{"message": {"content": None}}]}
        with patch("opticnerve.mind.brain.requests.post", return_value=empty):
            with self.assertRaisesRegex(RuntimeError, "no text"):
                brain.think("x", "y")

    def test_options_that_do_not_fit_the_brain_are_refused(self):
        from opticnerve.mind.brain import create_mind_brain

        with self.assertRaisesRegex(ConfigError, "needs --mind-url"):
            create_mind_brain(self.config, "openai", None, None, None)
        with self.assertRaisesRegex(ConfigError, "thinking off"):
            create_mind_brain(self.config, "ollama", None, "low", None)
        with self.assertRaisesRegex(ConfigError, "must be one of"):
            create_mind_brain(self.config, "openai", "m", "huge", "http://x/v1")
        self.assertEqual(
            create_mind_brain(self.config, "ollama", "qwen", None, "http://192.0.2.5:11434/").url, "http://192.0.2.5:11434"
        )


class HouseCommandTests(MindTestCase):
    def test_show_prints_the_map_and_the_diary_and_clear_needs_yes(self):
        import argparse
        import io
        from contextlib import redirect_stdout

        from opticnerve.commands.house import cmd_house_clear, cmd_house_show

        output = io.StringIO()
        with redirect_stdout(output):
            cmd_house_show(self.config, argparse.Namespace(entries=5, json=False))
        self.assertIn("Nothing yet", output.getvalue())
        HouseMap("").record(0.0, 0.0, "kitchen window", "night-vision", NIGHT)
        HouseDiary("").append("light changed from night-vision to lit", MORNING, kind="light")
        output = io.StringIO()
        with redirect_stdout(output):
            cmd_house_show(self.config, argparse.Namespace(entries=5, json=True))
        shown = json.loads(output.getvalue())
        self.assertEqual(shown["map"][0]["note"], "kitchen window")
        self.assertEqual(shown["diary"][0]["kind"], "light")
        with self.assertRaisesRegex(ConfigError, "--yes"):
            cmd_house_clear(self.config, argparse.Namespace(yes=False))
        with redirect_stdout(io.StringIO()):
            cmd_house_clear(self.config, argparse.Namespace(yes=True))
        self.assertEqual(HouseMap("").known(), [])
        self.assertEqual(HouseDiary("").entries(), [])


class GuardianPersonaTests(MindTestCase):
    def test_the_guardian_pack_loads_with_the_pet_rules_in_both_languages(self):
        for language in ("es", "en"):
            config = dataclasses.replace(self.config, persona="guardian", language=language)
            self.assertEqual(load_rules(config).persona, "guardian")
            from opticnerve.mind.loop import load_catalog, mind_instructions

            text = mind_instructions(config, load_catalog(config))
            self.assertNotIn("{gestures}", text)
            self.assertIn("unexplored_zones", text)
            self.assertIn("pan +1 es el extremo izquierdo" if language == "es" else "pan +1 is far left", text)

    def test_the_product_instructions_reach_the_mind(self):
        from opticnerve.mind.loop import load_catalog, mind_instructions

        config = dataclasses.replace(self.config, product_instructions="Never promise security guarantees.")
        self.assertTrue(mind_instructions(config, load_catalog(config)).endswith("Never promise security guarantees."))
        self.assertNotIn("Never promise", mind_instructions(self.config, load_catalog(self.config)))


@lru_cache(maxsize=8)
def scene_jpeg(with_sofa: bool = True, gray: bool = False) -> bytes:
    return jpeg(scene_frame(with_sofa, gray))


def scene_frame(with_sofa: bool = True, gray: bool = False) -> np.ndarray:
    """A flat 640x360 frame (color or the infrared gray), with a bright sofa in the middle."""
    image = np.full((360, 640, 3), 110 if gray else (40, 90, 160), np.uint8)
    if with_sofa:
        image[144:216, 256:384] = 230
    return image


class SkippingEngine(FakeEngine):
    """The body skips one look (a head down, a budget): the head stays where it was."""

    def __init__(self, body, skip_index):
        super().__init__(body)
        self.skip_index = skip_index

    def perform(self, name, steps, priority, kind="ambient", after_step=None):
        self.performed.append((name, steps, priority))
        self.kinds.append(kind)
        results = []
        for index, step in enumerate(steps):
            if index == self.skip_index:
                results.append({"step": step.as_dict(), "skipped": "head_down"})
            else:
                self.body.look_at(step.value["pan"], step.value["tilt"], step.value["speed"])
                results.append({"step": step.as_dict(), "result": {}})
            if after_step is not None and not after_step(index):
                return FakeHandle({"outcome": "aborted", "steps": results})
        return FakeHandle({"outcome": "done", "steps": results})


class FakeStillCamera:
    """The scan's still camera without a stream: the frames come from the patched capture_stop."""

    def __init__(self, config, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return None


class PanoramaMindTests(MindTestCase):
    """scan, rechecks and check with the camera frames and the face detector replaced."""

    SOFA_STOP = (0.2, 0.0)
    FACE_STOP = (-0.4, 0.0)

    def test_full_scan_action_uses_the_wider_grid_and_keeps_a_night_reference(self):
        self.light = "night-vision"
        action = self.act("scan")
        action["action"]["coverage"] = "full"
        mind, brain, engine, body, records, clock = self.mind([action], [scene_jpeg(gray=True)], NIGHT)
        mind.turn("timer")
        steps = engine.performed[0][1]
        self.assertEqual(len(steps), 28)
        tilts = sorted({step.value["tilt"] for step in steps})
        self.assertEqual(len(tilts), 4)
        self.assertEqual((tilts[0], tilts[-1]), (-1, 1))
        self.assertIsNotNone(self.panorama.full_references()["night"])
        self.assertEqual([r for r in records if r["type"] == "mind_scan"][0]["coverage"], "full")

    def setUp(self) -> None:
        super().setUp()
        from opticnerve.mind.camera_model import C210, Pose
        from opticnerve.mind.panorama import Panorama, Tile

        def no_features(frames, model, **_kwargs):
            for frame in frames:
                frame.pose = Pose(*model.head_angles(frame.pan, frame.tilt, frame.approach))
            return {"pairs": 0, "refined": 0, "median_px_before": None, "median_px_after": None}

        self.Tile = Tile
        self.panorama = Panorama(C210, "")
        self.labeled: List[bytes] = []
        self.light = "lit"
        self.someone_at_face_stop = True
        self.enterContext(patch("opticnerve.pet.faces.yunet_detector", return_value=None))
        self.enterContext(patch("opticnerve.mind.panorama.StillCamera", FakeStillCamera))
        self.enterContext(patch("opticnerve.mind.panorama.capture_stop", side_effect=self.capture))
        self.enterContext(patch("opticnerve.mind.panorama.panorama_picture", return_value=b"picture"))
        self.enterContext(patch("opticnerve.mind.panorama.refine_poses", side_effect=no_features))
        self.now_frame = scene_frame()
        self.enterContext(patch("opticnerve.pet.pictures.fresh_frame", side_effect=lambda body: (0.0, self.now_frame)))

    def capture(self, camera, pan, tilt, approach, detector):
        self.assertEqual(camera.body.position(), (pan, tilt), "a frame is only taken where the head stands")
        faces = 1 if (pan, tilt) == self.FACE_STOP and self.someone_at_face_stop else 0
        gray = self.light != "lit"
        data = scene_jpeg((pan, tilt) == self.SOFA_STOP, gray)
        return self.Tile(pan=pan, tilt=tilt, jpeg=data, light=self.light, approach=approach, faces=faces)

    def labeler(self):
        import cv2

        sofas = [scene_frame(True, False).astype(int), scene_frame(True, True).astype(int)]

        def label(data: bytes):
            self.labeled.append(data)
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            small = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA).astype(int)
            if any(np.abs(small - sofa).mean() < 3 for sofa in sofas):
                return [{"label": "sofa", "box": [0.4, 0.4, 0.6, 0.6]}]
            return []

        return label

    def mind(self, answers, frames, wall, engine=None, present=False, still_camera=None, vision=None):
        body = RecordingBody(self.config, time_scale=0.0)
        brain = FakeBrain(answers)
        records: List[Dict[str, Any]] = []
        frame_iter = iter(frames)
        clock = {"wall": wall, "mono": 1000.0}
        mind = InnerMind(
            self.config,
            body=body,
            brain=brain,
            frame=lambda: next(frame_iter),
            log=records.append,
            wall_clock=lambda: clock["wall"],
            clock=lambda: clock["mono"],
            panorama=self.panorama,
            labeler=self.labeler,
            still_camera=None if still_camera is None else (lambda: still_camera(body)),
            vision=vision,
        )
        engine = engine(body) if engine is not None else FakeEngine(body, present=present)
        mind.attach(engine)
        return mind, brain, engine, body, records, clock

    @staticmethod
    def act(kind):
        return {"see": "", "action": {"type": kind}, "why": ""}

    def results(self, records):
        return [record["result"] for record in records if record["type"] == "mind"]

    def presence(self, mind):
        return [(entry["text"], entry["pan"], entry["tilt"]) for entry in mind.diary.entries() if entry["kind"] == "presence"]

    def test_a_scan_and_a_recheck_take_their_stills_from_the_camera_they_are_given(self):
        opened: List[str] = []

        class Lent(FakeStillCamera):
            def __enter__(self):
                opened.append("open")
                return self

            def __exit__(self, *exc_info):
                opened.append("close")

        day = scene_jpeg()
        mind, _, engine, _, records, clock = self.mind(
            [self.act("scan")], [day, day], MORNING, still_camera=lambda body: Lent(None, body)
        )
        mind.turn("timer")
        self.assertTrue(self.results(records)[0].startswith("done:"), self.results(records))
        self.assertEqual(opened, ["open", "close"], "one camera for the whole scan")
        clock["wall"] = datetime(2026, 11, 19, 9, 40, tzinfo=timezone.utc)
        self.assertTrue(mind.turn("timer"))
        self.assertEqual(engine.performed[-1][0], "mind-recheck")
        self.assertEqual(opened, ["open", "close", "open", "close"])

    def test_a_refused_look_takes_no_still_camera_and_none_opens_once_it_ended(self):
        from opticnerve.mind.loop import StillOnDemand

        opened: List[str] = []

        class Talking(FakeEngine):
            def perform(self, name, steps, priority, kind="ambient", after_step=None):
                return "talking"  # a conversation began while the mind decided

        day = scene_jpeg()
        mind, _, _, _, records, _ = self.mind(
            [self.act("scan")],
            [day],
            MORNING,
            engine=Talking,
            still_camera=lambda body: opened.append("open") or FakeStillCamera(None, body),
        )
        mind.turn("timer")
        self.assertEqual(self.results(records), ["not done: the pet is talking"])
        self.assertEqual(opened, [], "recognition keeps its stream")
        with StillOnDemand(lambda: FakeStillCamera(None, None)) as late:
            pass
        with self.assertRaisesRegex(RuntimeError, "closed"):
            late.get()  # a look that outlived the wait

    def test_a_scan_maps_the_house_in_one_go_with_people_in_view_and_notes_them(self):
        day = scene_jpeg()
        mind, brain, engine, body, records, clock = self.mind(
            [self.act("scan"), self.act("scan")], [day, day], MORNING, present=True
        )
        mind.turn("timer")
        self.assertEqual(brain.situations[0]["panorama"], {"day": None, "night": None})
        self.assertTrue(brain.situations[0]["can_scan"])
        self.assertNotIn("places", brain.situations[0])
        name, steps, _ = engine.performed[0]
        self.assertEqual((name, engine.kinds[0], len(steps)), ("mind-scan", "survey", 16))
        self.assertEqual({step.value["speed"] for step in steps}, {0.6})
        self.assertEqual(
            self.results(records)[0],
            "done: 1 places mapped, day panorama kept; 1 stops had someone in view and will be looked at again later",
        )
        self.assertEqual(len(self.labeled), 16, "every frame is labeled, the one with someone in it too")
        self.assertEqual(self.panorama.references(), {"day": "2026-11-19T09:30+00:00", "night": None})
        [sofa] = self.panorama.places()
        self.assertEqual((sofa["name"], sofa["seen_from"]), ("sofa", [0.2, 0.0]))
        self.assertAlmostEqual(sofa["pan"], 0.2, delta=0.03, msg="the lens center and the backlash move it a little")
        self.assertEqual(self.presence(mind), [("someone in view during the scan", -0.4, 0.0)])
        face_stop = [stop["index"] for stop in self.panorama.stops("lit") if (stop["pan"], stop["tilt"]) == self.FACE_STOP]
        self.assertEqual([item["stop"] for item in self.panorama.rechecks("lit")], face_stop)
        scan = [record for record in records if record["type"] == "mind_scan"][0]
        self.assertEqual((scan["light"], scan["stops"], scan["with_people"]), ("lit", 16, 1))

        clock["mono"] += 60
        clock["wall"] = datetime(2026, 11, 19, 9, 31, tzinfo=timezone.utc)
        mind.turn("timer")
        self.assertEqual(self.results(records)[1], "refused: the house was mapped in this light 1 minutes ago")
        shown = {"name": "sofa", "pan": sofa["pan"], "tilt": sofa["tilt"], "interest": 3}
        self.assertEqual(brain.situations[1]["places"], [shown])
        self.assertEqual(len(engine.performed), 1)

    def test_a_stop_someone_hid_is_looked_at_again_until_it_is_clear(self):
        day = scene_jpeg()
        mind, brain, engine, body, records, clock = self.mind([self.act("scan")], [day, day, day], MORNING)
        mind.turn("timer")
        [recheck] = self.panorama.rechecks("lit")

        clock["wall"] = datetime(2026, 11, 19, 9, 40, tzinfo=timezone.utc)
        self.assertTrue(mind.turn("timer"))
        name, steps, _ = engine.performed[-1]
        self.assertEqual((name, engine.kinds[-1]), ("mind-recheck", "survey"))
        self.assertEqual([(step.value["pan"], step.value["tilt"]) for step in steps], [self.FACE_STOP])
        self.assertEqual(len(brain.situations), 1, "a recheck is not a decision of the brain")
        self.assertEqual(len(self.labeled), 16, "a frame with a face in it is not labeled again")
        [still] = self.panorama.rechecks("lit")
        self.assertEqual((still["tries"], still["due"]), (1, "2026-11-19T10:00:00+00:00"))
        self.assertEqual(self.presence(mind)[-1], ("someone in view again at a recheck", -0.4, 0.0))

        self.someone_at_face_stop = False
        clock["wall"] = datetime(2026, 11, 19, 10, 0, tzinfo=timezone.utc)
        self.assertTrue(mind.turn("timer"))
        self.assertEqual(self.panorama.rechecks("lit"), [])
        self.assertEqual(len(self.labeled), 17, "the clear frame is labeled")
        refreshed = [record for record in records if record["type"] == "mind_recheck"][-1]
        self.assertEqual((refreshed["stop"], refreshed["people"]), (recheck["stop"], 0))
        self.assertEqual(self.panorama.stops("lit")[recheck["stop"]]["people"], 0)
        self.assertEqual(len(self.presence(mind)), 2)

    def test_an_asked_post_defers_a_scheduled_panorama_recheck(self):
        day = scene_jpeg()
        mind, brain, engine, body, records, clock = self.mind([self.act("scan"), self.act("rest")], [day, day, day], MORNING)
        mind.turn("timer")
        pending = self.panorama.rechecks("lit")
        self.assertTrue(pending)
        mind.keep_post((0.3, -0.2))
        clock["wall"] = datetime(2026, 11, 19, 9, 40, tzinfo=timezone.utc)
        mind.turn("timer")
        self.assertFalse(any(name == "mind-recheck" for name, _, _ in engine.performed))
        self.assertEqual(self.panorama.rechecks("lit"), pending)
        self.assertIn("asked_to_stay", brain.situations[-1])
        mind.keep_post(None)
        mind.turn("timer")
        self.assertEqual(engine.performed[-1][0], "mind-recheck")

    def test_a_scan_is_refused_too_dark_and_kept_for_the_night_at_night(self):
        dark = jpeg(np.full((90, 160, 3), 5, np.uint8))
        night = scene_jpeg(gray=True)
        mind, _, engine, _, records, _ = self.mind([self.act("scan"), self.act("scan")], [dark, night], NIGHT)
        mind.turn("timer")
        self.assertIn("too dark", self.results(records)[0])
        self.light = "night-vision"
        mind.turn("timer")
        self.assertTrue(self.results(records)[1].startswith("done: 1 places mapped, night panorama kept"))
        self.assertEqual({step.value["speed"] for step in engine.performed[0][1]}, {0.15}, "slow in quiet hours")
        self.assertEqual(self.panorama.references(), {"day": None, "night": "2026-11-19T03:00+00:00"})

    def test_eyes_closed_while_the_stops_are_labeled_send_no_more_and_keep_nothing(self):
        from opticnerve.mind.panorama import LABEL_WORKERS

        vision = VisionState("on-demand")
        labeler = self.labeler

        def closing():
            label = labeler()

            def first(data: bytes):
                vision.set_enabled(False)  # "close your eyes" while the first stops are labeled
                return label(data)

            return first

        self.labeler = closing
        mind, _, _, _, records, _ = self.mind([self.act("scan")], [scene_jpeg()], MORNING, vision=vision)
        mind.turn("timer")
        self.assertEqual(self.results(records)[0], "not done: image sharing was turned off: no pictures now")
        self.assertLessEqual(len(self.labeled), LABEL_WORKERS, "only the stops already on their way were sent")
        self.assertFalse(self.panorama.exists)

    def test_a_skipped_look_ends_the_scan_without_keeping_anything(self):
        mind, _, engine, _, records, _ = self.mind(
            [self.act("scan")], [scene_jpeg()], MORNING, engine=lambda body: SkippingEngine(body, skip_index=3)
        )
        mind.turn("timer")
        self.assertEqual(self.results(records)[0], "not done: the body refused (head_down)")
        self.assertFalse(self.panorama.exists)
        self.assertEqual(len(self.labeled), 0)

    def test_a_check_compares_the_places_with_the_panorama_of_the_same_light(self):
        self.someone_at_face_stop = False
        day, night = scene_jpeg(), scene_jpeg(gray=True)
        answers = [self.act("scan"), self.act("check"), self.act("rest"), self.act("check")]
        mind, brain, engine, body, records, clock = self.mind(answers, [day, day, day, night], MORNING)
        mind.turn("timer")
        self.now_frame = scene_frame(with_sofa=False)
        mind.turn("timer")
        name, steps, _ = engine.performed[-1]
        self.assertEqual((name, engine.kinds[-1]), ("mind-check", "responsive"))
        self.assertEqual([(step.value["pan"], step.value["tilt"]) for step in steps], [self.SOFA_STOP])
        result = self.results(records)[1]
        self.assertTrue(result.startswith("done: compared with the day panorama of 2026-11-19T09:30; most changed: sofa"))

        mind.turn("timer")
        check = brain.situations[2]["check"]
        self.assertEqual(check["compared_with"], "day panorama of 2026-11-19T09:30")
        self.assertEqual(check["places"][0]["place"], "sofa")
        self.assertGreater(check["places"][0]["change"], 0.2)
        self.assertEqual(len(brain.images), 3, "now, the sofa when the house was mapped, the sofa now")
        self.assertIn("images", brain.situations[2])

        clock["wall"] = NIGHT
        mind.turn("timer")
        self.assertEqual(
            self.results(records)[3],
            "refused: no night panorama to compare with yet; map the house in this light first (scan)",
        )


if __name__ == "__main__":
    unittest.main()
