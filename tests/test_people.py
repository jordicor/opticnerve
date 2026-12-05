import argparse
import io
import json
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from opticnerve.commands.people import (
    ENROLL_MIN_FACE_PIXELS,
    _clearly,
    cmd_people_add,
    cmd_people_delete,
    cmd_people_list,
    collect_face_samples,
)
from opticnerve.config import Config, camera_places
from opticnerve.errors import ConfigError
from opticnerve.live import conversation_context, presence_line
from opticnerve.people import (
    EMBEDDING_SIZE,
    MAX_TEMPLATES,
    PERSON_FILE,
    add_templates,
    delete_person,
    find_person,
    load_people,
    people_at,
    people_dir,
    person_id,
    save_person,
)
from opticnerve.pet.faces import MATCH_CLEAR, MATCH_DOUBT, FaceIdentifier, PeopleRecognizer, Presence

from .helpers import CAMERA_ENV, temp_home

ENROLLED = datetime(2026, 11, 21, 18, 0, tzinfo=timezone.utc)


def unit(*values: float) -> np.ndarray:
    """A unit embedding pointing along the first axes given (the rest zero)."""
    vector = np.zeros(EMBEDDING_SIZE)
    vector[: len(values)] = values
    return vector / np.linalg.norm(vector)


def row(width: float = 120.0, nose_offset: float = 0.0, score: float = 0.95) -> list:
    """A YuNet row: box at (100, 80), eyes 40 px apart, the nose ``nose_offset`` eye distances off center."""
    nose_x = 160.0 + nose_offset * 40.0
    return [100.0, 80.0, width, width, 140.0, 120.0, 180.0, 120.0, nose_x, 140.0, 145.0, 165.0, 175.0, 165.0, score]


class PeopleStoreTests(unittest.TestCase):
    def test_people_are_stored_one_owner_and_members_of_their_places(self):
        with temp_home():
            self.assertEqual(load_people(), [])
            owner = save_person("Jordi", "owner", [], [unit(1.0)], ENROLLED)
            mother = save_person("María José", "member", ["shield"], [unit(0.0, 1.0)], ENROLLED)
            self.assertEqual((owner.id, mother.id), ("jordi", "maria-jose"))
            self.assertEqual([person.id for person in people_at("shield")], ["jordi", "maria-jose"])
            self.assertEqual([person.id for person in people_at("home")], ["jordi"], "the owner is at home everywhere")
            self.assertEqual(mother.summary()["places"], ["shield"])
            self.assertNotIn("templates", json.dumps(mother.summary()))
            self.assertEqual(mother.enrolled_at, "2026-11-21T18:00:00+00:00")
            with self.assertRaisesRegex(ConfigError, "already an owner"):
                save_person("Otro", "owner", [], [unit(1.0)], ENROLLED)
            with self.assertRaisesRegex(ConfigError, "already enrolled"):
                save_person("jordi", "member", ["home"], [unit(1.0)], ENROLLED)
            with self.assertRaisesRegex(ConfigError, "needs the places"):
                save_person("Ana", "member", [], [unit(1.0)], ENROLLED)
            self.assertEqual(find_person("María José").id, "maria-jose")
            folder = delete_person("maria-jose")
            self.assertFalse(folder.exists(), "the folder goes with its templates")
            with self.assertRaisesRegex(ConfigError, "Nobody called"):
                find_person("maria-jose")

    def test_another_look_joins_the_templates_up_to_a_cap(self):
        with temp_home():
            save_person("Jordi", "owner", [], [unit(1.0)], ENROLLED)
            jordi = add_templates("Jordi", [unit(1.0, 0.3), unit(1.0, 0.4)])
            self.assertEqual(len(jordi.templates), 3)
            self.assertEqual(jordi.summary()["face_samples"], 3)
            with self.assertRaisesRegex(ConfigError, f"room for 37 more of {MAX_TEMPLATES}"):
                add_templates("Jordi", [unit(1.0)] * MAX_TEMPLATES)
            with self.assertRaisesRegex(ConfigError, "Nobody called"):
                add_templates("Ana", [unit(1.0)])
            # Templates of another face model cannot be compared: enroll again.
            path = people_dir() / "jordi" / PERSON_FILE
            data = json.loads(path.read_text(encoding="utf-8"))
            data["face"]["model"] = "face-sface"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "of the model 'face-sface', not face-arcface: enroll them again"):
                load_people()

    def test_a_damaged_person_file_fails_with_the_fix(self):
        with temp_home():
            save_person("Jordi", "owner", [], [unit(1.0)], ENROLLED)
            path = people_dir() / "jordi" / PERSON_FILE
            data = json.loads(path.read_text(encoding="utf-8"))
            data["face"]["templates"] = [[0.1, 0.2]]
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "people delete NAME --yes"):
                load_people()
            with self.assertRaisesRegex(ConfigError, "Face templates must be"):
                save_person("Ana", "member", ["home"], [[0.0] * EMBEDDING_SIZE], ENROLLED)
            # The fix the error gives works on the damaged file itself.
            with redirect_stdout(io.StringIO()):
                cmd_people_delete(argparse.Namespace(name="Jordi", yes=True))
            self.assertEqual(load_people(), [])
        with self.assertRaisesRegex(ConfigError, "letters or digits"):
            person_id("¿?")

    def test_list_and_delete_commands(self):
        with temp_home():
            save_person("Jordi", "owner", [], [unit(1.0), unit(1.0, 0.1)], ENROLLED)
            output = io.StringIO()
            with redirect_stdout(output):
                cmd_people_list(argparse.Namespace(json=False))
            self.assertIn("Jordi  owner (every place)  learns from conversation  2 face samples", output.getvalue())
            with self.assertRaisesRegex(ConfigError, "--yes"):
                cmd_people_delete(argparse.Namespace(name="Jordi", yes=False))
            with redirect_stdout(io.StringIO()):
                cmd_people_delete(argparse.Namespace(name="Jordi", yes=True))
            self.assertEqual(load_people(), [])


def toward(first: float, *rest: float) -> np.ndarray:
    """A unit embedding whose similarity to unit(1.0) is exactly ``first`` (the rest spread on other axes)."""
    vector = np.zeros(EMBEDDING_SIZE)
    vector[0] = first
    spread = rest or (1.0,)
    vector[2 : 2 + len(spread)] = spread
    vector[2:] *= np.sqrt(1.0 - first * first) / np.linalg.norm(vector[2:])
    return vector


class RecognitionTests(unittest.TestCase):
    def test_a_face_two_people_could_be_is_at_most_a_maybe_of_the_nearer(self):
        with temp_home():
            people = [
                save_person("Jordi", "owner", [], [unit(1.0, 0.25)], ENROLLED),
                save_person("Jorge", "member", ["home"], [unit(1.0, -0.2)], ENROLLED),
            ]
        match = FaceIdentifier(lambda image, face: unit(1.0), people)(None, "face")
        self.assertIsNone(match.person, "nobody gets someone else's role: a father, a son")
        self.assertEqual(match.maybe, "jorge", "the nearer one, to ask")

    def test_a_clear_match_needs_a_margin_and_a_close_one_is_a_maybe(self):
        with temp_home():
            people = [
                save_person("Jordi", "owner", [], [unit(1.0), unit(1.0, 0.2)], ENROLLED),
                save_person("Ana", "member", ["home"], [unit(0.0, 1.0)], ENROLLED),
            ]
        seen = {"jordi-ish": unit(0.9, 0.3), "doubt": toward(MATCH_DOUBT + 0.02), "stranger": toward(MATCH_DOUBT - 0.02)}
        identify = FaceIdentifier(lambda image, face: seen[face], people)
        jordi, doubt, stranger = (identify(None, face) for face in ("jordi-ish", "doubt", "stranger"))
        self.assertEqual((jordi.person, jordi.maybe), ("jordi", None))
        self.assertGreaterEqual(jordi.score, MATCH_CLEAR)
        self.assertEqual((doubt.person, doubt.maybe), (None, "jordi"), "probably Jordi: ask before assuming")
        self.assertEqual((stranger.person, stranger.maybe), (None, None), "nobody enrolled looks like it: a guest")

    def test_who_is_in_view_comes_from_the_people_on_disk_now(self):
        owner_face, stranger_face = row(), row()
        # Faces that cannot be told: too small, an unsure detection (a still object), turned away.
        unclear = [row(width=20.0), row(score=0.72), row(nose_offset=0.8)]
        embeddings = {id(owner_face): unit(1.0, 0.1), id(stranger_face): unit(0.0, 0.0, 1.0)}
        compared = []

        def embed(image, face):
            compared.append(id(face))
            return embeddings[id(face)]

        with temp_home():
            recognize = PeopleRecognizer(FakeDetector(), embed, "home")
            self.assertIsNone(recognize([[owner_face]]), "nobody enrolled: nothing to tell")
            save_person("Jordi", "owner", [], [unit(1.0)], ENROLLED)
            frame = [owner_face, stranger_face, *unclear]
            presence = recognize([frame, frame])
            self.assertEqual(([person.id for person in presence.known], presence.others), (["jordi"], 1))
            # Sure faces too small or turned away may be anyone: counted, so nothing personal is told.
            self.assertEqual(presence.unclear, 2, "the unsure detection (a still object) is not a face at all")
            self.assertFalse(any(id(face) in compared for face in unclear), "faces that cannot be told are not compared")
            self.assertEqual(recognize([unclear]).known, ())
            self.assertFalse(recognize([unclear]).only_guests, "unclear faces are not guests")
            self.assertFalse(presence.only_guests)
            self.assertTrue(recognize([[stranger_face]]).only_guests)
            # No picture (the first seconds, the stream lent to a scan): it cannot tell anyone, nor a stranger.
            self.assertEqual(recognize([]), Presence((), 1, seen=False))
            self.assertTrue(recognize([]).only_guests)
            once = recognize([[owner_face]])
            self.assertEqual((once.known, once.others), ((), 1), "one look is not enough: a guest until a second one")
            delete_person("Jordi")
            self.assertIsNone(recognize([[owner_face]]), "deleted: no longer recognized, without a restart")

    def test_the_same_face_twice_is_one_person_and_one_person_is_in_a_frame_once(self):
        jordi, mirror = row(), row()
        lookalike, other_lookalike = row(), row()
        embeddings = {
            id(jordi): toward(0.8, 1.0),
            id(mirror): toward(0.78, 1.0, 0.1),  # the same face in the mirror over the sofa
            id(lookalike): toward(0.8, 0.0, 1.0),
            id(other_lookalike): toward(0.8, 0.0, -1.0),  # like Jordi, but not like the other one
        }
        with temp_home():
            save_person("Jordi", "owner", [], [unit(1.0)], ENROLLED)
            recognize = PeopleRecognizer(FakeDetector(), lambda image, face: embeddings[id(face)], "home")
            reflected = recognize([[jordi, mirror]] * 2)
            self.assertEqual(([person.id for person in reflected.known], reflected.others, reflected.unclear), (["jordi"], 0, 0))
            # Two faces that both look like Jordi but not like each other: one of them is someone else, or a
            # picture, so nothing personal while it is there.
            twins = recognize([[lookalike, other_lookalike]] * 2)
            self.assertEqual(([person.id for person in twins.known], twins.unclear), (["jordi"], 1))

    def test_a_companion_alike_to_someone_recognized_is_never_taken_for_a_copy(self):
        jordi, companion = row(), row()
        # The companion's face is 0.75 alike to Jordi's (copies start at 0.50), yet matches nobody enrolled.
        embeddings = {id(jordi): unit(0.8, 0.6), id(companion): unit(0.2, 0.98)}
        with temp_home():
            save_person("Jordi", "owner", [], [unit(1.0)], ENROLLED)
            recognize = PeopleRecognizer(FakeDetector(), lambda image, face: embeddings[id(face)], "home")
            presence = recognize([[jordi, companion]] * 2)
            self.assertEqual(([person.id for person in presence.known], presence.others), (["jordi"], 1))

    def test_the_last_frames_vote(self):
        owner_face, stranger_face, doubt_face = row(), row(), row()
        embeddings = {id(owner_face): unit(1.0), id(stranger_face): unit(0.0, 0.0, 1.0), id(doubt_face): toward(0.32)}
        with temp_home():
            save_person("Jordi", "owner", [], [unit(1.0)], ENROLLED)
            recognize = PeopleRecognizer(FakeDetector(), lambda image, face: embeddings[id(face)], "home")
            # Clear in two of three frames, and in the third he is only probable: Jordi.
            jordi = recognize([[owner_face], [doubt_face], [owner_face]])
            self.assertEqual(([person.id for person in jordi.known], jordi.unclear, jordi.maybe), (["jordi"], 0, ()))
            # Clear in one of three: maybe Jordi, a guest meanwhile.
            once = recognize([[owner_face], [], [doubt_face]])
            self.assertEqual((once.known, once.others, [person.id for person in once.maybe]), ((), 1, ["jordi"]))
            self.assertTrue(once.only_guests, "maybe someone of the house is a guest for what it may hear")
            # Not in the latest frame: older frames hand nobody their memories.
            gone = recognize([[owner_face], [owner_face], []])
            self.assertEqual((gone.known, [person.id for person in gone.maybe]), ((), ["jordi"]))
            # A stranger in any of the last frames still counts.
            seen = recognize([[owner_face, stranger_face], [owner_face], [owner_face]])
            self.assertEqual(([person.id for person in seen.known], seen.others), (["jordi"], 1))

    def test_a_conversation_knows_whom_the_camera_sees_and_that_a_guest_is_a_guest(self):
        with temp_home():
            owner = save_person("Jordi", "owner", [], [unit(1.0)], ENROLLED)
        line = presence_line(Presence((owner,), 1))
        self.assertIn("In view you recognize Jordi (your owner)", line)
        self.assertIn("Someone else in view you do not recognize.", line)
        self.assertIn("a guest", presence_line(Presence((), 1)))
        maybe = presence_line(Presence((), 2, 0, (owner,)))
        self.assertIn("Someone in view may be one of your people, but you are not sure", maybe)
        self.assertNotIn("Jordi", maybe, "a stranger would learn who lives here")
        self.assertIn("Someone else in view you do not recognize.", maybe)
        self.assertNotIn("else", presence_line(Presence((), 1, 0, (owner,))))
        unseen = presence_line(Presence((), 1, seen=False))
        self.assertIn("You cannot see who is in view right now", unseen)
        self.assertIn("whoever speaks is a guest", unseen)
        self.assertNotIn("do not recognize", unseen, "nobody was seen: not a stranger either")
        engine = SimpleNamespace(config=SimpleNamespace(now=lambda: ENROLLED), mood=lambda: {})
        self.assertIn("you recognize Jordi", conversation_context(engine, present=line))


class FakeDetector:
    """Frames are lists of YuNet rows; bgr() passes them through."""

    def bgr(self, frame):
        return frame

    def rows(self, image):
        return image or None


class EnrollmentTests(unittest.TestCase):
    def run_frames(self, frames, embeddings, samples=3, seconds=30.0, quality=None, belongs=None):
        clock = {"t": 0.0}
        queue = list(frames)
        quality = quality or {}

        def next_frame():
            clock["t"] += 0.8
            return clock["t"], queue.pop(0) if queue else []

        said = []
        taken = collect_face_samples(
            next_frame,
            FakeDetector(),
            lambda image, face: (embeddings[id(face)], *quality.get(id(face), (100.0, 0.5))),
            samples=samples,
            seconds=seconds,
            belongs=belongs,
            clock=lambda: clock["t"],
            say=said.append,
        )
        return taken, said

    def test_samples_come_from_one_face_that_looks_at_the_camera_and_stays_the_same_person(self):
        first, drift, far, second, third = row(), row(), row(), row(), row()
        other, dark = row(), row()
        small, turned = row(width=ENROLL_MIN_FACE_PIXELS - 1), row(nose_offset=0.6)
        embeddings = {
            id(first): unit(1.0),
            id(drift): unit(1.0, 1.0),  # like the first (cosine 0.71)
            id(far): unit(0.0, 1.0),  # like the drift, not like the first: refused
            id(second): unit(1.0, 0.3),
            id(third): unit(1.0, 0.2),
            id(other): unit(0.0, 0.0, 1.0),
            id(dark): unit(1.0),
        }
        # The sharpest two of the four taken are kept; a face nearly black is not taken.
        quality = {
            id(first): (50.0, 0.5),
            id(drift): (300.0, 0.5),
            id(second): (200.0, 0.4),
            id(third): (80.0, 0.6),
            id(dark): (900.0, 0.05),
        }
        frames = [
            [],
            [first, other],
            [small],
            [turned],
            [dark],
            [first, row(score=0.72)],
            [other],
            [drift],
            [far],
            [second],
            [third],
        ]
        taken, said = self.run_frames(frames, embeddings, samples=2, quality=quality)
        self.assertTrue(all(np.allclose(got, want) for got, want in zip(taken, [unit(1.0, 1.0), unit(1.0, 0.3)], strict=True)))
        self.assertEqual(said[-1], "face sample 4 of 4; turn your head a little for the next one")

    def test_another_look_must_clearly_be_the_person_and_time_up_keeps_what_is_enough(self):
        stranger, night, night_too, maybe = row(), row(), row(), row()
        embeddings = {
            id(stranger): unit(0.0, 1.0),
            id(night): toward(0.5, 1.0),
            id(night_too): toward(0.45, 1.0, 0.2),
            id(maybe): toward(0.32, 1.0, 0.1),  # only maybe Jordi: someone else must not join his templates
        }
        with temp_home():
            jordi = save_person("Jordi", "owner", [], [unit(1.0)], ENROLLED)
            identifier = FaceIdentifier(lambda image, face: None, [jordi])
            belongs = _clearly(identifier, "jordi")
            frames = [[stranger], [night], [maybe], [night_too]]
            # Two of the four candidates wanted, then time is up: two are enough.
            taken, _ = self.run_frames(frames, embeddings, samples=2, seconds=4.0, belongs=belongs)
            self.assertEqual(len(taken), 2)
            with self.assertRaisesRegex(RuntimeError, r"Only 2 of 3 face samples .*a face not clearly the person enrolled: 2"):
                self.run_frames(frames, embeddings, samples=3, seconds=4.0, belongs=belongs)

    def test_without_enough_samples_it_fails_with_what_went_wrong(self):
        with self.assertRaisesRegex(
            RuntimeError, r"Only 0 of 3 face samples in 5s \(frames with a face too small \(come closer\): \d+\)"
        ):
            self.run_frames([[row(width=30.0)]] * 10, {}, seconds=5.0)


class PlaceConfigTests(unittest.TestCase):
    def test_a_camera_names_its_place_and_recognition_can_be_switched_off(self):
        env = {**CAMERA_ENV, "OPTICNERVE_PLACE": "miami"}
        with temp_home(env) as home:
            (home / "cameras.json").write_text(
                json.dumps(
                    {
                        "oficina": {"host": "192.0.2.11"},
                        "shield": {"host": "192.0.2.12", "place": "mollet-home", "recognize_people": False},
                    }
                ),
                encoding="utf-8",
            )
            here, office, shield = Config.load(), Config.load("oficina"), Config.load("shield")
            self.assertEqual((here.place, office.place, shield.place), ("miami", "oficina", "mollet-home"))
            self.assertEqual(camera_places(), ["miami", "mollet-home", "oficina"])
            add = argparse.Namespace(name="Ana", role="member", place=["casa"], samples=5, seconds=60.0, again=False, learn=None)
            with self.assertRaisesRegex(ConfigError, "No camera is in casa; the places here: miami, mollet-home, oficina"):
                cmd_people_add(office, add)
            again = argparse.Namespace(name="Ana", role=None, place=None, samples=5, seconds=60.0, again=True, learn=None)
            with self.assertRaisesRegex(ConfigError, "Nobody called 'Ana'"):
                cmd_people_add(office, again)
            save_person("Ana", "member", ["oficina"], [unit(1.0)], ENROLLED)
            with self.assertRaisesRegex(ConfigError, "people add 'Ana' --again"):
                cmd_people_add(office, argparse.Namespace(**{**vars(add), "place": ["oficina"]}))
            with self.assertRaisesRegex(ConfigError, "their role, places and learning stay"):
                cmd_people_add(office, argparse.Namespace(**{**vars(again), "role": "member"}))
            add_templates("Ana", [unit(1.0)] * (MAX_TEMPLATES - 3))
            with self.assertRaisesRegex(ConfigError, "room for 2 more of 40 \\(--samples\\)"):
                cmd_people_add(office, again)
            self.assertEqual((here.recognize_people, office.recognize_people, shield.recognize_people), (True, True, False))
            with patch.dict("os.environ", {"OPTICNERVE_RECOGNIZE_PEOPLE": "false"}):
                self.assertFalse(Config.load("oficina").recognize_people, "off for every camera")
            (home / "cameras.json").write_text(
                json.dumps({"Salon": {"host": "192.0.2.13"}, "bad": {"place": "Salón"}}), encoding="utf-8"
            )
            self.assertEqual(Config.load("Salon").place, "salon", "a profile name is its place, in lowercase")
            with self.assertRaisesRegex(ConfigError, "place in camera profile 'bad' must be letters, digits"):
                Config.load("bad")


if __name__ == "__main__":
    unittest.main()
