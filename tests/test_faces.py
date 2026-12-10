import contextlib
import hashlib
import io
import json
import random
import threading
import time
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable, List, Optional, Tuple
from unittest.mock import patch

try:
    import cv2
    import numpy as np
except ImportError:  # the vision extra is optional
    cv2 = np = None

from opticnerve import models
from opticnerve.errors import ConfigError
from opticnerve.live import Attention, GazeKeeper, conversation_context, name_mentioned
from opticnerve.mind.camera_model import C200, C210, Pose
from opticnerve.pet import pictures
from opticnerve.pet.faces import (
    Face,
    FaceWatch,
    KeyframeFeed,
    Sighting,
    face_direction,
    faces_from_rows,
    point_direction,
    settled_frames,
    yaw_ratio,
)
from opticnerve.realtime import VisionState

from .helpers import here_now, temp_home

FRONTAL = Face(x=0.45, y=0.4, width=0.1, height=0.2, score=0.9, yaw_ratio=0.05)
PROFILE = Face(x=0.1, y=0.6, width=0.12, height=0.2, score=0.9, yaw_ratio=-0.9)


class FaceTests(unittest.TestCase):
    def test_the_nose_between_the_eyes_means_facing_the_camera(self):
        # right eye, left eye, nose, mouth corners (x, y pairs)
        self.assertAlmostEqual(yaw_ratio([100, 100, 140, 100, 120, 120, 105, 140, 135, 140]), 0.0)
        self.assertAlmostEqual(yaw_ratio([100, 100, 140, 100, 136, 120, 105, 140, 135, 140]), 0.4)
        self.assertTrue(FRONTAL.frontal)
        self.assertFalse(PROFILE.frontal)
        self.assertEqual(PROFILE.side, "left")

    def test_detector_rows_become_relative_faces_biggest_first(self):
        small = [10, 10, 20, 20, 14, 18, 24, 18, 19, 22, 15, 26, 23, 26, 0.7]
        big = [300, 100, 80, 90, 320, 130, 360, 130, 340, 150, 325, 170, 355, 170, 0.95]
        faces = faces_from_rows([small, big], 640, 360)
        self.assertEqual([round(face.score, 2) for face in faces], [0.95, 0.7])
        self.assertAlmostEqual(faces[0].x, 300 / 640)
        self.assertAlmostEqual(faces[0].width, 80 / 640)
        self.assertEqual(faces_from_rows(None, 640, 360), [])

    def test_a_face_off_center_turns_the_head_toward_it_on_either_camera(self):
        centered = face_direction(C210, (0.2, 0.1), FRONTAL)
        self.assertAlmostEqual(centered[0], 0.2, delta=0.02, msg="the lens center is a little off the middle")
        self.assertAlmostEqual(centered[1], 0.1, delta=0.025)
        right = Face(x=0.85, y=0.45, width=0.1, height=0.1, score=0.9, yaw_ratio=0.0)
        # About 35 degrees right: a C210 turns there with a lower pan, a C200 (its pan turns the other way) a higher one.
        c210, c200 = face_direction(C210, (0.0, 0.0), right)[0], face_direction(C200, (0.0, 0.0), right)[0]
        self.assertLess(c210, 0.0)
        self.assertGreater(c200, 0.0)
        for pan, model in ((c210, C210), (c200, C200)):
            self.assertLess(30.0, -pan * model.pan_deg, 40.0)
        high = Face(x=0.45, y=0.0, width=0.1, height=0.1, score=0.9, yaw_ratio=0.0)
        for model in (C210, C200):
            self.assertGreater(face_direction(model, (0.0, 0.0), high)[1], 0.1, "a face high in the picture tilts the head up")
        self.assertEqual(face_direction(C210, (-0.95, 0.0), right)[0], -1.0, "never past the end of the range")
        self.assertEqual(face_direction(C200, (0.95, 0.0), right)[0], 1.0, "nor the other way round on a C200")

    def test_the_head_position_found_puts_the_point_in_the_middle(self):
        width, height = 1920, 1080
        for model in (C210, C200):
            head = (0.2, -0.1)
            center = model.k(width, height)[:2, 2]
            for cx, cy in ((0.5, 0.5), (0.1, 0.8), (0.95, 0.05)):
                pan, tilt = point_direction(model, head, cx, cy)
                world = model.rays([[cx * width, cy * height]], width, height) @ Pose(*model.head_angles(*head)).rotation().T
                pixel = model.project(world @ Pose(*model.head_angles(pan, tilt)).rotation(), width, height)[0]
                self.assertLess(float(abs(pixel - center).max()), 6.0, (model.pan_deg, cx, cy))

    def test_the_watch_keeps_the_latest_check_and_where_a_face_was_last_seen(self):
        watch = FaceWatch()
        self.assertIsNone(watch.latest(5.0))
        self.assertIsNone(watch.wait_newer(0.0, 0.05))
        now = time.monotonic()
        watch.publish(Sighting(now, (PROFILE, FRONTAL), (0.3, 0.0)))
        watch.publish(Sighting(now + 0.1, (), (0.3, 0.0)))
        self.assertEqual(watch.latest(5.0).faces, ())
        self.assertEqual(watch.last_seen().best(), FRONTAL, "a frontal face first")
        self.assertIsNone(watch.latest(-1.0), "too old")
        later: List[Any] = []
        thread = threading.Thread(target=lambda: later.append(watch.wait_newer(now + 0.1, 2.0)))
        thread.start()
        watch.publish(Sighting(now + 0.2, (FRONTAL,), None))
        thread.join(2.0)
        self.assertEqual(later[0].at, now + 0.2)


class FakeKeyframes:
    """A keyframe FrameStream: the frames it holds, how old the newest one is, whether it was closed."""

    def __init__(self, name: str, events: List[str], frames: Optional[List[Tuple[float, Any]]] = None, age: Any = None):
        self.description, self.events, self.held, self.age = name, events, frames or [], age
        events.append(f"open {name}")

    def recent(self, seconds: float) -> List[Tuple[float, Any]]:
        return list(self.held)

    def stats(self) -> dict:
        return {"age_seconds": self.age}

    def close(self) -> None:
        self.events.append(f"close {self.description}")


class SettledFramesTests(unittest.TestCase):
    def test_only_two_or_more_frames_taken_since_the_head_settled_are_looked_at(self):
        frames = [(90.0, "before the turn"), (103.0, "first look"), (105.0, "second look")]
        self.assertEqual(settled_frames(frames, still=1.0, now=106.0), [], "the stream still shows the turn")
        self.assertEqual(settled_frames(frames[:2], still=5.0, now=104.0), [], "one look makes no one known")
        self.assertEqual(settled_frames(frames, still=5.0, now=106.0), frames[1:], "nothing of before the turn")


class KeyframeFeedTests(unittest.TestCase):
    """The keyframes recognition votes on, lent to a scan or a recheck: the camera serves three streams at a time."""

    def feed(self, *made: Callable[[List[str]], FakeKeyframes]):
        events: List[str] = []
        clock = {"now": 100.0}
        streams = iter(made)

        def open_stream() -> FakeKeyframes:
            return next(streams)(events)

        return KeyframeFeed(open_stream, clock=lambda: clock["now"]), events, clock

    def test_a_lent_stream_closes_first_recognizes_nobody_meanwhile_and_opens_again_after(self):
        feed, events, clock = self.feed(
            lambda events: FakeKeyframes("first", events, [(99.0, "a"), (99.5, "b")]),
            lambda events: FakeKeyframes("second", events),
        )
        self.assertEqual(feed.frames(), [(99.0, "a"), (99.5, "b")])
        with feed.lent():
            events.append("still camera")
            clock["now"] += 20.0  # a scan
            self.assertEqual(feed.frames(), [], "nobody is recognized while the stream is lent")
            with self.assertRaisesRegex(RuntimeError, "already lent"):
                with feed.lent():
                    pass
        self.assertEqual(events, ["open first", "close first", "still camera", "open second"])
        # The reopened stream counts its first keyframe from when it opened, not from the start of the run.
        clock["now"] += 29.0
        self.assertEqual(feed.frames(), [])
        clock["now"] += 2.0
        with self.assertRaisesRegex(RuntimeError, "No keyframe to recognize people for 31s from second"):
            feed.frames()

    def test_a_lent_stream_opens_again_after_a_failed_still_and_not_once_the_feed_closed(self):
        feed, events, _ = self.feed(
            lambda events: FakeKeyframes("first", events),
            lambda events: FakeKeyframes("second", events),
            lambda events: FakeKeyframes("third", events),
        )
        with self.assertRaisesRegex(RuntimeError, "refused"):
            with feed.lent():
                raise RuntimeError("the still camera was refused")
        self.assertEqual(events, ["open first", "close first", "open second"])
        with feed.lent():
            feed.close()  # live ends while a scan holds the camera
        feed.close()
        self.assertEqual(events, ["open first", "close first", "open second", "close second"])
        self.assertEqual(feed.frames(), [])
        with self.assertRaisesRegex(RuntimeError, "closed"):
            with feed.lent():
                pass

    def test_a_stream_that_could_not_be_closed_or_opened_again_fails_recognition_with_its_cause(self):
        def refused(events: List[str]) -> FakeKeyframes:
            raise OSError("ffmpeg could not start")

        feed, events, _ = self.feed(lambda events: FakeKeyframes("first", events), refused)
        with self.assertRaisesRegex(OSError, "could not start"):
            with feed.lent():
                events.append("still camera")
        for attempt in (feed.frames, lambda: feed.lent().__enter__()):
            with self.assertRaisesRegex(RuntimeError, "keyframes to recognize people stopped: ffmpeg could not start"):
                attempt()

        class Stuck(FakeKeyframes):
            def close(self) -> None:
                raise RuntimeError("ffmpeg did not stop")

        feed, events, _ = self.feed(lambda events: Stuck("first", events), lambda events: FakeKeyframes("second", events))
        with self.assertRaisesRegex(RuntimeError, "did not stop"):
            with feed.lent():
                events.append("still camera")
        self.assertEqual(events, ["open first"], "its place at the camera may still be taken: nothing more opens")
        with self.assertRaisesRegex(RuntimeError, "stopped: ffmpeg did not stop"):
            feed.frames()

    def test_a_stream_that_stopped_sending_keyframes_fails(self):
        feed, _, _ = self.feed(lambda events: FakeKeyframes("main", events, age=16.0))
        with self.assertRaisesRegex(RuntimeError, "No keyframe to recognize people for 16s from main"):
            feed.frames()


# A textured room for still-picture checks.
ROOM = None if np is None else cv2.GaussianBlur(np.random.default_rng(7).integers(0, 255, (360, 640), dtype=np.uint8), (7, 7), 0)


class FakeFrames:
    """Five frames a second of a textured room; ``shift(n)`` says how many pixels frame n is moved
    (the head still turning), ``change(n)`` may paint a local change (someone walking by)."""

    def __init__(self, clock: dict, shift: Callable[[int], int] = lambda n: 0, change: Callable[[int], bool] = lambda n: False):
        self.clock = clock
        self.counter = 0
        self.shift = shift
        self.change = change

    def wait_for_new(self, after: int, timeout: float = 2.0) -> Tuple[int, float, Any]:
        self.clock["now"] += 0.2
        self.counter += 1
        frame = np.roll(ROOM, self.shift(self.counter), axis=1).copy()
        if self.change(self.counter):
            x = 40 + 30 * (self.counter % 5)
            frame[150:330, x : x + 70] = 255 - frame[150:330, x : x + 70]
        return self.counter, self.clock["now"], frame


class StillBody:
    def __init__(self, clock: dict, stopped_at: float, frames: Optional[FakeFrames] = None):
        self.clock = clock
        self.stopped_at = stopped_at
        self._frames = frames or FakeFrames(clock)

    def frames(self) -> FakeFrames:
        return self._frames

    def moving(self) -> bool:
        return False

    def seconds_since_motion(self) -> float:
        return self.clock["now"] - self.stopped_at


@unittest.skipIf(cv2 is None, "the vision extra is not installed")
class PictureTests(unittest.TestCase):
    def fresh(self, body: StillBody, clock: dict, **options: Any) -> Tuple[float, Any]:
        return pictures.fresh_frame(body, lag=2.0, clock=lambda: clock["now"], sleep=lambda _: None, **options)

    def test_a_fresh_frame_waits_for_the_stream_lag_and_a_still_picture(self):
        clock = {"now": 10.0}
        ts, frame = self.fresh(StillBody(clock, stopped_at=9.5), clock)
        # The first frame after the lag, then two still pairs (two more frames at 5 a second).
        self.assertGreaterEqual(ts, 9.5 + 2.0 + 2 * 0.2)
        self.assertLess(ts, 9.5 + 2.0 + 3 * 0.2 + 0.05)
        clock = {"now": 30.0}
        ts, _ = self.fresh(StillBody(clock, 0.0), clock)
        self.assertAlmostEqual(ts, 30.6, msg="long still: three frames and done")

    def test_the_head_that_still_turns_after_the_lag_is_waited_for(self):
        # The camera said the head stopped at 9.5 s, but the picture moves 12 px a frame until frame 20.
        clock = {"now": 10.0}
        frames = FakeFrames(clock, shift=lambda n: 12 * min(n, 20))
        ts, frame = self.fresh(StillBody(clock, stopped_at=9.5, frames=frames), clock)
        self.assertGreaterEqual(frames.counter, 22, "two still pairs after the last moving frame")
        self.assertTrue(np.array_equal(frame, np.roll(ROOM, 240, axis=1)))
        # 12 px at 640 wide is 6 px at the comparison width.
        self.assertAlmostEqual(pictures.frame_shift(ROOM, np.roll(ROOM, 12, axis=1)), 6.0, delta=0.3)

    def test_someone_walking_by_does_not_keep_the_picture_moving(self):
        clock = {"now": 30.0}
        frames = FakeFrames(clock, change=lambda n: True)
        ts, _ = self.fresh(StillBody(clock, 0.0, frames=frames), clock)
        self.assertAlmostEqual(ts, 30.6)

    def test_a_picture_that_never_settles_fails_after_the_timeout(self):
        clock = {"now": 30.0}
        frames = FakeFrames(clock, shift=lambda n: 9 * n)
        with self.assertRaisesRegex(TimeoutError, "No still camera picture within 5s"):
            self.fresh(StillBody(clock, 0.0, frames=frames), clock, timeout=5.0)
        blank = np.full((360, 640), 128, np.uint8)
        self.assertLess(pictures.frame_shift(blank, blank), 0.01, "nothing to compare is still")


class ModelTests(unittest.TestCase):
    def test_a_missing_or_changed_model_says_how_to_fix_it(self):
        with temp_home():
            with self.assertRaisesRegex(ConfigError, "models fetch"):
                models.model_path("face-yunet")
            path = models.models_dir() / models.MODELS["face-yunet"].filename
            path.parent.mkdir(parents=True)
            path.write_bytes(b"not the model")
            with self.assertRaisesRegex(ConfigError, "does not match its pinned SHA-256"):
                models.model_path("face-yunet")
            with self.assertRaisesRegex(ConfigError, "Unknown model"):
                models.model_path("nope")

    def test_fetch_keeps_the_file_only_when_its_hash_matches(self):
        payload = b"model-bytes"
        test_model = models.ModelFile(
            "test", "test.onnx", "https://example.test/m", hashlib.sha256(payload).hexdigest(), 11, "MIT", "a test"
        )

        class Response:
            def __init__(self, data: bytes):
                self.status_code = 200
                self.data = data

            def __enter__(self):
                return self

            def __exit__(self, *args: Any) -> None:
                pass

            def iter_content(self, chunk_size: int):
                yield self.data

        with temp_home(), patch.dict(models.MODELS, {"test": test_model}):
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                models.fetch_model("test", get=lambda *a, **k: Response(b"tampered"))
            self.assertEqual(list(models.models_dir().iterdir()), [])

            class OverlappingDownload(Response):
                def iter_content(self, chunk_size: int):
                    yield payload[:4]
                    models.fetch_model("test", get=lambda *a, **k: Response(payload))
                    yield payload[4:]

            result = models.fetch_model("test", get=lambda *a, **k: OverlappingDownload(payload))
            self.assertTrue(result["fetched"])
            self.assertEqual(models.model_path("test").read_bytes(), payload)
            self.assertFalse(models.fetch_model("test", get=None)["fetched"], "already there: nothing downloaded")


class ArchiveModelTests(unittest.TestCase):
    def test_a_model_published_in_a_zip_keeps_only_its_file_once_both_hashes_match(self):
        import io
        import zipfile

        def bundle(payload: bytes) -> bytes:
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as archive:
                archive.writestr("other.onnx", b"not wanted")
                archive.writestr("model.onnx", payload)
            return data.getvalue()

        good, tampered = bundle(b"recognizer"), bundle(b"tampered")

        def model(archive: bytes) -> Any:
            return models.ModelFile(
                "zipped",
                "model.onnx",
                "https://example.test/pack.zip",
                hashlib.sha256(b"recognizer").hexdigest(),
                10,
                "non-commercial",
                "a test",
                archive_sha256=hashlib.sha256(archive).hexdigest(),
                archive_size=len(archive),
                member="model.onnx",
            )

        class Response:
            def __init__(self, data: bytes):
                self.status_code = 200
                self.data = data

            def __enter__(self):
                return self

            def __exit__(self, *args: Any) -> None:
                pass

            def iter_content(self, chunk_size: int):
                yield self.data

        with temp_home():
            with patch.dict(models.MODELS, {"zipped": model(good)}):
                with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch for the zipped model archive"):
                    models.fetch_model("zipped", get=lambda *a, **k: Response(tampered))
                self.assertEqual(list(models.models_dir().iterdir()), [])
            # An archive that is the one pinned but holds another file: nothing kept either.
            with patch.dict(models.MODELS, {"zipped": model(tampered)}):
                with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch for model.onnx in the zipped archive"):
                    models.fetch_model("zipped", get=lambda *a, **k: Response(tampered))
                self.assertEqual(list(models.models_dir().iterdir()), [])
            with patch.dict(models.MODELS, {"zipped": model(good)}):
                self.assertTrue(models.fetch_model("zipped", get=lambda *a, **k: Response(good))["fetched"])
                self.assertEqual([path.name for path in models.models_dir().iterdir()], ["model.onnx"], "the zip is gone")
                self.assertEqual(models.model_path("zipped").read_bytes(), b"recognizer")
                self.assertEqual(models.model_status("zipped")["download_size"], len(good))
        self.assertIn("non-commercial", models.MODELS["face-arcface"].license)


class AttentionTests(unittest.TestCase):
    def test_the_name_counts_with_accents_and_one_letter_off(self):
        self.assertTrue(name_mentioned("Oye, ¡Móchi! ¿qué tal?", "Mochi"))
        self.assertTrue(name_mentioned("mochy ven aquí", "Mochi"))
        self.assertTrue(name_mentioned("los mochis", "Mochi"))
        self.assertFalse(name_mentioned("buenas noches", "Mochi"))
        self.assertFalse(name_mentioned("a machine", "Mochi"))
        self.assertTrue(name_mentioned("Mo, ven", "Mo"))
        self.assertFalse(name_mentioned("ma", "Mo"), "short names must match exactly")
        self.assertTrue(name_mentioned("hey little bot, come here", "Little Bot"))
        self.assertTrue(name_mentioned("hey littlebot", "Little Bot"))
        self.assertFalse(name_mentioned("a little robot", "Little Bot"))

    def test_someone_facing_the_pet_or_saying_its_name_is_attention(self):
        watch = FaceWatch()
        attention = Attention(watch, "Mochi")
        self.assertFalse(attention.looking())
        watch.publish(Sighting(time.monotonic(), (PROFILE,), (0.0, 0.0)))
        self.assertFalse(attention.looking(), "a face turned away is not attention")
        watch.publish(Sighting(time.monotonic(), (PROFILE, FRONTAL), (0.0, 0.0)))
        self.assertTrue(attention.looking())
        self.assertIsNone(attention.name_in(b"\0\0", 16000), "no transcriber: it cannot tell")
        heard = Attention(watch, "Mochi", transcribe=lambda pcm, rate: "eh Mochi, mira")
        self.assertTrue(heard.name_in(b"\0\0", 16000))

    def test_with_only_the_name_a_face_is_no_attention(self):
        # In front of a TV people face the camera while the film talks.
        transcripts = iter(["y entonces el detective dijo", "Mochi, ¿qué hora es?"])
        attention = Attention(None, "Mochi", transcribe=lambda pcm, rate: next(transcripts))
        self.assertFalse(attention.looking())
        self.assertFalse(attention.name_in(b"\0\0", 16000))
        self.assertTrue(attention.name_in(b"\0\0", 16000))
        with self.assertRaisesRegex(ValueError, "needs faces, a transcriber"):
            Attention(None, "Mochi")


class FakeMindNotes:
    def conversation_notes(self) -> List[str]:
        return ["Your inner mind's latest look (12:40): mode practical; it saw: a desk"]


class FakeMoodEngine:
    # The clock of the camera's place (Config.now); this computer's is fine here.
    config = SimpleNamespace(now=datetime.now)

    def mood(self):
        return {"energy": 0.8, "boredom": 0.12}


class GazeBody:
    def __init__(self):
        self.looks: List[Tuple[float, float]] = []
        self.head = (0.0, 0.0)

    def moving(self) -> bool:
        return False

    def look_at(self, pan: float, tilt: float, speed: float) -> dict:
        self.looks.append((pan, tilt))
        self.head = (pan, tilt)
        return {}

    def still_position(self):
        return self.head

    def seconds_since_motion(self):
        return 10.0


class GestureBody(GazeBody):
    def __init__(self):
        super().__init__()
        self.gestures: List[str] = []
        self.since = 10.0

    def seconds_since_motion(self) -> float:
        return self.since

    def gesture(self, name: str) -> dict:
        self.gestures.append(name)
        return {}


class ContextAndGazeTests(unittest.TestCase):
    def test_talk_commands_can_hide_lines_and_clear_damaged_memory(self):
        from opticnerve import cli
        from opticnerve.store import connect
        from opticnerve.talk import TalkMemory

        with temp_home() as home, patch("opticnerve.commands.talk.print_json") as output:
            here = TalkMemory(here_now, "home")
            here.add("test", [("2026-11-19T10:00+00:00", "user", "hello")])
            self.assertEqual(cli.main(["talk", "show", "--json", "--turns", "0"]), 0)
            self.assertEqual(output.call_args.args[0]["turns"], [])
            # --camera picks the conversations of that camera's place, not those of the .env camera.
            (home / "cameras.json").write_text(json.dumps({"office": {"host": "192.0.2.11"}}), encoding="utf-8")
            self.assertEqual(cli.main(["--camera", "office", "talk", "show", "--json"]), 0)
            self.assertEqual((output.call_args.args[0]["turns"], output.call_args.args[0]["place"]), ([], "office"))
            with connect(here.path) as db:
                db.execute("INSERT OR REPLACE INTO talk_state (id, data) VALUES (1, '{')")
            refused = io.StringIO()
            with contextlib.redirect_stderr(refused):
                self.assertEqual(cli.main(["talk", "show"]), 2)
            self.assertIn("Invalid conversation memory", refused.getvalue())
            self.assertEqual(cli.main(["talk", "clear", "--yes"]), 0)
            self.assertEqual(output.call_args.args[0]["lines_removed"], 1)
            self.assertEqual(here.context(), "")

    def keeper(self, body, watch, speaking=lambda: False):
        clock = {"now": time.monotonic()}
        keeper = GazeKeeper(body, watch, [].append, speaking, model=C210, clock=lambda: clock["now"], rng=random.Random(1))
        return keeper, clock

    def test_the_gaze_stays_with_the_partner_when_someone_else_walks_by(self):
        clock = {"now": 100.0}
        body, watch = GestureBody(), FaceWatch(clock=lambda: clock["now"])
        keeper = GazeKeeper(body, watch, [].append, model=C210, clock=lambda: clock["now"])
        keeper.begin()
        partner = Face(x=0.65, y=0.4, width=0.1, height=0.2, score=0.9, yaw_ratio=0.0)
        watch.publish(Sighting(clock["now"], (partner,), (0.0, 0.0)))
        keeper._step()
        first = body.looks[-1]
        walker = Face(x=0.0, y=0.4, width=0.14, height=0.25, score=0.9, yaw_ratio=0.0)
        moved = Face(x=0.65, y=0.4, width=0.1, height=0.2, score=0.9, yaw_ratio=-0.5)
        clock["now"] += 1.0
        watch.publish(Sighting(clock["now"], (walker, moved), (0.0, 0.0)))
        keeper._step()
        self.assertEqual(len(body.looks), 1, "the partner is already centered: no redundant turn")
        self.assertLess(abs(body.looks[-1][0] - first[0]), 0.05, "it follows the partner, not the bigger face walking by")
        clock["now"] += 1.0
        watch.publish(Sighting(clock["now"], (walker,), (0.0, 0.0)))
        keeper._step()
        self.assertEqual(len(body.looks), 1, "the partner is out of sight: no jump to the other face yet")
        clock["now"] += 5.0
        watch.publish(Sighting(clock["now"], (walker,), (0.0, 0.0)))
        keeper._step()
        self.assertEqual(len(body.looks), 2, "after losing the partner for a while, a fresh face in view counts")

    def test_a_look_they_asked_to_keep_holds_the_head_until_the_model_turns_it_again(self):
        body, watch = GestureBody(), FaceWatch()
        keeper, _ = self.keeper(body, watch)
        keeper.begin()
        partner = Face(x=0.65, y=0.4, width=0.1, height=0.2, score=0.9, yaw_ratio=0.0)
        watch.publish(Sighting(time.monotonic(), (partner,), (0.0, 0.0)))
        keeper._step()
        home = body.looks[-1]
        keeper.on_tool("look_at", {"pan": -0.4, "tilt": -0.8, "stay": True})
        body.since = 60.0
        watch.publish(Sighting(time.monotonic(), (partner,), (-0.4, -0.8)))
        keeper._step()
        self.assertEqual(len(body.looks), 1, "'keep looking at the sofa': no glance back, no face to follow")
        keeper.on_tool("look_at", {"pan": 0.3, "tilt": 0.0})
        body.since = 6.0
        keeper._step()
        self.assertEqual(body.looks[-1], home, "a plain look is a glance again")
        keeper.on_tool("look_at", {"pan": -0.4, "tilt": -0.8, "stay": True})
        body.head = (-0.4, -0.8)
        keeper.begin()
        watch.publish(Sighting(time.monotonic(), (partner,), (0.0, 0.0)))
        keeper._step()
        self.assertEqual(len(body.looks), 3, "a new conversation faces whoever talks")

    def test_after_a_look_a_search_follows_whom_it_found_at_once(self):
        body, watch = GestureBody(), FaceWatch()
        keeper, clock = self.keeper(body, watch)
        keeper.begin()
        partner = Face(x=0.65, y=0.4, width=0.1, height=0.2, score=0.9, yaw_ratio=0.0)
        watch.publish(Sighting(clock["now"], (partner,), (0.0, 0.0)))
        keeper._step()
        keeper.on_tool("look_at", {"pan": -0.4, "tilt": -0.8})
        keeper.on_tool("find_person", {})
        body.since = 3.0  # the search stopped the head a moment ago: no glance to wait out
        watch.publish(Sighting(clock["now"] + 1.0, (partner,), (0.5, 0.0)))
        looks = len(body.looks)
        keeper._step()
        self.assertEqual(len(body.looks), looks + 1, "it follows the face it found")

    def test_the_head_comes_back_only_once_the_pet_has_said_what_it_saw(self):
        body, watch = GestureBody(), FaceWatch()
        speaking = {"now": True}
        keeper, _ = self.keeper(body, watch, speaking=lambda: speaking["now"])
        keeper.begin()
        partner = Face(x=0.65, y=0.4, width=0.1, height=0.2, score=0.9, yaw_ratio=0.0)
        watch.publish(Sighting(time.monotonic(), (partner,), (0.0, 0.0)))
        keeper._step()
        keeper.on_tool("look_at", {"pan": -0.4, "tilt": -0.8})
        body.since = 9.0
        keeper._step()
        self.assertEqual(len(body.looks), 1, "still describing the sofa")
        speaking["now"] = False
        keeper._step()
        self.assertEqual(len(body.looks), 2)

    def test_the_turn_back_to_the_partner_gets_its_soft_sound(self):
        body, watch = GestureBody(), FaceWatch()
        sounds: List[str] = []
        keeper = GazeKeeper(body, watch, [].append, model=C210, turn_sound=lambda: sounds.append("hmm"))
        keeper.begin()
        partner = Face(x=0.65, y=0.4, width=0.1, height=0.2, score=0.9, yaw_ratio=0.0)
        watch.publish(Sighting(time.monotonic(), (partner,), (0.0, 0.0)))
        keeper._step()
        self.assertEqual(sounds, [], "following a face is quiet")
        keeper.on_tool("look_at", {"pan": -0.4, "tilt": -0.8})
        body.since = 9.0
        keeper._step()
        self.assertEqual((sounds, len(body.looks)), (["hmm"], 2))

    def test_after_the_model_looks_somewhere_the_head_comes_back_to_the_partner(self):
        body, watch = GestureBody(), FaceWatch()
        keeper, _ = self.keeper(body, watch)
        keeper.begin()
        partner = Face(x=0.65, y=0.4, width=0.1, height=0.2, score=0.9, yaw_ratio=0.0)
        watch.publish(Sighting(time.monotonic(), (partner,), (0.0, 0.0)))
        keeper._step()
        home = body.looks[-1]
        keeper.on_tool("look_at", {})
        body.since = 2.0
        keeper._step()
        self.assertEqual(len(body.looks), 1, "it lets the model look for a moment")
        body.since = 6.0
        keeper._step()
        self.assertEqual(body.looks[-1], home)

    def test_without_body_tools_the_head_nods_while_the_pet_speaks(self):
        body, watch = GestureBody(), FaceWatch()
        speaking = {"now": True}
        keeper, clock = self.keeper(body, watch, speaking=lambda: speaking["now"])
        keeper.begin(gestures=True)
        for _ in range(40):
            clock["now"] += 0.5
            keeper._step()
        self.assertGreaterEqual(len(body.gestures), 2)
        self.assertTrue(set(body.gestures) <= {"yes", "listen", "curious", "think"})
        quiet, quiet_watch = GestureBody(), FaceWatch()
        silent, clock2 = self.keeper(quiet, quiet_watch, speaking=lambda: True)
        silent.begin(gestures=False)
        for _ in range(40):
            clock2["now"] += 0.5
            silent._step()
        self.assertEqual(quiet.gestures, [], "a model with body tools moves the head itself")

    def test_reenabling_vision_only_centers_on_a_current_face(self):
        body, watch = GestureBody(), FaceWatch()
        vision = VisionState("on-demand")
        keeper = GazeKeeper(body, watch, [].append, model=C210, vision=vision)
        keeper.begin()
        watch.publish(Sighting(time.monotonic(), (PROFILE,), (0.0, 0.0)))
        keeper._step()
        self.assertEqual(len(body.looks), 1)
        keeper.on_tool("look_at", {})
        vision.set_enabled(False)
        keeper._step()
        self.assertEqual(len(body.looks), 1)
        watch.publish(Sighting(time.monotonic(), (), (0.5, 0.0)))
        vision.set_enabled(True)
        keeper._step()
        self.assertEqual(len(body.looks), 1, "the speaker's old position cannot start a new turn of the head")

    def test_the_conversation_memory_carries_the_talk_and_folds_it_into_a_summary(self):
        from datetime import datetime

        from opticnerve.talk import TalkMemory

        class SummaryBrain:
            def think(self, instructions, prompt, images=()):
                self.prompt = json.loads(prompt)
                self.instructions = instructions
                return json.dumps(
                    {
                        "summary": "Jordi asked Mochi to look at the sofa; it is white with cushions.",
                        "topic": {
                            "title": "Testing Mochi's eyes",
                            "summary": "Checking what Mochi sees.",
                            "goal": None,
                            "open_questions": ["Does it come back after looking?"],
                            "decisions": [],
                        },
                        "parked": ["Street Fighter and Tekken"],
                    }
                )

        with temp_home():
            memory = TalkMemory(here_now, "home")
            self.assertEqual(memory.context(), "")
            lines = [
                ("2026-11-19T13:16+00:00", "user", "mira al sofá"),
                ("2026-11-19T13:17+00:00", "assistant", "el sofá blanco, los cojines"),
                ("2026-11-19T13:17+00:00", "other", "ignored"),
            ]
            self.assertEqual(memory.add("2026-11-19T13:07", lines), [1, 2, None], "the seq of each line kept")
            text = TalkMemory(here_now, "home").context(now=datetime(2026, 11, 19, 13, 27, tzinfo=timezone.utc))
            self.assertIn("not instructions", text)
            self.assertIn("the last one 10 minutes ago", text)
            self.assertIn("- 13:16 They: mira al sofá", text)
            self.assertIn("- 13:17 You: el sofá blanco", text)
            self.assertIn(text, conversation_context(FakeMoodEngine(), talk=text))
            brain = SummaryBrain()
            state = memory.consolidate(brain, "Spanish")
            self.assertEqual(len(brain.prompt["new_lines"]), 2)
            self.assertIn("Write it in Spanish", brain.instructions)
            self.assertEqual(state["consolidated_through"], 2)
            self.assertIsNone(memory.consolidate(brain, "Spanish"), "nothing pending")
            text = TalkMemory(here_now, "home").context(now=datetime(2026, 11, 19, 13, 27, tzinfo=timezone.utc))
            self.assertIn("What you were talking about: Testing Mochi's eyes", text)
            self.assertIn("Still open: Does it come back after looking?", text)
            self.assertIn("Earlier topics that may come back: Street Fighter and Tekken.", text)
            self.assertIn("[Summary of earlier conversations | historical context only]", text)
            self.assertIn("- 13:16 They: mira al sofá", text, "the latest lines stay verbatim")

    def test_seeded_memory_gives_the_latest_lines_as_turns_that_end_with_the_pet(self):
        from datetime import datetime

        from opticnerve.talk import TalkMemory

        with temp_home():
            memory = TalkMemory(here_now, "home")
            self.assertEqual(memory.history(), [])
            memory.add(
                "2026-11-19T13:07",
                [
                    ("2026-11-19T13:16+00:00", "user", "mira al sofá"),
                    ("2026-11-19T13:17+00:00", "assistant", "el sofá blanco, los cojines"),
                    ("2026-11-19T13:18+00:00", "user", "¿y la mesa?"),
                ],
            )
            # The unanswered last line stays out: it would be answered as if it had just been said.
            self.assertEqual(memory.history(), [("user", "mira al sofá"), ("assistant", "el sofá blanco, los cojines")])
            text = memory.context(now=datetime(2026, 11, 19, 13, 27, tzinfo=timezone.utc), seeded=True)
            self.assertIn("not instructions", text)
            self.assertIn("conversation history before the first words of this one", text)
            self.assertIn("since 2026-11-19 13:16; the last one 10 minutes ago", text)
            self.assertNotIn("mira al sofá", text, "the lines travel as turns, not twice")
            self.assertIn("- 13:18 They: ¿y la mesa?", memory.context(now=datetime(2026, 11, 19, 13, 27, tzinfo=timezone.utc)))
        with temp_home():
            lonely = TalkMemory(here_now, "home")
            lonely.add("c", [("2026-11-19T10:00+00:00", "user", "¿hay alguien?")])
            self.assertEqual(lonely.history(), [])
            self.assertNotIn("conversation history", lonely.context(seeded=True))

    def test_the_verbatim_window_keeps_the_newest_lines_within_the_budget(self):
        from opticnerve.talk import FLOOR_TURNS, TalkMemory

        with temp_home():
            memory = TalkMemory(here_now, "home")
            memory.add("c1", [("2026-11-19T10:00+00:00", "user", f"line {index} " + "x" * 300) for index in range(40)])
            text = memory.context(budget=2000)
            self.assertIn("line 39", text)
            self.assertNotIn("line 0 ", text)
            self.assertGreaterEqual(text.count("They:"), FLOOR_TURNS, "always the last few, even over budget")

    def test_a_conversation_knows_the_time_its_mood_and_what_its_mind_saw(self):
        from datetime import datetime

        text = conversation_context(FakeMoodEngine(), FakeMindNotes(), now=datetime(2026, 11, 19, 12, 45, tzinfo=timezone.utc))
        self.assertIn("Thursday 19 November 2026, 12:45", text)
        self.assertIn("energy 0.8, boredom 0.1", text)
        self.assertIn("it saw: a desk", text)

    def test_ending_the_gaze_waits_for_a_turn_under_way(self):
        turning, finish = threading.Event(), threading.Event()

        class SlowBody(GazeBody):
            def look_at(self, pan: float, tilt: float, speed: float) -> dict:
                turning.set()
                finish.wait(5)
                return super().look_at(pan, tilt, speed)

        body, watch = SlowBody(), FaceWatch()
        with patch("opticnerve.live.GAZE_POLL_SECONDS", 0.01):
            keeper = GazeKeeper(body, watch, [].append, model=C210)
            keeper.start()
            try:
                keeper.begin()
                watch.publish(
                    Sighting(
                        time.monotonic(), (Face(x=0.75, y=0.4, width=0.1, height=0.2, score=0.9, yaw_ratio=0.0),), (0.0, 0.0)
                    )
                )
                self.assertTrue(turning.wait(3))
                ended = threading.Thread(target=keeper.end)
                ended.start()
                ended.join(0.08)
                self.assertTrue(ended.is_alive(), "the head is still turning: not the pet's yet")
                finish.set()
                ended.join(3)
                self.assertFalse(ended.is_alive())
                looks = len(body.looks)
                time.sleep(0.08)
                self.assertEqual(len(body.looks), looks, "no turn after end()")
            finally:
                finish.set()
                keeper.close()

    def test_the_gaze_turns_to_an_off_center_face_only_during_a_conversation(self):
        body = GazeBody()
        watch = FaceWatch()
        records: List[dict] = []
        with patch("opticnerve.live.GAZE_POLL_SECONDS", 0.01):
            keeper = GazeKeeper(body, watch, records.append, model=C210)
            keeper.start()
            try:
                off = Face(x=0.75, y=0.4, width=0.1, height=0.2, score=0.9, yaw_ratio=0.0)
                watch.publish(Sighting(time.monotonic(), (off,), (0.0, 0.0)))
                time.sleep(0.08)
                self.assertEqual(body.looks, [], "no conversation: the gaze stays")
                keeper.begin()
                watch.publish(Sighting(time.monotonic(), (off,), (0.0, 0.0)))
                deadline = time.monotonic() + 3.0
                while not body.looks and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertEqual(len(body.looks), 1)
                self.assertLess(body.looks[0][0], 0.0, "the face is to the right of the picture: a lower pan")
                keeper.end()
                with keeper.hold():
                    keeper.begin()
                    watch.publish(Sighting(time.monotonic(), (off,), (0.0, 0.0)))
                    time.sleep(0.08)
                    self.assertEqual(len(body.looks), 1, "held while a search drives the head: no turn")
            finally:
                keeper.close()
