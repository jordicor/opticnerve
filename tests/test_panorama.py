from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from opticnerve import paths
from opticnerve.config import Config, camera_profile_list
from opticnerve.errors import ConfigError
from opticnerve.mind.camera_model import C210, MODELS, Pose, model_named
from opticnerve.mind.house import house_dir
from opticnerve.mind.panorama import (
    LABEL_SIZE,
    MERGE_DEGREES,
    PANORAMA_DIR,
    PANORAMA_FILE,
    PANORAMA_VERSION,
    SCAN_PANS,
    SCAN_TILTS,
    Panorama,
    StopResult,
    Tile,
    decode,
    interest_of,
    is_person,
    label_images,
    map_scan,
    merge_places,
    parse_objects,
    place_kind,
    place_of,
    places_of,
    scan_approaches,
    scan_light,
    scan_stops,
    split_boxes,
)
from tests.helpers import CAMERA_ENV, temp_home
from tests.scenes import box_around, view

MORNING = datetime(2026, 11, 19, 9, 30, tzinfo=timezone.utc)
NIGHT = datetime(2026, 11, 19, 3, 0, tzinfo=timezone.utc)
WIDTH, HEIGHT = 640, 360
PERSON = {"label": "person", "box": [0.3, 0.4, 0.9, 0.6]}


def encode(image: np.ndarray) -> bytes:
    ok, data = cv2.imencode(".jpg", image)
    assert ok
    return data.tobytes()


def pose_at(pan: float, tilt: float = 0.0) -> Pose:
    return Pose(*C210.head_angles(pan, tilt))


@lru_cache(maxsize=None)
def frame_at(pan: float, tilt: float = 0.0, light: str = "lit") -> np.ndarray:
    image = view(pose_at(pan, tilt))
    if light != "lit":  # the camera's infrared picture: gray
        image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return image


def tile(pan: float, tilt: float = 0.0, light: str = "lit", faces: int = 0) -> Tile:
    return Tile(pan, tilt, encode(frame_at(pan, tilt, "lit" if light == "dark" else light)), light, 0, faces)


def thing(label: str, pan: float, tilt: float, yaw: float, pitch: float, half=(4.0, 3.0)) -> dict:
    """A labeler's box for a thing at (yaw, pitch) degrees, in the frame of the stop (pan, tilt)."""
    return {"label": label, "box": box_around(pose_at(pan, tilt), yaw, pitch, half, WIDTH, HEIGHT)}


def place(label: str, pan: float, tilt: float, yaw: float, pitch: float, half=(4.0, 3.0)) -> dict:
    return place_of(C210, pose_at(pan, tilt), thing(label, pan, tilt, yaw, pitch, half), WIDTH, HEIGHT, (pan, tilt))


def stop(pan: float, tilt: float = 0.0, things=(), persons=(), light: str = "lit", faces: int = 0) -> StopResult:
    return StopResult(tile(pan, tilt, light, faces), pose_at(pan, tilt), (0.0, 0.0), list(things), list(persons))


SOFA = C210.head_angles(0.2, 0.0)  # straight ahead of the stop (0.2, 0.0)


class ParseObjectsTests(unittest.TestCase):
    def test_labels_and_boxes_are_read_clamped_and_normalized(self):
        raw = 'Here: [{"label": " Front  DOOR ", "box_2d": [100, 200, 900, 400]}, {"label": "lamp", "box": [0, 0, 1200, 50]}]'
        self.assertEqual(
            parse_objects(raw),
            [
                {"label": "front door", "box": [0.1, 0.2, 0.9, 0.4]},
                {"label": "lamp", "box": [0.0, 0.0, 1.0, 0.05]},
            ],
        )

    def test_invalid_items_are_dropped_and_no_list_is_an_error(self):
        raw = json.dumps(
            [
                {"label": "chair"},
                {"label": 3, "box_2d": [0, 0, 10, 10]},
                {"label": "flat", "box_2d": [500, 0, 500, 10]},
                {"label": "text", "box_2d": [0, 0, "10", 10]},
                "sofa",
                {"label": "table", "box_2d": [0, 0, 10, 10]},
            ]
        )
        self.assertEqual([item["label"] for item in parse_objects(raw)], ["table"])
        with self.assertRaises(ValueError):
            parse_objects("I see a sofa.")

    def test_people_are_told_apart_from_things(self):
        self.assertTrue(all(is_person(label) for label in ("person", "people", "woman", "standing man")))
        self.assertFalse(any(is_person(label) for label in ("personal computer", "chair", "mannequin")))
        things, persons = split_boxes([{"label": "sofa", "box": [0, 0, 1, 1]}, PERSON])
        self.assertEqual(([t["label"] for t in things], persons), (["sofa"], [PERSON]))


class ScanTests(unittest.TestCase):
    def test_full_scan_covers_each_bodys_travel_with_overlapping_rows(self):
        from opticnerve.mind.camera_model import POCKET3
        from opticnerve.mind.stitch import frame_window

        for model, limits in ((C210, (-1, 1)), (POCKET3, (-65 / 90, 1))):
            stops = scan_stops(0.9, model, coverage="full")
            pans = sorted({p for p, _ in stops})
            tilts = sorted({t for _, t in stops})
            self.assertEqual((pans[0], pans[-1]), (-1, 1))
            self.assertAlmostEqual(tilts[0], limits[0])
            self.assertEqual(tilts[-1], limits[1])
            self.assertEqual(stops[0], (1, limits[1]))
            self.assertGreater(len(stops), 16)
            self.assertLessEqual(len(stops), 48)
            left, right, top, bottom = frame_window(model, Pose(0, 0), 1920, 1080)
            self.assertLess(max(b - a for a, b in zip(pans, pans[1:])) * abs(model.pan_deg), (left - right) * 0.7)
            self.assertLess(max(b - a for a, b in zip(tilts, tilts[1:])) * abs(model.tilt_deg), (top - bottom) * 0.7)

    def test_scan_stops_start_at_the_end_nearest_the_head_and_come_back_lower(self):
        stops = scan_stops(0.9)
        self.assertEqual(len(stops), 2 * len(SCAN_PANS))
        self.assertEqual(stops[0], (SCAN_PANS[-1], SCAN_TILTS[0]))
        self.assertEqual(stops[len(SCAN_PANS) - 1], (SCAN_PANS[0], SCAN_TILTS[0]))
        self.assertEqual(stops[len(SCAN_PANS)], (SCAN_PANS[0], SCAN_TILTS[1]))
        self.assertEqual(scan_stops(-0.9)[0], (SCAN_PANS[0], SCAN_TILTS[0]))

    def test_each_stop_knows_which_way_the_pan_arrived(self):
        stops = scan_stops(-0.9)
        ways = scan_approaches(stops, -0.9)
        self.assertEqual(ways[: len(SCAN_PANS)], [-1] + [1] * (len(SCAN_PANS) - 1), "eye level, left to right")
        self.assertEqual(ways[len(SCAN_PANS)], 1, "the tilt move down keeps the last pan way")
        self.assertEqual(set(ways[len(SCAN_PANS) + 1 :]), {-1}, "the lower row comes back")

    def test_interest_by_label_with_unknown_things_in_the_middle(self):
        self.assertEqual(interest_of("door"), 3)
        self.assertEqual(interest_of("wooden chair"), 2)
        self.assertEqual(interest_of("wall"), 0)
        self.assertEqual(interest_of("guitar"), 1)

    def test_the_light_of_a_scan_is_the_light_of_most_stops(self):
        self.assertEqual(scan_light([tile(0.2, light="dark"), tile(0.5), tile(0.8)]), "lit")
        with self.assertRaises(ValueError):
            scan_light([])


class PlaceTests(unittest.TestCase):
    def test_a_place_is_the_direction_of_its_box_and_the_head_position_to_look_at_it(self):
        yaw, pitch = C210.head_angles(0.2, -0.45)
        sofa = place("sofa", 0.2, -0.45, yaw + 6.0, pitch - 3.0)
        self.assertAlmostEqual(sofa["yaw"], yaw + 6.0, delta=0.3)
        self.assertAlmostEqual(sofa["pitch"], pitch - 3.0, delta=0.3)
        pan, tilt = C210.head_position(sofa["yaw"], sofa["pitch"])
        self.assertEqual((sofa["pan"], sofa["tilt"]), (round(pan, 3), round(tilt, 3)))
        self.assertGreater(sofa["pan"], 0.2, "a thing left of the middle needs a higher pan")
        self.assertEqual((sofa["interest"], sofa["seen_from"]), (3, [0.2, -0.45]))
        self.assertLess(sofa["yaw_range"][0], sofa["yaw"])
        self.assertGreater(sofa["yaw_range"][1], sofa["yaw"])

    def test_a_box_across_the_back_keeps_its_real_width_and_the_head_goes_as_far_as_it_can(self):
        pan = 1.0
        yaw, pitch = C210.head_angles(pan, 0.0)
        tv = place("tv", pan, 0.0, yaw + 12.0, pitch, half=(6.0, 4.0))  # past +180: shown as about -178
        self.assertAlmostEqual(tv["yaw"], yaw + 12.0 - 360.0, delta=0.3)
        self.assertAlmostEqual(tv["yaw_range"][1] - tv["yaw_range"][0], 12.0, delta=1.0)
        self.assertEqual(tv["pan"], -1.0, "beyond the head's reach on this side: the nearest end")


class MergeTests(unittest.TestCase):
    def test_the_same_thing_from_two_stops_is_one_place_and_the_rest_are_numbered_left_to_right(self):
        # A door between the stops -0.4 (near its left edge) and -0.1 (nearer the middle).
        door_yaw = -40.0
        door_far = place("door", -0.4, 0.0, door_yaw, 10.0)
        door_near = place("door", -0.1, 0.0, door_yaw, 10.0)
        chair_left = place("chair", 0.5, 0.0, C210.head_angles(0.5, 0.0)[0], 10.0)
        chair_right = place("chair", -0.7, 0.0, C210.head_angles(-0.7, 0.0)[0], 10.0)
        places = merge_places([door_far, chair_left, door_near, chair_right])
        self.assertEqual([p["name"] for p in places], ["chair", "door", "chair 2"])
        self.assertEqual(places[1]["seen_from"], [-0.1, 0.0], "the box nearer the middle of its frame wins")
        self.assertFalse(any(key.startswith("_") for p in places for key in p))

    def test_one_thing_labeled_differently_from_two_stops_is_one_place(self):
        # Seen 2026-11-20: "sofa" / "sectional sofa" and "sliding glass door" / "sliding glass doors".
        sofa = place("sofa", -0.1, 0.0, -40.0, 5.0, half=(10.0, 5.0))
        sectional = place("sectional sofa", -0.4, 0.0, -40.0, 5.0, half=(10.0, 5.0))
        doors = place("sliding glass doors", -0.4, 0.0, -40.0, 25.0)
        door = place("sliding glass door", -0.1, 0.0, -40.0, 25.0)
        self.assertEqual(sorted(p["name"] for p in merge_places([sofa, sectional, doors, door])), ["sliding glass door", "sofa"])
        self.assertEqual(
            [place_kind(label) for label in ("couch", "glass dining table", "windows", "glass", "doorway", "tv stand")],
            ["sofa", "table", "window", "glass", "door", "stand"],
        )

    def test_a_big_thing_seen_whole_and_in_part_is_one_place(self):
        # The doors fill the frame of stop -0.4; stop -0.1 sees only their lower left end.
        yaw = C210.head_angles(-0.4, 0.0)[0]
        whole = place("sliding glass doors", -0.4, 0.0, yaw, 10.0, half=(16.0, 14.0))
        part_box = box_around(pose_at(-0.1), yaw + 12.0, 0.0, (4.0, 4.0), WIDTH, HEIGHT)
        part = place_of(C210, pose_at(-0.1), {"label": "door", "box": part_box}, WIDTH, HEIGHT, (-0.1, 0.0))
        self.assertGreater(abs(whole["pitch"] - part["pitch"]), MERGE_DEGREES[1], "the centers alone would keep two")
        self.assertEqual([p["name"] for p in merge_places([whole, part])], ["sliding glass doors"])
        lamp = dict(part, label="lamp")
        self.assertEqual(len(merge_places([whole, lamp])), 2, "another kind of thing is another place")

    def test_one_thing_seen_on_both_sides_of_the_back_is_one_place(self):
        left = place("tv", 1.0, 0.0, 179.0, 10.0)
        right = place("tv", -1.0, 0.0, -179.0, 10.0)
        self.assertEqual([p["name"] for p in merge_places([left, right])], ["tv"])

    def test_two_things_in_one_frame_stay_two_places_however_close(self):
        left = place_of(C210, pose_at(0.2), {"label": "chair", "box": [0.6, 0.40, 0.8, 0.46]}, WIDTH, HEIGHT, (0.2, 0.0))
        right = place_of(C210, pose_at(0.2), {"label": "chair", "box": [0.6, 0.47, 0.8, 0.53]}, WIDTH, HEIGHT, (0.2, 0.0))
        self.assertLess(abs(left["yaw"] - right["yaw"]), MERGE_DEGREES[0])
        self.assertEqual([p["name"] for p in merge_places([left, right])], ["chair", "chair 2"])


class MapScanTests(unittest.TestCase):
    def test_every_frame_is_labeled_at_the_label_size_and_people_are_kept_apart(self):
        tiles = [tile(-0.1), tile(0.2)]
        sent = [cv2.resize(frame_at(pan), LABEL_SIZE, interpolation=cv2.INTER_AREA).astype(int) for pan in (-0.1, 0.2)]
        sizes = []

        def labeler(data: bytes):
            image = decode(data)
            sizes.append(image.shape[1::-1])
            which = int(np.argmin([np.abs(image.astype(int) - frame).mean() for frame in sent]))
            return [thing("sofa", 0.2, 0.0, SOFA[0] + 3.0, SOFA[1]), PERSON] if which == 1 else []

        stops, places, refined = map_scan(tiles, labeler, C210)
        self.assertEqual(sizes, [LABEL_SIZE, LABEL_SIZE])
        self.assertEqual((refined["pairs"], refined["refined"]), (1, 2))
        self.assertEqual([s.people for s in stops], [0, 1])
        self.assertEqual(stops[1].persons, [PERSON])
        self.assertEqual([p["name"] for p in places], ["sofa"])
        self.assertAlmostEqual(places[0]["yaw"], SOFA[0] + 3.0, delta=0.5)
        np.testing.assert_allclose(stops[1].nudge, (0.0, 0.0), atol=0.15)

    def test_a_frame_looks_where_the_camera_said_the_head_stood(self):
        # A C200 reports where its head is, in whole degrees: sent to pan 0.2, it stood a degree short.
        stood = (0.2 - 1.0 / C210.pan_deg, 0.0)
        frame = view(Pose(*C210.head_angles(*stood)))
        tiles = [tile(-0.1), Tile(0.2, 0.0, encode(frame), "lit", 0, 0, stood)]
        stops, _, refined = map_scan(tiles, lambda data: [], C210)
        self.assertEqual((refined["pairs"], stops[1].tile.head()), (1, stood))
        np.testing.assert_allclose(stops[1].nudge, (0.0, 0.0), atol=0.15)

    def test_label_images_keeps_the_order_of_the_frames(self):
        images = [np.full((360, 640, 3), value, np.uint8) for value in (20, 120, 220)]
        answers = label_images(images, lambda data: [{"label": str(round(decode(data).mean())), "box": [0, 0, 1, 1]}])
        self.assertEqual([answer[0]["label"] for answer in answers], ["20", "120", "220"])


class PanoramaStoreTests(unittest.TestCase):
    def test_quick_refresh_keeps_the_full_reference_and_its_frames(self):
        panorama = Panorama(C210, "")
        full = [stop(-0.1), stop(0.2)]
        panorama.save_scan(full, [], {}, now=MORNING, coverage="full")
        original = [panorama.stop_jpeg(s) for s in panorama.stops("lit")]
        panorama.save_scan([stop(0.5)], [], {}, now=MORNING + timedelta(minutes=45))
        loaded = Panorama(C210, "")
        self.assertEqual(len(loaded.stops("lit")), 1)
        self.assertEqual(loaded.full_references()["day"], MORNING.isoformat(timespec="minutes"))
        stored = json.loads(loaded.path.read_text())["full_references"]["lit"]["stops"]
        self.assertEqual([loaded.stop_jpeg(s) for s in stored], original)
        self.assertTrue((loaded.folder / "panorama_day_full.jpg").exists())

    def test_verified_placement_change_withholds_places_until_a_fresh_scan(self):
        panorama = Panorama(C210, "")
        panorama.save_scan([stop(0.2, light="night-vision")], [{"name": "old sofa"}], {}, now=NIGHT, coverage="full")
        panorama.orientation = {"status": "misaligned"}
        self.assertEqual(panorama.places(), [])
        panorama.save_scan([stop(0.2)], [{"name": "new sofa"}], {}, now=MORNING)
        self.assertEqual(panorama.places(), [{"name": "new sofa"}])
        self.assertIsNone(panorama.references()["night"])
        self.assertIsNone(panorama.full_references()["night"])

    def setUp(self) -> None:
        self.enterContext(temp_home({"OPTICNERVE_LANGUAGE": "es"}))
        self.config = Config.load()
        self.folder = house_dir("") / PANORAMA_DIR
        self.enterContext(
            patch(
                "opticnerve.mind.panorama.panorama_picture",
                side_effect=lambda _model, stops, _places: (
                    b"picture:" + b"|".join(hashlib.sha256(item.tile.jpeg).digest()[:8] for item in stops)
                ),
            )
        )

    def sofa_stop(self, light: str = "lit") -> StopResult:
        return stop(0.2, things=[thing("sofa", 0.2, 0.0, *SOFA, half=(8.0, 6.0))], light=light)

    def test_a_day_and_a_night_scan_keep_one_reference_each_and_the_latest_places(self):
        panorama = Panorama(C210, "")
        self.assertFalse(panorama.exists)
        self.assertEqual(panorama.references(), {"day": None, "night": None})
        day = [stop(-0.1), self.sofa_stop()]
        panorama.save_scan(day, places_of(C210, day), {"pairs": 1}, now=MORNING)
        self.assertTrue((self.folder / "panorama_day.jpg").exists())
        self.assertEqual(sorted(p.name for p in self.folder.glob("tile_*")), ["tile_day_0.jpg", "tile_day_1.jpg"])
        night = [stop(-0.1, light="night-vision"), self.sofa_stop("night-vision"), stop(0.5)]
        panorama.save_scan(night, places_of(C210, night), {"pairs": 2}, now=NIGHT)

        loaded = Panorama(C210, "")
        self.assertEqual(loaded.references(), {"day": "2026-11-19T09:30+00:00", "night": "2026-11-19T03:00+00:00"})
        self.assertEqual(loaded.captured(), "2026-11-19T03:00+00:00")
        self.assertEqual(loaded.place("SOFA")["seen_from"], [0.2, 0.0])
        self.assertIsNone(loaded.place("bed"))
        self.assertEqual([s["pan"] for s in loaded.stops("lit")], [-0.1, 0.2])
        self.assertEqual(len(loaded.stops("night-vision")), 3)
        self.assertEqual(loaded.stops("dark"), [])
        self.assertEqual(loaded.model(), C210)
        self.assertTrue((self.folder / "panorama_night.jpg").exists())
        stored = json.loads((self.folder / PANORAMA_FILE).read_text(encoding="utf-8"))
        self.assertEqual((stored["version"], stored["references"]["lit"]["refined"]), (PANORAMA_VERSION, {"pairs": 1}))
        record = stored["references"]["lit"]["stops"][1]
        self.assertEqual((record["yaw"], record["pitch"]), (round(SOFA[0], 3), round(SOFA[1], 3)))
        self.assertEqual((record["things"][0]["label"], record["persons"], record["people"]), ("sofa", [], 0))
        self.assertEqual(record["reached"], [0.2, 0.0], "a C210 stands where it was sent")

        loaded.save_scan([self.sofa_stop()], loaded.places(), {}, now=MORNING)
        self.assertEqual(sorted(p.name for p in self.folder.glob("tile_day_*")), ["tile_day_0.jpg"], "old day tiles go")

    def test_a_dark_scan_is_not_kept_and_a_file_of_another_version_fails_with_a_fix(self):
        with self.assertRaisesRegex(ValueError, "too dark"):
            Panorama(C210, "").save_scan([stop(0.2, light="dark")], [], {}, now=NIGHT)
        self.folder.mkdir(parents=True)
        (self.folder / PANORAMA_FILE).write_text('{"version": 1, "places": []}', encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "another version.*house clear --yes"):
            Panorama(C210, "")
        (self.folder / PANORAMA_FILE).write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "not JSON"):
            Panorama(C210, "")

    def test_a_stop_someone_was_in_is_rechecked_less_and_less_often_then_left_to_the_next_scan(self):
        panorama = Panorama(C210, "")
        day = [stop(-0.1), stop(0.2, persons=[PERSON]), stop(0.5, faces=1)]
        data = panorama.save_scan(day, places_of(C210, day), {}, now=MORNING)
        self.assertEqual([s["people"] for s in data["references"]["lit"]["stops"]], [0, 1, 1])
        self.assertEqual([item["stop"] for item in panorama.rechecks("lit")], [1, 2])
        self.assertIsNone(panorama.due_recheck("lit", MORNING + timedelta(minutes=9)))
        self.assertIsNone(panorama.due_recheck("night-vision", MORNING + timedelta(hours=1)))
        now = MORNING + timedelta(minutes=10)
        due = panorama.due_recheck("lit", now)
        self.assertEqual((due["index"], due["pan"], due["recheck"]["tries"]), (1, 0.2, 0))

        for minutes in (20, 40, 80):
            self.assertEqual(
                panorama.recheck_failed("lit", 1, now), (now + timedelta(minutes=minutes)).isoformat(timespec="seconds")
            )
        self.assertIsNone(panorama.recheck_failed("lit", 1, now), "after the last try the next scan sees it")
        self.assertEqual([item["stop"] for item in Panorama(C210, "").rechecks("lit")], [2])

    def test_a_clear_recheck_takes_the_stop_again_where_it_really_looked(self):
        panorama = Panorama(C210, "")
        chair = thing("chair", 0.2, 0.0, SOFA[0] - 5.0, SOFA[1] - 5.0)
        day = [stop(-0.1), stop(0.2, things=[chair], persons=[PERSON]), stop(0.5)]
        panorama.save_scan(day, places_of(C210, day), {}, now=MORNING)
        old_picture = (self.folder / "panorama_day.jpg").read_bytes()
        # The head landed a little off this time; nobody in view, and a lamp where the person stood.
        landed = Pose(SOFA[0] + 0.8, SOFA[1] - 0.5)
        again = Tile(0.2, 0.0, encode(view(landed)), "lit", 0, 0)
        lamp = {"label": "lamp", "box": box_around(landed, SOFA[0], SOFA[1], (3.0, 6.0), WIDTH, HEIGHT)}
        later = MORNING + timedelta(minutes=30)

        result = panorama.refresh_stop("lit", 1, again, [lamp], now=later)
        self.assertEqual(result, {"stop": 1, "pairs": 2, "places": 1})
        record = panorama.stops("lit")[1]
        self.assertAlmostEqual(record["yaw"], landed.yaw, delta=0.15)
        self.assertAlmostEqual(record["pitch"], landed.pitch, delta=0.15)
        self.assertEqual((record["persons"], record["people"], record["things"][0]["label"]), ([], 0, "lamp"))
        self.assertEqual(panorama.rechecks("lit"), [])
        self.assertEqual([p["name"] for p in panorama.places()], ["lamp"], "the chair hidden then is not there now")
        self.assertAlmostEqual(panorama.place("lamp")["yaw"], SOFA[0], delta=0.3)
        self.assertEqual(panorama.captured(), "2026-11-19T10:00+00:00")
        self.assertEqual((self.folder / "tile_day_1.jpg").read_bytes(), again.jpeg)
        self.assertNotEqual((self.folder / "panorama_day.jpg").read_bytes(), old_picture)

    def test_change_at_measures_each_place_against_the_reference_frame(self):
        panorama = Panorama(C210, "")
        day = [self.sofa_stop(), stop(-0.4)]
        panorama.save_scan(day, places_of(C210, day), {}, now=MORNING)
        sofa_stop, other = panorama.stops("lit")
        same = panorama.change_at(sofa_stop, decode(panorama.stop_jpeg(sofa_stop)))
        self.assertEqual((same["change"], same["places"]), (0.0, {"sofa": 0.0}))
        moved = decode(panorama.stop_jpeg(sofa_stop))
        y0, x0, y1, x1 = day[0].things[0]["box"]
        rows, cols = slice(int(y0 * HEIGHT), int(y1 * HEIGHT)), slice(int(x0 * WIDTH), int(x1 * WIDTH))
        ys, xs = np.indices(moved[rows, cols].shape[:2])
        moved[rows, cols] = (((ys // 8 + xs // 8) % 2) * 255)[..., None].astype(np.uint8)  # something else entirely
        gone = panorama.change_at(sofa_stop, moved)
        self.assertGreater(gone["places"]["sofa"], 0.2, "the sofa's box changed all its edges")
        self.assertLess(gone["change"], gone["places"]["sofa"])
        self.assertEqual(panorama.change_at(other, moved)["places"], {}, "not seen from there")


class HouseCommandPanoramaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(temp_home({"OPTICNERVE_LANGUAGE": "es"}))
        self.config = Config.load()

    def test_show_lists_the_places_and_clear_erases_the_panorama(self):
        from opticnerve.commands.house import cmd_house_clear, cmd_house_show

        day = [stop(0.2, things=[thing("sofa", 0.2, 0.0, *SOFA)])]
        with patch("opticnerve.mind.panorama.panorama_picture", return_value=b"picture"):
            Panorama(C210, "").save_scan(day, places_of(C210, day), {}, now=MORNING)
        output = io.StringIO()
        with redirect_stdout(output):
            cmd_house_show(self.config, argparse.Namespace(entries=5, json=False))
        self.assertIn("day 2026-11-19 09:30, night not yet", output.getvalue())
        self.assertIn("sofa: +0.20, +0.00; interest 3", output.getvalue())
        output = io.StringIO()
        with redirect_stdout(output):
            cmd_house_show(self.config, argparse.Namespace(entries=5, json=True))
        shown = json.loads(output.getvalue())["panorama"]
        self.assertEqual((shown["references"]["day"], shown["places"][0]["name"]), ("2026-11-19T09:30+00:00", "sofa"))
        with redirect_stdout(io.StringIO()):
            cmd_house_clear(self.config, argparse.Namespace(yes=True))
        self.assertFalse((house_dir("") / PANORAMA_DIR).exists())
        self.assertFalse(Panorama(C210, "").exists)


class CameraProfileTests(unittest.TestCase):
    """Each camera keeps its own house and is mapped with its own measured model."""

    def setUp(self) -> None:
        self.home = self.enterContext(temp_home({"OPTICNERVE_LANGUAGE": "es", **CAMERA_ENV}))
        profiles = {"office": {"host": "192.0.2.20", "user": "office-user", "password_file": "office.pass.txt", "model": "c200"}}
        (self.home / "cameras.json").write_text(json.dumps(profiles), encoding="utf-8")
        (self.home / "office.pass.txt").write_text("office-pass\n", encoding="utf-8")

    def run_cli(self, *argv: str) -> str:
        from opticnerve.cli import main

        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(list(argv)), 0)
        return output.getvalue()

    def test_a_camera_profile_keeps_its_own_house_apart_from_the_env_camera(self):
        shown = json.loads(self.run_cli("house", "show", "--json"))
        self.assertEqual(Path(shown["path"]), self.home / "house")
        with patch.dict(MODELS, {"C200": C210}):
            shown = json.loads(self.run_cli("--camera", "office", "house", "show", "--json"))
        self.assertEqual(Path(shown["path"]), self.home / "cameras" / "office" / "house")

    def test_the_model_comes_from_the_profile_or_the_env_and_must_be_a_measured_one(self):
        self.assertEqual((Config.load().camera_model, Config.load("office").camera_model), ("C210", "C200"))
        with patch.dict("os.environ", {"OPTICNERVE_CAMERA_MODEL": "c200"}):
            self.assertEqual(Config.load().camera_model, "C200")
        self.assertEqual(camera_profile_list()[0]["model"], "C200")
        self.assertIs(model_named(" c210 "), C210)
        with self.assertRaisesRegex(ConfigError, "known: .*C210"):
            model_named("C999")

    def test_a_panorama_made_with_another_model_fails_with_a_fix(self):
        folder = house_dir("") / PANORAMA_DIR
        folder.mkdir(parents=True)
        other = dataclasses.replace(C210, f_norm=0.6)
        stored = {"version": PANORAMA_VERSION, "camera": other.to_dict(), "places": [], "references": {}}
        (folder / PANORAMA_FILE).write_text(json.dumps(stored), encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "another camera model.*house clear --yes"):
            Panorama(C210, "")
        self.assertEqual(Panorama(other, "").model(), other)

    def test_profile_names_are_plain_names(self):
        for name in ("../escape", "a/b", "x" * 65):
            with self.assertRaises(ConfigError):
                paths.camera_dir(name)
        self.assertEqual(paths.camera_dir("living-room_2"), self.home / "cameras" / "living-room_2")
        self.assertEqual(paths.camera_dir(""), self.home)


if __name__ == "__main__":
    unittest.main()
