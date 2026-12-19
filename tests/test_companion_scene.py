import asyncio
import threading
import unittest
from functools import lru_cache
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np

from opticnerve.companion.scene import MAP_SECONDS, SCAN_PANS, SceneMap, match_view
from opticnerve.companion.scene_tools import SCENE_MOVES, SCENE_TOOLS
from opticnerve.companion.tools import CompanionTools
from opticnerve.errors import ConfigError
from opticnerve.mind.camera_model import POCKET3, Pose
from opticnerve.mind.panorama import decode, encode
from opticnerve.realtime import RealtimeEvent, VisionState
from opticnerve.realtime.elevenlabs import client_tool
from opticnerve.realtime.session import RealtimeSession
from opticnerve.realtime.tools import HEAD_TOOLS, LOOK_TOOLS, VISION_TOOLS
from tests.scenes import view


@lru_cache(maxsize=32)
def pocket_jpeg(pan: int, tilt: int) -> bytes:
    return encode(view(Pose(pan, tilt), model=POCKET3), 90)


class SceneCamera:
    can_aim = True
    can_track = True
    can_record = True
    can_settings = True
    routes_voice = False

    def __init__(self):
        self.head = (180, 5)
        self.factor = 1
        self.selfie = False
        self.offset = 0
        self.actions = []
        self.on_picture = lambda: None
        self.pictures = 0

    def status(self):
        return {"pan_degrees": self.head[0], "tilt_degrees": self.head[1]}

    def zoom(self):
        return {"factor": self.factor}

    def selfie_tracking(self):
        return {"enabled": self.selfie}

    def aim(self, pan, tilt):
        self.actions.append((pan, tilt))
        self.head = (pan, tilt)
        return {"stopped": True, "limit_reached": False, **self.status()}

    def picture(self):
        self.pictures += 1
        self.on_picture()
        return pocket_jpeg(-self.head[0] + self.offset, self.head[1])

    def stop(self):
        self.actions.append("stop")


def labels(view_id="2"):
    return [
        {
            "view_id": view_id,
            "label": "tree",
            "box_2d": [100, 200, 500, 700],
            "note": "Potential background; check light on the face.",
        },
        {"view_id": view_id, "label": "person", "box_2d": [800, 800, 950, 950], "note": ""},
    ]


class SceneTests(unittest.TestCase):
    def test_scan_labels_revisit_and_expiry_use_actual_source_views(self):
        camera = SceneCamera()
        scene = SceneMap(camera)
        result, sheet = scene.scan(lambda: None)
        self.assertEqual(camera.head, (180, 5))
        self.assertEqual(camera.pictures, len(SCAN_PANS))
        self.assertEqual([v[0] for v in camera.actions[:-1]], list(reversed(SCAN_PANS)))
        self.assertEqual(decode(sheet).shape, (1028, 1920, 3))
        tagged = scene.tag(result["scan_id"], labels())
        self.assertEqual([p["name"] for p in tagged["places"]], ["tree"])
        self.assertEqual(tagged["views"][1]["view_center_from_scan_start_degrees"], -160)
        result, image = scene.look_at(result["scan_id"], tagged["places"][0]["place_id"], lambda: None)
        self.assertTrue(result["ok"], result)
        self.assertEqual(camera.head, (20, 0))
        self.assertEqual(result["reference_match"]["status"], "matched")
        self.assertGreater(len(image), 100)
        with patch("opticnerve.companion.scene.time.monotonic", return_value=scene._created + MAP_SECONDS + 1):
            with self.assertRaisesRegex(ConfigError, "expired"):
                scene.read()
        self.assertFalse(scene._views)

    def test_repositioned_support_clears_map_and_returns_fresh_view(self):
        camera = SceneCamera()
        scene = SceneMap(camera)
        result, _ = scene.scan(lambda: None)
        tagged = scene.tag(result["scan_id"], labels())
        camera.offset = 20
        result, image = scene.look_at(result["scan_id"], tagged["places"][0]["place_id"], lambda: None)
        self.assertFalse(result["ok"])
        self.assertEqual(result["reference_match"]["status"], "changed")
        self.assertTrue(image)
        with self.assertRaises(ConfigError):
            scene.read()

    def test_flat_or_people_only_anchors_cannot_verify_a_view(self):
        textured = encode(view(Pose(0, 0), model=POCKET3), 90)
        blank = encode(np.full((360, 640, 3), 100, dtype=np.uint8), 90)
        self.assertEqual(match_view(blank, blank, [])["status"], "unknown")
        for label in ("person", "children", "women", "men", "television", "computer monitors"):
            self.assertEqual(match_view(textured, textured, [{"label": label, "box": [0, 0, 1, 1]}])["status"], "unknown", label)

    def test_invalid_labels_are_atomic_and_old_scan_ids_are_rejected(self):
        scene = SceneMap(SceneCamera())
        result, _ = scene.scan(lambda: None)
        scene.tag(result["scan_id"], labels())
        for change in ({"box_2d": [0, True, 20, 40]}, {"box_2d": [0, 0, float("nan"), 40]}, {"view_id": "7"}, {"label": " "}):
            entries = labels()
            entries[1].update(change)
            with self.assertRaises(ConfigError):
                scene.tag(result["scan_id"], entries)
            self.assertEqual(scene.read()["places"][0]["name"], "tree")
        scene.read(clear=True)
        with self.assertRaises(ConfigError):
            scene.tag(result["scan_id"], labels())

    def test_preconditions_do_not_move_or_change_zoom_or_selfie(self):
        for field in ("factor", "selfie"):
            camera = SceneCamera()
            setattr(camera, field, 2 if field == "factor" else True)
            with self.assertRaises(ConfigError):
                SceneMap(camera).scan(lambda: None)
            self.assertFalse(camera.actions)

    def test_stop_or_vision_revocation_cancels_scan_without_a_return_move(self):
        for action in ("stop", "vision", "close"):
            camera = SceneCamera()
            companion = CompanionTools(camera, "Test")
            vision = VisionState("on-demand")
            revision = vision.revision

            def interrupt():
                if action == "stop":
                    companion.run("camera_stop", {})
                elif action == "close":
                    self.assertTrue(companion.close())
                else:
                    vision.set_enabled(False)

            camera.on_picture = interrupt
            with self.assertRaises(ConfigError):
                companion.run("camera_scan", {}, vision="on-demand", check_vision=lambda: vision.require(revision))
            self.assertEqual([a for a in camera.actions if a != "stop"], [(210, 0)])
            self.assertFalse(companion.scene._views)

    def test_limit_or_pose_change_does_not_publish_partial_map(self):
        camera = SceneCamera()
        with patch.object(
            camera, "aim", return_value={"stopped": True, "limit_reached": True, "pan_degrees": 200, "tilt_degrees": 0}
        ):
            scene = SceneMap(camera)
            with self.assertRaisesRegex(RuntimeError, "did not reach"):
                scene.scan(lambda: None)
            self.assertFalse(scene._views)
        camera.on_picture = lambda: setattr(camera, "head", (0, 30))
        with self.assertRaisesRegex(RuntimeError, "moved during"):
            SceneMap(camera).scan(lambda: None)

    def test_catalog_uses_existing_motion_vision_budget_and_provider_paths(self):
        companion = CompanionTools(SceneCamera(), "Test")
        catalog = {spec.name: spec for spec in companion.catalog([])}
        self.assertTrue(SCENE_TOOLS <= catalog.keys())
        self.assertTrue(SCENE_TOOLS - {"camera_places"} <= set(VISION_TOOLS))
        self.assertTrue(SCENE_MOVES <= HEAD_TOOLS)
        self.assertTrue(SCENE_MOVES <= set(LOOK_TOOLS))
        for name in SCENE_MOVES:
            config = client_tool(catalog[name])
            self.assertEqual(config["response_timeout_secs"], 120)
            self.assertEqual(config["execution_mode"], "post_tool_speech")
        with self.assertRaisesRegex(ConfigError, "image sharing"):
            companion.run("camera_scan", {})
        old = companion.admit("camera_scan")
        companion.admit("camera_stop")
        with self.assertRaisesRegex(ConfigError, "canceled"):
            companion.run("camera_scan", {}, vision="on-demand", check_vision=lambda: None, cancellation=old)
        self.assertFalse(companion.camera.actions)

    def test_clear_works_with_vision_off_and_cancels_queued_scan(self):
        companion = CompanionTools(SceneCamera(), "Test")
        companion.run("camera_scan", {}, vision="on-demand", check_vision=lambda: None)
        queued = companion.admit("camera_scan", {})
        result = companion.run("camera_places", {"clear": True}, vision="off")
        self.assertTrue(result.result["cleared"])
        with self.assertRaisesRegex(ConfigError, "canceled"):
            companion.run("camera_scan", {}, vision="on-demand", check_vision=lambda: None, cancellation=queued)
        self.assertFalse(companion.scene._views)
        following = companion.admit("camera_follow_subject", {})
        companion.run("camera_places", {"clear": True}, vision="off")
        companion._require_admitted(following)

    def test_relabeling_invalidates_old_place_ids_and_an_active_revisit(self):
        camera = SceneCamera()
        scene = SceneMap(camera)
        result, _ = scene.scan(lambda: None)
        scan_id = result["scan_id"]
        first = scene.tag(scan_id, labels())["places"][0]["place_id"]
        replacement = labels("4")
        replacement[0]["label"] = "bench"
        scene.tag(scan_id, replacement)
        with self.assertRaisesRegex(ConfigError, "Unknown place_id"):
            scene.look_at(scan_id, first, lambda: None)
        current = scene.read()["places"][0]["place_id"]
        camera.on_picture = lambda: scene.tag(scan_id, labels())
        with self.assertRaisesRegex(ConfigError, "canceled"):
            scene.look_at(scan_id, current, lambda: None)
        self.assertEqual(scene.read()["places"][0]["name"], "tree")

    def test_discard_during_capture_stops_and_prevents_remaining_views(self):
        camera = SceneCamera()
        scene = SceneMap(camera)
        entered, release = threading.Event(), threading.Event()
        camera.on_picture = lambda: (entered.set(), release.wait(3))
        errors = []

        def scan():
            try:
                scene.scan(lambda: None)
            except ConfigError as exc:
                errors.append(exc)

        worker = threading.Thread(target=scan)
        worker.start()
        try:
            self.assertTrue(entered.wait(3))
            self.assertEqual(scene.read(clear=True), {"cleared": True})
            self.assertIn("stop", camera.actions)
        finally:
            release.set()
            worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertFalse(scene._views)

    def test_expiry_during_preflight_prevents_a_revisit_move(self):
        camera = SceneCamera()
        scene = SceneMap(camera)
        result, _ = scene.scan(lambda: None)
        place = scene.tag(result["scan_id"], labels())["places"][0]
        camera.actions.clear()

        def expire():
            scene._created -= MAP_SECONDS + 1
            return {"factor": 1}

        camera.zoom = expire
        with self.assertRaisesRegex(ConfigError, "expired"):
            scene.look_at(result["scan_id"], place["place_id"], lambda: None)
        self.assertFalse(camera.actions)

    def test_vision_tool_interrupts_an_inflight_scan_turn(self):
        camera = SceneCamera()
        companion = CompanionTools(camera, "Test")
        vision = VisionState("on-demand")
        revision = vision.revision
        entered, stopped = threading.Event(), threading.Event()
        errors = []

        def aim(pan, tilt):
            entered.set()
            if not stopped.wait(3):
                raise AssertionError("Vision off did not stop the running turn")
            raise ConfigError("Movement stopped")

        camera.aim, camera.stop = aim, stopped.set

        def scan():
            try:
                companion.run("camera_scan", {}, vision="on-demand", check_vision=lambda: vision.require(revision))
            except ConfigError as exc:
                errors.append(exc)

        worker = threading.Thread(target=scan)
        worker.start()
        try:
            self.assertTrue(entered.wait(3))

            async def disable():
                session = SimpleNamespace(
                    vision=vision,
                    companion=companion,
                    _image_lock=asyncio.Lock(),
                    stats={"images_sent": 0},
                    provider=SimpleNamespace(discard_pending_images=lambda: 0),
                    _log=lambda message: None,
                    _close_eyes=None,  # A companion has no home panel to put in privacy.
                    _stop_live_video_locked=AsyncMock(),
                )
                return await RealtimeSession._vision_settings(
                    session, RealtimeEvent(kind="tool_call", args={"action": "disable"})
                )

            result = asyncio.run(disable())
            self.assertTrue(result.result["ok"])
            self.assertTrue(stopped.is_set())
        finally:
            stopped.set()
            worker.join(3)
        self.assertEqual(len(errors), 1)
        self.assertEqual(camera.pictures, 0)
