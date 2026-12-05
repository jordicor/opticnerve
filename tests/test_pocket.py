from __future__ import annotations

import dataclasses
import json
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from opticnerve import paths
from opticnerve.body import Body, body_lease
from opticnerve.config import Config
from opticnerve.devices import speaker_config
from opticnerve.errors import ConfigError
from opticnerve.media import ffmpeg_input_for_source, parse_media_source
from opticnerve.mind.camera_model import C210, POCKET3
from opticnerve.mind.panorama import StillCamera, scan_stops
from opticnerve.pocket import PAN, TILT, ZOOM, PocketSession
from opticnerve.ptz import MoveInterrupted, create_ptz
from opticnerve.realtime import VisionState
from opticnerve.realtime.tools import ToolRunner, build_tools
from tests.helpers import CAMERA_ENV, temp_home


class Controls:
    def __init__(self, name):
        self.values = {PAN: 180, TILT: 0, ZOOM: 100}
        self.threads = [threading.get_ident()]
        self.closed = False

    def get(self, prop):
        self.threads.append(threading.get_ident())
        return self.values[prop]

    def set(self, prop, value):
        self.threads.append(threading.get_ident())
        self.values[prop] = value

    def close(self):
        self.threads.append(threading.get_ident())
        self.closed = True


class PocketTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(temp_home(CAMERA_ENV))
        self.base = Config.load("")
        self.config = dataclasses.replace(
            self.base,
            camera_profile="pocket3",
            camera_model="POCKET3",
            host="",
            usb_video_device="OsmoPocket3",
            video_source="webcam:OsmoPocket3",
            audio_source="mic:Pocket",
            mic_gain_db=0,
            speaker_camera="",
        )

    def test_profile_sources_and_gain_are_independent_of_tapo(self):
        paths.cameras_file().write_text(
            json.dumps(
                {
                    "pocket3": {
                        "model": "POCKET3",
                        "usb_video_device": "OsmoPocket3",
                        "video_source": "webcam:OsmoPocket3",
                        "audio_source": "mic:Pocket",
                        "mic_gain_db": 0,
                        "speaker_camera": "",
                        "place": "home",
                        "host": "",
                    }
                }
            )
        )
        with patch.dict("os.environ", {"OPTICNERVE_MIC_GAIN_DB": "18"}):
            pocket = Config.load("pocket3")
            pocket.require_camera()
            self.assertEqual(pocket.mic_gain_db, 0)
            self.assertEqual(speaker_config(pocket).mic_gain_db, 18)
            self.assertEqual(pocket.video_source, "webcam:OsmoPocket3")
            self.assertEqual(speaker_config(pocket).camera_profile, "")

    def test_missing_or_recursive_speaker_fails(self):
        with self.assertRaises(ConfigError):
            speaker_config(dataclasses.replace(self.config, speaker_camera=None))
        with patch("opticnerve.devices.Config.load", return_value=self.config), self.assertRaises(ConfigError):
            speaker_config(self.config)

    def test_usb_source_is_video_only_and_uses_dshow(self):
        with self.assertRaises(ConfigError):
            parse_media_source("webcam:OsmoPocket3", "audio")
        with patch("opticnerve.media.sys.platform", "win32"):
            args = ffmpeg_input_for_source(self.config, parse_media_source(self.config.video_source, "video"), None)
        self.assertIn("video=OsmoPocket3", args)
        self.assertNotIn("-rtsp_transport", args)

    def test_controls_stay_on_one_thread_and_close(self):
        instances = []

        def factory(name):
            instances.append(Controls(name))
            return instances[-1]

        with PocketSession(self.config, controls_factory=factory) as session:
            self.assertEqual(session.look_at(0.728, 0.0111111, 1), (0.728, 1 / 90))
            self.assertEqual(session.zoom(2), 2)
            with self.assertRaises(ConfigError):
                session.zoom(float("nan"))
        self.assertTrue(instances[0].closed)
        self.assertEqual(len(set(instances[0].threads)), 1)
        self.assertNotEqual(instances[0].threads[0], threading.get_ident())

    def test_stop_cancels_pending_motion(self):
        with PocketSession(self.config, controls_factory=Controls) as session:
            errors = []

            def move():
                try:
                    session.look_at(-0.5, 0.2, 0.1)
                except MoveInterrupted as exc:
                    errors.append(exc)

            thread = threading.Thread(target=move)
            thread.start()
            time.sleep(0.08)
            session.stop()
            thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(len(errors), 1)

    def test_factory_and_tool_catalog_select_capabilities(self):
        with create_ptz(self.config) as session:
            self.assertIsInstance(session, PocketSession)
        self.assertIn("inspect_detail", [t.name for t in build_tools(self.config, True)])
        self.assertNotIn("inspect_detail", [t.name for t in build_tools(self.base, True)])
        self.assertNotIn("inspect_detail", [t.name for t in build_tools(self.config, False)])

    def test_advertised_but_unreachable_downward_tilt_fails_before_opening_usb(self):
        factory = MagicMock()
        with PocketSession(self.config, controls_factory=factory) as session:
            with self.assertRaisesRegex(ConfigError, "-65..90"):
                session.look_at(0, -1)
        factory.assert_not_called()

    def test_detail_respects_vision_permissions(self):
        body = MagicMock()
        runner = ToolRunner(self.config, body, MagicMock(), vision=VisionState("off"))
        self.assertFalse(runner.run("inspect_detail", {"factor": 2}).result["ok"])
        body.inspect_detail.assert_not_called()

    def test_detail_restores_zoom_after_capture_error(self):
        frames = MagicMock()
        frames.wait_for_new.side_effect = lambda *a, **kw: (1, time.monotonic() + 5, object())
        with Body(self.config, muted=True) as body:
            body.ptz = MagicMock()
            body.ptz.zoom.return_value = 1
            with (
                patch.object(body, "frames", return_value=frames),
                patch("opticnerve.pet.pictures.frame_shift", return_value=0),
                patch("opticnerve.pet.pictures.jpeg", side_effect=RuntimeError("encode failed")),
            ):
                with self.assertRaisesRegex(RuntimeError, "encode failed"):
                    body.inspect_detail(2)
            self.assertEqual(body.ptz.zoom.call_args_list[-1].args, (1,))
            self.assertFalse(body.moving())

    def test_mapping_borrows_usb_feed_without_closing_it(self):
        body = MagicMock()
        with StillCamera(self.config, body) as camera:
            self.assertIs(camera.frames(), body.frames.return_value)
        body.frames.return_value.close.assert_not_called()
        for (_, tilt), (_, reference) in zip(scan_stops(0, POCKET3), scan_stops(0)):
            self.assertAlmostEqual(POCKET3.head_angles(0, tilt)[1], C210.head_angles(0, reference)[1])

    def test_lease_reserves_both_body_and_speaker(self):
        with patch("opticnerve.body.body_lock") as lock:
            with body_lease(self.config):
                pass
        self.assertEqual([call.args[0] for call in lock.call_args_list], ["", "pocket3"])
