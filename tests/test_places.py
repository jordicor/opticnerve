"""Other places (places.py): looking at another place's cameras and turning one, only for the owner."""

import asyncio
import json
import subprocess
import unittest
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

try:
    import cv2
    import numpy as np
except ImportError:  # the vision extra is optional
    cv2 = np = None

from opticnerve import paths
from opticnerve.body import BODY_LOCK_FILE, RecordingBody
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.files import exclusive_lock
from opticnerve.memory import Audience
from opticnerve.people import EMBEDDING_SIZE, save_person
from opticnerve.places import Elsewhere, grab_jpeg, images_off, mark_vision, other_places, places_text
from opticnerve.realtime import VisionState
from opticnerve.realtime import session as session_module
from opticnerve.realtime.session import RealtimeSession
from opticnerve.realtime.tools import ToolRunner, build_instructions, build_tools

from .helpers import CAMERA_ENV, enroll_owner, here_now, temp_home
from .test_realtime import FakeMic, FakeOut, FakeProvider, end_after, mic_item

# Jordi's places: home (the camera of the .env, in Miami), the office and his mother's, both in Mollet.
CAMERAS = {
    "oficina": {"host": "192.0.2.20", "place": "oficina", "timezone": "Europe/Madrid"},
    "shield": {"host": "192.0.2.30", "place": "shield", "timezone": "Europe/Madrid"},
}


def write_cameras(home: Any, cameras: Dict[str, Any]) -> None:
    (home / "cameras.json").write_text(json.dumps(cameras), encoding="utf-8")


class FakeGrabs:
    """Stands in for places.grab_jpeg: a gray picture of each camera, or a failure for those in ``failing``
    (whose message carries the camera's password, as ffmpeg's would); ``during`` runs while one is taken."""

    def __init__(self, failing: Tuple[str, ...] = (), during: Optional[Dict[str, Any]] = None):
        self.calls: List[str] = []
        self.failing = failing
        self.during = during or {}

    def __call__(self, config: Config) -> bytes:
        self.calls.append(config.camera_profile)
        if config.camera_profile in self.during:
            self.during.pop(config.camera_profile)()
        if config.camera_profile in self.failing:
            raise RuntimeError(f"ffmpeg could not reach {config.rtsp_url(config.sensor_stream)}: Connection refused")
        return cv2.imencode(".jpg", np.full((360, 640, 3), 128, np.uint8))[1].tobytes()


class VisionMarkTests(unittest.TestCase):
    def test_a_live_tells_the_other_places_while_images_are_off_at_its_camera(self):
        with temp_home():
            heard: List[str] = []
            vision = VisionState("on-demand", on_change=heard.append)
            vision.set_enabled(True)
            self.assertEqual(heard, [], "no change, nothing to tell")
            vision.set_enabled(False)
            self.assertEqual(heard, ["off"])
            self.assertFalse(images_off("oficina"))
            mark_vision("oficina", "off")
            self.assertTrue(images_off("oficina"))
            self.assertFalse(images_off(""), "each camera has its own mark")
            mark_vision("oficina", "on-demand")
            self.assertFalse(images_off("oficina"))
            mark_vision("oficina", "on-demand")  # twice: nothing to remove


class OtherPlacesTests(unittest.TestCase):
    def test_the_other_places_are_named_from_the_profiles_and_a_camera_switched_off_is_never_reached(self):
        with temp_home(CAMERA_ENV) as home:
            pocket = {"model": "pocket3", "place": "rodaje"}  # it films wherever it goes: no camera of a place
            write_cameras(
                home,
                {**CAMERAS, "shield": {**CAMERAS["shield"], "reachable": False}, "salon": {"place": "home"}, "pocket": pocket},
            )
            self.assertEqual(other_places("home"), {"oficina": (("oficina", "oficina"),)})
            self.assertEqual(other_places("oficina"), {"home": (("", "home"), ("salon", "salon"))}, "the camera of the .env too")
            self.assertFalse(Config.load("shield").reachable)
            self.assertTrue(Config.load("oficina").reachable)
            with patch.dict("os.environ", {"OPTICNERVE_REACHABLE": "false"}):
                self.assertEqual(other_places("home"), {}, "switched off for every camera")
            write_cameras(home, {"oficina": {**CAMERAS["oficina"], "reachable": "no"}})
            with self.assertRaisesRegex(ConfigError, "reachable in camera profile 'oficina' must be true or false"):
                other_places("home")
        with temp_home():
            self.assertEqual(other_places("oficina"), {}, "the .env without a host is no camera")
        self.assertEqual(
            places_text({"oficina": ("oficina",), "casa": ("salón", "cocina")}),
            "oficina (rooms: oficina); casa (rooms: salón, cocina)",
        )


@unittest.skipIf(cv2 is None, "needs the vision extra")
class LookAtPlaceTests(unittest.TestCase):
    def test_another_place_is_seen_through_each_of_its_cameras_named_by_room_and_the_time_there(self):
        with temp_home(CAMERA_ENV) as home:
            write_cameras(
                home,
                {
                    **CAMERAS,
                    "despacho": {"host": "192.0.2.21", "place": "oficina", "room": "despacho", "timezone": "Europe/Madrid"},
                },
            )
            grabs = FakeGrabs()
            elsewhere = Elsewhere("home", grab=grabs)
            self.assertEqual(elsewhere.places, {"oficina": ("oficina", "despacho"), "shield": ("shield",)})
            picture, result = elsewhere.look("oficina")
            self.assertEqual(
                cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR).shape, (360, 1280, 3), "two tiles side by side"
            )
            madrid = Config.load("oficina").now().strftime("%H:%M")
            self.assertEqual(
                result,
                {
                    "place": "oficina",
                    "cameras": [
                        {"room": "oficina", "time_there": madrid, "picture": True},
                        {"room": "despacho", "time_there": madrid, "picture": True},
                    ],
                },
            )
            self.assertEqual(sorted(grabs.calls), ["despacho", "oficina"])
            _, one = elsewhere.look("oficina", room="Despacho")
            self.assertEqual([camera["room"] for camera in one["cameras"]], ["despacho"])
            # The office's other camera is switched off later: the despacho is still reachable alone.
            write_cameras(
                home,
                {
                    "oficina": {**CAMERAS["oficina"], "reachable": False},
                    "despacho": {"host": "192.0.2.21", "place": "oficina", "room": "despacho", "timezone": "Europe/Madrid"},
                },
            )
            self.assertEqual(elsewhere.look("oficina", room="despacho")[1]["cameras"][0]["picture"], True)
            with self.assertRaisesRegex(ConfigError, "'oficina' .* changed since this 'live' started"):
                elsewhere.look("oficina")
            for place, error in (("home", "the place you are in"), ("casa", "Unknown place: casa")):
                with self.assertRaisesRegex(ConfigError, error):
                    elsewhere.look(place)
            with self.assertRaisesRegex(ConfigError, "no camera in the room 'cocina'"):
                elsewhere.look("oficina", room="cocina")

    def test_a_camera_whose_images_are_off_there_shows_nothing_and_one_that_fails_does_not_hide_the_others(self):
        with temp_home(CAMERA_ENV) as home:
            write_cameras(home, {**CAMERAS, "despacho": {"host": "192.0.2.21", "place": "oficina", "room": "despacho"}})
            grabs = FakeGrabs(failing=("despacho",))
            elsewhere = Elsewhere("home", grab=grabs)
            mark_vision("oficina", "off")
            with self.assertRaisesRegex(RuntimeError, "No camera of oficina answered: ffmpeg could not reach") as failed:
                elsewhere.look("oficina")
            self.assertNotIn("camera-pass", str(failed.exception))
            mark_vision("oficina", "on-demand")
            _, result = elsewhere.look("oficina")
            self.assertEqual([camera["picture"] for camera in result["cameras"]], [True, False])
            self.assertIn("ffmpeg could not reach", result["cameras"][1]["note"])
            self.assertNotIn("camera-pass", json.dumps(result))
            mark_vision("despacho", "off")
            grabs.calls.clear()
            _, result = elsewhere.look("oficina")
            self.assertEqual(
                result["cameras"][1],
                {
                    "room": "despacho",
                    "time_there": result["cameras"][1]["time_there"],
                    "picture": False,
                    "note": "someone there turned images off",
                },
            )
            self.assertEqual(grabs.calls, ["oficina"], "nothing is taken where images are off")
            # Someone at the office turns images off while the despacho's picture is still being taken.
            mark_vision("despacho", "on-demand")
            grabs = FakeGrabs(during={"despacho": lambda: mark_vision("oficina", "off")})
            _, result = Elsewhere("home", grab=grabs).look("oficina")
            self.assertEqual([camera["picture"] for camera in result["cameras"]], [False, True])

    def test_a_picture_of_another_place_is_taken_in_memory_from_its_own_stream_and_its_errors_hide_the_password(self):
        with temp_home({**CAMERA_ENV, "OPTICNERVE_VIDEO_SOURCE": "loop-file:clip.mp4"}) as home:
            write_cameras(home, CAMERAS)
            config = Config.load("oficina")
            commands: List[List[str]] = []

            def run(command: List[str], **options: Any) -> Any:
                commands.append(command)
                if len(commands) == 1:
                    return subprocess.CompletedProcess(command, 0, b"JPEG", b"")
                url = config.rtsp_url(config.sensor_stream)
                return subprocess.CompletedProcess(command, 1, b"", f"{url}: Connection refused".encode())

            with patch("opticnerve.places.subprocess.run", run):
                self.assertEqual(grab_jpeg(config), b"JPEG")
                with self.assertRaisesRegex(RuntimeError, "No picture from the camera of the oficina") as failed:
                    grab_jpeg(config)
            self.assertNotIn("camera-pass", str(failed.exception))
            self.assertIn(config.rtsp_url("stream2"), commands[0], "the camera's own small stream, not the clip")
            self.assertEqual(commands[0][-1], "pipe:1", "never a file on disk")

    def test_turning_a_camera_of_another_place_waits_for_nobody_and_leaves_a_head_its_own_pet_holds(self):
        with temp_home(CAMERA_ENV) as home:
            write_cameras(home, {**CAMERAS, "despacho": {"host": "192.0.2.21", "place": "oficina", "room": "despacho"}})
            turns: List[Tuple[str, float, float]] = []

            def turn(config: Config, pan: float, tilt: float) -> Tuple[float, float]:
                turns.append((config.camera_profile, pan, tilt))
                return pan, tilt

            elsewhere = Elsewhere("home", grab=FakeGrabs(), turn=turn)
            _, result = elsewhere.look("shield", turn=(0.5, -0.2))
            self.assertEqual(turns, [("shield", 0.5, -0.2)])
            self.assertEqual(result["cameras"][0]["turned"], {"to": [0.5, -0.2], "done": True, "position": [0.5, -0.2]})
            with self.assertRaisesRegex(ConfigError, "say which room's camera to turn"):
                elsewhere.look("oficina", turn=(0.5, 0.0))
            _, result = elsewhere.look("oficina", room="despacho", turn=(0.1, 0.0), dry_run=True)
            self.assertEqual(result["cameras"][0]["turned"], {"to": [0.1, 0.0], "simulated": True})
            self.assertEqual(len(turns), 1)
            # The shield's own 'live' (or any controller) holds its head.
            busy = lambda: AssertionError("free")  # noqa: E731
            with exclusive_lock(paths.camera_runtime_file(BODY_LOCK_FILE, "shield"), 0.0, busy):
                _, result = elsewhere.look("shield", turn=(0.0, 0.0))
            self.assertFalse(result["cameras"][0]["turned"]["done"])
            self.assertTrue(result["cameras"][0]["picture"], "the picture is taken as it points")
            self.assertEqual(len(turns), 1)
            with self.assertRaisesRegex(ConfigError, "within \\[-1, 1\\]"):
                elsewhere.look("shield", turn=(2.0, 0.0))

    def test_a_head_that_fails_to_turn_still_shows_its_picture_without_the_camera_password(self):
        with temp_home(CAMERA_ENV) as home:
            write_cameras(home, CAMERAS)

            def turn(config: Config, pan: float, tilt: float) -> Tuple[float, float]:
                raise RuntimeError(f"The head did not turn: fault for {config.camera_password}")

            _, result = Elsewhere("home", grab=FakeGrabs(), turn=turn).look("shield", turn=(0.5, 0.0))
            tile = result["cameras"][0]
            self.assertEqual(tile["turned"], {"to": [0.5, 0.0], "done": False, "why": "The head did not turn: fault for ***"})
            self.assertTrue(tile["picture"])


class OnvifDeadlineTests(unittest.TestCase):
    def test_every_onvif_request_has_a_deadline(self):
        from types import SimpleNamespace

        from opticnerve.ptz import ONVIF_TIMEOUT_SECONDS, get_onvif_services

        made: Dict[str, Any] = {}

        class FakeCamera:
            def __init__(self, *args: Any, **options: Any):
                made.update(options)

            def create_media_service(self) -> Any:
                return SimpleNamespace(GetProfiles=lambda: [SimpleNamespace(token="profile")])

            def create_ptz_service(self) -> Any:
                return object()

        with temp_home(CAMERA_ENV), patch("opticnerve.ptz.onvif_camera_class", lambda: FakeCamera):
            get_onvif_services(Config.load(""))
        # A head over the Internet that stops answering fails the request instead of holding it forever.
        self.assertEqual(made["transport"].operation_timeout, ONVIF_TIMEOUT_SECONDS)


class FakeElsewhere:
    places = {"oficina": ("oficina",)}

    def __init__(self) -> None:
        self.looks: List[Any] = []
        self.during: Optional[Any] = None

    def look(self, place: str, room: Optional[str] = None, turn: Any = None, dry_run: bool = False) -> Any:
        self.looks.append((place, room, turn, dry_run))
        if self.during is not None:
            self.during()
        return b"JPEG", {"place": place, "cameras": [{"room": "oficina", "time_there": "21:05", "picture": True}]}


class LookAtPlaceToolTests(unittest.TestCase):
    def test_another_place_is_for_the_owner_only_and_never_with_a_stranger_in_view(self):
        with temp_home(CAMERA_ENV):
            config = Config.load("")
            owner = enroll_owner("Jordi")
            member = save_person("Ana", "member", ["home"], [[0.0, 1.0] + [0.0] * (EMBEDDING_SIZE - 2)], here_now())
            elsewhere = FakeElsewhere()
            runner = ToolRunner(
                config, RecordingBody(config, time_scale=0), FakeOut(), vision=VisionState("on-demand"), elsewhere=elsewhere
            )
            with_owner = Audience("home", "", (owner,))
            runner.meet(lambda: with_owner, "talk-1", with_owner)
            outcome = runner.run("look_at_place", {"place": "Oficina", "room": None, "pan": None, "tilt": None})
            self.assertTrue(outcome.result["ok"])
            self.assertEqual(outcome.image, b"JPEG")
            self.assertEqual(elsewhere.looks[-1], ("oficina", None, None, False))
            self.assertTrue(runner.run("look_at_place", {"place": "oficina", "pan": 0.3, "tilt": -0.1}).result["ok"])
            self.assertEqual(elsewhere.looks[-1], ("oficina", None, (0.3, -0.1), False))
            self.assertIn("both pan and tilt", runner.run("look_at_place", {"place": "oficina", "pan": 0.3}).result["error"])
            # With his mother next to him it is still his to ask; with someone the pet does not know, never.
            runner.meet(lambda: Audience("home", "", (owner, member)), "talk-1", with_owner)
            self.assertTrue(runner.run("look_at_place", {"place": "oficina"}).result["ok"])
            for audience in (Audience("home", "", (owner,), guests=1), Audience("home", "", (owner,), unclear=1)):
                runner.meet(lambda audience=audience: audience, "talk-1", with_owner)
                refused = runner.run("look_at_place", {"place": "oficina"})
                self.assertIn("what the cameras of another place see is not for them", refused.result["error"])
                self.assertIsNone(refused.image)
            for opened_with in (Audience("home", "", (member,)), Audience("home", ""), Audience("home", "", (), guests=1)):
                runner.meet(lambda: Audience("home", ""), "talk-2", opened_with)
                self.assertIn("Only your owner", runner.run("look_at_place", {"place": "oficina"}).result["error"])
            # Jordi walked away and his mother stayed: another place is not hers to reach.
            for now in (Audience("home", "", (member,)), Audience("home", "")):
                runner.meet(lambda now=now: now, "talk-1", with_owner)
                self.assertIn("You do not see your owner now", runner.run("look_at_place", {"place": "oficina"}).result["error"])
            self.assertEqual(len(elsewhere.looks), 3, "nothing was looked at for anyone else")
            # Someone the pet does not know walks in while the office is being looked at: no picture.
            in_view = [with_owner]
            runner.meet(lambda: in_view[0], "talk-1", with_owner)
            elsewhere.during = lambda: in_view.__setitem__(0, Audience("home", "", (owner,), guests=1))
            late = runner.run("look_at_place", {"place": "oficina"})
            self.assertIn("not for them", late.result["error"])
            self.assertIsNone(late.image)
            elsewhere.during = None
            runner.vision.set_enabled(False)
            runner.meet(lambda: with_owner, "talk-3", with_owner)
            self.assertIn("Image sharing is off", runner.run("look_at_place", {"place": "oficina"}).result["error"])
            alone = ToolRunner(config, RecordingBody(config, time_scale=0), FakeOut(), vision=VisionState("on-demand"))
            self.assertIn("Unknown tool", alone.run("look_at_place", {"place": "oficina"}).result["error"])
            self.assertIn("look_at_place", [tool.name for tool in build_tools(config, True, places=elsewhere.places)])
            self.assertNotIn("look_at_place", [tool.name for tool in build_tools(config, True)])
            text = build_instructions(config, "on-demand", places=elsewhere.places)
            self.assertIn("You live in other places too, through cameras of their own: oficina (rooms: oficina)", text)
            self.assertNotIn("look_at_place", build_instructions(config, "on-demand"))


@unittest.skipIf(cv2 is None, "needs the vision extra")
class FromMiamiTests(unittest.TestCase):
    """The exit check of phase 6: "mira si hay alguien en la oficina" from Miami works for the owner and is
    refused to a guest."""

    def setUp(self):
        self.enterContext(patch.object(session_module, "END_GRACE_SECONDS", 0.0))

    def conversation(self, audience: Audience) -> FakeProvider:
        async def ask(provider: FakeProvider) -> None:
            provider.emit(kind="transcript", role="user", text="mira si hay alguien en la oficina")
            provider.emit(kind="tool_call", call_id="c1", name="look_at_place", args={"place": "oficina"})
            await provider.wait_results(1)

        provider = FakeProvider(script=end_after(ask))
        config = Config.load("")
        session = RealtimeSession(
            config,
            provider,
            RecordingBody(config, time_scale=0),
            FakeMic([mic_item(0.1)], end=False),
            FakeOut(),
            gate="always",
            vision=VisionState("on-demand"),
            log=lambda line: None,
            audience=lambda: audience,
            elsewhere=Elsewhere(config.place, grab=self.grabs),
        )
        asyncio.run(asyncio.wait_for(session.run(), 20))
        return provider

    def test_the_owner_sees_the_office_from_miami_and_a_guest_does_not(self):
        with temp_home({**CAMERA_ENV, "OPTICNERVE_TIMEZONE": "America/New_York"}) as home:
            write_cameras(home, CAMERAS)
            self.grabs = FakeGrabs()
            owner = enroll_owner("Jordi")
            provider = self.conversation(Audience("home", "", (owner,)))
            instructions, tools = provider.connected[0]
            self.assertIn("look_at_place", tools)
            self.assertIn("oficina (rooms: oficina); shield (rooms: shield)", instructions)
            _, name, result, _ = provider.results[0]
            self.assertEqual(name, "look_at_place")
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["cameras"][0]["room"], "oficina")
            self.assertEqual(len(provider.images), 1, "the office's picture reached the model")
            self.assertEqual(self.grabs.calls, ["oficina"])

            guest = self.conversation(Audience("home", "", (), guests=1))
            _, _, refused, _ = guest.results[0]
            self.assertFalse(refused["ok"])
            self.assertIn("Only your owner", refused["error"])
            self.assertEqual(guest.images, [])
            self.assertEqual(len(self.grabs.calls), 1, "the office was never looked at for the guest")


if __name__ == "__main__":
    unittest.main()
