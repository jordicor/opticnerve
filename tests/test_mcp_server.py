import base64
import dataclasses
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, call, patch

from opticnerve import mcp_server, memory, paths, sounds
from opticnerve.cli import build_parser, main
from opticnerve.commands.mcp import cmd_mcp
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.gestures import load_gestures
from opticnerve.mcp_server import CameraBody, build_server, client_registration, shell_join
from opticnerve.ptz import PtzSession

from .helpers import CAMERA_ENV, enroll_owner, temp_home

try:
    from mcp import Client
except ImportError:
    Client = None

# read_snapshot_image only trusts the JPEG magic bytes, so a tiny fake frame is enough.
TINY_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00tapo-test-frame\xff\xd9"
STT_URL = "http://127.0.0.1:8000/v1/audio/transcriptions"
HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
READ_ONLY_TOOLS = {"look", "listen", "ptz_status", "list_presets", "status", "recall"}
MEMORY_GUIDANCE = (
    "Keep a fact only when someone asks you to keep it",
    "never what you see in images",
    "Forget a fact only when the person it is about",
)


def gesture_result(name: str) -> dict:
    return {"gesture": name, "steps": 2, "duration_seconds": 1.25}


class BodyFixture:
    """Isolated home, a fake PTZ session and mocked sound playback for every test."""

    def setUp(self):
        super().setUp()
        self.home = self.enterContext(temp_home(CAMERA_ENV))
        self.play_sound = self.enterContext(patch.object(mcp_server, "play_sound_clip", return_value={"sound": "chirp"}))
        self.enterContext(patch.object(mcp_server, "sound_path", return_value=Path("sound.wav")))
        self.enterContext(patch.object(mcp_server, "wav_duration_seconds", return_value=0.0))
        self.config = Config.load()
        self.session = MagicMock(spec=PtzSession)

    def make_body(self, dry_run: bool = False, **overrides) -> CameraBody:
        config = dataclasses.replace(self.config, **overrides) if overrides else self.config
        return CameraBody(config, dry_run, session=self.session)


def write_jpeg(config, out, stream, video_source=None):
    Path(out).write_bytes(TINY_JPEG)
    return Path(out)


class CameraBodyTests(BodyFixture, unittest.TestCase):
    def test_move_is_clamped_like_the_converse_brain(self):
        body = self.make_body()
        result = body.move("left", 5.0)
        self.session.move.assert_called_once_with("left", 2.0, 0.5)
        self.assertEqual(result["clamped_from"], 5.0)
        body.move("up", 0.01)
        self.session.move.assert_called_with("up", 0.1, 0.5)
        body.move("down", 1.0)
        self.session.move.assert_called_with("down", 1.0, 0.5)

    def test_dry_run_only_reports_physical_actions(self):
        body = self.make_body(dry_run=True)
        with (
            patch.object(mcp_server, "speak_text") as speak,
            patch.object(mcp_server, "phrase_play") as phrase,
            patch.object(mcp_server, "native_set_privacy") as privacy,
        ):
            results = [
                body.move("left", 1.0),
                body.gesture("yes"),
                body.express("happy"),
                body.say("Hello there"),
                body.play_sound("chirp"),
                body.play_phrase("hello"),
                body.stop(),
                body.sleep(),
                body.wake(),
                body.goto_preset("door"),
            ]
        for result in results:
            self.assertTrue(result["dry_run"], result)
        self.assertEqual(self.session.method_calls, [])
        speak.assert_not_called()
        phrase.assert_not_called()
        privacy.assert_not_called()
        self.play_sound.assert_not_called()

    def test_gesture_blocks_on_the_shared_session_and_reports_its_duration(self):
        with patch.object(
            mcp_server, "play_gesture", side_effect=lambda config, name, dry_run, session: gesture_result(name)
        ) as play:
            result = self.make_body().gesture("yes")
        play.assert_called_once_with(self.config, "yes", False, session=self.session)
        self.assertEqual(result["duration_seconds"], 1.25)
        self.assertIn("elapsed_seconds", result)

    def test_express_plays_the_persona_emotion(self):
        expressed = {
            "emotion": "happy",
            "gesture": "happy-dance",
            "sound": "happy",
            "gesture_result": gesture_result("happy-dance"),
        }
        with patch.object(mcp_server, "express_emotion", return_value=expressed) as express:
            result = self.make_body().express("happy")
        express.assert_called_once_with(self.config, "happy", session=self.session)
        self.assertEqual((result["gesture"], result["sound"], result["duration_seconds"]), ("happy-dance", "happy", 1.25))

    def test_unknown_names_fail_fast(self):
        body = self.make_body()
        for action in (
            lambda: body.gesture("moonwalk"),
            lambda: body.express("hungry"),
            lambda: body.play_sound("meow"),
            lambda: body.play_phrase("nope"),
            lambda: body.move("sideways", 1.0),
        ):
            with self.assertRaisesRegex(ConfigError, "Unknown"):
                action()
        self.assertEqual(self.session.method_calls, [])

    def test_physical_actions_run_one_at_a_time(self):
        active = []
        peaks = []
        guard = threading.Lock()

        def track_action(name):
            with guard:
                active.append(name)
                peaks.append(len(active))
            time.sleep(0.05)
            with guard:
                active.remove(name)

        def slow_gesture(config, name, dry_run, session):
            track_action(name)
            return gesture_result(name)

        body = self.make_body()
        self.play_sound.side_effect = lambda config, name: track_action(name)
        with (
            patch.object(mcp_server, "play_gesture", side_effect=slow_gesture),
            patch.object(mcp_server, "record_audio", side_effect=lambda *args: track_action("listen")),
        ):
            threads = [threading.Thread(target=body.gesture, args=(name,)) for name in ("yes", "no", "greet")]
            threads.append(threading.Thread(target=body.listen, args=(1.0, False)))
            threads.append(threading.Thread(target=body.play_sound, args=("chirp",)))
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(len(peaks), 5)
        self.assertEqual(max(peaks), 1)

    def test_stop_interrupts_a_running_gesture_at_once(self):
        calls = []
        onvif = MagicMock()
        onvif.ContinuousMove.side_effect = lambda request: calls.append("move")
        onvif.Stop.side_effect = lambda request: calls.append("stop")
        session = PtzSession(self.config)
        session._ptz, session._profile = onvif, MagicMock(token="profile-1")
        body = CameraBody(self.config, False, session=session)
        errors = []

        def gesture():
            try:
                body.gesture("look-behind")  # one 6.4 s step
            except RuntimeError as exc:
                errors.append(exc)

        worker = threading.Thread(target=gesture)
        worker.start()
        deadline = time.monotonic() + 2.0
        while not calls and time.monotonic() < deadline:
            time.sleep(0.01)
        started = time.monotonic()
        self.assertEqual(body.stop(), {"stopped": True})
        stop_seconds = time.monotonic() - started
        worker.join(2.0)
        self.assertFalse(worker.is_alive())
        self.assertLess(stop_seconds, 0.5)
        self.assertEqual(calls, ["move", "stop", "stop"])
        self.assertIn("cancelled by a stop request", str(errors[0]))

    def test_a_new_line_waits_for_the_previous_one_to_finish(self):
        spoken = {"speech": "babble", "audio": "line.wav", "go2rtc": {}}
        with (
            patch.object(mcp_server, "speak_text", return_value=spoken) as speak,
            patch.object(mcp_server, "audio_duration_seconds", return_value=0.3),
        ):
            body = self.make_body()
            body.speaker.margin_seconds = 0.0
            first = body.say("  Hello!  ")
            started = time.monotonic()
            body.say("How are you?")
            waited = time.monotonic() - started
        self.assertEqual(first, {"said": "Hello!", "speech": "babble", "audio_seconds": 0.3})
        self.assertEqual(speak.call_args_list[0], call(self.config, "Hello!", "default", None))
        self.assertGreaterEqual(waited, 0.2)

    def test_sounds_and_phrases_play_through_the_speaker(self):
        phrase = {"phrase": "hello", "speech": "babble", "audio": "hello.wav"}
        with (
            patch.object(mcp_server, "phrase_play", return_value=phrase) as play_phrase,
            patch.object(mcp_server, "audio_duration_seconds", return_value=0.5),
        ):
            body = self.make_body()
            sound = body.play_sound("chirp")
            line = body.play_phrase("hello")
        self.play_sound.assert_called_once_with(self.config, "chirp")
        play_phrase.assert_called_once_with(self.config, "hello", False, None)
        self.assertEqual(sound, {"played_sound": "chirp", "audio_seconds": 0.0})
        self.assertEqual((line["text"], line["audio_seconds"]), ("Oh! Hello!", 0.5))

    def test_say_rejects_blank_and_too_long_lines(self):
        body = self.make_body()
        with self.assertRaisesRegex(ConfigError, "non-empty"):
            body.say("   ")
        with self.assertRaisesRegex(ConfigError, "300"):
            body.say("a" * 301)

    def test_listen_reports_the_backend_that_transcribed_the_recording(self):
        body = self.make_body(stt_url=STT_URL, language="es", stt_fallback_enabled=True, openai_api_key="test-key")
        with (
            patch.object(mcp_server, "record_audio") as record,
            patch("opticnerve.stt.stt_local_http", side_effect=RuntimeError("Local server unavailable")),
            patch("opticnerve.stt.stt_openai", return_value="hola Mochi") as transcribe,
        ):
            result = body.listen(4.0, True)
        self.assertEqual(result["text"], "hola Mochi")
        self.assertEqual(result["backend"], "openai")
        wav_path = Path(record.call_args.args[1])
        record.assert_called_once_with(body.config, str(wav_path), 4.0, None)
        transcribe.assert_called_once_with(body.config, wav_path, "es")
        self.assertFalse(wav_path.exists())

    def test_listen_without_stt_fails_instead_of_keeping_a_recording(self):
        wav = self.home / "captures" / "audio.wav"
        with (
            patch.object(mcp_server, "record_audio", return_value=wav) as record,
            patch.object(mcp_server, "stt_transcribe") as transcribe,
        ):
            body = self.make_body()
            with self.assertRaisesRegex(ConfigError, "cannot transcribe.*OPTICNERVE_STT_URL.*transcribe=false"):
                body.listen(2.0, True)
            record.assert_not_called()
            raw = body.listen(2.0, False)
        transcribe.assert_not_called()
        record.assert_called_once_with(self.config, None, 2.0, None)
        self.assertEqual(raw, {"seconds": 2.0, "audio": str(wav)})
        with self.assertRaises(ConfigError):
            body.listen(20.0, False)

    def test_privacy_uses_the_selected_native_credentials(self):
        with patch.object(mcp_server, "pytapo_installed", return_value=True):
            camera = self.make_body(dry_run=True, native_auth="camera")
            cloud = self.make_body(dry_run=True, native_auth="cloud-account", tapo_cloud_password="secret")
        self.assertTrue(camera.sleep()["would_enable_privacy_mode"])
        unavailable = cloud.sleep()
        self.assertFalse(unavailable["would_enable_privacy_mode"])
        self.assertIn("OPTICNERVE_CLOUD_USER", unavailable["note"])

    def test_sleep_without_pytapo_is_gesture_only(self):
        with patch.object(mcp_server, "pytapo_installed", return_value=False):
            body = self.make_body(tapo_cloud_password="cloud-secret")
        with (
            patch.object(mcp_server, "play_gesture", return_value=gesture_result("fall-asleep")) as play,
            patch.object(mcp_server, "native_set_privacy") as privacy,
        ):
            result = body.sleep()
        play.assert_called_once_with(body.config, "fall-asleep", False, session=self.session)
        privacy.assert_not_called()
        self.assertTrue(result["asleep"])
        self.assertIn("pytapo", result["note"])
        self.assertNotIn("privacy_mode", result)

    def test_sleep_and_wake_toggle_privacy_when_available(self):
        with patch.object(mcp_server, "pytapo_installed", return_value=True):
            body = self.make_body(tapo_cloud_password="cloud-secret")
        order = MagicMock()
        order.play_gesture.side_effect = lambda config, name, dry_run, session: gesture_result(name)
        order.native_set_privacy.side_effect = lambda config, enabled, auth: {"privacy": enabled, "response": {}}
        with (
            patch.object(mcp_server, "play_gesture", order.play_gesture),
            patch.object(mcp_server, "native_set_privacy", order.native_set_privacy),
        ):
            asleep = body.sleep()
            awake = body.wake()
        self.assertEqual(
            [entry[0] for entry in order.mock_calls],
            ["play_gesture", "native_set_privacy", "native_set_privacy", "play_gesture"],
        )
        self.assertEqual(order.native_set_privacy.call_args_list[0].args[1:], (True, "admin-cloud"))
        self.assertEqual(order.native_set_privacy.call_args_list[1].args[1:], (False, "admin-cloud"))
        self.assertTrue(asleep["privacy_mode"])
        self.assertFalse(awake["privacy_mode"])
        self.assertNotIn("note", asleep)

    def test_status_lists_catalogs_without_credentials(self):
        status = self.make_body().status()
        self.assertEqual((status["persona"], status["pet_name"], status["language"]), ("kawaii", "Mochi", "en"))
        self.assertEqual(status["camera"]["host"], "192.0.2.10")
        self.assertIn("fall-asleep", status["gestures"])
        self.assertIn("happy", status["emotions"])
        self.assertEqual(status["sounds"], list(sounds.SOUND_NAMES))
        self.assertIn("hello", status["phrases"])
        self.assertNotIn("camera-pass", json.dumps(status))

    def test_memory_tools_remember_recall_and_forget_for_the_owner(self):
        body = self.make_body()
        with self.assertRaisesRegex(ConfigError, "owner is not enrolled yet"):
            body.remember("Likes green tea.", "person")
        enroll_owner("Jordi")
        remembered = body.remember("  Likes   green tea. ", "person")["remembered"]
        self.assertEqual(
            (remembered["id"], remembered["text"], remembered["source_role"]), ("jordi-1", "Likes green tea.", "owner")
        )
        self.assertEqual(body.remember("The boiler is in the garage.", "place")["remembered"]["id"], "place-1")
        self.assertIn("- [jordi-1] Likes green tea. (Jordi asked you to keep it", body.recall()["memory"])
        self.assertEqual([fact["id"] for fact in body.recall("boiler")["facts"]], ["place-1"])
        self.assertEqual(body.forget("jordi-1")["forgot"]["text"], "Likes green tea.")
        self.assertNotIn("green tea", body.recall()["memory"])
        with self.assertRaisesRegex(ConfigError, "There is no fact jordi-1"):
            body.forget("jordi-1")
        with self.assertRaisesRegex(ConfigError, "at most 200"):
            body.remember("x" * 201, "place")
        self.assertEqual(self.session.method_calls, [])

    def test_dry_run_memory_tools_only_report(self):
        body = self.make_body()
        body.remember("Old fact.", "place")
        dry = self.make_body(dry_run=True)
        self.assertEqual(dry.remember("Likes green tea.", "place")["would_remember"]["id"], "place-2")
        self.assertEqual(dry.forget("place-1")["would_forget"]["text"], "Old fact.")
        self.assertIn("Old fact.", body.recall()["memory"])
        self.assertNotIn("green tea", body.recall()["memory"])

    def test_persona_with_an_unknown_sound_fails_at_startup(self):
        folder = self.home / "personas" / "kawaii"
        folder.mkdir(parents=True)
        (folder / "persona.json").write_text(
            json.dumps({"emotions": {"happy": {"gesture": "yes", "sound": "meow"}}}), encoding="utf-8"
        )
        (folder / "phrases.en.json").write_text(json.dumps({"hello": "Hi!"}), encoding="utf-8")
        with self.assertRaisesRegex(ConfigError, "unknown sound 'meow'"):
            self.make_body()

    def test_look_uses_the_substream_and_deletes_the_capture(self):
        captured = []

        def fake_snapshot(config, out, stream, video_source=None):
            captured.append(Path(out))
            return write_jpeg(config, out, stream)

        with patch.object(mcp_server, "snapshot", side_effect=fake_snapshot) as snap:
            data, mime_type, info = self.make_body().look("sub")
        self.assertEqual(snap.call_args.args[2], "stream2")
        self.assertEqual((data, mime_type), (TINY_JPEG, "image/jpeg"))
        self.assertEqual((info["quality"], info["source"]), ("sub", "camera"))
        self.assertEqual(captured[0].parent, paths.runtime_dir())
        self.assertFalse(captured[0].exists())

    @unittest.skipUnless(HAS_FFMPEG, "needs ffmpeg and ffprobe")
    def test_main_quality_is_downscaled_to_1280_px(self):
        wide = self.home / "wide.jpg"
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=1920x1080",
                "-frames:v",
                "1",
                str(wide),
            ],
            check=True,
            timeout=60,
        )

        def fake_snapshot(config, out, stream, video_source=None):
            shutil.copyfile(wide, out)
            return Path(out)

        with patch.object(mcp_server, "snapshot", side_effect=fake_snapshot) as snap:
            data, mime_type, _ = self.make_body().look("main")
        self.assertEqual(snap.call_args.args[2], "stream1")
        result = self.home / "result.jpg"
        result.write_bytes(data)
        self.assertEqual(mcp_server.image_width(result), 1280)
        self.assertEqual(list(paths.runtime_dir().glob("mcp-look-*")), [])


@unittest.skipUnless(Client is not None, "needs the mcp extra: uv sync --extra mcp")
class McpServerTests(BodyFixture, unittest.IsolatedAsyncioTestCase):
    async def test_pocket_exposes_bounded_detail_tool_without_opening_usb(self):
        from dataclasses import replace

        config = replace(self.config, camera_model="POCKET3", usb_video_device="OsmoPocket3", speaker_camera="")
        body = CameraBody(config, dry_run=True, session=self.session)
        async with Client(build_server(body)) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            refused = await client.call_tool("inspect_detail", {"factor": 5})
        self.assertIn("inspect_detail", tools)
        self.assertFalse(tools["inspect_detail"].annotations.read_only_hint)
        self.assertTrue(refused.is_error)
        self.session.move.assert_not_called()

    async def test_tool_schemas_enumerate_the_loaded_names(self):
        body = self.make_body()
        async with Client(build_server(body)) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
        expected_tools = {"look", "move", "gesture", "express", "say", "play_sound", "play_phrase", "listen", "goto_preset"}
        expected_tools |= {"stop", "sleep", "wake", "remember", "forget"} | READ_ONLY_TOOLS
        self.assertEqual(set(tools), expected_tools)

        def prop(tool, name):
            return tools[tool].input_schema["properties"][name]

        self.assertEqual(sorted(prop("gesture", "name")["enum"]), sorted(load_gestures()))
        self.assertEqual(sorted(prop("express", "emotion")["enum"]), sorted(body.emotions))
        self.assertEqual(prop("play_sound", "name")["enum"], list(sounds.SOUND_NAMES))
        self.assertEqual(prop("play_phrase", "name")["enum"], sorted(body.phrases))
        self.assertEqual(prop("move", "direction")["enum"], ["left", "right", "up", "down"])
        self.assertEqual(prop("look", "quality")["enum"], ["sub", "main"])
        self.assertEqual(prop("say", "text")["maxLength"], 300)
        self.assertEqual((prop("listen", "seconds")["minimum"], prop("listen", "seconds")["maximum"]), (1.0, 15.0))
        self.assertIn("tell them you are listening", tools["listen"].description)
        self.assertEqual(prop("remember", "text")["maxLength"], 200)
        self.assertEqual(prop("remember", "about")["enum"], ["person", "place", "pet"])
        self.assertEqual(tools["forget"].input_schema["required"], ["fact_id"])
        for guidance in MEMORY_GUIDANCE:
            self.assertIn(guidance, tools["remember"].description)
        for name, tool in tools.items():
            self.assertEqual(tool.annotations.read_only_hint, name in READ_ONLY_TOOLS, name)
            self.assertEqual(tool.annotations.destructive_hint, name == "forget", name)

    async def test_invented_names_are_rejected_before_the_body_moves(self):
        with patch.object(mcp_server, "play_gesture") as play:
            async with Client(build_server(self.make_body())) as client:
                result = await client.call_tool("gesture", {"name": "moonwalk"})
        self.assertTrue(result.is_error)
        self.assertIn("Input should be", result.content[0].text)
        play.assert_not_called()

    async def test_look_returns_image_content(self):
        with patch.object(mcp_server, "snapshot", side_effect=write_jpeg):
            async with Client(build_server(self.make_body())) as client:
                result = await client.call_tool("look", {})
        self.assertFalse(result.is_error)
        image, text = result.content
        self.assertEqual((image.type, image.mime_type), ("image", "image/jpeg"))
        self.assertEqual(base64.b64decode(image.data), TINY_JPEG)
        info = json.loads(text.text)
        self.assertEqual((info["quality"], info["stream"]), ("sub", "stream2"))
        self.assertEqual(list(paths.runtime_dir().glob("mcp-look-*")), [])

    async def test_failures_become_masked_tool_errors(self):
        leak = RuntimeError("go2rtc rejected rtsp://camera-user:camera-pass@192.0.2.10:554/stream1")
        with (
            patch.object(mcp_server, "speak_text", side_effect=leak),
            patch.object(mcp_server, "play_gesture", side_effect=ConfigError("Gesture 'yes' is broken")),
        ):
            async with Client(build_server(self.make_body())) as client:
                said = await client.call_tool("say", {"text": "hi"})
                moved = await client.call_tool("gesture", {"name": "yes"})
                still_alive = await client.call_tool("move", {"direction": "left", "seconds": 0.5})
        self.assertTrue(said.is_error)
        self.assertIn("rtsp://***@192.0.2.10", said.content[0].text)
        self.assertNotIn("camera-pass", said.content[0].text)
        self.assertTrue(moved.is_error)
        self.assertIn("Gesture 'yes' is broken", moved.content[0].text)
        self.assertFalse(still_alive.is_error)
        self.session.move.assert_called_once_with("left", 0.5, 0.5)

    async def test_resources_describe_the_persona_and_catalogs(self):
        async with Client(build_server(self.make_body())) as client:
            listed = {str(item.uri) for item in (await client.list_resources()).resources}
            persona = json.loads((await client.read_resource("tapo://persona")).contents[0].text)
            emotions = json.loads((await client.read_resource("tapo://emotions")).contents[0].text)
            gestures = json.loads((await client.read_resource("tapo://gestures")).contents[0].text)
        self.assertEqual(listed, {"tapo://persona", "tapo://emotions", "tapo://gestures"})
        self.assertEqual(persona["pet_name"], "Mochi")
        self.assertIn("Mochi", persona["prompt"])
        self.assertIn("happy", {item["emotion"] for item in emotions})
        self.assertIn("fall-asleep", {item["name"] for item in gestures})

    async def test_memory_tools_round_trip_through_the_client(self):
        async with Client(build_server(self.make_body())) as client:
            arguments = {"text": "Likes green tea.", "about": "pet"}
            remembered = json.loads((await client.call_tool("remember", arguments)).content[0].text)
            recalled = json.loads((await client.call_tool("recall", {})).content[0].text)
            searched = json.loads((await client.call_tool("recall", {"query": "green"})).content[0].text)
            unknown = await client.call_tool("forget", {"fact_id": "pet-9"})
            forgot = json.loads((await client.call_tool("forget", {"fact_id": "pet-1"})).content[0].text)
        self.assertEqual(remembered["remembered"]["id"], "pet-1")
        self.assertIn("- [pet-1] Likes green tea.", recalled["memory"])
        self.assertEqual([fact["text"] for fact in searched["facts"]], ["Likes green tea."])
        self.assertTrue(unknown.is_error)
        self.assertIn("There is no fact pet-9", unknown.content[0].text)
        self.assertEqual(forgot["forgot"]["id"], "pet-1")
        self.assertEqual(memory.active_facts("pet", "home")[1], 0)

    async def test_dry_run_memory_tools_do_not_write_through_the_client(self):
        async with Client(build_server(self.make_body(dry_run=True))) as client:
            result = json.loads(
                (await client.call_tool("remember", {"text": "Likes green tea.", "about": "pet"})).content[0].text
            )
        self.assertTrue(result["dry_run"])
        self.assertEqual(memory.active_facts("pet", "home")[1], 0)

    def test_dry_run_is_announced_in_the_instructions(self):
        self.assertIn("DRY RUN", build_server(self.make_body(dry_run=True)).instructions)
        self.assertNotIn("DRY RUN", build_server(self.make_body()).instructions)
        instructions = build_server(self.make_body()).instructions
        self.assertIn("call recall at the start of a conversation", instructions)
        for guidance in MEMORY_GUIDANCE:
            self.assertIn(guidance, instructions)
        self.assertIn(
            "Product instructions", build_server(self.make_body(product_instructions="Product instructions")).instructions
        )


class McpCliTests(unittest.TestCase):
    def run_cli(self, *argv: str) -> str:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.assertEqual(main(list(argv)), 0)
        return buffer.getvalue()

    def test_mcp_command_starts_the_stdio_server(self):
        args = build_parser().parse_args(["mcp", "--dry-run"])
        self.assertIs(args.handler, cmd_mcp)
        self.assertTrue(args.needs_config)
        with temp_home(CAMERA_ENV), patch("opticnerve.commands.mcp.serve_stdio") as serve:
            self.assertEqual(main(["mcp", "--dry-run"]), 0)
        config, dry_run = serve.call_args.args
        self.assertEqual((config.host, dry_run), ("192.0.2.10", True))

    def test_missing_sdk_has_an_install_hint(self):
        with patch.dict(sys.modules, {"mcp.server.mcpserver": None}):
            # --inexact: a plain uv sync would uninstall every other extra.
            with self.assertRaisesRegex(RuntimeError, "uv sync --inexact --extra mcp"):
                mcp_server.require_mcp()

    def test_a_product_registers_its_own_package_so_its_profile_comes_along(self):
        from opticnerve import __version__
        from opticnerve.products import ProductProfile

        product = ProductProfile(
            name="homepet",
            version="0.1.0",
            engine_version=__version__,
            description="Fixture product",
            toolset="home",
            persona="kawaii",
            default_name="Fixture",
            instructions={"en": "Product instructions", "es": "Instrucciones del producto"},
        )
        with temp_home(), patch.object(mcp_server, "GUI_PATH_PLATFORMS", ()):
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                self.assertEqual(main(["mcp-config", "--client", "codex"], product=product), 0)
        self.assertIn(shell_join([sys.executable, "-m", "homepet"]), buffer.getvalue())

    def test_mcp_config_prints_each_client_registration(self):
        with (
            temp_home(),
            patch("opticnerve.mcp_server.shutil.which", return_value=sys.executable) as which,
            patch.object(mcp_server, "GUI_PATH_PLATFORMS", ()),
        ):
            home = str(paths.home())
            claude = self.run_cli("mcp-config", "--client", "claude-code").strip()
            codex = self.run_cli("mcp-config", "--client", "codex").strip()
            grok = self.run_cli("mcp-config", "--client", "grok-build").strip()
            desktop = json.loads(
                self.run_cli(
                    "--camera",
                    "office",
                    "--persona",
                    "serious",
                    "mcp-config",
                    "--client",
                    "claude-desktop",
                    "--dry-run",
                    "--name",
                    "tapo-office",
                )
            )
            everything = self.run_cli("mcp-config")
        launch = shell_join([sys.executable, "-m", "opticnerve", "--home", home, "mcp"])
        self.assertEqual(claude, "claude mcp add --transport stdio tapo -- " + launch)
        self.assertEqual(codex, "codex mcp add tapo -- " + launch)
        self.assertEqual(grok, "grok mcp add tapo -- " + launch)
        server = desktop["mcpServers"]["tapo-office"]
        # Claude Desktop does not search the shell PATH: the command is absolute.
        self.assertEqual(server["command"], sys.executable)
        which.assert_called_with(sys.executable)
        self.assertNotIn("env", server)
        self.assertEqual(
            server["args"],
            [
                "-m",
                "opticnerve",
                "--home",
                home,
                "--camera",
                "office",
                "--persona",
                "serious",
                "mcp",
                "--dry-run",
            ],
        )
        for marker in ("# Claude Code", "# Codex", "# Claude Desktop", "claude mcp add", "codex mcp add", '"mcpServers"'):
            self.assertIn(marker, everything)

    def test_desktop_registration_carries_the_shell_path_on_macos(self):
        launch = ["uv", "run", "opticnerve", "mcp"]
        with (
            patch("opticnerve.mcp_server.shutil.which", return_value="/opt/homebrew/bin/uv"),
            patch.object(mcp_server, "GUI_PATH_PLATFORMS", (sys.platform,)),
            patch.dict(os.environ, {"PATH": "/opt/homebrew/bin:/usr/bin"}),
        ):
            server = json.loads(client_registration("claude-desktop", "tapo", launch))["mcpServers"]["tapo"]
        self.assertEqual(
            server, {"command": "/opt/homebrew/bin/uv", "args": launch[1:], "env": {"PATH": "/opt/homebrew/bin:/usr/bin"}}
        )

    def test_desktop_registration_fails_without_the_command_on_path(self):
        with patch("opticnerve.mcp_server.shutil.which", return_value=None):
            with self.assertRaisesRegex(ConfigError, "Cannot find 'uv' on PATH"):
                client_registration("claude-desktop", "tapo", ["uv", "run"])
        # Claude Code and Codex start the server from a shell, so they keep the bare command.
        self.assertTrue(client_registration("codex", "tapo", ["uv", "run"]).endswith("-- uv run"))

    def test_registration_rejects_unsafe_server_names(self):
        with self.assertRaisesRegex(ConfigError, "server name"):
            client_registration("codex", "tapo; rm -rf ~", ["uv"])


if __name__ == "__main__":
    unittest.main()
