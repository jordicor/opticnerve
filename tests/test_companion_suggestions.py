import asyncio
import base64
import threading
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from opticnerve import image_edit
from opticnerve.body import RecordingBody
from opticnerve.companion.remote import CAMERA_COMMANDS, PHONE_COMMANDS, RemoteCamera, validate_command
from opticnerve.companion.suggestions import REFERENCE, Suggestions
from opticnerve.companion.tools import CompanionTools
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.realtime import VisionState
from opticnerve.realtime.session import RealtimeSession
from opticnerve.realtime.tools import LOOK_TOOLS, VISION_TOOLS, ToolRunner

from .helpers import AsyncTestCase, temp_home
from .test_companion_views import PhoneCamera
from .test_realtime import FakeContinuousProvider, FakeMic, FakeOut, FakeProvider, end_after, mic_item


def photo(width=1280, height=720, value=90, extension=".jpg") -> bytes:
    frame = np.full((height, width, 3), value, np.uint8)
    return cv2.imencode(extension, frame)[1].tobytes()


STILL = photo()
EDITED = photo(2048, 1152, 200, ".png")


class FakeEditor:
    provider = "fake"
    model = "fake-image-1"

    def __init__(self, picture=None, error=None):
        self.picture = EDITED if picture is None else picture
        self.error = error
        self.calls = []
        self.release = threading.Event()
        self.release.set()

    def edit(self, images, prompt):
        self.calls.append((list(images), prompt))
        self.release.wait(5)
        if self.error is not None:
            raise self.error
        return self.picture


class SuggestionCamera(PhoneCamera):
    can_aim = True

    def __init__(self):
        super().__init__()
        self.shown = []

    def picture(self):
        return STILL

    def show_suggestion(self, jpeg):
        self.shown.append(jpeg)
        height, width = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape[:2]
        return {"shown": True, "width": width, "height": height}


class SuggestionToolTests(unittest.TestCase):
    def setUp(self):
        self.home = temp_home()
        self.home.__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)
        self.camera = SuggestionCamera()
        self.editor = FakeEditor()
        self.tools = CompanionTools(self.camera, "Mochi", suggestions=Suggestions(self.editor, self.camera.show_suggestion))
        self.notes = []
        self.noted = threading.Event()
        self.tools.notify = lambda text: (self.notes.append(text), self.noted.set())
        config = Config.load()
        self.vision = VisionState("on-demand")
        self.runner = ToolRunner(config, RecordingBody(config, time_scale=0), FakeOut(), companion=self.tools, vision=self.vision)

    def suggest(self, **args):
        return self.runner.run("show_suggestion", {"instruction": "the same man sitting on the bench", **args})

    def test_the_picture_reaches_the_phone_and_the_model_hears_it_later(self):
        self.editor.release.clear()
        outcome = self.suggest()
        # The tool answers before the image model is done: the conversation goes on meanwhile.
        self.assertTrue(outcome.result["ok"])
        self.assertEqual(outcome.result["suggestion"], "preparing")
        self.assertIsNone(outcome.image)
        self.assertEqual(self.notes, [])
        self.editor.release.set()
        self.assertTrue(self.noted.wait(5))
        images, prompt = self.editor.calls[0]
        self.assertEqual(images, [STILL])
        self.assertIn("the same man sitting on the bench", prompt)
        self.assertIn("same light", prompt)
        self.assertNotIn(REFERENCE.strip(), prompt)
        shown = self.camera.shown[0]
        self.assertTrue(shown.startswith(b"\xff\xd8"))
        height, width = cv2.imdecode(np.frombuffer(shown, np.uint8), cv2.IMREAD_COLOR).shape[:2]
        self.assertEqual((width, height), (1600, 900))
        self.assertIn("now on the phone's screen (1600x900", self.notes[0])

    def test_one_picture_at_a_time(self):
        self.editor.release.clear()
        self.assertTrue(self.suggest().result["ok"])
        busy = self.suggest()
        self.assertFalse(busy.result["ok"])
        self.assertIn("still being made", busy.result["error"])
        self.editor.release.set()
        self.assertTrue(self.noted.wait(5))
        self.noted.clear()
        self.assertTrue(self.suggest().result["ok"])
        self.assertTrue(self.noted.wait(5))
        self.assertEqual(len(self.camera.shown), 2)

    def test_image_sharing_off_sends_nothing(self):
        self.vision.set_enabled(False)
        outcome = self.suggest()
        self.assertFalse(outcome.result["ok"])
        self.assertEqual(self.editor.calls, [])
        # Turned off after the still was taken: it never reaches the image model.
        self.vision.set_enabled(True)
        revision = self.vision.revision
        checks, drawing = [], threading.Event()

        def check_vision():
            # The third check is the drawing's own, in the background: it waits until sharing is turned off.
            checks.append(1)
            if len(checks) == 3:
                drawing.wait(5)
            self.vision.require(revision)

        outcome = self.tools.run(
            "show_suggestion", {"instruction": "stand by the door"}, vision="on-demand", check_vision=check_vision
        )
        self.assertTrue(outcome.result["ok"])
        self.vision.set_enabled(False)
        drawing.set()
        self.assertTrue(self.noted.wait(5))
        self.assertEqual(self.editor.calls, [])
        self.assertIn("could not be made", self.notes[0])
        self.assertEqual(self.camera.shown, [])

    def test_a_failure_is_told_and_frees_the_next_picture(self):
        self.editor.error = RuntimeError("fake answered 400: moderation_blocked")
        self.assertTrue(self.suggest().result["ok"])
        self.assertTrue(self.noted.wait(5))
        self.assertIn("could not be made: fake answered 400: moderation_blocked", self.notes[0])
        self.assertEqual(self.camera.shown, [])
        self.editor.error = None
        self.noted.clear()
        self.assertTrue(self.suggest().result["ok"])
        self.assertTrue(self.noted.wait(5))
        self.assertEqual(len(self.camera.shown), 1)

    def test_a_conversation_that_ends_drops_the_picture(self):
        self.editor.release.clear()
        self.assertTrue(self.suggest().result["ok"])
        self.tools.close()
        self.editor.release.set()
        self.assertFalse(self.noted.wait(0.5))
        self.assertEqual(self.camera.shown, [])

    def test_a_view_of_the_map_is_edited_with_the_current_still_as_reference(self):
        view = photo(1280, 720, 30)
        self.tools.scene.view_picture = Mock(return_value=view)
        self.assertTrue(self.suggest(scan_id="scan", view_id="3").result["ok"])
        self.assertTrue(self.noted.wait(5))
        self.tools.scene.view_picture.assert_called_once_with("scan", "3")
        images, prompt = self.editor.calls[0]
        self.assertEqual(images, [view, STILL])
        self.assertIn(REFERENCE.strip(), prompt)
        self.assertFalse(self.suggest(view_id="3").result["ok"])

    def test_arguments_are_checked(self):
        for args in ({}, {"instruction": " "}, {"instruction": "x" * 601}, {"instruction": "sit", "zoom": 2}):
            with self.subTest(args=args):
                self.assertFalse(self.runner.run("show_suggestion", args).result["ok"])
        self.assertEqual(self.editor.calls, [])

    def test_offered_only_with_an_image_model_and_a_phone(self):
        self.assertIn("show_suggestion", [tool.name for tool in self.tools.catalog([])])
        self.assertIn("show_suggestion", self.tools.instructions("on-demand"))
        # It sends a still to an image model: refused with image sharing off, left out for voices without images.
        self.assertIn("show_suggestion", VISION_TOOLS)
        self.assertNotIn("show_suggestion", LOOK_TOOLS)
        plain = CompanionTools(SuggestionCamera(), "Mochi")
        self.assertNotIn("show_suggestion", [tool.name for tool in plain.catalog([])])
        self.assertNotIn("show_suggestion", plain.instructions("on-demand"))
        computer = SuggestionCamera()
        computer.routes_voice = False
        local = CompanionTools(computer, "Mochi", suggestions=Suggestions(self.editor, computer.show_suggestion))
        self.assertNotIn("show_suggestion", [tool.name for tool in local.catalog([])])


class SuggestionSessionTests(AsyncTestCase):
    async def test_duplex_keeps_the_real_call_pending_while_audio_and_other_tools_continue(self):
        with temp_home(), patch("opticnerve.realtime.session.END_GRACE_SECONDS", 0):
            config = Config.load()
            camera = SuggestionCamera()
            editor = FakeEditor()
            editor.release.clear()
            tools = CompanionTools(camera, "Mochi", suggestions=Suggestions(editor, camera.show_suggestion))
            mic = FakeMic([], end=False)

            async def script(provider):
                provider.emit(kind="tool_call", call_id="s", name="show_suggestion", args={"instruction": "stand left"})
                while not editor.calls:
                    await asyncio.sleep(0.01)
                mic.queue.put(mic_item(0.1))
                provider.emit(kind="tool_call", call_id="sources", name="vision_sources", args={})
                await provider.wait_results(1)
                while not provider.audio:
                    await asyncio.sleep(0.01)
                editor.release.set()
                await provider.wait_results(2)

            provider = FakeContinuousProvider(end_after(script))
            session = RealtimeSession(
                config,
                provider,
                RecordingBody(config),
                mic,
                FakeOut(),
                vision=VisionState("on-demand"),
                companion=tools,
                gate="always",
                log=lambda text: None,
            )
            await asyncio.wait_for(session.run(), 3)
            self.assertEqual([result[0] for result in provider.results], ["sources", "s", "end"])
            self.assertEqual(provider.results[1][2]["suggestion"], "shown")
            self.assertEqual(provider.texts, [])
            self.assertEqual(len(camera.shown), 1)

    async def test_the_voice_model_is_told_when_the_picture_is_on_the_screen(self):
        with (
            temp_home(),
            patch("opticnerve.realtime.session.END_GRACE_SECONDS", 0),
            patch("opticnerve.realtime.session.PUMP_POLL_SECONDS", 0.01),
            patch("opticnerve.realtime.session.TICK_SECONDS", 0.01),
        ):
            config = Config.load()
            camera = SuggestionCamera()
            tools = CompanionTools(camera, "Mochi", suggestions=Suggestions(FakeEditor(), camera.show_suggestion))

            async def script(provider):
                provider.emit(kind="tool_call", call_id="s", name="show_suggestion", args={"instruction": "stand left"})
                await provider.wait_results(1)
                self.assertEqual(provider.results[0][2]["suggestion"], "preparing")
                while not provider.texts:
                    await asyncio.sleep(0.01)
                self.assertIn("now on the phone's screen", provider.texts[0])

            provider = FakeProvider(end_after(script))
            session = RealtimeSession(
                config,
                provider,
                RecordingBody(config),
                FakeMic([], end=False),
                FakeOut(),
                vision=VisionState("on-demand"),
                companion=tools,
                gate="always",
                max_minutes=0.1,
                log=lambda text: None,
            )
            await asyncio.wait_for(session.run(), 10)
            self.assertIn("show_suggestion", provider.connected[0][1])
            self.assertEqual(len(camera.shown), 1)


class PhoneCommandTests(unittest.TestCase):
    def test_only_the_server_sends_a_suggestion_to_the_phone(self):
        encoded = base64.b64encode(STILL).decode("ascii")
        validate_command("suggestion_show", {"jpeg": encoded}, PHONE_COMMANDS)
        with self.assertRaises(ConfigError):
            validate_command("suggestion_show", {"jpeg": encoded}, CAMERA_COMMANDS)
        for arguments in ({}, {"jpeg": ""}, {"jpeg": encoded, "extra": 1}, {"jpeg": "A" * 2097156}):
            with self.subTest(size=len(str(arguments))), self.assertRaises(ConfigError):
                validate_command("suggestion_show", arguments, PHONE_COMMANDS)

    def test_the_phone_must_confirm_what_it_shows(self):
        camera = RemoteCamera(Mock(), can_record=True, can_track=True, can_settings=True)
        camera._call = Mock(return_value={"shown": True, "width": 1600, "height": 900, "service_ms": 3})
        self.assertEqual(camera.show_suggestion(STILL), {"shown": True, "width": 1600, "height": 900})
        command, arguments = camera._call.call_args.args
        self.assertEqual((command, base64.b64decode(arguments["jpeg"])), ("suggestion_show", STILL))
        camera._call.return_value = {"shown": False}
        with self.assertRaises(RuntimeError):
            camera.show_suggestion(STILL)
        with self.assertRaises(ConfigError):
            camera.show_suggestion(b"not a jpeg")


def reply(status=200, body=None, content=b""):
    response = Mock(status_code=status, reason="Bad Request", content=content)
    response.json.return_value = body if body is not None else {}
    return response


class ImageEditTests(unittest.TestCase):
    def test_providers_are_chosen_by_the_owner_and_need_their_key(self):
        with temp_home():
            self.assertIsNone(image_edit.image_editor(Config.load()))
        with temp_home({"OPTICNERVE_SUGGESTION_PROVIDER": "gemini", "GEMINI_API_KEY": ""}):
            with self.assertRaises(ConfigError) as error:
                image_edit.image_editor(Config.load())
            self.assertIn("GEMINI_API_KEY", str(error.exception))
        with temp_home({"OPTICNERVE_SUGGESTION_PROVIDER": "openai", "OPENAI_API_KEY": "sk-test"}):
            editor = image_edit.image_editor(Config.load())
            self.assertEqual((editor.provider, editor.model), ("openai", image_edit.DEFAULT_MODELS["openai"]))
        with temp_home(
            {"OPTICNERVE_SUGGESTION_PROVIDER": "elevenlabs", "ELEVENLABS_API_KEY": "xi", "OPTICNERVE_SUGGESTION_MODEL": "m"}
        ):
            self.assertEqual(image_edit.image_editor(Config.load()).model, "m")
        with temp_home({"OPTICNERVE_SUGGESTION_PROVIDER": "chatgpt"}), self.assertRaises(ConfigError):
            Config.load()

    def test_gemini_edit(self):
        picture = photo(1024, 576, 10, ".png")
        answer = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "Here"},
                            {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(picture).decode()}},
                        ]
                    }
                }
            ]
        }
        with patch("opticnerve.image_edit.requests.post", return_value=reply(body=answer)) as post:
            self.assertEqual(image_edit.GeminiEditor("g-key", "gemini-model").edit([STILL, STILL], "prompt"), picture)
        url = post.call_args.args[0]
        body, headers = post.call_args.kwargs["json"], post.call_args.kwargs["headers"]
        self.assertEqual(url, "https://generativelanguage.googleapis.com/v1/models/gemini-model:generateContent")
        self.assertEqual(headers, {"x-goog-api-key": "g-key"})
        parts = body["contents"][0]["parts"]
        self.assertEqual(parts[0], {"text": "prompt"})
        self.assertEqual(base64.b64decode(parts[1]["inline_data"]["data"]), STILL)
        self.assertEqual(len(parts), 3)
        self.assertEqual(body["generationConfig"]["imageConfig"], {"aspectRatio": "16:9", "imageSize": "1K"})
        blocked = {"candidates": [{"finishReason": "IMAGE_SAFETY", "content": {"parts": []}}]}
        with patch("opticnerve.image_edit.requests.post", return_value=reply(body=blocked)):
            with self.assertRaisesRegex(RuntimeError, "IMAGE_SAFETY"):
                image_edit.GeminiEditor("g-key", "m").edit([STILL], "prompt")
        with patch("opticnerve.image_edit.requests.post", return_value=reply(400, {"error": {"message": "bad model"}})):
            with self.assertRaisesRegex(RuntimeError, "Gemini answered 400: bad model"):
                image_edit.GeminiEditor("g-key", "m").edit([STILL], "prompt")

    def test_openai_edit(self):
        picture = photo(1280, 720, 10)
        with patch(
            "opticnerve.image_edit.requests.post",
            return_value=reply(body={"data": [{"b64_json": base64.b64encode(picture).decode()}]}),
        ) as post:
            self.assertEqual(image_edit.OpenAIEditor("sk", "gpt-image-x").edit([photo(1283, 721)], "prompt"), picture)
        body = post.call_args.kwargs["json"]
        self.assertEqual(post.call_args.kwargs["headers"], {"Authorization": "Bearer sk"})
        self.assertEqual((body["model"], body["size"], body["output_format"], body["n"]), ("gpt-image-x", "1280x720", "jpeg", 1))
        self.assertTrue(body["images"][0]["image_url"].startswith("data:image/jpeg;base64,"))
        refusal = {"error": {"code": "moderation_blocked", "message": "Your request was rejected"}}
        with patch("opticnerve.image_edit.requests.post", return_value=reply(400, refusal)):
            with self.assertRaisesRegex(RuntimeError, "OpenAI answered 400: Your request was rejected"):
                image_edit.OpenAIEditor("sk", "m").edit([STILL], "prompt")

    def test_elevenlabs_edit_waits_for_the_picture(self):
        picture = photo(640, 360, 10)
        polls = [
            reply(body={"id": "g1", "status": "generating"}),
            reply(
                body={
                    "id": "g1",
                    "status": "completed",
                    "content_url": "https://cdn.example/g1",
                    "content_mime_type": "image/jpeg",
                }
            ),
        ]
        downloads = [*polls, reply(content=picture)]
        with (
            patch("opticnerve.image_edit.POLL_SECONDS", 0),
            patch("opticnerve.image_edit.requests.post", return_value=reply(body={"id": "g1", "status": "pending"})) as post,
            patch("opticnerve.image_edit.requests.get", side_effect=downloads) as get,
        ):
            self.assertEqual(image_edit.ElevenLabsEditor("xi", "gemini-3.1-flash-image").edit([STILL], "prompt"), picture)
        body = post.call_args.kwargs["json"]
        self.assertEqual(post.call_args.kwargs["headers"], {"xi-api-key": "xi"})
        self.assertEqual(
            (body["model_id"], body["aspect_ratio"], body["images"][0]["type"]),
            ("gemini-3.1-flash-image", "16:9", "inline_base64"),
        )
        self.assertEqual(get.call_args_list[0].args[0], "https://api.elevenlabs.io/v1/flows/image/g1")
        # The signed picture address gets no key.
        self.assertEqual(get.call_args_list[-1].args, ("https://cdn.example/g1",))
        self.assertNotIn("headers", get.call_args_list[-1].kwargs)
        failed = reply(body={"id": "g1", "status": "failed", "failure_reason": "moderated", "error_message": "no"})
        with (
            patch("opticnerve.image_edit.POLL_SECONDS", 0),
            patch("opticnerve.image_edit.requests.post", return_value=reply(body={"id": "g1", "status": "pending"})),
            patch("opticnerve.image_edit.requests.get", return_value=failed),
        ):
            with self.assertRaisesRegex(RuntimeError, "moderated"):
                image_edit.ElevenLabsEditor("xi", "gpt-image-2").edit([STILL], "prompt")

    def test_pictures_are_shown_as_bounded_jpegs(self):
        shown = image_edit.as_jpeg(photo(3000, 1000, 120, ".png"), 1600)
        self.assertTrue(shown.startswith(b"\xff\xd8"))
        self.assertEqual(cv2.imdecode(np.frombuffer(shown, np.uint8), cv2.IMREAD_COLOR).shape[:2], (533, 1600))
        with self.assertRaises(RuntimeError):
            image_edit.as_jpeg(b"not a picture", 1600)
        self.assertEqual(image_edit.nearest_ratio(720, 1280, image_edit.GEMINI_RATIOS), "9:16")


if __name__ == "__main__":
    unittest.main()
