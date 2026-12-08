import argparse
import base64
import copy
import io
import json
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from opticnerve.brains import ollama as brain
from opticnerve.cli import build_parser
from opticnerve.errors import ConfigError
from opticnerve.security import mask_secret
from opticnerve.speaker import SpeakerPacer

from .helpers import temp_home

PNG_BYTES = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")


class FakeResponse:
    def __init__(self, payload, status_code=200, text=""):
        self._payload = payload
        self.status_code = status_code
        self.text = text

    def json(self):
        return self._payload


class ConverseVisualTests(unittest.TestCase):
    def setUp(self):
        # converse reads and updates the pet memory in the bridge home: never touch the real one.
        self.enterContext(temp_home())
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        output_dir = Path(self.temp_dir.name)
        self.config = SimpleNamespace(
            ollama_url="http://ollama.test:11434",
            ollama_model="visual-model",
            ollama_keep_alive="30m",
            video_source="camera",
            output_dir=output_dir,
            require_camera=Mock(),
            voice_aliases=lambda: {"default": {"id": "voice-id"}, "excited": {"id": "voice-id-2"}},
            persona="kawaii",
            language="en",
            pet_name="",
            speech="babble",
            place="home",
            camera_profile="",
            product_instructions="",
        )

    def opts(self, **overrides):
        values = {
            "stream": None,
            "speaker_stream": None,
            "voice": None,
            "dry_run": True,
            "no_speak": True,
            "ollama_url": None,
            "model": None,
            "video_source": None,
            "vision": "on",
            "snapshot": False,
            "snapshot_file": None,
            "thinking": "off",
        }
        values.update(overrides)
        return argparse.Namespace(**values)

    def image_file(self, name="image.png", data=PNG_BYTES):
        path = Path(self.temp_dir.name) / name
        path.write_bytes(data)
        return path

    @patch("opticnerve.brains.ollama.load_gestures", return_value={})
    @patch("opticnerve.brains.ollama.load_phrases", return_value={})
    def test_initial_snapshot_file_is_attached_once_and_not_returned_as_base64(self, _phrases, _gestures):
        image_path = self.image_file()
        calls = []

        def fake_chat(_config, messages, tools, *_args, **kwargs):
            calls.append((copy.deepcopy(messages), copy.deepcopy(tools), kwargs))
            return {"role": "assistant", "content": "Veo la imagen."}

        with patch("opticnerve.brains.ollama.ollama_chat", side_effect=fake_chat):
            result = brain.converse(
                self.config,
                "Que ves?",
                self.opts(snapshot_file=str(image_path)),
            )

        expected = base64.b64encode(PNG_BYTES).decode("ascii")
        self.assertEqual(calls[0][0][1]["images"], [expected])
        self.assertEqual(sum("images" in message for message in calls[0][0]), 1)
        self.assertEqual(result["snapshots"][0]["origin"], "initial")
        self.assertEqual(result["snapshots"][0]["path"], str(image_path))
        self.assertNotIn(expected, json.dumps(result))

    @patch("opticnerve.brains.ollama.load_gestures", return_value={})
    @patch("opticnerve.brains.ollama.load_phrases", return_value={})
    def test_look_attaches_image_to_correlated_tool_message_and_cleans_temp_file(self, _phrases, _gestures):
        capture_path = self.image_file("look.png", PNG_BYTES)
        captured = brain.ConverseImage(
            data_base64=base64.b64encode(PNG_BYTES).decode("ascii"),
            mime_type="image/png",
            byte_count=len(PNG_BYTES),
            source={"kind": "camera"},
            temporary_path=capture_path,
        )
        calls = []

        def fake_chat(_config, messages, _tools, *_args, **_kwargs):
            calls.append(copy.deepcopy(messages))
            if len(calls) == 1:
                return {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "look-1", "function": {"name": "look", "arguments": {}}}],
                }
            return {"role": "assistant", "content": "Ahora si: hay una escena."}

        with (
            patch("opticnerve.brains.ollama.converse_capture_image", return_value=captured) as capture_mock,
            patch("opticnerve.brains.ollama.ollama_chat", side_effect=fake_chat),
        ):
            result = brain.converse(self.config, "Mira ahora", self.opts())

        tool_message = calls[1][-1]
        self.assertEqual(tool_message["role"], "tool")
        self.assertEqual(tool_message["tool_name"], "look")
        self.assertEqual(tool_message["tool_call_id"], "look-1")
        self.assertEqual(tool_message["images"], [captured.data_base64])
        self.assertEqual(capture_mock.call_count, 1)
        self.assertEqual(result["vision"]["images"], 1)
        self.assertEqual(result["vision"]["look_calls"], 1)
        self.assertFalse(capture_path.exists())
        self.assertNotIn(captured.data_base64, json.dumps(result))

    @patch("opticnerve.brains.ollama.load_gestures", return_value={})
    @patch("opticnerve.brains.ollama.load_phrases", return_value={})
    def test_look_failure_is_recoverable_tool_error(self, _phrases, _gestures):
        calls = []

        def fake_chat(_config, messages, _tools, *_args, **_kwargs):
            calls.append(copy.deepcopy(messages))
            if len(calls) == 1:
                return {
                    "role": "assistant",
                    "tool_calls": [{"id": "look-fail", "function": {"name": "look", "arguments": {}}}],
                }
            return {"role": "assistant", "content": "No puedo ver ahora mismo."}

        with (
            patch("opticnerve.brains.ollama.converse_capture_image", side_effect=RuntimeError("camera timeout")),
            patch("opticnerve.brains.ollama.ollama_chat", side_effect=fake_chat),
        ):
            result = brain.converse(self.config, "Que hay?", self.opts())

        tool_message = calls[1][-1]
        self.assertIn("[error] look: camera timeout", tool_message["content"])
        self.assertNotIn("images", tool_message)
        self.assertEqual(result["reply"], "No puedo ver ahora mismo.")
        self.assertEqual(result["vision"]["images"], 0)

    @patch("opticnerve.brains.ollama.load_gestures", return_value={})
    @patch("opticnerve.brains.ollama.load_phrases", return_value={})
    def test_look_limit_applies_across_calls_in_one_batch(self, _phrases, _gestures):
        images = []
        for index in range(brain.CONVERSE_MAX_LOOK_CALLS):
            path = self.image_file(f"look-{index}.png", PNG_BYTES)
            images.append(
                brain.ConverseImage(
                    data_base64=base64.b64encode(path.read_bytes()).decode("ascii"),
                    mime_type="image/png",
                    byte_count=path.stat().st_size,
                    source={"kind": "camera"},
                    temporary_path=path,
                )
            )
        round_count = 0

        def fake_chat(_config, _messages, _tools, *_args, **_kwargs):
            nonlocal round_count
            round_count += 1
            if round_count == 1:
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": f"look-{i}", "function": {"name": "look", "arguments": {}}}
                        for i in range(brain.CONVERSE_MAX_LOOK_CALLS + 1)
                    ],
                }
            return {"role": "assistant", "content": "Listo."}

        with (
            patch("opticnerve.brains.ollama.converse_capture_image", side_effect=images) as capture_mock,
            patch("opticnerve.brains.ollama.ollama_chat", side_effect=fake_chat),
        ):
            result = brain.converse(self.config, "Mira varias veces", self.opts())

        self.assertEqual(capture_mock.call_count, brain.CONVERSE_MAX_LOOK_CALLS)
        self.assertEqual(len(result["actions"]), brain.CONVERSE_MAX_LOOK_CALLS + 1)
        self.assertIn("look limit reached", result["actions"][-1]["result"])
        self.assertEqual(result["vision"]["look_calls"], brain.CONVERSE_MAX_LOOK_CALLS + 1)
        self.assertEqual(result["vision"]["images"], brain.CONVERSE_MAX_LOOK_CALLS)

    @patch("opticnerve.brains.ollama.load_gestures", return_value={})
    @patch("opticnerve.brains.ollama.load_phrases", return_value={})
    def test_dry_run_allows_look_but_blocks_ptz(self, _phrases, _gestures):
        capture_path = self.image_file("dry-look.png", PNG_BYTES)
        image = brain.ConverseImage(
            data_base64=base64.b64encode(PNG_BYTES).decode("ascii"),
            mime_type="image/png",
            byte_count=len(PNG_BYTES),
            source={"kind": "camera"},
            temporary_path=capture_path,
        )
        round_count = 0

        def fake_chat(_config, _messages, _tools, *_args, **_kwargs):
            nonlocal round_count
            round_count += 1
            if round_count == 1:
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "look", "function": {"name": "look", "arguments": {}}},
                        {"id": "move", "function": {"name": "move", "arguments": {"direction": "left"}}},
                    ],
                }
            return {"role": "assistant", "content": "Hecho."}

        with (
            patch("opticnerve.brains.ollama.converse_capture_image", return_value=image) as capture_mock,
            patch("opticnerve.brains.ollama.ptz_move") as ptz_mock,
            patch("opticnerve.brains.ollama.ollama_chat", side_effect=fake_chat),
        ):
            result = brain.converse(self.config, "Mira y gira", self.opts(dry_run=True))

        capture_mock.assert_called_once()
        ptz_mock.assert_not_called()
        self.assertIn("[dry-run] move", result["actions"][1]["result"])

    @patch("opticnerve.brains.ollama.load_gestures", return_value={})
    @patch("opticnerve.brains.ollama.load_phrases", return_value={})
    def test_initial_capture_forwards_source_and_is_cleaned_if_chat_fails(self, _phrases, _gestures):
        source_path = self.image_file("source.png")
        capture_path = self.image_file("captured.png", PNG_BYTES)
        image = brain.ConverseImage(
            data_base64=base64.b64encode(PNG_BYTES).decode("ascii"),
            mime_type="image/png",
            byte_count=len(PNG_BYTES),
            source={"kind": "file", "media": "video"},
            temporary_path=capture_path,
        )
        opts = self.opts(
            snapshot=True,
            stream="stream2",
            video_source=f"file:{source_path}",
        )

        with (
            patch("opticnerve.brains.ollama.converse_capture_image", return_value=image) as capture_mock,
            patch("opticnerve.brains.ollama.ollama_chat", side_effect=RuntimeError("chat failed")),
        ):
            with self.assertRaisesRegex(RuntimeError, "chat failed"):
                brain.converse(self.config, "Mira", opts)

        capture_mock.assert_called_once_with(self.config, "stream2", f"file:{source_path}")
        self.assertFalse(capture_path.exists())

    @patch("opticnerve.brains.ollama.load_gestures", return_value={})
    @patch("opticnerve.brains.ollama.load_phrases", return_value={"didnt-understand": "Huh? Again?"})
    def test_empty_terminal_model_content_uses_fallback(self, _phrases, _gestures):
        with patch("opticnerve.brains.ollama.ollama_chat", return_value={"role": "assistant", "content": "", "thinking": "long"}):
            result = brain.converse(self.config, "Piensa", self.opts())

        self.assertEqual(result["reply"], "Huh? Again?")
        self.assertTrue(result["truncated"])

    @patch("opticnerve.brains.ollama.load_gestures", return_value={})
    @patch("opticnerve.brains.ollama.load_phrases", return_value={})
    def test_total_tool_call_limit_blocks_extra_physical_actions(self, _phrases, _gestures):
        round_count = 0

        def fake_chat(_config, _messages, _tools, *_args, **_kwargs):
            nonlocal round_count
            round_count += 1
            if round_count == 1:
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": f"move-{index}",
                            "function": {"name": "move", "arguments": {"direction": "left", "seconds": 0.1}},
                        }
                        for index in range(brain.CONVERSE_MAX_TOOL_CALLS + 2)
                    ],
                }
            return {"role": "assistant", "content": "Ya basta."}

        with (
            patch("opticnerve.brains.ollama.ptz_move") as ptz_mock,
            patch("opticnerve.brains.ollama.ollama_chat", side_effect=fake_chat),
        ):
            result = brain.converse(self.config, "Muevete", self.opts(dry_run=False))

        self.assertEqual(ptz_mock.call_count, brain.CONVERSE_MAX_TOOL_CALLS)
        self.assertIn("tool-call limit reached", result["actions"][-1]["result"])

    @patch("opticnerve.brains.ollama.load_gestures", return_value={})
    @patch("opticnerve.brains.ollama.load_phrases", return_value={})
    def test_malformed_tool_arguments_are_reported_to_the_model(self, _phrases, _gestures):
        cases = [
            ({"name": "move", "arguments": {"direction": "left", "seconds": None}}, "'seconds' must be a number; got null"),
            ({"name": "move", "arguments": {"direction": "left", "seconds": [1]}}, "'seconds' must be a number; got [1]"),
            ({"name": "move", "arguments": {"direction": "left", "seconds": "2"}}, "'seconds' must be a number"),
            ({"name": "move", "arguments": {"direction": "left", "seconds": float("nan")}}, "'seconds' must be a number"),
            ({"name": "move", "arguments": {"direction": None}}, "'direction' must be a string; got null"),
            ({"name": "move", "arguments": "[1, 2]"}, "the arguments must be a JSON object; got [1, 2]"),
            ({"name": "move", "arguments": "{not json"}, "the arguments are not valid JSON"),
            ({"name": "move", "arguments": ["left"]}, "the arguments must be a JSON object"),
            ({"name": "speak", "arguments": {"text": None}}, "'text' must be a string; got null"),
            ({"name": "remember", "arguments": {"text": 42}}, "'text' must be a string; got 42"),
        ]
        for function, message in cases:
            with self.subTest(function=function):
                turns = iter(
                    [
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {"id": "bad", "function": function},
                                {"id": "ok", "function": {"name": "move", "arguments": {"direction": "left"}}},
                            ],
                        },
                        {"role": "assistant", "content": "Sorry!"},
                    ]
                )
                with (
                    patch("opticnerve.brains.ollama.ptz_move") as ptz_mock,
                    patch("opticnerve.brains.ollama.speak_text") as speak_mock,
                    patch("opticnerve.brains.ollama.ollama_chat", side_effect=lambda *_a, **_k: next(turns)),
                ):
                    result = brain.converse(self.config, "Move", self.opts(dry_run=False))
                bad, ok = result["actions"]
                self.assertTrue(bad["result"].startswith(f"[error] {function['name']}: "), bad["result"])
                self.assertIn(message, bad["result"])
                self.assertEqual(ok["result"], "moved left 1.0s")
                ptz_mock.assert_called_once()
                speak_mock.assert_not_called()
                self.assertEqual(result["reply"], "Sorry!")

    @patch("opticnerve.brains.ollama.load_gestures", return_value={})
    @patch("opticnerve.brains.ollama.load_phrases", return_value={})
    def test_a_tool_call_without_a_function_object_is_an_unknown_tool(self, _phrases, _gestures):
        turns = iter(
            [{"role": "assistant", "tool_calls": [{"id": "x", "function": "move"}]}, {"role": "assistant", "content": "Ok"}]
        )
        with patch("opticnerve.brains.ollama.ollama_chat", side_effect=lambda *_a, **_k: next(turns)):
            result = brain.converse(self.config, "Move", self.opts())
        self.assertEqual(result["actions"][0]["result"], "[error] unknown tool ")

    @patch("opticnerve.brains.ollama.load_gestures", return_value={})
    @patch("opticnerve.brains.ollama.load_phrases", return_value={})
    def test_final_reply_waits_for_the_line_a_tool_spoke(self, _phrases, _gestures):
        replies = iter(
            [
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "s1", "function": {"name": "speak", "arguments": {"text": "Hmm, let me see"}}}],
                },
                {"role": "assistant", "content": "It is a cat."},
            ]
        )
        started = []

        def speak(config, text, voice, stream_name):
            started.append(time.monotonic())
            return {"speech": "babble", "audio": "line.wav", "go2rtc": {}}

        with (
            patch("opticnerve.brains.ollama.ollama_chat", side_effect=lambda *args, **kwargs: next(replies)),
            patch("opticnerve.brains.ollama.speak_text", side_effect=speak),
            patch("opticnerve.brains.ollama.audio_duration_seconds", return_value=0.3),
            patch("opticnerve.brains.ollama.SpeakerPacer", side_effect=lambda: SpeakerPacer(margin_seconds=0.0)),
        ):
            result = brain.converse(self.config, "What is that?", self.opts(dry_run=False, no_speak=False, vision="off"))

        self.assertTrue(result["spoke"])
        # go2rtc replaces the playing clip on every POST: the reply starts after the tool's line ended.
        self.assertEqual(len(started), 2)
        self.assertGreaterEqual(started[1] - started[0], 0.25)

    @patch("opticnerve.brains.ollama.load_gestures", return_value={})
    @patch("opticnerve.brains.ollama.load_phrases", return_value={})
    def test_vision_off_does_not_probe_or_offer_look_and_warns_model(self, _phrases, _gestures):
        seen = {}

        def fake_chat(_config, messages, tools, *_args, **_kwargs):
            seen["messages"] = copy.deepcopy(messages)
            seen["tools"] = copy.deepcopy(tools)
            return {"role": "assistant", "content": "Ahora no puedo ver."}

        with (
            patch("opticnerve.brains.ollama.ollama_model_capabilities") as probe_mock,
            patch("opticnerve.brains.ollama.ollama_chat", side_effect=fake_chat),
        ):
            result = brain.converse(self.config, "Que ves?", self.opts(vision="off"))

        probe_mock.assert_not_called()
        self.assertNotIn("look", [tool["function"]["name"] for tool in seen["tools"]])
        self.assertIn("You have no image this turn", seen["messages"][0]["content"])
        self.assertFalse(result["vision"]["enabled"])

    def test_auto_requires_reported_vision_and_tools_for_explicit_snapshot(self):
        with (
            patch("opticnerve.brains.ollama.ollama_model_capabilities", return_value=["completion", "tools"]),
            patch("opticnerve.brains.ollama.converse_capture_image") as capture_mock,
            patch("opticnerve.brains.ollama.ollama_chat") as chat_mock,
        ):
            with self.assertRaisesRegex(ConfigError, "does not report: vision"):
                brain.converse(self.config, "Mira", self.opts(vision="auto", snapshot=True))
        capture_mock.assert_not_called()
        chat_mock.assert_not_called()

    @patch("opticnerve.brains.ollama.load_gestures", return_value={})
    @patch("opticnerve.brains.ollama.load_phrases", return_value={})
    def test_auto_probe_failure_degrades_to_text_only_without_explicit_image(self, _phrases, _gestures):
        seen_tools = []

        def fake_chat(_config, _messages, tools, *_args, **_kwargs):
            seen_tools.extend(tool["function"]["name"] for tool in tools)
            return {"role": "assistant", "content": "Solo texto."}

        with (
            patch("opticnerve.brains.ollama.ollama_model_capabilities", side_effect=RuntimeError("offline")),
            patch("opticnerve.brains.ollama.ollama_chat", side_effect=fake_chat),
        ):
            result = brain.converse(self.config, "Hola", self.opts(vision="auto"))

        self.assertNotIn("look", seen_tools)
        self.assertFalse(result["vision"]["enabled"])
        self.assertIn("offline", result["vision"]["reason"])

    def test_ollama_chat_passes_boolean_thinking(self):
        response = FakeResponse({"message": {"role": "assistant", "content": "ok"}})
        with patch("opticnerve.brains.ollama.requests.post", return_value=response) as post_mock:
            brain.ollama_chat(self.config, [], [], thinking=True)
        self.assertIs(post_mock.call_args.kwargs["json"]["think"], True)

    def test_capability_probe_normalizes_capabilities(self):
        response = FakeResponse({"capabilities": ["Vision", "tools", "vision", "thinking"]})
        with patch("opticnerve.brains.ollama.requests.post", return_value=response) as post_mock:
            capabilities = brain.ollama_model_capabilities(self.config)
        self.assertEqual(capabilities, ["thinking", "tools", "vision"])
        self.assertTrue(post_mock.call_args.args[0].endswith("/api/show"))

    def test_tool_schema_gives_look_no_model_controlled_source(self):
        tools = brain.converse_tools([], [], include_look=True)
        look = next(tool for tool in tools if tool["function"]["name"] == "look")
        self.assertEqual(look["function"]["parameters"]["properties"], {})
        self.assertIs(look["function"]["parameters"]["additionalProperties"], False)

    def test_secret_query_values_are_masked(self):
        value = "https://example.test/frame.jpg?token=secret-value&mode=still&api_key=second-secret"
        masked = mask_secret(value)
        self.assertNotIn("secret-value", masked)
        self.assertNotIn("second-secret", masked)
        self.assertIn("mode=still", masked)

    def test_parser_accepts_visual_options_and_rejects_two_initial_images(self):
        parser = build_parser()
        args = parser.parse_args(
            [
                "converse",
                "--text",
                "hola",
                "--vision",
                "on",
                "--snapshot",
                "--video-source",
                "file:scene.mp4",
                "--thinking",
                "on",
            ]
        )
        self.assertTrue(args.snapshot)
        self.assertEqual(args.video_source, "file:scene.mp4")
        self.assertEqual(args.thinking, "on")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["converse", "--text", "hola", "--snapshot", "--snapshot-file", "image.png"])


if __name__ == "__main__":
    unittest.main()
