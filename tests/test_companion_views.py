import asyncio
import base64
import json
import time
import unittest
from unittest.mock import AsyncMock, Mock, patch

from opticnerve.body import RecordingBody
from opticnerve.companion.remote import PHONE_COMMANDS, RemoteCamera, validate_command
from opticnerve.companion.tools import CompanionTools
from opticnerve.companion.views import POCKET
from opticnerve.companion.voice_confirmation import VoiceCommandPolicy, VoiceRequest
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.realtime import VisionState
from opticnerve.realtime.elevenlabs import ElevenLabsAgent
from opticnerve.realtime.gemini import GeminiLive
from opticnerve.realtime.openai_live import OpenAILive
from opticnerve.realtime.session import RealtimeSession
from opticnerve.realtime.tools import LOOK_TOOLS, ToolRunner

from .helpers import AsyncTestCase, phone_audio_state, temp_home
from .test_companion import JPEG, Camera
from .test_realtime import KEYS, FakeContinuousProvider, FakeMic, FakeOut, FakeProvider, end_after

FRONT = {"id": "phone:1", "label": "Phone front (1)", "facing": "front", "min_zoom": 0.7, "max_zoom": 4}


class PhoneCamera(Camera):
    routes_voice = True

    def __init__(self):
        super().__init__()
        self.vision_sources = Mock(return_value={"phone_cameras_enabled": True, "sources": [POCKET, FRONT]})
        self.vision_capture = Mock(return_value=(b"phone image", {"source": FRONT, "zoom": 2}))


class ViewTests(unittest.TestCase):
    def setUp(self):
        self.home = temp_home()
        self.home.__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)
        self.camera = PhoneCamera()
        self.tools = CompanionTools(self.camera, "Mochi")
        config = Config.load()
        self.vision = VisionState("on-demand")
        self.runner = ToolRunner(config, RecordingBody(config, time_scale=0), FakeOut(), companion=self.tools, vision=self.vision)

    def test_glance_default_and_pocket_actions_remain_independent(self):
        self.assertEqual(self.runner.run("look", {}).image, JPEG)
        glance = self.runner.run("vision_look", {"source": "phone:1", "zoom": 2})
        self.assertEqual(glance.image, b"phone image")
        self.assertEqual(glance.result["default_view"]["source"], "pocket")
        self.assertIn("phone:1", glance.image_context)
        self.assertEqual(self.runner.run("look", {}).image, JPEG)
        route = self.runner.run("vision_route", {"source": "phone:1", "zoom": 2})
        self.assertEqual(self.tools.views.default()["source"], "pocket")
        route.image_commit()
        self.assertTrue(route.result["default_changed"])
        self.assertEqual(self.runner.run("look", {}).image, b"phone image")
        move = self.runner.run("camera_move", {"direction": "left"})
        self.assertTrue(move.result["ok"])
        self.assertEqual(move.image, JPEG)
        self.assertIn("Pocket", move.image_context)
        self.assertEqual(self.tools.views.default(), {"source": "phone:1", "zoom": 2})
        self.assertTrue(self.runner.run("start_recording", {}).result["ok"])
        self.assertTrue(self.camera.recording)
        returned = self.runner.run("vision_route", {"source": "pocket"})
        self.assertEqual(returned.image, JPEG)
        returned.image_commit()
        self.assertEqual(self.runner.run("look", {}).image, JPEG)

    def test_permission_revocation_and_failed_capture_do_not_change_default(self):
        for name in ("vision_look", "vision_route"):
            self.assertIn(name, LOOK_TOOLS)
            self.vision.set_enabled(False)
            self.assertFalse(self.runner.run(name, {"source": "phone:1"}).result["ok"])
        self.camera.vision_capture.assert_not_called()
        self.vision.set_enabled(True)
        self.camera.vision_capture.side_effect = RuntimeError("Camera in use")
        self.assertFalse(self.runner.run("vision_route", {"source": "phone:1"}).result["ok"])
        self.assertEqual(self.tools.views.default()["source"], "pocket")

        def revoke(*args):
            self.vision.set_enabled(False)
            return b"late", {"source": FRONT}

        self.camera.vision_capture.side_effect = revoke
        self.assertFalse(self.runner.run("vision_route", {"source": "phone:1"}).result["ok"])
        self.assertEqual(self.tools.views.default()["source"], "pocket")

    def test_phone_glance_invalidates_pending_pocket_selection_without_stopping_camera(self):
        self.tools._view = (b"old image", "old id", time.monotonic())
        self.runner.run("vision_look", {"source": "phone:1"})
        self.assertIsNone(self.tools._view)
        self.assertEqual(self.camera.actions, [])
        self.tools.close()
        self.assertFalse(self.runner.run("look", {}).result["ok"])

    def test_invalid_sources_and_zooms_are_rejected_before_capture(self):
        for args in (
            {"source": "front"},
            {"source": "phone:../1"},
            {"source": "phone:1", "zoom": True},
            {"source": "phone:1", "zoom": float("nan")},
            {"source": "pocket", "zoom": 2},
        ):
            self.assertFalse(self.runner.run("vision_route", args).result["ok"])
        self.camera.vision_capture.assert_not_called()
        for args in ({"source": "pocket", "zoom": 1}, {"source": "phone:1"}):
            with self.assertRaises(ConfigError):
                validate_command("vision_capture", args, PHONE_COMMANDS)

    def test_remote_checks_camera_zoom_geometry_and_freshness(self):
        camera = RemoteCamera(Mock(), can_record=True, can_track=True, can_settings=True)
        reply = {
            "source": FRONT,
            "zoom": 2,
            "mirrored": False,
            "width": 720,
            "height": 960,
            "jpeg": base64.b64encode(JPEG).decode(),
            "age_ms": 0,
            "service_ms": 0,
        }
        with patch.object(camera, "_call", return_value=reply):
            self.assertEqual(camera.vision_capture("phone:1", 2)[0], JPEG)
        for fields in ({"source": {**FRONT, "id": "phone:0"}}, {"zoom": 1}, {"mirrored": True}, {"age_ms": 2000}, {"height": 0}):
            with patch.object(camera, "_call", return_value={**reply, **fields}), self.assertRaises(RuntimeError):
                camera.vision_capture("phone:1", 2)

    def prepare_object(self):
        self.camera.can_track = True
        self.camera.object_view = Mock(return_value=(JPEG, "a" * 32, phone_audio_state()))
        self.camera.stop_tracking = Mock()
        self.tools.command_policy = VoiceCommandPolicy(require_confirmation=False)
        view = self.runner.run("camera_tracking_view", {"target": "object", "description": "the horse"})
        self.assertTrue(view.result["ok"])
        return {"view_id": view.result["view_id"], "request_id": view.result["request_id"], "box": [0.5, 0.5, 0.2, 0.4]}

    def test_default_phone_look_retires_pending_pocket_coordinates(self):
        self.runner.run("vision_route", {"source": "phone:1"}).image_commit()
        selection = self.prepare_object()
        self.camera.start_tracking = Mock()
        self.runner.run("look", {})
        self.assertFalse(self.runner.run("camera_track", selection).result["ok"])
        self.camera.start_tracking.assert_not_called()

    def test_phone_glance_preserves_settings_approval_and_accepted_tracking(self):
        approval = self.tools._approval = VoiceRequest.create(
            "ISO", phone_audio_state(), self.tools.command_policy, setting=("iso", "400")
        )
        self.runner.run("vision_look", {"source": "phone:1"})
        self.assertIs(self.tools._approval, approval)
        selection = self.prepare_object()

        def acknowledged(*args, **kwargs):
            self.runner.run("vision_look", {"source": "phone:1"})
            return {"active": True, "subject_visible": True, "target_id": 7}

        self.camera.start_tracking = Mock(side_effect=acknowledged)
        self.assertTrue(self.runner.run("camera_track", selection).result["ok"])
        self.camera.stop_tracking.assert_not_called()

    def test_phone_glance_cancels_a_pocket_view_still_being_captured(self):
        self.prepare_object()

        def delayed_view():
            self.runner.run("vision_look", {"source": "phone:1"})
            return JPEG, "b" * 32, phone_audio_state()

        self.camera.object_view.side_effect = delayed_view
        outcome = self.runner.run("camera_tracking_view", {"target": "object", "description": "the horse"})
        self.assertFalse(outcome.result["ok"])
        self.assertIsNone(self.tools._view)


class SourceDeliveryTests(AsyncTestCase):
    async def test_default_changes_only_when_the_session_accepts_the_image(self):
        for revoke in ("before", "after", "never", "duplex"):
            with (
                self.subTest(revoke=revoke),
                temp_home(),
                patch("opticnerve.realtime.session.END_GRACE_SECONDS", 0),
                patch("opticnerve.realtime.session.PUMP_POLL_SECONDS", 0.01),
                patch("opticnerve.realtime.session.TICK_SECONDS", 0.01),
            ):
                config = Config.load()
                vision = VisionState("on-demand")
                tools = CompanionTools(PhoneCamera(), "Mochi")

                async def script(provider):
                    provider.emit(kind="tool_call", call_id="view", name="vision_route", args={"source": "phone:1"})
                    await provider.wait_results(1)
                    allowed = revoke in ("never", "duplex")
                    self.assertEqual(provider.results[0][2]["ok"], allowed)
                    self.assertEqual(tools.views.default()["source"], "phone:1" if allowed else "pocket")
                    if revoke == "duplex":
                        self.assertIn("phone:1", provider.results[0][2]["image_context"])
                        self.assertEqual(provider.log[:2], ["result:vision_route", "image"])

                provider = (FakeContinuousProvider if revoke == "duplex" else FakeProvider)(end_after(script))
                session = RealtimeSession(
                    config,
                    provider,
                    RecordingBody(config),
                    FakeMic([], end=False),
                    FakeOut(),
                    vision=vision,
                    companion=tools,
                    gate="always",
                    max_minutes=0.1,
                    log=lambda text: None,
                )
                send_picture = session._send_picture

                async def interleaved(image, revision, context="", **options):
                    if "phone:1" in context and revoke == "before":
                        vision.set_enabled(False)
                    sent = await send_picture(image, revision, context, **options)
                    if "phone:1" in context and revoke == "after":
                        vision.set_enabled(False)
                    return sent

                session._send_picture = interleaved
                await asyncio.wait_for(session.run(), 5)

    async def test_image_sources_stay_with_queued_images_and_are_revocable(self):
        with temp_home({**KEYS, "ELEVENLABS_API_KEY": "test-key"}):
            config = Config.load()
            live = OpenAILive(config)
            live._send_json = AsyncMock()
            live._waiting_calls.add("call")
            await live.send_image(JPEG, context="Phone front")
            await live.send_tool_result("call", "vision_look", {"ok": True}, silent=False)
            output = live._send_json.call_args_list[0].args[0]["item"]["output"]
            self.assertEqual(output[1]["text"], "Phone front")
            self.assertEqual(output[2]["type"], "input_image")
            gemini = GeminiLive(config)
            gemini._ready = asyncio.Event()
            gemini._ready.set()
            gemini._ws = AsyncMock()
            await gemini.send_image(JPEG, context="Phone rear")
            context, frame = [json.loads(call.args[0]) for call in gemini._ws.send.call_args_list]
            self.assertEqual(context["clientContent"]["turns"][0]["parts"][0]["text"], "Phone rear")
            self.assertFalse(context["clientContent"]["turnComplete"])
            self.assertEqual(set(frame["realtimeInput"]), {"video"})
            eleven = ElevenLabsAgent(config)
            eleven._send_json = AsyncMock()
            eleven._store = Mock()
            eleven._store.upload.return_value = "image-file"
            eleven._open_calls.add("call")
            await eleven.send_image(JPEG, context="Phone front")
            self.assertEqual(eleven.discard_pending_images(), 1)
            await eleven.send_tool_result("call", "vision_look", {"ok": False}, silent=False)
            self.assertEqual(eleven._send_json.call_count, 1)
            await eleven.send_image(JPEG, context="Pocket")
            messages = [call.args[0] for call in eleven._send_json.call_args_list]
            self.assertEqual(messages[-2]["type"], "contextual_update")
            self.assertIn("Pocket", messages[-2]["text"])
            self.assertEqual(messages[-1]["files"][0]["file_id"], "image-file")
