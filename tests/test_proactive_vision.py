import asyncio
import dataclasses
import threading
import time
from unittest.mock import AsyncMock, Mock, patch

from opticnerve.body import RecordingBody
from opticnerve.companion.recording_voice import RecordingState
from opticnerve.companion.tools import CompanionTools
from opticnerve.companion.views import POCKET
from opticnerve.companion.voice_confirmation import VoiceCommandPolicy
from opticnerve.config import Config
from opticnerve.errors import ConfigError
from opticnerve.realtime import RealtimeEvent, VisionState
from opticnerve.realtime.gemini import GeminiLive
from opticnerve.realtime.gemini_duplex import GeminiLiveDuplex
from opticnerve.realtime.session import RealtimeSession

from .helpers import AsyncTestCase, phone_audio_state, temp_home
from .test_companion import JPEG
from .test_companion_settings import SettingsCamera
from .test_companion_views import FRONT, PhoneCamera
from .test_realtime import KEYS, FakeAttention, FakeContinuousProvider, FakeMic, FakeOut, FakeProvider


class CoachingTests(AsyncTestCase):
    async def asyncSetUp(self):
        self.enterContext(temp_home(KEYS))
        self.enterContext(patch("opticnerve.realtime.session.OBSERVATION_SECONDS", 0.02))
        self.enterContext(patch("opticnerve.realtime.session.PUMP_POLL_SECONDS", 0.01))
        self.enterContext(patch("opticnerve.realtime.session.TICK_SECONDS", 0.01))
        self.config = Config.load()
        self.camera = PhoneCamera()
        self.camera.picture = Mock(return_value=JPEG)
        self.tools = CompanionTools(self.camera, "Mochi")
        self.provider = FakeProvider()
        self.provider.supports_proactive_video = True
        self.vision = VisionState("on-demand")

    async def wait_for(self, condition):
        async with asyncio.timeout(2):
            while not condition():
                await asyncio.sleep(0.005)

    async def start(self, **options):
        self.session = RealtimeSession(
            self.config,
            self.provider,
            RecordingBody(self.config),
            FakeMic([], end=False),
            FakeOut(),
            vision=self.vision,
            companion=self.tools,
            gate="always",
            proactive_vision=True,
            log=lambda line: None,
            **options,
        )
        self.running = asyncio.create_task(self.session.run())
        self.addAsyncCleanup(self.stop)
        await self.wait_for(lambda: self.session._connected_at is not None)

    async def stop(self):
        if not self.running.done():
            self.session.request_stop()
            await asyncio.wait_for(self.running, 3)

    async def test_background_observation_keeps_a_quiet_coaching_session_active(self):
        await self.start(idle_timeout=0.03)
        await self.wait_for(lambda: len(self.provider.images) >= 3)
        self.assertTrue(self.provider.proactive_video)
        self.assertFalse(self.running.done())  # Quiet coaching remains active, within the session budget.

    async def test_revocation_and_phone_glances_keep_existing_controls(self):
        self.provider = FakeContinuousProvider()
        self.provider.supports_proactive_video = True
        await self.start()
        self.session.out.speaking_flag = True
        await self.session._on_event(RealtimeEvent("interaction_active"))
        before = len(self.provider.images)
        await self.wait_for(lambda: len(self.provider.images) >= before + 2)
        await self.session._vision_settings(RealtimeEvent("tool_call", args={"action": "disable"}))
        before = len(self.provider.images)
        await asyncio.sleep(0.06)
        self.assertEqual(len(self.provider.images), before)
        await self.session._vision_settings(RealtimeEvent("tool_call", args={"action": "enable"}))
        await self.wait_for(lambda: len(self.provider.images) > before)
        self.tools.views.commit({"source": FRONT, "zoom": 1})
        before = len(self.provider.images)
        await asyncio.sleep(0.06)
        self.assertEqual(len(self.provider.images), before)
        self.tools.views.commit({"source": POCKET})
        await self.wait_for(lambda: len(self.provider.images) > before)
        self.tools.run("start_recording", {})
        self.assertTrue(self.camera.recording)
        self.assertEqual(self.camera.actions, [True])
        await self.stop()
        self.assertTrue(self.camera.recording)

    async def test_pending_confirmation_and_tracking_view_are_not_replaced(self):
        self.camera.settings = Mock(return_value=SettingsCamera().settings())
        self.camera.command_audio = Mock(return_value=phone_audio_state())
        self.camera.set_setting = Mock(return_value={"changed": True})
        await self.start()
        await self.wait_for(lambda: bool(self.provider.images))
        pending = self.tools.run("camera_set_setting", {"setting": "white_balance", "value": "6000"}).result
        self.assertTrue(pending["confirmation_required"])
        self.camera.set_setting.assert_not_called()
        before = len(self.provider.images)
        await asyncio.sleep(0.06)
        self.assertEqual(len(self.provider.images), before)
        self.assertEqual(self.tools._approval.identity, pending["request_id"])
        # The existing headset guard still applies when code confirmation is disabled.
        self.tools.command_policy = VoiceCommandPolicy(require_confirmation=False)
        self.camera.command_audio.side_effect = ConfigError("Select a headset microphone and output")
        with self.assertRaisesRegex(ConfigError, "headset"):
            self.tools.run("camera_set_setting", {"setting": "white_balance", "value": "6100"})
        self.camera.set_setting.assert_not_called()
        self.tools._approval = None
        self.tools._view = (JPEG, "selection", time.monotonic())
        await asyncio.sleep(0.06)
        self.assertEqual(len(self.provider.images), before)
        self.assertEqual(self.tools._view[1], "selection")

    async def test_capture_in_flight_is_dropped_when_permission_changes(self):
        entered, release = threading.Event(), threading.Event()

        def capture():
            entered.set()
            if not release.wait(2):
                raise RuntimeError("Test capture was not released")
            return JPEG

        self.camera.picture.side_effect = capture
        try:
            await self.start()
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            await asyncio.sleep(0.06)
            self.assertEqual(self.camera.picture.call_count, 1)
            await self.session._vision_settings(RealtimeEvent("tool_call", args={"action": "disable"}))
            release.set()
            await asyncio.sleep(0.06)
            self.assertEqual(self.provider.images, [])
        finally:
            release.set()

    async def test_on_demand_image_keeps_priority_until_its_response_finishes(self):
        await self.start()
        await self.session._send_picture(b"phone glance", self.vision.revision, "Phone front")
        before = len(self.provider.images)
        await asyncio.sleep(0.06)
        self.assertEqual(len(self.provider.images), before)
        await self.session._on_event(RealtimeEvent("turn_complete"))
        await self.wait_for(lambda: len(self.provider.images) > before)

    async def test_coaching_keeps_time_limit_and_fails_on_camera_loss(self):
        await self.start(max_minutes=0.002, idle_timeout=0.03)
        summary = await asyncio.wait_for(self.running, 2)
        self.assertEqual(summary["reason"], "max_minutes")
        self.assertGreater(summary["proactive_images_sent"], 0)

        self.tools = CompanionTools(self.camera, "Mochi")
        self.provider = FakeProvider()
        self.provider.supports_proactive_video = True
        self.camera.picture.side_effect = RuntimeError("Pocket preview disconnected")
        await self.start()
        with self.assertRaisesRegex(RuntimeError, "Pocket preview disconnected"):
            await asyncio.wait_for(self.running, 2)
        self.assertTrue(self.provider.closed)
        self.assertEqual(self.camera.actions, [])


class GeminiVideoTests(AsyncTestCase):
    async def test_live_one_drops_coaching_when_recording_starts_during_the_frame_wait(self):
        with temp_home(KEYS):
            config = Config.load()
            provider = GeminiLive(config, "gemini-live-1")
            provider._ready = asyncio.Event()
            provider._ready.set()
            provider._send_raw = AsyncMock()
            recording = RecordingState()
            recording.observe(False, time.monotonic())
            session = RealtimeSession(
                config,
                provider,
                RecordingBody(config),
                FakeMic([]),
                FakeOut(),
                vision=VisionState("on-demand"),
                proactive_vision=True,
                gate="voice",
                attention=FakeAttention(True, True),
                recording=recording,
                recording_standby=AsyncMock(),
                next_provider=FakeProvider,
                log=lambda line: None,
            )
            async with provider._image_send_lock:
                pending = asyncio.create_task(
                    session._send_picture(JPEG, session.vision.revision, await_reply=False, observation=0)
                )
                await asyncio.sleep(0)
                recording.observe(True, time.monotonic())
            self.assertFalse(await pending)

            recording.observe(False, time.monotonic())
            sending_context = asyncio.Event()
            release = asyncio.Event()

            async def send_context(text):
                sending_context.set()
                await release.wait()

            provider.send_context = send_context
            pending = asyncio.create_task(
                session._send_picture(JPEG, session.vision.revision, "Pocket", await_reply=False, observation=0)
            )
            await asyncio.wait_for(sending_context.wait(), 1)
            recording.observe(True, time.monotonic())
            release.set()
            self.assertFalse(await pending)
            provider._send_raw.assert_not_awaited()
            self.assertTrue(await session._send_picture(JPEG, session.vision.revision))
            provider._send_raw.assert_awaited_once()

    async def test_duplex_rechecks_permission_after_waiting_for_the_frame_slot(self):
        with temp_home(KEYS):
            config = Config.load()
            provider = GeminiLiveDuplex(config)
            provider._send_raw = AsyncMock()
            provider._ready = asyncio.Event()
            session = RealtimeSession(
                config,
                provider,
                RecordingBody(config),
                FakeMic([]),
                FakeOut(),
                vision=VisionState("on-demand"),
                log=lambda line: None,
            )
            pending = asyncio.create_task(session._send_picture(JPEG, session.vision.revision))
            await asyncio.sleep(0)
            self.assertFalse(pending.done())
            await asyncio.wait_for(session._vision_settings(RealtimeEvent("tool_call", args={"action": "disable"})), 0.5)
            provider._ready.set()
            self.assertFalse(await pending)
            async with provider.image_slot() as send:
                provider._ready.clear()
                with self.assertRaisesRegex(RuntimeError, "disconnected"):
                    await send(JPEG)
            provider._send_raw.assert_not_awaited()

    async def test_concurrent_glances_obey_one_frame_per_second(self):
        with temp_home(KEYS):
            provider = GeminiLive(Config.load())
        clock = [100.0]
        orig_sleep = asyncio.sleep
        frames = []

        async def fake_sleep(seconds):
            clock[0] += seconds
            await orig_sleep(0)

        async def send(message):
            if "video" in message.get("realtimeInput", {}):
                frames.append(clock[0])

        provider._ready = asyncio.Event()
        provider._ready.set()
        provider.send_context = AsyncMock()
        provider._send_raw = AsyncMock(side_effect=send)
        with (
            patch("opticnerve.realtime.gemini.time.monotonic", side_effect=lambda: clock[0]),
            patch("opticnerve.realtime.gemini.asyncio.sleep", side_effect=fake_sleep),
        ):
            await asyncio.gather(provider.send_image(JPEG), provider.send_image(JPEG, context="Phone front"))
        self.assertEqual(len(frames), 2)
        self.assertGreaterEqual(frames[1] - frames[0], 0.99)

    async def test_unsupported_provider_or_thinking_fails_before_connection(self):
        with temp_home(KEYS):
            config = Config.load()
            with self.assertRaisesRegex(ConfigError, "fast mode"):
                GeminiLive(dataclasses.replace(config, realtime_thinking="high"))
            with self.assertRaisesRegex(ConfigError, "Gemini 4 Live"):
                RealtimeSession(
                    config,
                    FakeProvider(),
                    RecordingBody(config),
                    FakeMic([], end=False),
                    FakeOut(),
                    companion=CompanionTools(PhoneCamera(), "Mochi"),
                    proactive_vision=True,
                )


class CameraObservationTests(AsyncTestCase):
    async def asyncSetUp(self):
        self.enterContext(temp_home(KEYS))
        self.enterContext(patch("opticnerve.realtime.session.OBSERVATION_SECONDS", 0.02))
        self.enterContext(patch("opticnerve.realtime.session.PUMP_POLL_SECONDS", 0.01))
        self.enterContext(patch("opticnerve.realtime.session.TICK_SECONDS", 0.01))
        self.config = dataclasses.replace(Config.load(), camera_profile="living-room", room="Living room")
        self.picture = Mock(return_value=JPEG)
        self.provider = FakeProvider()
        self.provider.supports_proactive_video = True
        self.vision = VisionState("on-demand")
        self.out = FakeOut()
        self.body = RecordingBody(self.config)

    async def wait_for(self, condition):
        async with asyncio.timeout(2):
            while not condition():
                await asyncio.sleep(0.005)

    def start(self, **options):
        self.session = RealtimeSession(
            self.config,
            self.provider,
            self.body,
            FakeMic([], end=False),
            self.out,
            vision=self.vision,
            proactive_vision=True,
            picture=self.picture,
            snapshot_fn=Mock(side_effect=AssertionError("Must reuse the body's video stream")),
            log=lambda line: None,
            **options,
        )
        self.running = asyncio.create_task(self.session.run())
        self.addAsyncCleanup(self.stop)

    async def stop(self):
        if not self.running.done():
            self.session.request_stop()
            await asyncio.wait_for(self.running, 3)

    async def test_c210_observes_only_after_conversation_opens_and_uses_existing_speaker(self):
        self.start(gate="voice", name_only=True)
        await self.wait_for(lambda: self.session.waiting)
        await asyncio.sleep(0.06)
        self.picture.assert_not_called()
        self.assertFalse(self.provider.connected)
        self.assertTrue(self.session.open_now("You were called by name."))
        await self.wait_for(lambda: bool(self.provider.images))
        # An opening image may not trigger a reply (or the greeting finished before the image arrived).
        await self.wait_for(lambda: self.session.stats["proactive_images_sent"] >= 2)
        instructions = self.provider.connected[0][0]
        self.assertIn("Proactive vision is enabled", instructions)
        self.assertNotIn("Pocket visual coaching", instructions)
        self.assertNotIn("Once they have what they asked for", instructions)
        self.provider.emit(kind="audio", pcm=bytes(480), rate=24000, turn="observation")
        await self.wait_for(lambda: bool(self.out.written))
        await self.stop()
        before = len(self.provider.images)
        await asyncio.sleep(0.06)
        self.assertEqual(len(self.provider.images), before)
        self.assertEqual(self.body.actions, [])

    async def test_image_sharing_and_pin_prompt_pause_observations(self):
        self.start(gate="always")
        await self.wait_for(lambda: bool(self.provider.images))
        self.session._pin_answer_at = 0  # An existing owner-PIN request is waiting for its spoken answer.
        before = len(self.provider.images)
        await asyncio.sleep(0.06)
        self.assertEqual(len(self.provider.images), before)
        self.session._pin_answer_at = None
        await self.wait_for(lambda: len(self.provider.images) > before)
        await self.session._vision_settings(RealtimeEvent("tool_call", args={"action": "disable"}))
        before = len(self.provider.images)
        await asyncio.sleep(0.06)
        self.assertEqual(len(self.provider.images), before)
        await self.session._vision_settings(RealtimeEvent("tool_call", args={"action": "enable"}))
        await self.wait_for(lambda: len(self.provider.images) > before)

    async def test_daily_budget_still_ends_a_quiet_observation_session(self):
        self.start(gate="always", max_minutes=1, daily_budget_minutes=0.002, idle_timeout=0.03)
        summary = await asyncio.wait_for(self.running, 2)
        self.assertEqual(summary["reason"], "daily_budget")
        self.assertGreater(summary["proactive_images_sent"], 0)
