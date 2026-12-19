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
from .test_realtime import KEYS, FakeAttention, FakeContinuousProvider, FakeMic, FakeOut, FakeProvider, square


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
            ws_live = FakeProvider()
            ws_live.name = "openai-live"
            with self.assertRaisesRegex(ConfigError, "gpt-live-1.2 over --transport webrtc"):
                RealtimeSession(
                    config,
                    ws_live,
                    RecordingBody(config),
                    FakeMic([], end=False),
                    FakeOut(),
                    proactive_vision=True,
                )
            ok_video = FakeProvider()
            ok_video.supports_proactive_video = True
            with self.assertRaisesRegex(ConfigError, "OPTICNERVE_SHARE_IMAGES"):
                RealtimeSession(
                    dataclasses.replace(config, share_images=False),
                    ok_video,
                    RecordingBody(config),
                    FakeMic([], end=False),
                    FakeOut(),
                    proactive_vision=True,
                )
            with self.assertRaisesRegex(ConfigError, "OPTICNERVE_SHARE_IMAGES"):
                RealtimeSession(
                    dataclasses.replace(config, share_images=False),
                    FakeProvider(),
                    RecordingBody(config),
                    FakeMic([], end=False),
                    FakeOut(),
                    vision=VisionState("on-demand"),
                    proactive_vision=False,
                )

    async def test_live_video_provider_observes_while_speaking_and_stops_on_revoke_view_pin_or_rec(self):
        class FakeLiveVideoProvider(FakeProvider):
            supports_proactive_video = True
            observes_while_speaking = True
            renewable = True

            def __init__(self):
                super().__init__()
                self.video_frames = []
                self.video_stops = 0
                self.proactive_video = False
                self.events_order = []

            def fresh(self):
                clone = FakeLiveVideoProvider()
                clone.proactive_video = self.proactive_video
                return clone

            def renewal_ready(self):
                return True

            async def send_video_frame(self, jpeg: bytes, *, allowed=None) -> bool:
                if not self.proactive_video:
                    raise RuntimeError("GPT-Live WebRTC was opened without a live video track")
                if allowed is not None and not allowed():
                    return False
                self.video_frames.append(jpeg)
                return True

            async def stop_video(self) -> None:
                self.video_stops += 1
                self.events_order.append("stop_video")

            async def send_tool_result(self, call_id, name, result, silent):
                self.events_order.append(f"tool_result:{name}")
                await super().send_tool_result(call_id, name, result, silent)

        with (
            temp_home(KEYS),
            patch("opticnerve.realtime.session.OBSERVATION_SECONDS", 0.02),
            patch("opticnerve.realtime.session.PUMP_POLL_SECONDS", 0.01),
            patch("opticnerve.realtime.session.TICK_SECONDS", 0.01),
            patch("opticnerve.realtime.session.RENEW_QUIET_SECONDS", 0.02),
        ):
            config = Config.load()
            camera = PhoneCamera()
            camera.picture = Mock(return_value=JPEG)
            tools = CompanionTools(camera, "Mochi")
            provider = FakeLiveVideoProvider()
            vision = VisionState("on-demand")
            out = FakeOut(speaking=True)
            session = RealtimeSession(
                config,
                provider,
                RecordingBody(config),
                FakeMic([], end=False),
                out,
                vision=vision,
                companion=tools,
                gate="always",
                proactive_vision=True,
                log=lambda line: None,
            )
            running = asyncio.create_task(session.run())
            try:
                async with asyncio.timeout(2):
                    while len(provider.video_frames) < 2:
                        await asyncio.sleep(0.005)
                # Live observations go to send_video_frame even while speaking; backend send_image stays empty.
                self.assertTrue(provider.proactive_video)
                self.assertEqual(provider.images, [])
                # Explicit on-demand image routes to send_image without freezing live video via _visual_reply_pending.
                self.assertTrue(await session._send_picture(b"still-look", vision.revision, "Phone front"))
                self.assertEqual(len(provider.images), 1)
                self.assertFalse(session._visual_reply_pending)
                frames_after_look = len(provider.video_frames)
                async with asyncio.timeout(2):
                    while len(provider.video_frames) <= frames_after_look:
                        await asyncio.sleep(0.005)

                # Tool-driven view switch to FRONT stops live video BEFORE send_tool_result.
                provider.events_order.clear()
                provider.emit(kind="tool_call", call_id="c_front", name="vision_route", args={"source": FRONT["id"]})
                await provider.wait_results(1)
                self.assertTrue(provider.results[0][2]["ok"], provider.results[0])
                self.assertIn("stop_video", provider.events_order)
                self.assertLess(
                    provider.events_order.index("stop_video"), provider.events_order.index("tool_result:vision_route")
                )
                frames_after_front = len(provider.video_frames)
                await asyncio.sleep(0.05)
                self.assertEqual(len(provider.video_frames), frames_after_front)

                # Returning to Pocket resumes live video; PIN challenge pauses it again.
                tools.views.commit({"source": POCKET})
                async with asyncio.timeout(2):
                    while len(provider.video_frames) <= frames_after_front:
                        await asyncio.sleep(0.005)
                stops_before = provider.video_stops
                session._pin_answer_at = 0
                async with asyncio.timeout(2):
                    while provider.video_stops <= stops_before:
                        await asyncio.sleep(0.005)
                session._pin_answer_at = None
                frames_before_revoke = len(provider.video_frames)
                async with asyncio.timeout(2):
                    while len(provider.video_frames) <= frames_before_revoke:
                        await asyncio.sleep(0.005)

                # Revoking vision calls stop_video() immediately under _image_lock.
                stops_before = provider.video_stops
                await session._vision_settings(RealtimeEvent("tool_call", args={"action": "disable"}))
                self.assertGreater(provider.video_stops, stops_before)
            finally:
                session.request_stop()
                await asyncio.wait_for(running, 3)

            # Audio-only REC segment: when REC stops while open, it must NOT crash; it renews with proactive_video=True.
            recording = RecordingState()
            recording.observe(True, time.monotonic())
            rec_provider = FakeLiveVideoProvider()
            rec_mic = FakeMic([], end=False)
            rec_out = FakeOut()
            rec_standby = AsyncMock()
            rec_session = RealtimeSession(
                config,
                rec_provider,
                RecordingBody(config),
                rec_mic,
                rec_out,
                vision=VisionState("on-demand"),
                companion=CompanionTools(camera, "Mochi"),
                proactive_vision=True,
                gate="voice",
                attention=FakeAttention(True, True),
                recording=recording,
                recording_standby=rec_standby,
                next_provider=FakeLiveVideoProvider,
                log=lambda line: None,
            )
            self.assertFalse(rec_provider.proactive_video)
            rec_task = asyncio.create_task(rec_session.run())
            try:
                async with asyncio.timeout(2):
                    while not rec_session.waiting:
                        await asyncio.sleep(0.005)
                rec_session._record_result_generation = recording.generation
                rec_session._record_result_at = time.monotonic()
                self.assertTrue(rec_session.open_now("Handle REC request."))
                async with asyncio.timeout(2):
                    while rec_session._connected_at is None:
                        await asyncio.sleep(0.005)
                self.assertFalse(rec_session.provider.proactive_video)
                # A pending user transcript without a spoken reply (no turn_complete) must not block upgrade.
                rec_provider.emit(kind="transcript", role="user", text="Hold that angle")
                await asyncio.sleep(0.02)
                # Stopping REC while open upgrades via _renew_provider() to live video and preserves the transcript.
                recording.observe(False, time.monotonic() + 1.0)
                async with asyncio.timeout(2):
                    while not (
                        rec_session.provider is not rec_provider
                        and rec_session.provider.proactive_video
                        and len(rec_session.provider.video_frames) >= 1
                    ):
                        await asyncio.sleep(0.01)
                self.assertEqual(rec_session.stats["renewed"], 1)
                rec_standby.assert_not_awaited()
                self.assertIn("Hold that angle", str(rec_session.provider.histories))
                # External REC start while audio is playing wakes _observe_camera immediately and calls stop_video().
                rec_out.speaking_flag = True
                stops_before = rec_session.provider.video_stops
                recording.observe(True, time.monotonic() + 2.0)
                async with asyncio.timeout(1):
                    while rec_session.provider.video_stops <= stops_before:
                        await asyncio.sleep(0.005)
                # Once playback ends, the session exits into recording standby.
                rec_out.speaking_flag = False
                async with asyncio.timeout(1):
                    while rec_standby.await_count == 0:
                        await asyncio.sleep(0.005)
            finally:
                rec_session.request_stop()
                await asyncio.wait_for(rec_task, 3)

            # If REC restarts during old.close() inside renewal, do NOT open a new paid connection; enter standby.
            restarted = RecordingState()
            restarted.observe(True, time.monotonic())
            replacements = []
            standby_reached = asyncio.Event()
            close_triggered = asyncio.Event()

            class AbortOnRecProvider(FakeLiveVideoProvider):
                def fresh(self):
                    clone = AbortOnRecProvider()
                    clone.proactive_video = self.proactive_video
                    replacements.append(clone)
                    return clone

                async def close(self):
                    close_triggered.set()
                    restarted.observe(True, time.monotonic() + 1.5)
                    return await super().close()

            async def standby_hook():
                standby_reached.set()
                abort_session.request_stop()

            abort_first = AbortOnRecProvider()
            abort_session = RealtimeSession(
                config,
                abort_first,
                RecordingBody(config),
                FakeMic([], end=False),
                FakeOut(),
                vision=VisionState("on-demand"),
                companion=CompanionTools(camera, "Mochi"),
                proactive_vision=True,
                gate="voice",
                attention=FakeAttention(True, True),
                recording=restarted,
                recording_standby=standby_hook,
                next_provider=AbortOnRecProvider,
                log=lambda line: None,
            )
            abort_task = asyncio.create_task(abort_session.run())
            try:
                async with asyncio.timeout(2):
                    while not abort_session.waiting:
                        await asyncio.sleep(0.005)
                abort_session._record_result_generation = restarted.generation
                abort_session._record_result_at = time.monotonic()
                self.assertTrue(abort_session.open_now("Handle REC request."))
                async with asyncio.timeout(2):
                    while abort_session._connected_at is None:
                        await asyncio.sleep(0.005)
                restarted.observe(False, time.monotonic() + 1.0)
                await asyncio.wait_for(standby_reached.wait(), 2)
                result = await asyncio.wait_for(abort_task, 2)
                self.assertTrue(close_triggered.is_set())
                self.assertEqual(result["renewed"], 0)
                self.assertEqual(replacements, [])
            finally:
                if not abort_task.done():
                    abort_session.request_stop()
                    await asyncio.wait_for(abort_task, 2)

            # An audio-only segment whose upgrade stays blocked (e.g. pending PIN) still ends on idle_timeout.
            blocked_rec = RecordingState()
            blocked_rec.observe(True, time.monotonic())
            blocked_provider = FakeLiveVideoProvider()
            blocked_standby = AsyncMock()
            blocked_session = RealtimeSession(
                config,
                blocked_provider,
                RecordingBody(config),
                FakeMic([], end=False),
                FakeOut(),
                vision=VisionState("on-demand"),
                companion=CompanionTools(camera, "Mochi"),
                proactive_vision=True,
                gate="voice",
                attention=FakeAttention(True, True),
                recording=blocked_rec,
                recording_standby=blocked_standby,
                next_provider=FakeLiveVideoProvider,
                idle_timeout=0.06,
                log=lambda line: None,
            )
            blocked_task = asyncio.create_task(blocked_session.run())
            try:
                async with asyncio.timeout(2):
                    while not blocked_session.waiting:
                        await asyncio.sleep(0.005)
                self.assertTrue(blocked_session.open_now("Handle REC request."))
                async with asyncio.timeout(2):
                    while blocked_session._connected_at is None:
                        await asyncio.sleep(0.005)
                blocked_session._record_result_generation = blocked_rec.generation
                blocked_session._record_result_at = time.monotonic()
                blocked_session._pin_answer_at = 0
                blocked_rec.observe(False, time.monotonic() + 1.0)
                result = await asyncio.wait_for(blocked_task, 2)
                self.assertEqual(result["reason"], "idle_timeout")
                self.assertEqual(result["renewed"], 0)
                blocked_standby.assert_not_awaited()
            finally:
                if not blocked_task.done():
                    blocked_session.request_stop()
                    await asyncio.wait_for(blocked_task, 2)

            # REC starting while opening context is gathered disables proactive_video before connect().
            toctou_rec = RecordingState()
            toctou_provider = FakeLiveVideoProvider()
            toctou_session = RealtimeSession(
                config,
                toctou_provider,
                RecordingBody(config),
                FakeMic([], end=False),
                FakeOut(),
                vision=VisionState("on-demand"),
                companion=CompanionTools(camera, "Mochi"),
                proactive_vision=True,
                gate="voice",
                attention=FakeAttention(True, True),
                recording=toctou_rec,
                recording_standby=AsyncMock(),
                next_provider=FakeLiveVideoProvider,
                log=lambda line: None,
            )
            orig_opening = toctou_session._opening_context

            def rec_starts_during_opening():
                toctou_rec.observe(True, time.monotonic())
                return orig_opening()

            toctou_session._opening_context = rec_starts_during_opening
            toctou_task = asyncio.create_task(toctou_session.run())
            try:
                async with asyncio.timeout(2):
                    while not toctou_session.waiting:
                        await asyncio.sleep(0.005)
                self.assertTrue(toctou_session.open_now("Open before REC"))
                async with asyncio.timeout(2):
                    while not toctou_provider.connected:
                        await asyncio.sleep(0.005)
                self.assertFalse(toctou_provider.proactive_video)
            finally:
                toctou_session.request_stop()
                await asyncio.wait_for(toctou_task, 2)

            # REC restarting DURING replacement.connect() inside renewal cancels connect() and enters standby cleanly.
            mid_rec = RecordingState()
            mid_rec.observe(True, time.monotonic())
            mid_replacements = []
            mid_connect_started = asyncio.Event()
            mid_connect_cancelled = asyncio.Event()
            mid_standby = asyncio.Event()

            class MidConnectAbortProvider(FakeLiveVideoProvider):
                def __init__(self):
                    super().__init__()
                    self.final_usage = None

                def fresh(self):
                    clone = MidConnectAbortProvider()
                    clone.proactive_video = self.proactive_video
                    clone.final_usage = {"voice_seconds": 3.0}
                    mid_replacements.append(clone)
                    return clone

                async def close(self):
                    await super().close()
                    return self.final_usage

                async def connect(self, instructions, tools, history=()):
                    if self in mid_replacements:
                        mid_connect_started.set()
                        try:
                            await asyncio.sleep(10)
                        except asyncio.CancelledError:
                            mid_connect_cancelled.set()
                            raise
                    await super().connect(instructions, tools, history)

            async def mid_standby_hook():
                mid_standby.set()
                mid_session.request_stop()

            mid_first = MidConnectAbortProvider()
            mid_session = RealtimeSession(
                config,
                mid_first,
                RecordingBody(config),
                FakeMic([], end=False),
                FakeOut(),
                vision=VisionState("on-demand"),
                companion=CompanionTools(camera, "Mochi"),
                proactive_vision=True,
                gate="voice",
                attention=FakeAttention(True, True),
                recording=mid_rec,
                recording_standby=mid_standby_hook,
                next_provider=MidConnectAbortProvider,
                log=lambda line: None,
            )
            mid_task = asyncio.create_task(mid_session.run())
            try:
                async with asyncio.timeout(2):
                    while not mid_session.waiting:
                        await asyncio.sleep(0.005)
                self.assertTrue(mid_session.open_now("Handle REC request."))
                async with asyncio.timeout(2):
                    while mid_session._connected_at is None:
                        await asyncio.sleep(0.005)
                mid_session._record_result_generation = mid_rec.generation
                mid_session._record_result_at = time.monotonic()
                mid_rec.observe(False, time.monotonic() + 1.0)
                await asyncio.wait_for(mid_connect_started.wait(), 2)
                mid_rec.observe(True, time.monotonic() + 2.0)
                await asyncio.wait_for(mid_standby.wait(), 2)
                result = await asyncio.wait_for(mid_task, 2)
                self.assertTrue(mid_connect_cancelled.is_set())
                self.assertEqual(len(mid_replacements), 1)
                self.assertTrue(mid_replacements[0].closed)
                self.assertEqual(result["renewed"], 0)
                self.assertEqual(result["usage"]["sum"].get("voice_seconds"), 3.0)
            finally:
                if not mid_task.done():
                    mid_session.request_stop()
                    await asyncio.wait_for(mid_task, 2)

            # REC restarting during _continuation_state on post-REC auto-reopen must NOT connect or raise TypeError.
            reopen_rec = RecordingState()
            reopen_rec.observe(True, time.monotonic())
            reopen_providers = []
            reopen_standby_count = [0]
            reopen_second_standby = asyncio.Event()
            reopen_mic = FakeMic([], end=False)

            def make_reopen_provider():
                p = FakeLiveVideoProvider()
                reopen_providers.append(p)
                return p

            async def reopen_standby_hook():
                reopen_standby_count[0] += 1
                if reopen_standby_count[0] == 1:
                    reopen_rec.observe(False, time.monotonic() + 1.0)
                    reopen_mic.queue.put((time.monotonic() + 1.1, bytes(640), 0.0))
                else:
                    reopen_second_standby.set()
                    reopen_session.request_stop()

            reopen_first = make_reopen_provider()
            reopen_session = RealtimeSession(
                config,
                reopen_first,
                RecordingBody(config),
                reopen_mic,
                FakeOut(),
                vision=VisionState("on-demand"),
                companion=CompanionTools(camera, "Mochi"),
                proactive_vision=True,
                gate="voice",
                attention=FakeAttention(True, True),
                recording=reopen_rec,
                recording_standby=reopen_standby_hook,
                next_provider=make_reopen_provider,
                log=lambda line: None,
            )
            orig_cont = reopen_session._continuation_state

            def rec_restarts_during_continuation():
                reopen_rec.observe(True, time.monotonic() + 2.0)
                return orig_cont()

            reopen_session._continuation_state = rec_restarts_during_continuation
            reopen_task = asyncio.create_task(reopen_session.run())
            try:
                async with asyncio.timeout(2):
                    while not reopen_session.waiting:
                        await asyncio.sleep(0.005)
                self.assertTrue(reopen_session.open_now("Open before REC standby"))
                await asyncio.wait_for(reopen_second_standby.wait(), 2)
                await asyncio.wait_for(reopen_task, 2)
                self.assertGreaterEqual(len(reopen_providers), 2)
                self.assertFalse(reopen_providers[1].connected)
            finally:
                if not reopen_task.done():
                    reopen_session.request_stop()
                    await asyncio.wait_for(reopen_task, 2)

            # An ABA REC cycle (start then stop) during an in-flight camera_picture drops the stale frame.
            aba_rec = RecordingState()
            aba_rec.observe(False, time.monotonic())
            aba_entered, aba_release = threading.Event(), threading.Event()
            aba_camera = PhoneCamera()
            aba_calls = [0]

            def slow_aba_picture():
                aba_calls[0] += 1
                if aba_calls[0] == 1:
                    aba_entered.set()
                    aba_release.wait(2)
                return JPEG

            aba_camera.picture = slow_aba_picture
            aba_provider = FakeLiveVideoProvider()
            aba_session = RealtimeSession(
                config,
                aba_provider,
                RecordingBody(config),
                FakeMic([], end=False),
                FakeOut(),
                vision=VisionState("on-demand"),
                companion=CompanionTools(aba_camera, "Mochi"),
                proactive_vision=True,
                gate="voice",
                attention=FakeAttention(True, True),
                recording=aba_rec,
                recording_standby=AsyncMock(),
                next_provider=FakeLiveVideoProvider,
                log=lambda line: None,
            )
            aba_task = asyncio.create_task(aba_session.run())
            try:
                async with asyncio.timeout(2):
                    while not aba_session.waiting:
                        await asyncio.sleep(0.005)
                self.assertTrue(aba_session.open_now("Open for ABA test"))
                self.assertTrue(await asyncio.to_thread(aba_entered.wait, 2))
                aba_rec.observe(True, time.monotonic() + 1.0)
                aba_rec.observe(False, time.monotonic() + 2.0)
                aba_release.set()
                await asyncio.sleep(0.04)
                # The first capture spanned the REC cycle and must be dropped; only post-REC captures can be sent.
                self.assertLess(len(aba_provider.video_frames), aba_calls[0])
            finally:
                aba_release.set()
                aba_session.request_stop()
                await asyncio.wait_for(aba_task, 2)

            # First segment aborting on REC before connect must NOT flip continuing=True; first real connect opens fresh.
            first_rec = RecordingState()
            first_rec.observe(False, time.monotonic())
            first_providers = []
            first_mic = FakeMic([], end=False)
            first_standby_done = asyncio.Event()

            def make_first_provider():
                p = FakeLiveVideoProvider()
                first_providers.append(p)
                return p

            async def first_standby_hook():
                first_rec.observe(False, time.monotonic() + 2.0)
                first_standby_done.set()

            first_session = RealtimeSession(
                config,
                make_first_provider(),
                RecordingBody(config),
                first_mic,
                FakeOut(),
                vision=VisionState("on-demand"),
                companion=CompanionTools(camera, "Mochi"),
                proactive_vision=True,
                gate="voice",
                attention=FakeAttention(True, True),
                recording=first_rec,
                recording_standby=first_standby_hook,
                next_provider=make_first_provider,
                log=lambda line: None,
            )
            orig_first_opening = first_session._opening_context
            opening_calls = [0]

            def abort_first_opening():
                opening_calls[0] += 1
                if opening_calls[0] == 1:
                    first_rec.observe(True, time.monotonic() + 1.0)
                return orig_first_opening()

            first_session._opening_context = abort_first_opening
            first_task = asyncio.create_task(first_session.run())
            try:
                async with asyncio.timeout(2):
                    while not first_session.waiting:
                        await asyncio.sleep(0.005)
                # Voice triggers segment 1 (without open_now), which aborts during _opening_context when REC starts.
                now = time.monotonic() + 0.05
                for i in range(10):
                    first_mic.queue.put((now + i * 0.1, bytes(3200), 0.0))
                for i in range(20):
                    first_mic.queue.put((now + (10 + i) * 0.1, square(0.15, 100, 16000), 0.15))
                await asyncio.wait_for(first_standby_done.wait(), 2)
                self.assertFalse(first_providers[0].connected)
                # Once REC stops, a new voice connects as the real FIRST conversation (continuing=False, no continuation note).
                later = time.monotonic() + 3.0
                for i in range(10):
                    first_mic.queue.put((later + i * 0.1, bytes(3200), 0.0))
                for i in range(20):
                    first_mic.queue.put((later + (10 + i) * 0.1, square(0.15, 100, 16000), 0.15))
                async with asyncio.timeout(2):
                    while len(first_providers) < 2 or not first_providers[1].connected:
                        await asyncio.sleep(0.01)
                self.assertEqual(opening_calls[0], 2)
                self.assertNotIn("continuing the same conversation", first_providers[1].connected[0][0])
                self.assertTrue(first_session.conversation_id)
            finally:
                first_session.request_stop()
                await asyncio.wait_for(first_task, 2)

            # Renewable live-video provider with phone view selected must NOT negotiate proactive_video until back on Pocket.
            phone_tools = CompanionTools(camera, "Mochi")
            phone_tools.views.commit({"source": FRONT})
            phone_provider = FakeLiveVideoProvider()
            phone_session = RealtimeSession(
                config,
                phone_provider,
                RecordingBody(config),
                FakeMic([], end=False),
                FakeOut(),
                vision=VisionState("on-demand"),
                companion=phone_tools,
                proactive_vision=True,
                gate="always",
                log=lambda line: None,
            )
            self.assertFalse(phone_provider.proactive_video)
            phone_task = asyncio.create_task(phone_session.run())
            try:
                async with asyncio.timeout(2):
                    while not phone_provider.connected:
                        await asyncio.sleep(0.005)
                self.assertFalse(phone_provider.proactive_video)
                phone_tools.views.commit({"source": POCKET})
                async with asyncio.timeout(2):
                    while not (phone_session.provider is not phone_provider and phone_session.provider.proactive_video):
                        await asyncio.sleep(0.01)
            finally:
                phone_session.request_stop()
                await asyncio.wait_for(phone_task, 2)

            # _first_look() spanning a REC ABA cycle drops the stale image even within a single monotonic clock tick.
            with patch("opticnerve.companion.recording_voice.time.monotonic", return_value=100.0):
                fl_rec = RecordingState()
                fl_rec.observe(False, 100.0)
                fl_provider = FakeLiveVideoProvider()
                fl_camera = PhoneCamera()

                def aba_first_look_picture():
                    fl_rec.observe(True, 101.0)
                    fl_rec.observe(False, 102.0)
                    return JPEG

                fl_camera.picture = aba_first_look_picture
                fl_session = RealtimeSession(
                    config,
                    fl_provider,
                    RecordingBody(config),
                    FakeMic([], end=False),
                    FakeOut(),
                    vision=VisionState("on-demand"),
                    companion=CompanionTools(fl_camera, "Mochi"),
                    proactive_vision=False,
                    gate="voice",
                    attention=FakeAttention(True, True),
                    recording=fl_rec,
                    recording_standby=AsyncMock(),
                    next_provider=FakeLiveVideoProvider,
                    log=lambda line: None,
                )
                await fl_session._first_look()
                self.assertEqual(fl_provider.images, [])
                self.assertEqual(fl_rec.changed_at, 100.0)
                self.assertEqual(fl_rec.generation, 3)

            # _first_look() is also blocked while a PIN prompt is active or if the camera view changed mid-capture.
            pin_provider = FakeLiveVideoProvider()
            pin_tools = CompanionTools(camera, "Mochi")
            pin_session = RealtimeSession(
                config,
                pin_provider,
                RecordingBody(config),
                FakeMic([], end=False),
                FakeOut(),
                vision=VisionState("on-demand"),
                companion=pin_tools,
                proactive_vision=False,
                gate="always",
                log=lambda line: None,
            )
            pin_session._pin_answer_at = 0
            camera.picture = Mock(return_value=JPEG)
            await pin_session._first_look()
            camera.picture.assert_not_called()
            self.assertEqual(pin_provider.images, [])
            pin_session._pin_answer_at = None

            # If a PIN prompt begins while find_person runs (and returns no image), _first_look must not capture look.
            from opticnerve.realtime.tools import ToolOutcome

            def trigger_pin_during_find(name, args, revision):
                pin_session._pin_answer_at = 0
                return ToolOutcome({"found": False})

            with patch.object(pin_session, "_run_head_tool", side_effect=trigger_pin_during_find):
                await pin_session._first_look(find=True)
            camera.picture.assert_not_called()
            self.assertEqual(pin_provider.images, [])
            pin_session._pin_answer_at = None

            def switch_view_during_capture():
                outcome = pin_tools.run("vision_route", {"source": FRONT["id"]}, vision="on-demand", check_vision=lambda: None)
                outcome.image_commit()
                return JPEG

            camera.picture = switch_view_during_capture
            await pin_session._first_look()
            self.assertEqual(pin_tools.views.revision(), 1)
            self.assertEqual(pin_provider.images, [])
            camera.picture = Mock(return_value=JPEG)

            # LiveProtocol.send_background_image re-checks authorization before attaching queued automatic images.
            from opticnerve.realtime.openai_live import OpenAILive

            live_provider = OpenAILive(dataclasses.replace(config, openai_api_key="o-test"))
            sent_json = []

            async def capture_json(message):
                sent_json.append(message)

            live_provider._send_json = capture_json
            live_provider._waiting_calls.add("call-1")
            bg_allowed = [True]
            await live_provider.send_background_image(JPEG, context="Opening view", allowed=lambda: bg_allowed[0])
            bg_allowed[0] = False
            await live_provider.send_tool_result("call-1", "camera_status", {"ok": True}, False)
            out_item = next(m["item"] for m in sent_json if m.get("type") == "response.item.create")
            self.assertIsInstance(out_item["output"], str)
            self.assertNotIn("input_image", out_item["output"])
            # Explicit tool images (send_image, allowed=None) still attach cleanly.
            sent_json.clear()
            live_provider._waiting_calls.add("call-2")
            await live_provider.send_image(JPEG, context="Requested tracking view")
            await live_provider.send_tool_result("call-2", "camera_tracking_view", {"ok": True}, False)
            out_item2 = next(m["item"] for m in sent_json if m.get("type") == "response.item.create")
            self.assertIsInstance(out_item2["output"], list)
            self.assertEqual([part["type"] for part in out_item2["output"]], ["input_text", "input_text", "input_image"])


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
