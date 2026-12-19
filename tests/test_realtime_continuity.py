import asyncio
import dataclasses
import time
import unittest
from unittest.mock import AsyncMock, patch

from opticnerve.body import RecordingBody
from opticnerve.companion.recording_voice import RecordingState
from opticnerve.companion.tools import CompanionTools
from opticnerve.companion.voice_confirmation import audio_identity
from opticnerve.config import Config
from opticnerve.realtime import VisionState, budget
from opticnerve.realtime import session as session_module
from opticnerve.realtime.continuity import HISTORY_BYTES, recent_history
from opticnerve.realtime.gemini import GeminiLive
from opticnerve.realtime.openai_live import OpenAILive
from opticnerve.realtime.session import RealtimeSession

from .helpers import AsyncTestCase, phone_audio_state, temp_home
from .test_companion_views import PhoneCamera
from .test_realtime import MIC_RATE, FakeAttention, FakeContinuousProvider, FakeMic, FakeOut, FakeProvider, b64, square


class RenewingFake(FakeProvider):
    renewable = True
    seeds_history = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.session_deadline = time.monotonic() + 600
        self.next = None
        self.connecting = None
        self.final_usage = None

    def fresh(self):
        assert self.next is not None
        return self.next

    def renewal_ready(self):
        return self._queue.empty()

    async def connect(self, instructions, tools, history=()):
        if self.connecting:
            await self.connecting()
        await super().connect(instructions, tools, history)

    async def close(self):
        await super().close()
        return self.final_usage


class ContinuityTests(AsyncTestCase):
    async def asyncSetUp(self):
        self.enterContext(temp_home())
        self.enterContext(patch.object(session_module, "RENEW_QUIET_SECONDS", 0.03))
        self.enterContext(patch.object(session_module, "PUMP_POLL_SECONDS", 0.01))
        self.enterContext(patch.object(session_module, "TICK_SECONDS", 0.01))
        self.config = Config.load()
        self.body = RecordingBody(self.config, time_scale=0)
        self.mic, self.out = FakeMic([], end=False), FakeOut()
        self.first, self.second = RenewingFake(), RenewingFake()
        self.first.next = self.second
        self.logs = []

    async def wait_until(self, condition):
        async with asyncio.timeout(4):
            while not condition():
                await asyncio.sleep(0.01)

    def make(self, **kwargs):
        return RealtimeSession(
            self.config,
            self.first,
            self.body,
            self.mic,
            self.out,
            gate="always",
            log=self.logs.append,
            **kwargs,
        )

    async def start(self, session):
        task = asyncio.create_task(session.run())
        self.addAsyncCleanup(self.stop, session, task)
        await self.wait_until(lambda: session._provider_connected)
        return task

    async def stop(self, session, task):
        session.request_stop()
        if not task.done():
            await asyncio.wait_for(task, 3)
        else:
            task.exception()

    async def exercise_camera(self, companion=None):
        session = self.make(companion=companion, vision=VisionState("on-demand"))
        if companion:
            route = session._runner.run("vision_route", {"source": "phone:1", "zoom": 2})
            route.image_commit()
        position = self.body.position()
        task = await self.start(session)
        identity, runner = session.conversation_id, session._runner
        connected = session._connected_at
        self.first.emit(kind="transcript", role="user", text="The next shot is the white horse, in landscape.")
        self.first.emit(kind="transcript", role="assistant", text="Tracking is already active. Keep recording.")
        self.first.emit(kind="turn_complete")
        self.first.emit(kind="usage", usage={"seconds": 3, "input_tokens": 11})
        self.first.final_usage = {"seconds": 4}
        buffered = square(0.1, 20, MIC_RATE)

        async def new_connection():
            self.mic.queue.put((time.monotonic(), buffered, 0.1))
            await asyncio.sleep(0.08)

        self.second.connecting = new_connection
        self.first.session_deadline = time.monotonic() + 1
        await self.wait_until(lambda: session.stats["renewed"] == 1 and self.second.audio)
        self.assertEqual(self.second.audio[0], buffered)
        self.assertEqual(session.conversation_id, identity)
        self.assertIs(session._runner, runner)
        self.assertEqual(session._connected_at, connected)
        self.assertEqual(self.body.position(), position)
        self.assertEqual(self.out.started, 1)
        self.assertEqual(self.out.cleared, 0)
        self.assertIn("white horse", str(self.second.histories))
        self.assertIn("conversation_history", self.second.connected[0][1])
        self.assertFalse(task.done())
        self.assertEqual(budget.load_usage()[budget.today()]["sessions"], 1)
        if companion:
            self.assertFalse(companion._closed)
            self.assertEqual(companion.views.default(), {"source": "phone:1", "zoom": 2})
            self.assertTrue(companion.camera.recording)
            self.assertIs(companion._subject, self.subject)
            self.assertEqual(companion._authorized_until, self.auth_deadline)
            self.assertEqual(companion.camera.actions, [])
            with patch("opticnerve.companion.tools.time.monotonic", return_value=self.auth_deadline + 1):
                self.assertEqual(companion.continuation_state()["authorization_remaining_seconds"], 0)
                self.assertEqual(companion._authorized_until, self.auth_deadline)
        self.second.emit(kind="usage", usage={"seconds": 2, "input_tokens": 7})
        self.second.final_usage = {"seconds": 3}
        await self.wait_until(lambda: session.stats["usage"]["sum"].get("input_tokens") == 18)
        session.request_stop()
        result = await asyncio.wait_for(task, 3)
        self.assertEqual(result["usage"]["sum"], {"seconds": 7, "input_tokens": 18})

    async def test_c210_keeps_body_conversation_and_usage_across_provider_sessions(self):
        await self.exercise_camera()

    async def test_pocket_keeps_recording_subject_phone_view_and_authorization_deadline(self):
        camera = PhoneCamera()
        camera.recording = True
        companion = CompanionTools(camera, "Mochi")
        companion.audio_routes = phone_audio_state()
        companion._authorized_audio = audio_identity(companion.audio_routes)
        self.auth_deadline = companion._authorized_until = time.monotonic() + 300
        self.subject = companion._subject = object()
        await self.exercise_camera(companion)

    async def test_speaking_and_pending_tools_delay_renewal(self):
        session = self.make()
        await self.start(session)
        self.first.session_deadline = time.monotonic() + 10
        self.out.speaking_flag = True
        blocker = asyncio.Event()
        session._start_background(blocker.wait())
        await asyncio.sleep(0.08)
        self.assertFalse(self.first.closed)
        self.out.speaking_flag = False
        await asyncio.sleep(0.08)
        self.assertFalse(self.first.closed)
        blocker.set()
        await self.wait_until(lambda: session.stats["renewed"] == 1)

    async def test_pending_confirmation_finishes_or_expires_before_renewal(self):
        companion = CompanionTools(PhoneCamera(), "Mochi", audio_routes=phone_audio_state())
        companion._approval = companion._new_request("follow the horse", companion.audio_routes)
        request = companion._approval
        session = self.make(companion=companion)
        await self.start(session)
        self.first.session_deadline = time.monotonic() + 10
        await asyncio.sleep(0.08)
        self.assertFalse(self.first.closed)
        self.assertIs(companion._approval, request)
        request.deadline = time.monotonic() - 1
        await self.wait_until(lambda: session.stats["renewed"] == 1)
        self.assertIsNone(companion._approval)

    async def test_renewal_failure_is_reported_without_retry_or_reset(self):
        async def fail():
            raise RuntimeError("Provider rejected renewal")

        self.second.connecting = fail
        session = self.make()
        task = await self.start(session)
        self.first.session_deadline = time.monotonic() + 1
        with self.assertRaisesRegex(RuntimeError, "Provider rejected renewal"):
            await asyncio.wait_for(task, 3)
        self.assertTrue(self.second.closed)
        self.assertEqual(session.stats["renewed"], 0)

    async def test_configured_limit_is_not_extended_by_renewal(self):
        session = self.make(max_minutes=0.005)
        task = await self.start(session)
        # The provider's session ends before the conversation's limit, however late the test gets here.
        self.first.session_deadline = session._connected_at + 0.1
        result = await asyncio.wait_for(task, 3)
        self.assertEqual(result["reason"], "max_minutes")
        self.assertEqual(result["renewed"], 1)

    async def test_historical_actions_need_fresh_microphone_speech(self):
        self.first.supports_images = False
        session = self.make()
        await self.start(session)
        self.first.session_deadline = time.monotonic() + 1
        await self.wait_until(lambda: session.stats["renewed"] == 1)
        self.assertFalse(self.second.supports_images)
        self.assertNotIn("look", self.second.connected[0][1])
        self.second.emit(kind="tool_call", call_id="old", name="end_conversation", args={})
        await self.second.wait_results(1)
        self.assertFalse(self.second.results[0][2]["ok"])
        self.second.emit(kind="transcript", role="user", text="A transcript without fresh microphone audio")
        await asyncio.sleep(0.02)
        self.assertTrue(session._fresh_voice_required)
        self.mic.queue.put((time.monotonic(), square(0.0001, 20, MIC_RATE), 0.0001))
        self.mic.queue.put((time.monotonic(), square(0.1, 20, MIC_RATE), 0.1))
        await self.wait_until(lambda: session._fresh_voice_heard)
        self.second.emit(kind="transcript", role="user", text="Continue, please")
        await self.wait_until(lambda: not session._fresh_voice_required)

    async def test_native_resume_does_not_execute_the_same_action_twice(self):
        self.first._resumable = True
        session = self.make()
        await self.start(session)
        self.first.emit(kind="tool_call", call_id="once", name="look", args={})
        await self.first.wait_results(1)
        self.first.emit(kind="interaction_active")
        self.first.emit(kind="interrupted")
        self.first.emit(kind="go_away", time_left=10)
        self.first.emit(kind="tool_call", call_id="once", name="look", args={})
        await self.first.wait_results(2)
        self.assertEqual(len(session.stats["tool_calls"]), 1)
        self.assertEqual(self.first.resumes, 1)
        await asyncio.sleep(0.08)
        self.assertFalse(session._renewal_ready(), "A native resume keeps the unfinished interaction")
        self.first.emit(kind="turn_complete")
        await self.wait_until(session._renewal_ready)

    async def test_duplex_counts_only_connected_time_and_keeps_usage_on_failed_close(self):
        now = 100.0
        self.first = FakeContinuousProvider(resumable=True)
        session = self.make(clock=lambda: now)
        task = await self.start(session)
        now += 2

        async def rotate():
            nonlocal now
            now += 8
            await asyncio.sleep(0.03)  # The budget timer runs during the gap.
            self.first._resumable = False

        self.first.resume = rotate
        self.first.emit(kind="usage", usage={"total_audio_seconds": 2})
        async with session._provider_lock:  # A microphone write may be waiting for the new socket.
            self.first.emit(kind="go_away")
            await self.wait_until(lambda: session.stats["resumed"] == 1)
        now += 3
        self.first.cumulative_usage = {"total_audio_seconds": 5, "total_tokens": 12}
        self.first.close = AsyncMock(side_effect=RuntimeError("Completion failed"))
        session.request_stop()
        with self.assertRaisesRegex(RuntimeError, "Completion failed"):
            await task
        result = session.summary()
        self.assertEqual(result["seconds"], 5)
        self.assertEqual(result["usage"]["sum"], self.first.cumulative_usage)
        self.assertEqual(budget.load_usage()[budget.today()]["sessions"], 1)

    def live_one(self):
        provider = GeminiLive(
            dataclasses.replace(self.config, gemini_api_key="test-key", realtime_thinking="high"), "gemini-live-1"
        )
        provider._send_json = AsyncMock()
        return provider

    async def test_live_one_barge_in_drops_only_the_old_segment_and_keeps_the_whole_goodbye(self):
        provider = self.live_one()
        session = RealtimeSession(self.config, provider, self.body, self.mic, self.out, gate="always", log=self.logs.append)
        session._catalog()

        async def receive(message):
            for event in provider._handle(message):
                await session._on_event(event)

        pcm = square(0.1, rate=provider.output_rate)
        part = {"inlineData": {"mimeType": "audio/pcm", "data": b64(pcm)}}
        audio = {"serverContent": {"modelTurn": {"parts": [part]}}}
        await receive({"serverContent": {"inputTranscription": {"text": "Please check."}}})
        await receive(audio)
        await receive({"serverContent": {"turnComplete": True, "interactionStatus": "IN_PROGRESS"}})
        await session._barge_in()  # Only the playback queue remains. No server interruption.
        await receive({"voiceActivity": {"type": "ACTIVITY_START"}})
        await receive({"serverContent": {"inputTranscription": {"text": "Goodbye."}}})
        await receive(audio)
        self.assertFalse(session._barged)
        await receive({"toolCall": {"functionCalls": [{"id": "end", "name": "end_conversation"}]}})
        await self.wait_until(lambda: not session._tool_tasks)
        self.assertIsNotNone(session._ending_since)
        await receive(audio)
        await receive(
            {"serverContent": {"turnComplete": True, "interactionStatus": "IDLE"}, "usageMetadata": {"thoughtsTokenCount": 37}}
        )
        self.assertEqual(self.out.written, [pcm, pcm, pcm])
        self.assertEqual([text for _, _, text in session.transcript], ["Please check.", "Goodbye."])
        self.assertEqual(session.stats["usage"]["sum"]["thought_tokens"], 37)

    async def test_live_one_progress_keeps_the_request_open_through_a_slow_tool_and_rec_silence(self):
        provider = self.live_one()
        recording = RecordingState()
        now = 100.0
        session = RealtimeSession(
            self.config,
            provider,
            self.body,
            self.mic,
            self.out,
            gate="voice",
            attention=FakeAttention(True, True),
            recording=recording,
            recording_standby=AsyncMock(),
            next_provider=FakeProvider,
            clock=lambda: now,
            idle_timeout=10,
            vision=VisionState("on-demand"),
            proactive_vision=True,
            log=self.logs.append,
        )
        session._catalog()
        session._connected_at = session._charged_until = now

        async def receive(message):
            for event in provider._handle(message):
                await session._on_event(event)

        await receive({"serverContent": {"inputTranscription": {"text": "Disable image sharing."}}})
        progress = {"turnComplete": True, "interactionStatus": "IN_PROGRESS"}
        await receive({"serverContent": {**progress, "outputTranscription": {"text": "Checking."}}})
        self.assertFalse(session._observation_ready())
        recording.observe(True, time.monotonic())
        call = {"id": "off", "name": "vision_settings", "args": {"action": "disable"}}
        async with session._image_lock:
            await receive({"toolCall": {"functionCalls": [call]}})
            await asyncio.sleep(0)
            await receive({"serverContent": {**progress, "outputTranscription": {"text": "Still working."}}})
            provider._send_json.assert_not_awaited()
        await self.wait_until(lambda: not session._tool_tasks)
        self.assertEqual(session.vision.mode, "off")
        reply = {"id": "off", "name": "vision_settings", "response": {"ok": True, "vision": "off"}}
        provider._send_json.assert_awaited_once_with({"toolResponse": {"functionResponses": [reply]}})
        now += 13  # Exceed both REC and idle silence limits with no local tool pending.
        timer = asyncio.create_task(session._timer_loop(60, False))
        self.addCleanup(timer.cancel)
        await asyncio.sleep(0.04)
        self.assertFalse(timer.done())
        self.assertEqual(session.transcript, [])
        await receive(
            {"serverContent": {"outputTranscription": {"text": "Done."}, "turnComplete": True, "interactionStatus": "IDLE"}}
        )
        now += 1.1
        await asyncio.wait_for(timer, 1)
        self.assertFalse(session._ended.is_set())  # REC standby, not an idle timeout.
        self.assertEqual(session.stats["turns"], 1)
        self.assertEqual(
            [text for _, _, text in session.transcript], ["Disable image sharing.", "Checking. Still working. Done."]
        )

    async def test_older_context_remains_searchable_and_pins_are_excluded(self):
        session = self.make()
        session.transcript = [("now", "user", "The horse is named Atlas"), ("now", "user", "My PIN is 543219")]
        session.transcript += [("now", "assistant", "Later conversation " * 100)] * 10
        session.pins_tried = ["543219"]
        recent = recent_history(session._history_lines())
        self.assertLessEqual(sum(len(text.encode("utf-8")) for _, text in recent), HISTORY_BYTES)
        self.assertNotIn("Atlas", str(recent))
        self.assertEqual(session._conversation_history({"query": "Atlas", "offset": 0})["matches"], 1)
        self.assertEqual(session._conversation_history({"query": "543219", "offset": 0})["matches"], 0)


class LiveContinuationTests(unittest.TestCase):
    def test_renewal_waits_for_the_backend_reply_after_a_tool_result(self):
        with temp_home():
            provider = OpenAILive(dataclasses.replace(Config.load(), openai_api_key="test-key"))
        provider._queue = asyncio.Queue()

        async def send(message):
            pass

        provider._send_json = send
        asyncio.run(provider.send_tool_result("c1", "camera_status", {"ok": True}, False))
        self.assertFalse(provider.renewal_ready())
        provider._handle({"type": "response.event", "event": {"type": "response.created", "response": {"id": "r2"}}})
        provider._handle({"type": "response.event", "event": {"type": "response.completed", "response": {"id": "r1"}}})
        self.assertFalse(provider.renewal_ready())
        provider._handle({"type": "response.event", "event": {"type": "response.completed", "response": {"id": "r2"}}})
        self.assertTrue(provider.renewal_ready())
        loud = square(0.1, 40, provider.output_rate)
        provider._audio_events(loud)
        self.assertFalse(provider.renewal_ready())
        provider._audio_events(bytes(provider.output_rate * 2))
        self.assertTrue(provider.renewal_ready())

    def test_deadline_is_read_from_provider_and_history_seeds_voice_and_backend(self):
        with temp_home():
            provider = OpenAILive(dataclasses.replace(Config.load(), openai_api_key="test-key"))
        provider._session_started({"session": {"expires_at": time.time() + 1000}})
        self.assertAlmostEqual(provider.session_deadline - time.monotonic(), 1000, delta=2)
        history = [("user", "Keep following Atlas"), ("assistant", "Tracking is active")]
        config = provider._config("Continue quietly", [], history)
        sent = []

        async def send(message):
            sent.append(message)

        provider._send_json = send
        asyncio.run(provider._seed_backend(history))
        self.assertEqual(config["input"], [message["item"] for message in sent])
        self.assertEqual({message["type"] for message in sent}, {"response.item.create"})
        fresh = provider.fresh()
        self.assertEqual((fresh.model, fresh.voice, fresh.input_rate), (provider.model, provider.voice, provider.input_rate))
        with self.assertRaisesRegex(RuntimeError, "expires_at"):
            provider._session_started({"session": {}})
