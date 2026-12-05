import asyncio
import io
import json
import math
import threading
import time
import unittest
from array import array
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from fractions import Fraction
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from opticnerve import cli
from opticnerve.config import Config
from opticnerve.realtime import create_provider

from .helpers import temp_home
from .test_realtime import KEYS, FakeMic, FakeOut


class TransportSelectionTests(unittest.TestCase):
    def test_invalid_settings_fail_before_devices_open(self):
        for env, args, expected in (
            ({}, ["--provider", "gemini", "--transport", "webrtc"], "--provider openai-live"),
            ({"OPTICNERVE_REALTIME_TRANSPORT": "udp"}, [], "OPTICNERVE_REALTIME_TRANSPORT"),
            ({"OPTICNERVE_REALTIME_STANDBY_SECONDS": "15"}, [], "requires --transport webrtc"),
            (
                {"OPTICNERVE_REALTIME_WAKE_THRESHOLD": ".4"},
                ["--transport", "webrtc"],
                "requires OPTICNERVE_REALTIME_STANDBY_SECONDS",
            ),
            ({"OPTICNERVE_REALTIME_STANDBY_SECONDS": "5.5"}, ["--transport", "webrtc"], "whole number"),
            ({"OPTICNERVE_REALTIME_STANDBY_SECONDS": "61"}, ["--transport", "webrtc"], "5 to 60"),
            (
                {"OPTICNERVE_REALTIME_STANDBY_SECONDS": "5", "OPTICNERVE_REALTIME_WAKE_THRESHOLD": "nan"},
                ["--transport", "webrtc"],
                "0..1",
            ),
        ):
            with self.subTest(env=env, args=args), temp_home(KEYS | env), redirect_stderr(io.StringIO()) as errors:
                with patch("opticnerve.body.AudioStream") as mic:
                    self.assertEqual(cli.main(["realtime", "--provider", "openai-live", *args]), 2)
                    self.assertIn(expected, errors.getvalue())
                    mic.assert_not_called()


@unittest.skipUnless(find_spec("aiortc"), "install the webrtc extra")
class WebRTCTests(unittest.TestCase):
    def setUp(self):
        from pyee import EventEmitter

        from opticnerve.realtime import openai_live_webrtc as rtc

        self.rtc = rtc
        self.enterContext(
            temp_home(KEYS | {"OPTICNERVE_REALTIME_STANDBY_SECONDS": "15", "OPTICNERVE_REALTIME_WAKE_THRESHOLD": "0"})
        )
        self.peer = peer = EventEmitter()
        self.channel = channel = EventEmitter()
        channel.readyState = "open"
        peer.localDescription = SimpleNamespace(sdp="gathered offer")
        peer.createOffer = AsyncMock(return_value=SimpleNamespace(sdp="initial offer"))
        peer.setLocalDescription = AsyncMock()
        peer.addTrack = Mock()
        peer.createDataChannel = Mock(return_value=channel)
        peer.close = AsyncMock()
        self.enterContext(patch.object(rtc, "RTCPeerConnection", return_value=peer))
        self.post = self.enterContext(patch.object(rtc.requests, "post"))
        self.post.return_value.status_code = 201
        self.post.return_value.json.return_value = {"session": {"id": "live-test"}, "transport": {"sdp": "answer"}}

    def emit(self, kind, **fields):
        self.channel.emit("message", json.dumps({"type": kind, **fields}))

    def test_phone_context_does_not_use_an_unsupported_background_update(self):
        provider = create_provider(Config.load(), "openai-live", transport="webrtc")
        self.assertFalse(provider.context_updates)

    def test_cli_handshake_media_standby_and_final_usage(self):
        from av import AudioFrame

        mic = FakeMic([], end=False, rate=24000)
        sink = FakeOut(rate=24000)
        pcm = array("h", [800] * 480).tobytes()
        captured = []

        async def remote_audio():
            frame = AudioFrame(format="s16", layout="stereo", samples=960)
            tone = array("h", (int(8000 * math.sin(i * math.tau / 48)) for i in range(960) for _ in range(2)))
            frame.planes[0].update(tone.tobytes())
            frame.sample_rate, frame.time_base, frame.pts = 48000, Fraction(1, 48000), len(captured) * 960
            captured.append(frame)
            if len(captured) > 3:
                await asyncio.Future()
            return frame

        async def respond():
            track = self.peer.addTrack.call_args.args[0]
            self.emit("session.paused")
            mic.queue.put((0, pcm, 0.03))
            mic.queue.put((0, pcm, 0.03))
            frames = [await track.recv(), await track.recv()]
            for frame in frames:
                self.assertEqual((frame.sample_rate, frame.samples, frame.layout.name), (24000, 480, "mono"))
                self.assertEqual(bytes(frame.planes[0]), pcm)
            self.assertEqual([f.pts for f in frames], [0, 480])
            self.emit("session.resumed")
            self.emit("session.usage.updated", usage={"seconds": 5})
            self.peer.emit("track", SimpleNamespace(kind="audio", recv=remote_audio))
            while not sink.written:
                await asyncio.sleep(0)
            mic.queue.put(None)

        async def answer(description):
            self.assertEqual((description.type, description.sdp), ("answer", "answer"))
            self.peer.createDataChannel.assert_called_once_with("oai-events")
            self.assertFalse(self.channel.send.called)
            self.emit("session.started", session={"id": "live-test", "expires_at": time.time() + 7200})
            self.exchange = asyncio.create_task(asyncio.wait_for(respond(), 3))
            self.exchange.add_done_callback(lambda _: mic.queue.put(None))

        self.peer.setRemoteDescription = answer

        def finish(_):
            self.emit("response.event", event={"type": "response.completed", "response": {"usage": {"input_tokens": 23}}})
            self.emit("session.closed", usage={"seconds": 7, "active_seconds": 5, "paused_seconds": 2}, reason="close_requested")

        self.channel.send = Mock(side_effect=finish)
        with (
            patch("opticnerve.body.AudioStream", return_value=nullcontext(mic)),
            patch("opticnerve.realtime.audio.LocalSpeaker", return_value=nullcontext(sink)),
            patch("opticnerve.realtime.require_websockets_connect", side_effect=AssertionError),
            redirect_stdout(io.StringIO()) as output,
            redirect_stderr(io.StringIO()) as log,
        ):
            self.assertEqual(
                cli.main(
                    [
                        "realtime",
                        "--provider",
                        "openai-live",
                        "--transport",
                        "webrtc",
                        "--local-audio",
                        "--gate",
                        "always",
                        "--dry-run-body",
                        "--idle-timeout",
                        "4",
                    ]
                ),
                0,
            )
        self.exchange.result()
        request = self.post.call_args
        self.assertEqual(request.args, ("https://api.openai.com/v1/live/sessions",))
        self.assertEqual(request.kwargs["headers"]["Authorization"], "Bearer openai-test-key")
        body = request.kwargs["json"]
        self.assertEqual(body["transport"], {"type": "webrtc", "sdp": "gathered offer"})
        session = body["session"]
        self.assertNotIn("format", session["audio"])
        self.assertEqual(session["wake_policy"], {"type": "speech", "vad_threshold": 0.0})
        self.assertEqual(session["idle_timeout_s"], 15)
        self.assertIn("session.paused", log.getvalue())
        self.assertIn("session.resumed", log.getvalue())
        self.assertEqual([json.loads(c.args[0])["type"] for c in self.channel.send.call_args_list], ["session.close"])
        summary = json.loads(output.getvalue())
        self.assertEqual(summary["usage"]["sum"]["voice_seconds"], 7)
        self.assertEqual(summary["usage"]["sum"]["input_tokens"], 23)
        self.assertEqual(summary["usage"]["final"], {"voice_seconds": 7, "active_seconds": 5, "paused_seconds": 2})
        self.assertTrue(sink.written)
        self.peer.close.assert_awaited_once()

    def test_setup_failure_closes_peer_and_redacts_key(self):
        async def rejected():
            provider = create_provider(Config.load(), "openai-live", transport="webrtc")
            with self.assertRaisesRegex(RuntimeError, "not ready"):
                await provider.send_text("too early")
            self.post.return_value.status_code = 401
            self.post.return_value.text = "Invalid key openai-test-key"
            with self.assertRaisesRegex(RuntimeError, "HTTP 401") as error:
                await provider.connect("test", [])
            self.assertNotIn("openai-test-key", str(error.exception))
            self.assertNotIn("wake_policy", self.post.call_args.kwargs["json"]["session"])
            self.peer.close.assert_awaited_once()

        asyncio.run(rejected())

    def test_cancel_during_paid_post_collects_the_answer_and_closes_the_session(self):
        async def cancel_setup():
            provider = create_provider(Config.load(), "openai-live", transport="webrtc")
            loop = asyncio.get_running_loop()
            posting = asyncio.Event()
            release = threading.Event()
            response = self.post.return_value

            def post(*args, **kwargs):
                loop.call_soon_threadsafe(posting.set)
                if not release.wait(3):
                    raise AssertionError("The test did not release the POST")
                return response

            self.post.side_effect = post
            self.peer.setRemoteDescription = AsyncMock(
                side_effect=lambda _: self.emit("session.started", session={"expires_at": time.time() + 7200})
            )
            self.channel.send = Mock(side_effect=lambda _: self.emit("session.closed", usage={"seconds": 2}))
            connecting = asyncio.create_task(provider.connect("test", []))
            await asyncio.wait_for(posting.wait(), 3)
            connecting.cancel()
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(connecting, 3)
            self.assertEqual(provider.session_id, "live-test")
            self.assertEqual(json.loads(self.channel.send.call_args.args[0])["type"], "session.close")
            self.assertEqual(await provider.close(), {"voice_seconds": 2})
            self.peer.close.assert_awaited_once()

        asyncio.run(cancel_setup())

    def test_buffered_opening_and_barge_in_do_not_delay_current_microphone_audio(self):
        async def replay():
            track = self.rtc.MicrophoneTrack(8000)
            sample = 0
            # A second of opening speech, then the replayed audio from a 300 ms interruption.
            for count in (50, 15):
                for i in range(count):
                    track.chunks.put_nowait(bytes([i, 0]) * 160)
                for i in range(count):
                    frame = await track.recv()
                    self.assertEqual((frame.pts, bytes(frame.planes[0])), (sample, bytes([i, 0]) * 160))
                    sample += 160
            track.stop()

        # Both bursts were already captured in real time. Waiting another 1.3 seconds would keep the mic behind.
        asyncio.run(asyncio.wait_for(replay(), 0.5))
