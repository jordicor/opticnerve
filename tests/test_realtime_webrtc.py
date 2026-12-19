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
            ({}, ["--provider", "gemini", "--speech-eagerness", "low"], "--provider openai-live"),
            ({"OPTICNERVE_REALTIME_SPEECH_EAGERNESS": "low"}, ["--provider", "gemini"], "--provider openai-live"),
            ({"OPTICNERVE_REALTIME_SPEECH_EAGERNESS": "fast"}, [], "OPTICNERVE_REALTIME_SPEECH_EAGERNESS"),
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
        self.transceiver = SimpleNamespace(setCodecPreferences=Mock(), currentDirection="sendonly")
        peer.addTransceiver = Mock(return_value=self.transceiver)
        peer.createDataChannel = Mock(return_value=channel)
        peer.close = AsyncMock()
        self.enterContext(patch.object(rtc, "RTCPeerConnection", return_value=peer))
        self.post = self.enterContext(patch.object(rtc.requests, "post"))
        self.post.return_value.status_code = 201
        self.post.return_value.json.return_value = {"session": {"id": "live-test"}, "transport": {"sdp": "answer"}}

    def emit(self, kind, **fields):
        self.channel.emit("message", json.dumps({"type": kind, **fields}))

    def test_phone_context_does_not_use_an_unsupported_background_update(self):
        provider = create_provider(Config.load(), "openai-live", transport="webrtc", speech_eagerness="high")
        self.assertFalse(provider.context_updates)
        self.assertEqual(provider.model, "gpt-live-1.2")
        self.assertEqual(provider.speech_eagerness, "high")
        self.assertEqual(provider.fresh().speech_eagerness, "high")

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
                        "--speech-eagerness",
                        "low",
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
        self.assertEqual(session["model"], "gpt-live-1.2")
        self.assertEqual(session["speech_eagerness"], "low")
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

    def test_decode_video_frame_bounds_dimensions_and_rejects_invalid_jpeg(self):
        import av

        frame = av.VideoFrame(1281, 721, "rgb24")
        buf = io.BytesIO()
        with av.open(buf, mode="w", format="image2pipe") as container:
            stream = container.add_stream("mjpeg")
            stream.width, stream.height, stream.pix_fmt = 1281, 721, "yuvj420p"
            for packet in stream.encode(frame):
                buf.write(bytes(packet))
            for packet in stream.encode(None):
                buf.write(bytes(packet))
        decoded = self.rtc.decode_video_frame(buf.getvalue())
        self.assertEqual((decoded.width, decoded.height, decoded.format.name), (640, 360, "yuv420p"))
        with self.assertRaises(ValueError):
            self.rtc.decode_video_frame(b"")
        with self.assertRaises(ValueError):
            self.rtc.decode_video_frame(b"not a jpeg")

    def test_live_video_transceiver_streaming_pause_resume_and_sdp_rejection(self):
        import av

        from opticnerve.errors import ConfigError

        buf = io.BytesIO()
        with av.open(buf, mode="w", format="image2pipe") as container:
            stream = container.add_stream("mjpeg")
            stream.width, stream.height, stream.pix_fmt = 320, 180, "yuvj420p"
            for packet in stream.encode(av.VideoFrame(320, 180, "rgb24")):
                buf.write(bytes(packet))
            for packet in stream.encode(None):
                buf.write(bytes(packet))
        jpeg = buf.getvalue()

        async def scenario():
            legacy = create_provider(Config.load(), "openai-live", model="gpt-live-1.1", transport="webrtc")
            self.assertFalse(legacy.supports_proactive_video)
            legacy.proactive_video = True
            with self.assertRaisesRegex(ConfigError, "gpt-live-1.2"):
                await legacy.connect("test", [])

            provider = create_provider(Config.load(), "openai-live", model="gpt-live-1.2", transport="webrtc")
            self.assertTrue(provider.supports_proactive_video)
            self.assertTrue(provider.observes_while_speaking)
            provider.proactive_video = True
            self.assertTrue(provider.fresh().proactive_video)

            self.post.return_value.json.return_value = {
                "session": {"id": "live-vid"},
                "transport": {"sdp": "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\nm=video 9 UDP/TLS/RTP/SAVPF 102\r\n"},
            }
            self.peer.setRemoteDescription = AsyncMock(
                side_effect=lambda _: self.emit("session.started", session={"expires_at": time.time() + 7200})
            )
            sent = []

            def on_send(raw):
                msg = json.loads(raw)
                sent.append(msg)
                if msg["type"] == "session.close":
                    self.emit("session.closed", usage={"seconds": 4}, reason="close_requested")

            self.channel.send = Mock(side_effect=on_send)
            await provider.connect("Be Mochi.", [])
            self.peer.addTransceiver.assert_called_once()
            track = self.peer.addTransceiver.call_args.args[0]
            self.assertEqual(self.peer.addTransceiver.call_args.kwargs, {"direction": "sendonly"})
            self.transceiver.setCodecPreferences.assert_called_once()
            self.assertTrue(
                all(c.mimeType.lower() == "video/h264" for c in self.transceiver.setCodecPreferences.call_args.args[0])
            )
            self.assertIn("Live video policy:", self.post.call_args.kwargs["json"]["session"]["instructions"])

            self.assertTrue(await provider.send_video_frame(jpeg))
            f1 = await asyncio.wait_for(track.recv(), 1)
            self.assertEqual((f1.width, f1.height, f1.format.name), (320, 180, "yuv420p"))

            # Queue a frame then stop_video before recv: queued frame must be dropped and stop note sent once.
            self.assertTrue(await provider.send_video_frame(jpeg))
            await provider.stop_video()
            await provider.stop_video()
            self.assertEqual(
                [m["content"] for m in sent if m["type"] == "session.thinking.append"],
                [self.rtc.VIDEO_STOPPED_NOTE],
            )
            self.assertTrue(await provider.send_video_frame(jpeg))
            f2 = await asyncio.wait_for(track.recv(), 1)
            self.assertGreater(f2.pts, f1.pts)
            self.assertEqual(
                [m["content"] for m in sent if m["type"] == "session.thinking.append"],
                [self.rtc.VIDEO_STOPPED_NOTE, self.rtc.VIDEO_RESUMED_NOTE],
            )
            # close() drops any queued video frame before draining session.close.
            self.assertTrue(await provider.send_video_frame(jpeg))
            self.assertEqual(track._frames.qsize(), 1)
            seen_queued_before_end = []
            orig_end = provider._end_session

            async def check_cleared():
                seen_queued_before_end.append(track._frames.qsize())
                return await orig_end()

            provider._end_session = check_cleared
            self.assertEqual(await provider.close(), {"voice_seconds": 4.0})
            self.assertEqual(seen_queued_before_end, [0])

            # Rejected a=inactive in SDP answer fails fast AND closes the billable session gracefully.
            for rejected_sdp in (
                "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\nm=video 0 UDP/TLS/RTP/SAVPF 102\r\n",
                "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\nm=video 9 UDP/TLS/RTP/SAVPF 102\r\na=inactive\r\n",
            ):
                sent.clear()
                rejected = create_provider(Config.load(), "openai-live", model="gpt-live-1.2", transport="webrtc")
                rejected.proactive_video = True
                self.post.return_value.json.return_value = {"session": {"id": "live-rej"}, "transport": {"sdp": rejected_sdp}}
                with self.assertRaisesRegex(RuntimeError, "rejected the live video stream"):
                    await rejected.connect("Be Mochi.", [])
                self.assertEqual([m["type"] for m in sent], ["session.close"])
                self.assertEqual(rejected._final_usage, {"voice_seconds": 4.0})
                self.assertIsNone(rejected._peer)
                self.assertIsNone(rejected._video)

            # Missing H.264 codec fails before creating peer or issuing any paid POST.
            self.post.reset_mock()
            no_h264 = create_provider(Config.load(), "openai-live", model="gpt-live-1.2", transport="webrtc")
            no_h264.proactive_video = True
            with patch.object(self.rtc, "get_capabilities", return_value=SimpleNamespace(codecs=[])):
                with self.assertRaisesRegex(RuntimeError, "H.264"):
                    await no_h264.connect("Be Mochi.", [])
            self.post.assert_not_called()
            self.assertIsNone(no_h264._peer)

            # Missing/inactive transceiver currentDirection fails fast and closes session cleanly.
            sent.clear()
            self.transceiver.currentDirection = None
            bad_dir = create_provider(Config.load(), "openai-live", model="gpt-live-1.2", transport="webrtc")
            bad_dir.proactive_video = True
            self.post.return_value.json.return_value = {
                "session": {"id": "live-dir"},
                "transport": {"sdp": "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\nm=video 9 UDP/TLS/RTP/SAVPF 102\r\n"},
            }
            with self.assertRaisesRegex(RuntimeError, "rejected the live video stream"):
                await bad_dir.connect("Be Mochi.", [])
            self.assertEqual([m["type"] for m in sent], ["session.close"])
            self.assertIsNone(bad_dir._peer)

        asyncio.run(asyncio.wait_for(scenario(), 5))

    def test_discard_invalidates_inflight_decode_and_standby_syncs_video_state_on_resume(self):
        import av

        buf = io.BytesIO()
        with av.open(buf, mode="w", format="image2pipe") as container:
            stream = container.add_stream("mjpeg")
            stream.width, stream.height, stream.pix_fmt = 320, 180, "yuvj420p"
            for packet in stream.encode(av.VideoFrame(320, 180, "rgb24")):
                buf.write(bytes(packet))
            for packet in stream.encode(None):
                buf.write(bytes(packet))
        jpeg = buf.getvalue()

        async def scenario():
            provider = create_provider(Config.load(), "openai-live", model="gpt-live-1.2", transport="webrtc", standby_seconds=15)
            provider.proactive_video = True
            self.post.return_value.json.return_value = {
                "session": {"id": "live-stby"},
                "transport": {"sdp": "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\nm=video 9 UDP/TLS/RTP/SAVPF 102\r\n"},
            }
            self.peer.setRemoteDescription = AsyncMock(
                side_effect=lambda _: self.emit("session.started", session={"expires_at": time.time() + 7200})
            )
            sent = []

            def on_send(raw):
                msg = json.loads(raw)
                sent.append(msg)
                if msg["type"] == "session.close":
                    self.emit("session.closed", usage={"seconds": 3}, reason="close_requested")

            self.channel.send = Mock(side_effect=on_send)
            await provider.connect("Be Mochi.", [])

            # Revoking vision during JPEG decode drops the in-flight frame without changing backend count.
            entered, release = threading.Event(), threading.Event()
            real_decode = self.rtc.decode_video_frame

            def slow_decode(data):
                entered.set()
                release.wait(2)
                return real_decode(data)

            with patch.object(self.rtc, "decode_video_frame", side_effect=slow_decode):
                sending = asyncio.create_task(provider.send_video_frame(jpeg))
                self.assertTrue(await asyncio.to_thread(entered.wait, 1))
                self.assertEqual(provider.discard_pending_images(), 0)
                release.set()
                self.assertFalse(await sending)
            self.assertTrue(provider._video._frames.empty())

            # External transition (e.g. REC/PIN) flipping allowed() during to_thread decode also drops the frame.
            entered.clear()
            release.clear()
            still_allowed = [True]
            with patch.object(self.rtc, "decode_video_frame", side_effect=slow_decode):
                sending = asyncio.create_task(provider.send_video_frame(jpeg, allowed=lambda: still_allowed[0]))
                self.assertTrue(await asyncio.to_thread(entered.wait, 1))
                still_allowed[0] = False
                release.set()
                self.assertFalse(await sending)
            self.assertTrue(provider._video._frames.empty())

            # A queued frame whose allowed() flips to False before recv() consumes it is dropped, never transmitted.
            post_enqueue_allowed = [True]
            self.assertTrue(await provider.send_video_frame(jpeg, allowed=lambda: post_enqueue_allowed[0]))
            post_enqueue_allowed[0] = False
            recv_task = asyncio.create_task(provider._video.recv())
            await asyncio.sleep(0.02)
            self.assertFalse(recv_task.done())
            self.assertTrue(await provider.send_video_frame(jpeg, allowed=lambda: True))
            delivered = await asyncio.wait_for(recv_task, 1)
            self.assertEqual((delivered.width, delivered.height), (320, 180))

            # Standby defers video state notes and flushes only the latest state upon session.resumed.
            self.emit("session.resumed")
            self.assertTrue(await provider.send_video_frame(jpeg))
            self.assertEqual(provider.discard_pending_images(), 0)  # Clears RTP queue, does not deduct backend images_sent.
            self.assertTrue(provider._video._frames.empty())
            self.emit("session.paused")
            await provider.stop_video()
            self.assertEqual([m for m in sent if m["type"] == "session.thinking.append"], [])
            self.emit("session.resumed")
            self.assertEqual(
                [m["content"] for m in sent if m["type"] == "session.thinking.append"],
                [self.rtc.VIDEO_STOPPED_NOTE],
            )
            await provider.close()

        asyncio.run(asyncio.wait_for(scenario(), 5))

    def test_seed_backend_failure_closes_webrtc_session_gracefully(self):
        async def scenario():
            provider = create_provider(Config.load(), "openai-live", transport="webrtc")
            self.peer.setRemoteDescription = AsyncMock(
                side_effect=lambda _: self.emit("session.started", session={"expires_at": time.time() + 7200})
            )
            sent = []

            def on_send(raw):
                msg = json.loads(raw)
                sent.append(msg["type"])
                if msg["type"] == "session.close":
                    self.emit("session.closed", usage={"seconds": 2}, reason="close_requested")

            self.channel.send = Mock(side_effect=on_send)
            with patch.object(provider, "_seed_backend", side_effect=RuntimeError("seed boom")):
                with self.assertRaisesRegex(RuntimeError, "seed boom"):
                    await provider.connect("test", [], history=[("user", "hi")])
            self.assertEqual(sent, ["session.close"])
            self.assertEqual(provider._final_usage, {"voice_seconds": 2.0})
            self.assertIsNone(provider._peer)

        asyncio.run(asyncio.wait_for(scenario(), 5))

    def test_companion_gateway_gpt_live_1_2_webrtc_rec_parity(self):
        import dataclasses
        from contextlib import asynccontextmanager

        from aiortc.mediastreams import MediaStreamError
        from pyee import EventEmitter
        from websockets.asyncio.client import connect
        from websockets.asyncio.server import serve

        from opticnerve.companion.contract import PROTOCOL_VERSION
        from opticnerve.companion.server import CompanionServer
        from opticnerve.live import Attention

        from .test_companion import phone_audio_state
        from .test_companion_views import PhoneCamera
        from .test_realtime import square

        jpeg = self._make_jpeg()
        sessions = []

        def make_peer(*args, **kwargs):
            peer = EventEmitter()
            channel = EventEmitter()
            channel.readyState = "open"
            sent = []
            video_tracks = []
            transceivers = []
            audio_pcm = []
            audio_tasks = []
            rec = {
                "peer": peer,
                "channel": channel,
                "sent": sent,
                "video_tracks": video_tracks,
                "transceivers": transceivers,
                "audio_pcm": audio_pcm,
            }

            def on_send(raw):
                msg = json.loads(raw)
                sent.append(msg)
                if msg["type"] == "session.close":
                    channel.emit(
                        "message", json.dumps({"type": "session.closed", "usage": {"seconds": 5}, "reason": "close_requested"})
                    )

            channel.send = Mock(side_effect=on_send)
            peer.localDescription = SimpleNamespace(sdp="v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n")
            peer.createOffer = AsyncMock(return_value=SimpleNamespace(sdp="offer"))
            peer.setLocalDescription = AsyncMock()

            def add_track(track):
                async def drain():
                    try:
                        while True:
                            frame = await track.recv()
                            audio_pcm.append(bytes(frame.planes[0])[: frame.samples * 2])
                    except (asyncio.CancelledError, MediaStreamError):
                        pass

                audio_tasks.append(asyncio.create_task(drain()))

            peer.addTrack = Mock(side_effect=add_track)

            def add_transceiver(track, direction="sendonly"):
                video_tracks.append(track)
                t = SimpleNamespace(setCodecPreferences=Mock(), currentDirection="sendonly", direction=direction)
                transceivers.append(t)
                return t

            peer.addTransceiver = Mock(side_effect=add_transceiver)
            peer.createDataChannel = Mock(return_value=channel)
            peer.setRemoteDescription = AsyncMock(
                side_effect=lambda _: channel.emit(
                    "message", json.dumps({"type": "session.started", "session": {"expires_at": time.time() + 7200}})
                )
            )

            async def close_peer():
                for task in audio_tasks:
                    task.cancel()
                results = await asyncio.gather(*audio_tasks, return_exceptions=True)
                for result in results:
                    if isinstance(result, Exception) and not isinstance(result, (asyncio.CancelledError, MediaStreamError)):
                        raise result

            peer.close = AsyncMock(side_effect=close_peer)
            sessions.append(rec)
            return peer

        post_bodies = []

        def fake_post(url, headers=None, json=None, timeout=None, allow_redirects=None):
            post_bodies.append(json)
            has_video = bool(sessions[-1]["video_tracks"])
            sdp = "v=0\r\nm=audio 9 UDP/TLS/RTP/SAVPF 111\r\n" + (
                "m=video 9 UDP/TLS/RTP/SAVPF 96\r\na=recvonly\r\n" if has_video else ""
            )
            resp = Mock(status_code=201)
            resp.json.return_value = {"session": {"id": f"live-{len(post_bodies)}"}, "transport": {"sdp": sdp}}
            return resp

        async def scenario():
            camera = PhoneCamera()
            camera.can_record = True
            camera.can_track = True
            camera.can_settings = True
            camera.picture = Mock(return_value=jpeg)
            camera.command_audio = phone_audio_state
            camera.object_view = lambda: (jpeg, "a" * 32, phone_audio_state())
            camera.start_tracking = Mock(return_value={"active": True, "subject_visible": True, "target_id": 7})
            camera.audio_input = camera.audio_input_mode = None

            @asynccontextmanager
            async def factory(peer, role):
                yield camera

            words = [
                "Mochi, check the framing",
                "I was telling Mochi a story",
                "Mochi, track the white horse",
            ]
            attention = Attention(None, "Mochi", lambda pcm, rate: words.pop(0))
            with (
                patch.object(self.rtc, "RTCPeerConnection", side_effect=make_peer),
                patch.object(self.rtc.requests, "post", side_effect=fake_post),
                patch("opticnerve.companion.server.prepare_attention", return_value=("Mochi", attention)),
                patch("opticnerve.companion.server.HEARTBEAT_SECONDS", 5),
                patch("opticnerve.realtime.session.OBSERVATION_SECONDS", 0.02),
                patch("opticnerve.realtime.session.PUMP_POLL_SECONDS", 0.01),
                patch("opticnerve.realtime.session.TICK_SECONDS", 0.01),
            ):
                config = dataclasses.replace(
                    Config.load(),
                    gemini_api_key="g-test",
                    openai_api_key="o-test",
                    realtime_provider="gemini",
                    realtime_transport="websocket",
                )
                app = CompanionServer(config, "t" * 40, factory, idle_timeout=5)
                server = await serve(app.handle, "127.0.0.1", 0, process_request=app.http_request)
                port = server.sockets[0].getsockname()[1]

                async def receive(client, kind):
                    async with asyncio.timeout(5):
                        while True:
                            raw = await client.recv()
                            if isinstance(raw, str):
                                msg = json.loads(raw)
                                if msg["type"] == "error":
                                    self.fail(msg["message"])
                                if msg["type"] == kind:
                                    return msg

                async def send_speech(client, level=0.14):
                    silence = bytes(4800)
                    for pcm in [silence] * 8 + [square(level, 100, 24000)] * 25 + [silence] * 8:
                        await client.send(b"\x01" + pcm)

                try:
                    async with connect(f"ws://127.0.0.1:{port}/session") as client:
                        caps = {"transport": "wifi", "can_record": True, "can_track": True, "can_settings": True}
                        await client.send(
                            json.dumps(
                                {
                                    "type": "auth",
                                    "version": PROTOCOL_VERSION,
                                    "role": "gateway",
                                    "camera": caps,
                                    "token": "t" * 40,
                                }
                            )
                        )
                        await receive(client, "protocol")
                        await client.send(json.dumps({"type": "camera_ready", "version": PROTOCOL_VERSION}))
                        await receive(client, "ready")
                        await receive(client, "camera_status")
                        policy = {"require_headset": True, "require_confirmation": True, "authorization_seconds": 0}
                        await client.send(
                            json.dumps(
                                {
                                    "type": "start",
                                    "brain": "openai-live:gpt-live-1.2",
                                    "ai_language": "auto",
                                    "custom_instructions": "",
                                    "vision": "on-demand",
                                    "pocket_coaching": True,
                                    "command_policy": policy,
                                }
                            )
                        )
                        audio_cfg = await receive(client, "audio_config")
                        self.assertEqual((audio_cfg["input_rate"], audio_cfg["output_rate"]), (24000, 24000))
                        await client.send(json.dumps({"type": "audio_ready", "state": phone_audio_state()}))
                        await receive(client, "listening")
                        self.assertEqual(len(sessions), 0)

                        # 1. Outside REC: WebRTC #1 opens with m=video and delivers live coaching frames.
                        await send_speech(client)
                        await receive(client, "talking")
                        async with asyncio.timeout(3):
                            while not (
                                sessions and sessions[0]["video_tracks"] and not sessions[0]["video_tracks"][0]._frames.empty()
                            ):
                                await asyncio.sleep(0.01)
                        self.assertEqual(len(sessions), 1)
                        self.assertIn("Live video policy:", post_bodies[0]["session"]["instructions"])
                        frame = await asyncio.wait_for(sessions[0]["video_tracks"][0].recv(), 2)
                        self.assertEqual((frame.width, frame.height), (320, 180))

                        # 2. Manual REC starts: live video stops and WebRTC #1 closes cleanly into local standby.
                        camera.recording = True
                        await client.send(json.dumps({"type": "recording_state", "recording": True}))
                        await receive(client, "listening")
                        self.assertIn("session.close", [m["type"] for m in sessions[0]["sent"]])
                        self.assertTrue(
                            any(
                                m.get("type") == "session.thinking.append" and m.get("content") == self.rtc.VIDEO_STOPPED_NOTE
                                for m in sessions[0]["sent"]
                            )
                        )

                        # 3. Unaddressed narration during REC must stay disconnected (zero new WebRTC sessions).
                        narration_pcm = square(0.22, 100, 24000)
                        request_pcm = square(0.11, 100, 24000)
                        post_narration_pcm = square(0.26, 100, 24000)
                        confirm_pcm = square(0.15, 100, 24000)
                        await send_speech(client, level=0.22)
                        await asyncio.sleep(0.06)
                        self.assertEqual(len(sessions), 1)

                        # 4. Named REC request opens WebRTC #2 audio-only (NO m=video track, NO coaching frames).
                        await send_speech(client, level=0.11)
                        # Unaddressed narration right after the named phrase pause must never leak into WebRTC #2.
                        for _ in range(8):
                            await client.send(b"\x01" + post_narration_pcm)
                        await receive(client, "talking")
                        async with asyncio.timeout(3):
                            while len(post_bodies) < 2 or not sessions[1]["peer"].setRemoteDescription.called:
                                await asyncio.sleep(0.01)
                        self.assertEqual(len(sessions), 2)
                        self.assertEqual(sessions[1]["video_tracks"], [])
                        self.assertNotIn("Live video policy:", post_bodies[1]["session"]["instructions"])
                        async with asyncio.timeout(3):
                            while not any(request_pcm in chunk for chunk in sessions[1]["audio_pcm"]):
                                await asyncio.sleep(0.01)
                        self.assertFalse(any(narration_pcm in chunk for chunk in sessions[1]["audio_pcm"]))
                        self.assertFalse(any(post_narration_pcm in chunk for chunk in sessions[1]["audio_pcm"]))
                        ch2 = sessions[1]["channel"]
                        ch2.emit(
                            "message",
                            json.dumps(
                                {
                                    "type": "session.input_transcript.delta",
                                    "delta": "Mochi, track the white horse",
                                    "start_ms": 0,
                                    "end_ms": 1200,
                                }
                            ),
                        )
                        ch2.emit(
                            "message",
                            json.dumps({"type": "session.delegation.created", "delegation": {"id": "d1"}, "offset_ms": 1300}),
                        )
                        ch2.emit(
                            "message",
                            json.dumps(
                                {
                                    "type": "response.event",
                                    "delegation_id": "d1",
                                    "event": {"type": "response.created", "response": {"id": "r1"}},
                                }
                            ),
                        )
                        ch2.emit(
                            "message",
                            json.dumps(
                                {
                                    "type": "response.event",
                                    "delegation_id": "d1",
                                    "event": {
                                        "type": "response.output_item.done",
                                        "item": {
                                            "type": "function_call",
                                            "call_id": "c-view",
                                            "name": "camera_tracking_view",
                                            "arguments": json.dumps({"target": "object", "description": "the white horse"}),
                                        },
                                    },
                                }
                            ),
                        )
                        async with asyncio.timeout(3):
                            while not any(
                                m.get("type") == "response.item.create" and (m.get("item") or {}).get("call_id") == "c-view"
                                for m in sessions[1]["sent"]
                            ):
                                await asyncio.sleep(0.01)
                        raw_out = next(
                            m["item"]["output"]
                            for m in sessions[1]["sent"]
                            if m.get("type") == "response.item.create" and (m.get("item") or {}).get("call_id") == "c-view"
                        )
                        self.assertIsInstance(raw_out, list)
                        self.assertEqual([part["type"] for part in raw_out], ["input_text", "input_text", "input_image"])
                        tool_out = json.loads(raw_out[0]["text"])
                        self.assertTrue(tool_out.get("confirmation_required"), tool_out)
                        code = tool_out["confirmation_code"]
                        req_id = tool_out["request_id"]
                        ch2.emit(
                            "message",
                            json.dumps(
                                {
                                    "type": "response.event",
                                    "delegation_id": "d1",
                                    "event": {"type": "response.created", "response": {"id": "r1b"}},
                                }
                            ),
                        )
                        ch2.emit(
                            "message",
                            json.dumps(
                                {
                                    "type": "response.event",
                                    "delegation_id": "d1",
                                    "event": {"type": "response.completed", "response": {"id": "r1"}},
                                }
                            ),
                        )
                        ch2.emit(
                            "message",
                            json.dumps(
                                {
                                    "type": "response.event",
                                    "delegation_id": "d1",
                                    "event": {"type": "response.completed", "response": {"id": "r1b"}},
                                }
                            ),
                        )
                        # End REC phrase with silence, wait for standby (reply settles after quiet).
                        for _ in range(10):
                            await client.send(b"\x01" + bytes(4800))
                        # Emit a brief spoken confirmation prompt so SpeechGate closes the turn cleanly.
                        # (Simulate remote audio track -> SpeechGate turn_complete via provider event path or wait 1.1s.)
                        sessions[1]["peer"].emit("track", self._fake_remote_audio_track(24000))
                        await receive(client, "listening")
                        self.assertIn("session.close", [m["type"] for m in sessions[1]["sent"]])
                        # Re-check all outgoing PCM after WebRTC #2 fully closed and drained _send_loop.
                        self.assertTrue(any(request_pcm in chunk for chunk in sessions[1]["audio_pcm"]))
                        self.assertFalse(any(narration_pcm in chunk for chunk in sessions[1]["audio_pcm"]))
                        self.assertFalse(any(post_narration_pcm in chunk for chunk in sessions[1]["audio_pcm"]))

                        # 5. Named REC confirmation opens WebRTC #3 audio-only and confirms via delegated_utterance.
                        words.append(f"Mochi, yes {code}")
                        await send_speech(client, level=0.15)
                        await receive(client, "talking")
                        async with asyncio.timeout(3):
                            while len(post_bodies) < 3 or not sessions[2]["peer"].setRemoteDescription.called:
                                await asyncio.sleep(0.01)
                        self.assertEqual(len(sessions), 3)
                        self.assertEqual(sessions[2]["video_tracks"], [])
                        async with asyncio.timeout(3):
                            while not any(confirm_pcm in chunk for chunk in sessions[2]["audio_pcm"]):
                                await asyncio.sleep(0.01)
                        self.assertFalse(any(post_narration_pcm in chunk for chunk in sessions[2]["audio_pcm"]))
                        ch3 = sessions[2]["channel"]
                        ch3.emit(
                            "message",
                            json.dumps(
                                {
                                    "type": "session.input_transcript.delta",
                                    "delta": f"Mochi, yes {code}",
                                    "start_ms": 0,
                                    "end_ms": 900,
                                }
                            ),
                        )
                        ch3.emit(
                            "message",
                            json.dumps({"type": "session.delegation.created", "delegation": {"id": "d2"}, "offset_ms": 1000}),
                        )
                        ch3.emit(
                            "message",
                            json.dumps(
                                {
                                    "type": "response.event",
                                    "delegation_id": "d2",
                                    "event": {"type": "response.created", "response": {"id": "r2"}},
                                }
                            ),
                        )
                        ch3.emit(
                            "message",
                            json.dumps(
                                {
                                    "type": "response.event",
                                    "delegation_id": "d2",
                                    "event": {
                                        "type": "response.output_item.done",
                                        "item": {
                                            "type": "function_call",
                                            "call_id": "c-confirm",
                                            "name": "camera_confirm_command",
                                            "arguments": json.dumps({"request_id": req_id, "code": code}),
                                        },
                                    },
                                }
                            ),
                        )
                        async with asyncio.timeout(3):
                            while not any(
                                m.get("type") == "response.item.create" and (m.get("item") or {}).get("call_id") == "c-confirm"
                                for m in sessions[2]["sent"]
                            ):
                                await asyncio.sleep(0.01)
                        confirm_out = next(
                            json.loads(m["item"]["output"])
                            for m in sessions[2]["sent"]
                            if m.get("type") == "response.item.create" and (m.get("item") or {}).get("call_id") == "c-confirm"
                        )
                        self.assertTrue(confirm_out["ok"], confirm_out)
                        ch3.emit(
                            "message",
                            json.dumps(
                                {
                                    "type": "response.event",
                                    "delegation_id": "d2",
                                    "event": {
                                        "type": "response.output_item.done",
                                        "item": {
                                            "type": "function_call",
                                            "call_id": "c-view2",
                                            "name": "camera_tracking_view",
                                            "arguments": json.dumps(
                                                {"target": "object", "description": "the white horse", "request_id": req_id}
                                            ),
                                        },
                                    },
                                }
                            ),
                        )
                        async with asyncio.timeout(3):
                            while not any(
                                m.get("type") == "response.item.create" and (m.get("item") or {}).get("call_id") == "c-view2"
                                for m in sessions[2]["sent"]
                            ):
                                await asyncio.sleep(0.01)
                        ch3.emit(
                            "message",
                            json.dumps(
                                {
                                    "type": "response.event",
                                    "delegation_id": "d2",
                                    "event": {
                                        "type": "response.output_item.done",
                                        "item": {
                                            "type": "function_call",
                                            "call_id": "c-track",
                                            "name": "camera_track",
                                            "arguments": json.dumps(
                                                {"view_id": "a" * 32, "request_id": req_id, "box": [0.5, 0.5, 0.2, 0.2]}
                                            ),
                                        },
                                    },
                                }
                            ),
                        )
                        async with asyncio.timeout(3):
                            while not any(
                                m.get("type") == "response.item.create" and (m.get("item") or {}).get("call_id") == "c-track"
                                for m in sessions[2]["sent"]
                            ):
                                await asyncio.sleep(0.01)
                        track_out = next(
                            json.loads(m["item"]["output"])
                            for m in sessions[2]["sent"]
                            if m.get("type") == "response.item.create" and (m.get("item") or {}).get("call_id") == "c-track"
                        )
                        self.assertTrue(track_out["ok"], track_out)
                        camera.start_tracking.assert_called_once()
                        ch3.emit(
                            "message",
                            json.dumps(
                                {
                                    "type": "response.event",
                                    "delegation_id": "d2",
                                    "event": {"type": "response.created", "response": {"id": "r2b"}},
                                }
                            ),
                        )
                        ch3.emit(
                            "message",
                            json.dumps(
                                {
                                    "type": "response.event",
                                    "delegation_id": "d2",
                                    "event": {"type": "response.completed", "response": {"id": "r2"}},
                                }
                            ),
                        )
                        ch3.emit(
                            "message",
                            json.dumps(
                                {
                                    "type": "response.event",
                                    "delegation_id": "d2",
                                    "event": {"type": "response.completed", "response": {"id": "r2b"}},
                                }
                            ),
                        )
                        for _ in range(10):
                            await client.send(b"\x01" + bytes(4800))
                        sessions[2]["peer"].emit("track", self._fake_remote_audio_track(24000))
                        await receive(client, "listening")
                        self.assertIn("session.close", [m["type"] for m in sessions[2]["sent"]])
                        self.assertTrue(any(confirm_pcm in chunk for chunk in sessions[2]["audio_pcm"]))
                        self.assertFalse(any(narration_pcm in chunk for chunk in sessions[2]["audio_pcm"]))
                        self.assertFalse(any(post_narration_pcm in chunk for chunk in sessions[2]["audio_pcm"]))

                        # 6. REC stops: WebRTC #4 reopens with m=video and resumes live coaching frames.
                        camera.recording = False
                        await client.send(json.dumps({"type": "recording_state", "recording": False}))
                        await client.send(b"\x01" + bytes(4800))
                        await receive(client, "talking")
                        async with asyncio.timeout(3):
                            while len(post_bodies) < 4 or not sessions[3]["peer"].setRemoteDescription.called:
                                await asyncio.sleep(0.01)
                        self.assertEqual(len(sessions), 4)
                        self.assertEqual(len(sessions[3]["video_tracks"]), 1)
                        self.assertIn("Live video policy:", post_bodies[3]["session"]["instructions"])
                        async with asyncio.timeout(3):
                            while sessions[3]["video_tracks"][0]._frames.empty():
                                await asyncio.sleep(0.01)
                        resumed_frame = await asyncio.wait_for(sessions[3]["video_tracks"][0].recv(), 2)
                        self.assertEqual((resumed_frame.width, resumed_frame.height), (320, 180))

                        # 7. End conversation stops paid voice and local listening while keeping the camera open.
                        await client.send(json.dumps({"type": "voice_stop", "reason": "End conversation"}))
                        await receive(client, "voice_ended")
                        self.assertIn("session.close", [m["type"] for m in sessions[3]["sent"]])
                        self.assertFalse(camera.closed)
                finally:
                    server.close()
                    await server.wait_closed()

        asyncio.run(asyncio.wait_for(scenario(), 15))

    def _make_jpeg(self, width: int = 320, height: int = 180) -> bytes:
        import av

        frame = av.VideoFrame(width, height, "rgb24")
        buf = io.BytesIO()
        with av.open(buf, mode="w", format="image2pipe") as container:
            stream = container.add_stream("mjpeg")
            stream.width, stream.height, stream.pix_fmt = width, height, "yuvj420p"
            for packet in stream.encode(frame):
                buf.write(bytes(packet))
            for packet in stream.encode(None):
                buf.write(bytes(packet))
        return buf.getvalue()

    def _fake_remote_audio_track(self, rate: int):
        from av import AudioFrame

        from .test_realtime import square

        chunks = [square(0.1, 40, rate), bytes(rate * 2)]

        class Track:
            kind = "audio"

            async def recv(self):
                if not chunks:
                    await asyncio.Event().wait()
                pcm = chunks.pop(0)
                frame = AudioFrame(format="s16", layout="mono", samples=len(pcm) // 2)
                frame.sample_rate = rate
                frame.planes[0].update(pcm)
                return frame

        return Track()
