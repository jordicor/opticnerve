"""GPT-Live over WebRTC. RTP carries audio (and optional GPT-Live 1.2 H.264 video) and the ordered data channel carries events."""

from __future__ import annotations

import asyncio
import io
import json
import time
from contextlib import suppress
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import requests

from ..config import Config
from ..errors import ConfigError
from ..proc import uv_sync_hint
from ..security import mask_secret
from . import CONNECT_TIMEOUT_SECONDS, RealtimeEvent, ToolSpec
from .openai_compat import _error_text
from .openai_live import GPT_LIVE_1_2, LiveProtocol, supports_live_video
from .transport import EventStream, decode_message

try:
    import av
    from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
    from aiortc.codecs import get_capabilities
    from aiortc.mediastreams import MediaStreamError
    from av import AudioFrame, AudioResampler, VideoFrame
except ImportError as exc:
    raise ConfigError(f"WebRTC needs aiortc and PyAV. Install them with {uv_sync_hint('webrtc')}") from exc

MAX_VIDEO_DIMENSION = 640
VIDEO_TIME_BASE = Fraction(1, 90000)
VIDEO_STOPPED_NOTE = (
    "Live video is paused. Treat earlier video frames as history. Do not claim to see what is live now; "
    "delegate look to the backend if you need a fresh view."
)
VIDEO_RESUMED_NOTE = "Live video sharing has resumed. Use new frames to describe the current view."


def _sdp_accepts_video(sdp: str) -> bool:
    """True when the SDP answer has an active m=video section accepting incoming frames."""
    in_video = False
    for raw in sdp.splitlines():
        line = raw.strip()
        if line.startswith("m="):
            if in_video:
                return True
            if line.startswith("m=video "):
                parts = line.split()
                if len(parts) < 2 or parts[1] == "0":
                    return False
                in_video = True
        elif in_video and line in ("a=inactive", "a=sendonly"):
            return False
    return in_video


class MicrophoneTrack(AudioStreamTrack):
    """Timestamp every sample. The microphone paces live input, while buffered speech can catch up."""

    def __init__(self, rate: int):
        super().__init__()
        self.rate = rate
        self.chunks: "asyncio.Queue[bytes]" = asyncio.Queue(maxsize=50)
        self._pts = 0
        self._time_base = Fraction(1, rate)

    async def recv(self) -> AudioFrame:
        pcm = await self.chunks.get()
        frame = AudioFrame(format="s16", layout="mono", samples=len(pcm) // 2)
        frame.planes[0].update(pcm)
        frame.sample_rate, frame.time_base, frame.pts = self.rate, self._time_base, self._pts
        self._pts += frame.samples
        return frame


def decode_video_frame(jpeg: bytes, max_dimension: int = MAX_VIDEO_DIMENSION) -> VideoFrame:
    """Decode one JPEG into an even-sized yuv420p frame suitable for H.264 WebRTC encoding."""
    if not jpeg:
        raise ValueError("Empty JPEG frame for GPT-Live WebRTC video")
    try:
        with av.open(io.BytesIO(jpeg), format="mjpeg") as container:
            frame = next(container.decode(video=0))
    except (av.error.FFmpegError, StopIteration, ValueError) as exc:
        raise ValueError("Invalid JPEG frame for GPT-Live WebRTC video") from exc
    width, height = frame.width, frame.height
    longest = max(width, height)
    if longest > max_dimension:
        scale = max_dimension / longest
        width = round(width * scale)
        height = round(height * scale)
    width = max(2, width - (width % 2))
    height = max(2, height - (height % 2))
    return frame.reformat(width=width, height=height, format="yuv420p")


class LiveVideoTrack(VideoStreamTrack):
    """Latest-frame queue for gated live video. Sends nothing while paused or idle."""

    def __init__(self) -> None:
        super().__init__()
        self._frames: "asyncio.Queue[Optional[Tuple[VideoFrame, Optional[Callable[[], bool]]]]]" = asyncio.Queue(maxsize=1)
        self._origin: Optional[float] = None
        self._last_pts = -1

    def enqueue(self, frame: VideoFrame, *, allowed: Optional[Callable[[], bool]] = None) -> None:
        if self.readyState != "live":
            return
        now = time.monotonic()
        if self._origin is None:
            self._origin = now
        pts = max(self._last_pts + 1, int((now - self._origin) * 90000))
        self._last_pts = pts
        frame.pts = pts
        frame.time_base = VIDEO_TIME_BASE
        self.clear()
        self._frames.put_nowait((frame, allowed))

    def clear(self) -> int:
        dropped = 0
        while True:
            try:
                item = self._frames.get_nowait()
            except asyncio.QueueEmpty:
                return dropped
            if item is None:
                self._frames.put_nowait(None)
                return dropped
            dropped += 1

    def stop(self) -> None:
        super().stop()
        self.clear()
        with suppress(asyncio.QueueFull):
            self._frames.put_nowait(None)

    async def recv(self) -> VideoFrame:
        while True:
            item = await self._frames.get()
            if item is None or self.readyState != "live":
                raise MediaStreamError
            frame, allowed = item
            if allowed is not None and not allowed():
                continue
            return frame


def _create_session(key: str, session: Dict[str, Any], offer: str) -> Tuple[str, str]:
    try:
        response = requests.post(
            "https://api.openai.com/v1/live/sessions",
            headers={"Authorization": f"Bearer {key}"},
            json={"session": session, "transport": {"type": "webrtc", "sdp": offer}},
            timeout=CONNECT_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not create the GPT-Live WebRTC session: {mask_secret(str(exc), [key])}") from None
    if not 200 <= response.status_code < 300:
        detail = mask_secret(response.text, [key])[:400]
        raise RuntimeError(f"GPT-Live refused the WebRTC session (HTTP {response.status_code}): {detail}")
    try:
        result = response.json()
        session_id, answer = result["session"]["id"], result["transport"]["sdp"]
        if not all(isinstance(value, str) and value.strip() for value in (session_id, answer)):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("GPT-Live returned no session ID or SDP answer") from exc
    return session_id, answer


class OpenAILiveWebRTC(LiveProtocol, EventStream):
    def __init__(
        self,
        config: Config,
        model: str,
        voice: str,
        telephone: bool,
        standby_seconds: Optional[int],
        wake_threshold: Optional[float],
        speech_eagerness: str = "",
    ):
        LiveProtocol.__init__(self, config, model, voice, telephone, speech_eagerness=speech_eagerness)
        EventStream.__init__(self)
        self.supports_proactive_video = supports_live_video(self.model)
        self.observes_while_speaking = self.supports_proactive_video
        self.proactive_video = False
        self._standby_seconds = standby_seconds
        self._wake_threshold = wake_threshold
        self._peer: Optional[RTCPeerConnection] = None
        self._channel: Any = None
        self._mic = MicrophoneTrack(self.input_rate)
        self._video: Optional[LiveVideoTrack] = None
        self._video_transceiver: Any = None
        self._video_active = False
        self._video_ever_started = False
        self._video_generation = 0
        self._standby = standby_seconds is not None
        self._pending_video_note: Optional[str] = None
        self._answer_sdp = ""
        self._receiver: Optional["asyncio.Task[None]"] = None
        self._ready: Optional["asyncio.Future[None]"] = None
        self.session_id = ""

    def fresh(self):
        provider = type(self)(
            self.config,
            self.model,
            self.voice,
            self.telephone,
            self._standby_seconds,
            self._wake_threshold,
            speech_eagerness=self.speech_eagerness,
        )
        provider.proactive_video = self.proactive_video
        return provider

    async def connect(self, instructions: str, tools: List[ToolSpec], history: Sequence[Tuple[str, str]] = ()) -> None:
        if self.proactive_video and not self.supports_proactive_video:
            raise ConfigError(f"Live video over WebRTC requires {GPT_LIVE_1_2}; got {self.model}")
        h264 = []
        if self.proactive_video:
            h264 = [codec for codec in get_capabilities("video").codecs if codec.mimeType.lower() == "video/h264"]
            if not h264:
                raise RuntimeError("GPT-Live WebRTC live video requires an H.264 codec")
        self._queue = asyncio.Queue()
        self._ready = asyncio.get_running_loop().create_future()
        # The hosted server supplies a reachable ICE candidate. No third-party STUN server is needed.
        peer = self._peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        peer.addTrack(self._mic)
        if self.proactive_video:
            self._video = LiveVideoTrack()
            self._video_transceiver = peer.addTransceiver(self._video, direction="sendonly")
            self._video_transceiver.setCodecPreferences(h264)
        channel = self._channel = peer.createDataChannel("oai-events")
        channel.on("message", self._message)
        channel.on("close", lambda: self._fail("the data channel closed"))

        @peer.on("connectionstatechange")
        def connection_changed():
            if peer.connectionState in ("failed", "closed"):
                self._fail(f"the peer connection is {peer.connectionState}")

        @peer.on("track")
        def receive(track):
            if track.kind == "audio":
                self._receiver = asyncio.create_task(self._receive_audio(track))

        session = self._config(instructions, tools, history, live_video=self.proactive_video)
        if self._standby_seconds is not None:
            session["idle_timeout_s"] = self._standby_seconds
            session["wake_policy"] = {
                "type": "speech",
                "vad_threshold": 0.5 if self._wake_threshold is None else self._wake_threshold,
            }
        try:
            await peer.setLocalDescription(await peer.createOffer())
            starting = asyncio.create_task(self._start_session(peer, session))
            try:
                await asyncio.shield(starting)
            except asyncio.CancelledError:
                # A POST in flight can already be billable. Collect the answer and close through the data channel.
                await asyncio.gather(starting, return_exceptions=True)
                await self.close()
                raise
        except TimeoutError as exc:
            raise RuntimeError("GPT-Live WebRTC did not send session.started. Check outbound UDP connectivity") from exc
        except (ValueError, OSError) as exc:
            raise RuntimeError(f"GPT-Live WebRTC negotiation failed: {exc}") from exc
        finally:
            if not self._started:
                await self.close()
        try:
            if self.proactive_video and (
                not _sdp_accepts_video(self._answer_sdp)
                or getattr(self._video_transceiver, "currentDirection", None) != "sendonly"
            ):
                raise RuntimeError("GPT-Live WebRTC rejected the live video stream in the SDP answer")
            await self._seed_backend(history)
        except BaseException:
            with suppress(Exception):
                await self.close()
            raise

    async def _start_session(self, peer: RTCPeerConnection, session: Dict[str, Any]) -> None:
        self.session_id, answer = await asyncio.to_thread(_create_session, self._key, session, peer.localDescription.sdp)
        self._answer_sdp = answer
        await peer.setRemoteDescription(RTCSessionDescription(sdp=answer, type="answer"))
        await asyncio.wait_for(self._ready, CONNECT_TIMEOUT_SECONDS)

    def _message(self, raw: Union[str, bytes]) -> None:
        try:
            message = decode_message(raw)
            kind = message.get("type")
            if kind == "session.started":
                if not self._ready.done():
                    self._session_started(message)
                    self._ready.set_result(None)
            elif kind in ("error", "session.closed") and not self._started:
                self._fail(_error_text(message)[1] if kind == "error" else "the session closed during setup")
            else:
                if kind == "session.paused":
                    self._standby = True
                elif kind == "session.resumed":
                    self._standby = False
                    if (
                        self._pending_video_note is not None
                        and self._started
                        and not self._closing
                        and self._channel is not None
                        and self._channel.readyState == "open"
                    ):
                        note, self._pending_video_note = self._pending_video_note, None
                        self._channel.send(
                            json.dumps({"type": "session.thinking.append", "content": note, "delegation_id": None})
                        )
                for event in self._handle(message):
                    self._emit(event)
        except (RuntimeError, ValueError, TypeError) as exc:
            self._fail(str(exc))

    def _fail(self, detail: str) -> None:
        if self._closing:
            return
        self._closing = True
        message = f"GPT-Live WebRTC: {mask_secret(detail, [self._key])}"
        if not self._ready.done():
            self._ready.set_exception(RuntimeError(message))
        else:
            self._emit(RealtimeEvent(kind="error", message=message))
            self._emit(None)

    async def _receive_audio(self, track: Any) -> None:
        resampler = AudioResampler(format="s16", layout="mono", rate=self.output_rate)
        try:
            while True:
                frame = await track.recv()
                for output in resampler.resample(frame):
                    # FFmpeg aligns planes in memory. Only the actual samples belong to the stream.
                    pcm = bytes(output.planes[0])[: output.samples * 2]
                    for event in self._audio_events(pcm):
                        self._emit(event)
        except Exception as exc:
            self._fail(f"the incoming audio track ended: {str(exc) or type(exc).__name__}")

    async def _send_json(self, message: Dict[str, Any]) -> None:
        if not self._started or self._channel.readyState != "open":
            raise RuntimeError("GPT-Live WebRTC data channel is not ready")
        try:
            self._channel.send(json.dumps(message))
        except (ValueError, ConnectionError) as exc:
            raise RuntimeError(f"Could not send {message['type']} on the GPT-Live data channel: {exc}") from exc

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        if rate != self.input_rate:
            raise ValueError(f"GPT-Live expects microphone audio at {self.input_rate} Hz; got {rate} Hz")
        if not self._started or self._closing:
            raise RuntimeError("GPT-Live WebRTC is not connected")
        if pcm:
            await self._mic.chunks.put(pcm)

    def discard_pending_images(self) -> int:
        self._video_generation += 1
        if self._video is not None:
            self._video.clear()
        return super().discard_pending_images()

    async def _sync_video_note(self, note: str) -> None:
        if self._standby:
            self._pending_video_note = note
            return
        self._pending_video_note = None
        await self._send_thinking(note)

    async def send_video_frame(self, jpeg: bytes, *, allowed: Optional[Callable[[], bool]] = None) -> bool:
        """Push one gated live camera frame to the WebRTC H.264 video track."""
        if not self._started or self._closing:
            raise RuntimeError("GPT-Live WebRTC is not connected")
        video = self._video
        if video is None:
            raise RuntimeError("GPT-Live WebRTC was opened without a live video track")
        if allowed is not None and not allowed():
            return False
        generation = self._video_generation
        frame = await asyncio.to_thread(decode_video_frame, jpeg)
        if not self._started or self._closing or self._video is not video:
            raise RuntimeError("GPT-Live WebRTC disconnected during live video delivery")
        if generation != self._video_generation or (allowed is not None and not allowed()):
            return False

        def frame_allowed() -> bool:
            return (
                self._started
                and not self._closing
                and self._video is video
                and generation == self._video_generation
                and (allowed is None or allowed())
            )

        if not self._video_active and self._video_ever_started:
            await self._sync_video_note(VIDEO_RESUMED_NOTE)
            if not self._started or self._closing or self._video is not video:
                raise RuntimeError("GPT-Live WebRTC disconnected during live video delivery")
            if generation != self._video_generation or (allowed is not None and not allowed()):
                return False
        video.enqueue(frame, allowed=frame_allowed)
        self._video_active = True
        self._video_ever_started = True
        return True

    async def stop_video(self) -> None:
        """Drop queued frames immediately and inform the live voice that sharing paused."""
        self._video_generation += 1
        if self._video is not None:
            self._video.clear()
        if self._video_active:
            self._video_active = False
            if self._started and not self._closing and self._channel is not None and self._channel.readyState == "open":
                await self._sync_video_note(VIDEO_STOPPED_NOTE)

    async def close(self) -> Optional[Dict[str, float]]:
        self._video_generation += 1
        self._video_active = False
        if self._video is not None:
            self._video.clear()
        if self._peer is None:
            return self._final_usage
        try:
            return await self._end_session()
        finally:
            self._closing = True
            self._video_active = False
            if self._receiver is not None:
                self._receiver.cancel()
                await asyncio.gather(self._receiver, return_exceptions=True)
            self._mic.stop()
            if self._video is not None:
                self._video.stop()
                self._video = None
            self._video_transceiver = None
            await self._peer.close()
            self._peer = None
            if self._queue is not None:
                self._emit(None)
