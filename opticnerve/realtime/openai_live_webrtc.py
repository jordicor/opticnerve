"""GPT-Live over WebRTC. RTP carries audio and the ordered data channel carries commands and events."""

from __future__ import annotations

import asyncio
import json
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import requests

from ..config import Config
from ..errors import ConfigError
from ..proc import uv_sync_hint
from ..security import mask_secret
from . import CONNECT_TIMEOUT_SECONDS, RealtimeEvent, ToolSpec
from .openai_compat import _error_text
from .openai_live import LiveProtocol
from .transport import EventStream, decode_message

try:
    from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
    from av import AudioFrame, AudioResampler
except ImportError as exc:
    raise ConfigError(f"WebRTC needs aiortc and PyAV. Install them with {uv_sync_hint('webrtc')}") from exc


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
    ):
        LiveProtocol.__init__(self, config, model, voice, telephone)
        EventStream.__init__(self)
        self._standby_seconds = standby_seconds
        self._wake_threshold = wake_threshold
        self._peer: Optional[RTCPeerConnection] = None
        self._channel: Any = None
        self._mic = MicrophoneTrack(self.input_rate)
        self._receiver: Optional["asyncio.Task[None]"] = None
        self._ready: Optional["asyncio.Future[None]"] = None
        self.session_id = ""

    def fresh(self):
        return type(self)(self.config, self.model, self.voice, self.telephone, self._standby_seconds, self._wake_threshold)

    async def connect(self, instructions: str, tools: List[ToolSpec], history: Sequence[Tuple[str, str]] = ()) -> None:
        self._queue = asyncio.Queue()
        self._ready = asyncio.get_running_loop().create_future()
        # The hosted server supplies a reachable ICE candidate. No third-party STUN server is needed.
        peer = self._peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        peer.addTrack(self._mic)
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

        session = self._config(instructions, tools, history)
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
        await self._seed_backend(history)

    async def _start_session(self, peer: RTCPeerConnection, session: Dict[str, Any]) -> None:
        self.session_id, answer = await asyncio.to_thread(_create_session, self._key, session, peer.localDescription.sdp)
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

    async def close(self) -> Optional[Dict[str, float]]:
        if self._peer is None:
            return self._final_usage
        try:
            return await self._end_session()
        finally:
            self._closing = True
            if self._receiver is not None:
                self._receiver.cancel()
                await asyncio.gather(self._receiver, return_exceptions=True)
            self._mic.stop()
            await self._peer.close()
            self._peer = None
            if self._queue is not None:
                self._emit(None)
