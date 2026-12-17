"""Gemini Live Duplex 1 over the Live Interactions WebSocket.

The 16 kHz input clock keeps running through pauses. The 24 kHz output includes
silence even when idle. Caption streams can overlap and a single microphone
utterance can span several of them. Only the interaction status ends a request.
"""

from __future__ import annotations

import asyncio
import base64
import time
from contextlib import asynccontextmanager, suppress
from typing import Any, Sequence

from ..config import Config
from ..errors import ConfigError
from ..security import mask_secret
from . import CONNECT_TIMEOUT_SECONDS, RealtimeEvent, ToolSpec, require_api_key
from .audio import SpeechGate
from .continuity import history_context, recent_history
from .gemini import GEMINI_HISTORY_INSTRUCTIONS, GEMINI_INPUT_RATE, GEMINI_LIVE_DUPLEX_1, GEMINI_OUTPUT_RATE, THINKING_LEVELS
from .transport import WebSocketAdapter

LIVE_INTERACTIONS_URL = "wss://generativelanguage.googleapis.com/v1beta/interactions/live"
SILENCE_SECONDS = 0.1
CLOSE_TIMEOUT_SECONDS = 10.0


class GeminiLiveDuplex(WebSocketAdapter):
    name = "gemini"
    description = "Gemini Live Duplex 1"
    model = GEMINI_LIVE_DUPLEX_1
    input_rate = GEMINI_INPUT_RATE
    output_rate = GEMINI_OUTPUT_RATE
    supports_images = True
    supports_proactive_video = True
    continuous = True
    body_language = False
    silent_turns = False
    web_search = True
    seeds_history = True
    opening_audio_seconds = None

    def __init__(self, config: Config, voice: str = "", *, url: str = LIVE_INTERACTIONS_URL):
        key = require_api_key(config.gemini_api_key, "GEMINI_API_KEY", self.name)
        super().__init__(url, {"x-goog-api-key": key})
        self.thinking = config.realtime_thinking or "medium"
        if self.thinking not in THINKING_LEVELS:
            raise ConfigError("OPTICNERVE_REALTIME_THINKING for Gemini Live Duplex 1 must be low, medium, or high")
        self.voice = voice.strip()
        self._interaction_id = ""
        self._active = False
        self._transcripts: dict[str, str] = {}
        self._gate = SpeechGate(self.output_rate)
        self._image_lock = asyncio.Lock()
        self._last_image_at = -float("inf")
        self._next_silence_at = 0.0
        self._silence: asyncio.Task | None = None
        self._drained = asyncio.Event()
        self._completing = False
        self._completed = False
        self._failure = ""
        self.cumulative_usage: dict[str, float] = {}

    async def connect(self, instructions: str, tools: list[ToolSpec], history: Sequence[tuple[str, str]] = ()) -> None:
        generation = {"thinking_level": self.thinking, "audio_config": {"input_stream": "audio/pcm;rate=16000"}}
        if self.voice:
            generation["speech_config"] = [{"voice": self.voice}]
        create: dict[str, Any] = {
            "event_type": "interaction.create",
            "model": self.model,
            "store": False,
            "system_instruction": instructions,
            "generation_config": generation,
            "tools": [{"type": "google_search"}]
            + [
                {"type": "function", "name": tool.name, "description": tool.description, "parameters": tool.parameters}
                for tool in tools
            ],
        }
        recent = recent_history(history)
        if recent:
            create["system_instruction"] += GEMINI_HISTORY_INSTRUCTIONS
            create.update(input=history_context(recent), input_mode="silent")
        await self._attach(create)

    async def _attach(self, request: dict[str, Any]) -> None:
        expected = "interaction.connected" if self._interaction_id else "interaction.created"
        await self._open()
        try:
            await self._send_raw(request)
            async with asyncio.timeout(CONNECT_TIMEOUT_SECONDS):
                while True:
                    message = await self._recv_json()
                    for event in self._handle(message):
                        if event.kind == "error":
                            raise RuntimeError(event.message)
                        self._emit(event)
                    if any(item["event_type"] == expected for item in message.get("events", [message])):
                        break
            self._start_reader()
            self._next_silence_at = time.monotonic() + SILENCE_SECONDS
            if self._silence is None and not self._completing:
                self._silence = asyncio.create_task(self._keep_audio_running())
        except BaseException as exc:
            with suppress(Exception):
                await super().close()
            if isinstance(exc, TimeoutError):
                raise RuntimeError(f"Gemini Live Duplex 1 did not send {expected}") from exc
            raise

    def resumable(self) -> bool:
        return self._rotation_requested and bool(self._interaction_id)

    async def resume(self) -> None:
        if not self.resumable():
            raise RuntimeError("Gemini Live Duplex 1 did not request reconnection")
        # Detach the old transport, preserving every event up to its clean close.
        try:
            await self._ws.close()
            await self._reader
            if self._failure:
                raise RuntimeError(self._failure)
        except BaseException:
            # Cleanup must not interpret a failed detach as another request to reconnect.
            self._rotation_requested = False
            await self._stop_silence()
            with suppress(Exception):
                await super().close()
            raise
        if self._completed:
            return
        self._reader = self._ws = None
        self._rotation_requested = False
        await self._attach({"event_type": "interaction.connect", "id": self._interaction_id})

    async def _stop_silence(self) -> None:
        if self._silence is not None:
            self._silence.cancel()
            await asyncio.gather(self._silence, return_exceptions=True)
            self._silence = None

    async def _keep_audio_running(self) -> None:
        # Even while muted or waiting for a tool, inference advances only with input PCM.
        silence = base64.b64encode(bytes(int(self.input_rate * SILENCE_SECONDS) * 2)).decode("ascii")
        try:
            while True:
                # Follow the PCM clock. A timer that wakes a tick early must not skip a whole packet.
                deadline = self._next_silence_at
                await asyncio.sleep(deadline - time.monotonic())
                if self._drained.is_set() or self._completing:
                    return
                await self._wait_ready()
                if deadline == self._next_silence_at:
                    self._next_silence_at = deadline + SILENCE_SECONDS
                    await self._send_json({"event_type": "input.audio.append", "data": silence})
        except Exception as exc:
            self._emit(
                RealtimeEvent("error", message=f"{self.description} silence: {mask_secret(str(exc), self._headers.values())}")
            )

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        if rate != self.input_rate or len(pcm) % 2:
            raise ValueError("Gemini Live Duplex 1 needs 16 kHz mono PCM16")
        if pcm:
            self._next_silence_at = time.monotonic() + len(pcm) / 2 / rate + SILENCE_SECONDS
            await self._send_json({"event_type": "input.audio.append", "data": base64.b64encode(pcm).decode("ascii")})

    def speech_started(self, turn: int) -> None:
        """Order local voice admission after any calls already queued by the reader."""
        self._emit(RealtimeEvent("speech_started", turn=str(turn)))

    async def cancel(self, unplayed_seconds: float) -> None:
        """The session cuts local playback. Duplex keeps listening and has no response cancellation packet."""

    @asynccontextmanager
    async def image_slot(self):
        """Wait before taking the session's vision permission lock."""
        async with self._image_lock:
            # Faster frames on the same stream are silently dropped by the service.
            delay = self._last_image_at + 1.0 - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            await self._wait_ready()
            yield self._send_frame

    async def _send_frame(self, jpeg: bytes) -> None:
        # Never queue or replay a JPEG after the session's final permission and view checks.
        if not self._ready.is_set():
            raise RuntimeError("Gemini Live Duplex 1 disconnected during image delivery. No picture was sent.")
        await self._send_raw(
            {"event_type": "input.video.append", "mime_type": "image/jpeg", "data": base64.b64encode(jpeg).decode("ascii")}
        )
        self._last_image_at = time.monotonic()

    async def send_image(self, jpeg: bytes, *, context: str = "") -> None:
        if context:
            raise RuntimeError("Duplex image context must come from the initial instructions or a tool result")
        async with self.image_slot() as send:
            await send(jpeg)

    async def send_tool_result(self, call_id: str, name: str, result: dict[str, Any], silent: bool) -> None:
        await self._send_json(
            {
                "event_type": "function_result",
                "call_id": call_id,
                "name": name,
                "is_error": result.get("ok") is False,
                "result": result,
            }
        )

    def _handle(self, message: dict[str, Any]) -> list[RealtimeEvent]:
        events = []
        for event in message.get("events", [message]):
            if not isinstance(event, dict) or not event.get("event_type"):
                raise RuntimeError("Invalid Gemini Live Duplex 1 event")
            kind = event["event_type"]
            # Each update is a partial cumulative snapshot of this same interaction, even across sockets.
            if kind in ("interaction.status_update", "interaction.completed", "interaction.cancelled"):
                delta = {}
                for key, value in (event.get("usage") or {}).items():
                    if type(value) in (int, float):
                        change = value - self.cumulative_usage.get(key, 0)
                        if change:
                            delta[key] = change
                        self.cumulative_usage[key] = value
                if delta:
                    events.append(RealtimeEvent("usage", usage=delta))
            if kind == "interaction.created":
                identity = event.get("interaction_id")
                if self._interaction_id:
                    raise RuntimeError("Gemini Live Duplex 1 unexpectedly created another interaction")
                if not isinstance(identity, str) or not identity:
                    raise RuntimeError("Gemini Live Duplex 1 omitted the interaction ID")
                self._interaction_id = identity
            elif kind == "interaction.connected":
                if not self._interaction_id or event.get("interaction_id", self._interaction_id) != self._interaction_id:
                    raise RuntimeError("Gemini Live Duplex 1 reconnected to the wrong interaction")
            elif kind == "output.audio.append":
                pcm = base64.b64decode(event["data"], validate=True)
                for piece, segment, chunk in self._gate.feed(pcm):
                    if piece == "speech":
                        events.append(RealtimeEvent("audio", pcm=chunk, rate=self.output_rate, turn=segment))
            elif kind in ("output.transcript.start", "output.transcript.delta", "output.transcript.stop"):
                transcript = self._transcript(event)
                if transcript is not None:
                    events.append(transcript)
            elif kind == "function_call":
                if not event.get("call_id") or not event.get("name"):
                    raise RuntimeError("Gemini Live Duplex 1 omitted the function call ID or name")
                args = event.get("arguments")
                events.append(
                    RealtimeEvent(
                        "tool_call",
                        call_id=event["call_id"],
                        name=event["name"],
                        args=args if isinstance(args, dict) else ({} if args is None else None),
                    )
                )
            elif kind == "interaction.status_update":
                status = event.get("status")
                if status in ("in_progress", "requires_action") and not self._active:
                    self._active = True
                    events.append(RealtimeEvent("interaction_active"))
                elif status == "idle" and self._active:
                    self._active = False
                    events.append(RealtimeEvent("interaction_idle"))
                elif status in ("failed", "cancelled"):
                    self._drained.set()
                    events.append(RealtimeEvent("error", message=f"{self.description}: interaction {status}"))
            elif kind == "interaction.requires_reconnection" and not self._rotation_requested:
                self._rotation_requested = True
                self._ready.clear()
                if self._completing:
                    self._drained.set()
                else:
                    events.append(RealtimeEvent("go_away"))
            elif kind == "interaction.completed":
                self._completed = True
                self._drained.set()
                if not self._completing:
                    events.append(RealtimeEvent("error", message="Gemini Live Duplex 1 ended the interaction unexpectedly"))
                self._closing = True
            elif kind in ("error", "interaction.cancelled"):
                if kind == "interaction.cancelled":
                    self._drained.set()
                error = event.get("error") or {}
                detail = mask_secret(str(error.get("message") or error.get("code") or kind), self._headers.values())
                events.append(RealtimeEvent("error", message=f"{self.description}: {detail}"))
            # Unknown informational events include step.* echoes of the client's own inputs.
        return events

    def _emit(self, event: RealtimeEvent | None) -> None:
        # A generic error can precede the completion acknowledgment, even during close().
        if event is None:
            self._drained.set()
        elif event.kind == "error":
            self._failure = self._failure or event.message
        super()._emit(event)

    def _transcript(self, event: dict[str, Any]) -> RealtimeEvent | None:
        identity = event.get("transcript_id")
        if not isinstance(identity, str) or not identity:
            raise RuntimeError("Gemini Live Duplex 1 omitted the transcript ID")
        kind = event["event_type"]
        if kind == "output.transcript.start":
            role = {"user": "user", "model": "assistant"}.get(event.get("source"))
            if not role or identity in self._transcripts:
                raise RuntimeError("Invalid Gemini Live Duplex 1 transcript start")
            self._transcripts[identity] = role
            return RealtimeEvent("transcript_start", role=role, turn=identity)
        if identity not in self._transcripts:
            raise RuntimeError("Gemini Live Duplex 1 sent a transcript without its start")
        if kind == "output.transcript.stop":
            return RealtimeEvent("transcript_stop", role=self._transcripts.pop(identity), turn=identity)
        if event.get("transcription_type") == "final" and event.get("text"):
            return RealtimeEvent("transcript", role=self._transcripts[identity], turn=identity, text=event["text"])
        return None

    async def _request_completion(self) -> None:
        if self._rotation_requested or self._reader.done() or self._drained.is_set():
            return
        try:
            await self._send_raw({"event_type": "interaction.complete"})
        except RuntimeError:
            await self._drain_rotation_notice(self._ws)
            if not self._rotation_requested and not self._completed:
                raise
        else:
            await self._drained.wait()

    async def close(self, *, rotate=None) -> dict[str, float] | None:
        try:
            self._completing = True
            # A keepalive waiting for the next socket must never follow interaction.complete.
            await self._stop_silence()
            if self._reader is None:
                if self._failure:
                    raise RuntimeError(self._failure)
                return None
            try:
                async with asyncio.timeout(CLOSE_TIMEOUT_SECONDS):
                    await self._request_completion()
                    if self.resumable() and not self._failure and not self._completed:
                        # One announced rotation can precede or cross the completion request.
                        self._drained.clear()
                        await (rotate or self.resume)()
                        await self._request_completion()
            except TimeoutError as exc:
                raise RuntimeError(self._failure or "Gemini Live Duplex 1 timed out waiting for interaction.completed") from exc
            except RuntimeError as exc:
                if self._failure:
                    raise RuntimeError(self._failure) from exc
                raise
            if self._failure:
                raise RuntimeError(self._failure)
            if not self._completed:
                raise RuntimeError("Gemini Live Duplex 1 closed before interaction.completed")
            return self.cumulative_usage or None
        finally:
            await super().close()
