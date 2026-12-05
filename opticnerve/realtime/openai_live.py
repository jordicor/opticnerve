"""OpenAI GPT-Live adapter: a full-duplex live voice that hands every action to a Responses backend.

Protocol, as used here (primary WebSocket):
  connect   wss://api.openai.com/v1/live/sessions  with  Authorization: Bearer <key>
            client: session.start {session: {model, instructions, audio{format, output.voice},
            delegation{type: responses, responses{model, instructions, tools, tool_choice,
            parallel_tool_calls, reasoning}}}}  ->  server: session.started
  audio in  session.input_audio.append {audio: base64}, continuously: the live model decides by
            itself when to speak, so there is no turn to commit and no response to cancel
  audio out session.output_audio.delta {delta}: one continuous stream, silence included, with no
            turn or end-of-speech marker; SpeechGate cuts it into spoken stretches (the turns)
  text      session.input_transcript.delta / session.output_transcript.delta {delta, start_ms, end_ms}
  tools     the voice delegates to the backend (session.delegation.created) and the backend's events
            arrive as response.event {delegation_id, event}; a call is the nested
            response.output_item.done whose item is a function_call {call_id, name, arguments}; the
            client answers response.item.create {function_call_output} (a picture goes inside its
            output, next to the JSON) and response.create to let the backend go on
  speak     session.instructions.append {content, delegation_id: null} (the pet opens a conversation)
  usage     session.usage.updated {usage.seconds} is cumulative; the backend's tokens come in the
            nested response.completed of each backend response
  end       session.close  ->  session.closed {reason, usage}

The live voice cannot see and calls no tool: pictures and tools belong to the backend, and its
answers come back to the voice, which says them. So the instructions are split: the voice gets
the pet with a delegation policy naming what the backend can do, the backend gets the same pet
with the rule that the voice speaks for it. Body language (express, gesture, move) is left out:
every call would be a round trip through the backend, so the head moves by itself while the pet
talks (live.GazeKeeper), as with Gemini's extended thinking.

Standby (session.wake_policy, idle_timeout_s, billed lower while paused) exists only on WebRTC:
the WebSocket refuses it ("Unknown parameter: 'session.wake_policy'", tried 2026-11-19).

Sources (checked 2026-11-19, plus probes of tool calls and pictures through the backend):
  https://developers.openai.com/api/docs/models/gpt-live-1.1
  https://developers.openai.com/api/docs/guides/live-conversations
  https://developers.openai.com/api/docs/guides/live-delegation
  https://developers.openai.com/api/docs/guides/live-prompting
  https://developers.openai.com/api/docs/guides/live-migration
  https://developers.openai.com/api/reference/resources/live/primary-websocket
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

from ..body import pcm16_rms
from ..config import Config
from ..errors import ConfigError
from . import RealtimeEvent, ToolSpec, require_api_key
from .audio import alaw_decode, alaw_encode
from .continuity import live_history
from .openai_compat import _error_text, _usage, function_tool
from .transport import WebSocketAdapter

LIVE_URL = "wss://api.openai.com/v1/live/sessions"
DEFAULT_LIVE_MODEL = "gpt-live-1.1"
TELEPHONE_RATE = 8000
WIDEBAND_RATE = 24000
# The backend's reasoning: low keeps the spoken answer quick (a tool round trip took about 2 s).
BACKEND_EFFORT = "low"
CLOSE_TIMEOUT_SECONDS = 5.0
# What follows the name, with room left in GPT-Live's 5 s burst for the audio heard while connecting.
OPENING_AUDIO_SECONDS = 3.0
# Transcript times are on the audio timeline, independent of packet delivery and the pet's spoken replies.
UTTERANCE_PAUSE_MS = 2000
DELEGATION_MAX_SILENCE_MS = 6000

# SpeechGate: the stream's silence sits at RMS 8..30 of 32768 and the voice above 300 (measured
# 2026-11-19), so a stretch opens on a clear voice frame, keeps going while frames stay above the
# breath level and ends after SPEECH_HANGOVER_MS without them; a short pre-roll keeps soft onsets.
GATE_FRAME_MS = 20
SPEECH_START_RMS = 0.009
SPEECH_KEEP_RMS = 0.002
SPEECH_HANGOVER_MS = 500
SPEECH_PREROLL_MS = 160

VOICE_POLICY = """How this conversation works: you only speak and listen. A backend does everything else for \
you (it looks with the camera, turns the head, searches, remembers, ends the conversation) and tells you the \
result; when these instructions say to call a tool or to use one, delegate it to the backend instead.

Backchannel policy: no backchannels. Stay quiet while the person speaks, and answer when they have finished.
Interruption policy: stop speaking when the person interrupts and listen to them.
Do not treat a cough, music, the TV or a conversation nearby as a request.

Delegation policy:
Backend tools:
{tools}
Delegate to the backend when:
- The person asks for something one of these tools does, or these instructions say to use one.
- The answer depends on what you see: you cannot see unless the backend looks.
- A correction changes work already requested.
- The person says goodbye or asks you to hang up: only the backend ends the conversation (end_conversation).
Do not delegate when:
- You can answer from the conversation or from a result the backend already gave you.
- You need a brief clarification to understand the request.
Delegate to the backend before giving an answer that depends on it, and do not guess the result while waiting."""

BACKEND_PREAMBLE = """You are the backend of a live voice: the voice talks with the person in real time and \
hands you what needs a tool. You never speak to the person yourself: the voice says what you answer, so answer \
in the language of the conversation, in one or two short sentences of plain words (no lists, no markdown). Do \
what was asked with your tools (look takes a fresh picture that you then see: describe only what it shows), and \
report the result as facts: what you saw, where the head points now, what you found. The instructions below \
describe the pet you act for, its tools and what it knows; they were written for the pet itself."""


@dataclass
class TimedUtterance:
    start_ms: int
    end_ms: int
    text: str


class SpeechGate:
    """Cuts the live model's continuous output (voice and silence alike) into spoken stretches.

    feed() returns ("speech", turn, pcm) pieces to play and ("end", turn, b"") once a stretch is
    over; silence between stretches is dropped, so the half duplex hears the pet only while it speaks.
    """

    def __init__(self, rate: int):
        self.rate = rate
        self._frame_bytes = rate * GATE_FRAME_MS // 1000 * 2
        self._rest = b""
        self._preroll: Deque[bytes] = deque(maxlen=SPEECH_PREROLL_MS // GATE_FRAME_MS)
        self._count = 0
        self._quiet_ms = 0
        self.turn = ""

    def feed(self, pcm: bytes) -> List[Tuple[str, str, bytes]]:
        data = self._rest + pcm
        whole = len(data) - len(data) % self._frame_bytes
        self._rest = data[whole:]
        pieces: List[Tuple[str, str, bytes]] = []
        speech = bytearray()
        for start in range(0, whole, self._frame_bytes):
            frame = data[start : start + self._frame_bytes]
            level = pcm16_rms(frame)
            if not self.turn:
                if level < SPEECH_START_RMS:
                    self._preroll.append(frame)
                    continue
                self._count += 1
                self.turn = f"speech-{self._count}"
                self._quiet_ms = 0
                speech.extend(b"".join(self._preroll))
                self._preroll.clear()
            speech.extend(frame)
            self._quiet_ms = 0 if level >= SPEECH_KEEP_RMS else self._quiet_ms + GATE_FRAME_MS
            if self._quiet_ms >= SPEECH_HANGOVER_MS:
                pieces.append(("speech", self.turn, bytes(speech)))
                pieces.append(("end", self.turn, b""))
                speech = bytearray()
                self.turn = ""
        if speech:
            pieces.append(("speech", self.turn, bytes(speech)))
        return pieces


def live_audio_format(telephone: bool) -> Dict[str, Any]:
    """Both directions; unlike Realtime, GPT-Live wants the rate even for A-law."""
    return {"type": "audio/pcma", "rate": TELEPHONE_RATE} if telephone else {"type": "audio/pcm", "rate": WIDEBAND_RATE}


def voice_instructions(instructions: str, tools: List[ToolSpec], web_search: bool) -> str:
    lines = [f"- {tool.name}: {tool.description}" for tool in tools]
    if web_search:
        lines.append("- web search: current or factual things (the weather, news, opening hours, a fact to check).")
    return instructions + "\n\n" + VOICE_POLICY.format(tools="\n".join(lines) or "- none")


def live_session_config(
    model: str,
    voice: str,
    instructions: str,
    tools: List[ToolSpec],
    backend_model: str,
    web_search: bool = True,
) -> Dict[str, Any]:
    """The voice and delegation backend shared by both transports."""
    output: Dict[str, Any] = {"voice": voice} if voice else {}
    backend_tools: List[Dict[str, Any]] = [{"type": "web_search"}] if web_search else []
    backend_tools.extend(function_tool(tool) for tool in tools)
    responses: Dict[str, Any] = {
        "model": backend_model,
        "instructions": BACKEND_PREAMBLE + "\n\n" + instructions,
        "reasoning": {"effort": BACKEND_EFFORT},
        # One call at a time: each answered call is followed by one response.create.
        "parallel_tool_calls": False,
    }
    if backend_tools:
        responses["tools"] = backend_tools
        responses["tool_choice"] = "auto"
    return {
        "model": model,
        "instructions": voice_instructions(instructions, tools, web_search),
        "audio": {"output": output},
        "delegation": {"type": "responses", "responses": responses},
    }


class LiveProtocol:
    """GPT-Live instructions, events, tools, audio gating and final usage on either transport."""

    def __init__(
        self,
        config: Config,
        model: str = "",
        voice: str = "",
        telephone: bool = True,
    ):
        self.config = config
        self._key = require_api_key(config.openai_api_key, "OPENAI_API_KEY", "openai-live")
        self.name = "openai-live"
        self.description = "OpenAI GPT-Live"
        self.model = (model or DEFAULT_LIVE_MODEL).strip()
        if not self.model.startswith("gpt-live"):
            raise ConfigError(
                f"The openai-live provider runs GPT-Live models (like {DEFAULT_LIVE_MODEL}); got {self.model}. "
                "Realtime models such as gpt-realtime-2.1-mini use --provider openai"
            )
        self.backend_model = config.realtime_backend_model
        self.voice = voice.strip()
        self.telephone = telephone
        # Pictures go to the backend (a vision model); the live voice itself takes none.
        self.supports_images = True
        self.body_language = False
        self.seeds_history = True
        self.renewable = True
        # GPT-Live drops audio sent faster than 1.2x real time in bursts over 5 s ("Input audio is arriving too
        # quickly"): the voice heard while the name was checked goes out as its last seconds only.
        self.opening_audio_seconds = OPENING_AUDIO_SECONDS
        # The live voice speaks by itself; the backend that runs the tools cannot keep it silent.
        self.silent_turns = False
        self.web_search = True
        self.input_rate = TELEPHONE_RATE if telephone else WIDEBAND_RATE
        self.output_rate = self.input_rate
        self._gate = SpeechGate(self.output_rate)
        self._voice_seconds = 0.0
        self._waiting_calls: Set[str] = set()
        # Pictures that go inside the next call result (the look of that call, a find_person meanwhile).
        self._pending_images: List[tuple[bytes, str]] = []
        self._speaker: Optional[TimedUtterance] = None
        self._delegation_id = ""
        self._delegation_ms: Optional[int] = None
        self._session_closed = asyncio.Event()
        self._started = False
        self._final_usage: Optional[Dict[str, float]] = None
        self.close_reason = ""
        self._delegations: Set[str] = set()
        self._backend_responses: Set[str] = set()
        self._backend_requested = False

    def _config(self, instructions: str, tools: List[ToolSpec], history: Sequence[Tuple[str, str]] = ()) -> Dict[str, Any]:
        session = live_session_config(self.model, self.voice, instructions, tools, self.backend_model, self.web_search)
        if history:
            session["input"] = live_history(history)
        return session

    def _session_started(self, message: Dict[str, Any]) -> None:
        expires = (message.get("session") or {}).get("expires_at")
        if isinstance(expires, bool) or not isinstance(expires, (int, float)) or not math.isfinite(expires):
            raise RuntimeError("GPT-Live sent no valid session.expires_at; cannot schedule conversation continuity")
        remaining = expires - time.time()
        if remaining <= 0:
            raise RuntimeError("GPT-Live returned an already expired session")
        self.session_deadline = time.monotonic() + remaining
        self._started = True

    async def _seed_backend(self, history: Sequence[Tuple[str, str]]) -> None:
        # The voice and its delegated Responses backend have separate conversation state.
        for item in live_history(history):
            await self._send_json({"type": "response.item.create", "item": item})

    def renewal_ready(self) -> bool:
        return (
            not (self._waiting_calls or self._delegations or self._backend_responses or self._backend_requested)
            and super().renewal_ready()
        )

    def discard_pending_images(self) -> int:
        count = len(self._pending_images)
        self._pending_images.clear()
        return count

    def delegated_utterance(self, delegation_id: str) -> Optional[Tuple[int, str]]:
        """Only the latest delegation can act on the speaker who requested it, even after a spoken acknowledgment."""
        speaker, offset = self._speaker, self._delegation_ms
        if not delegation_id or delegation_id != self._delegation_id or speaker is None or offset is None:
            return None
        if speaker.start_ms >= offset or not 0 <= offset - speaker.end_ms <= DELEGATION_MAX_SILENCE_MS:
            return None
        return speaker.start_ms, speaker.text

    def _input_transcript(self, message: Dict[str, Any], text: str) -> None:
        start, end = message.get("start_ms"), message.get("end_ms")
        if type(start) is not int or type(end) is not int or not 0 <= start < end or message.get("client_event_id"):
            # An appended context item or untimed text cannot authorize camera settings.
            self._speaker = None
            return
        previous = self._speaker
        if previous is not None and end <= previous.start_ms:
            return
        offset = self._delegation_ms
        if (
            previous is None
            or start - previous.end_ms >= UTTERANCE_PAUSE_MS
            or (offset is not None and previous.start_ms < offset <= start)
        ):
            self._speaker = TimedUtterance(start, end, text)
        else:
            previous.end_ms = max(previous.end_ms, end)
            previous.text += text

    async def send_image(self, jpeg: bytes, *, context: str = "") -> None:
        """A picture for the backend: inside the next call result while a call waits (an item between a
        call and its result would break the backend's input), otherwise queued for its next response
        (the picture taken as the conversation opens)."""
        if self._waiting_calls:
            self._pending_images.append((jpeg, context))
            return
        await self._send_json(
            {
                "type": "response.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": context or "A fresh picture from the camera, taken as the conversation opened.",
                        },
                        {"type": "input_image", "image_url": _data_url(jpeg)},
                    ],
                },
            }
        )

    async def send_text(self, text: str) -> None:
        """The live voice speaks first: an application instruction it acts on at once."""
        await self._send_json({"type": "session.instructions.append", "content": text, "delegation_id": None})

    async def send_tool_result(self, call_id: str, name: str, result: Dict[str, Any], silent: bool) -> None:
        """The backend always continues (response.create): the voice waits for its answer, even after a
        silent body action."""
        self._waiting_calls.discard(call_id)
        text = json.dumps(result, ensure_ascii=False)
        output: Any = text
        if self._pending_images:
            output = [{"type": "input_text", "text": text}]
            for jpeg, context in self._pending_images:
                if context:
                    output.append({"type": "input_text", "text": context})
                output.append({"type": "input_image", "image_url": _data_url(jpeg)})
            self._pending_images.clear()
        await self._send_json(
            {"type": "response.item.create", "item": {"type": "function_call_output", "call_id": call_id, "output": output}}
        )
        self._backend_requested = True
        await self._send_json({"type": "response.create"})

    async def cancel(self, unplayed_seconds: float) -> None:
        """Nothing to send: GPT-Live has no response to cancel. The session drops the rest of the stretch
        it cut and sends the microphone again, so the voice hears the person and yields by itself."""

    def resumable(self) -> bool:
        return False

    async def resume(self) -> None:
        raise RuntimeError(f"{self.description} sessions cannot be resumed")

    async def _end_session(self) -> Optional[Dict[str, float]]:
        """Wait for the final cumulative usage before releasing the transport."""
        if self._started and not self._closing:
            self._closing = True
            try:
                await self._send_json({"type": "session.close"})
                await asyncio.wait_for(self._session_closed.wait(), CLOSE_TIMEOUT_SECONDS)
            except (RuntimeError, TimeoutError) as exc:
                logging.getLogger(__name__).warning("GPT-Live final usage was not confirmed: %s", str(exc) or "close timed out")
        return self._final_usage

    # --- server events -----------------------------------------------------------------

    def _handle(self, message: Dict[str, Any]) -> List[RealtimeEvent]:
        kind = str(message.get("type", ""))
        if kind in ("session.paused", "session.resumed"):
            return [RealtimeEvent(kind=kind.split(".")[1])]
        if kind == "session.output_transcript.delta":
            text = str(message.get("delta") or "")
            return [RealtimeEvent(kind="transcript", text=text, role="assistant", turn=self._gate.turn)] if text else []
        if kind == "session.input_transcript.delta":
            text = str(message.get("delta") or "")
            if text:
                self._input_transcript(message, text)
            return [RealtimeEvent(kind="transcript", text=text, role="user")] if text else []
        if kind == "session.delegation.created":
            delegation = message.get("delegation") or {}
            self._delegations.add(str(delegation.get("id") or ""))
            offset = message.get("offset_ms")
            if type(offset) is int and offset >= 0 and (self._delegation_ms is None or offset >= self._delegation_ms):
                self._delegation_id = str(delegation.get("id") or "")
                self._delegation_ms = offset
            return []
        if kind == "response.event":
            return self._backend(message)
        if kind == "session.usage.updated":
            return self._voice_usage(message)
        if kind == "session.closed":
            return self._closed(message)
        if kind == "error":
            _, text = _error_text(message)
            return [RealtimeEvent(kind="error", message=f"{self.description}: {text}", fatal=False)]
        return []

    def _audio_events(self, pcm: bytes) -> List[RealtimeEvent]:
        events: List[RealtimeEvent] = []
        for piece, turn, chunk in self._gate.feed(pcm):
            if piece == "speech":
                events.append(RealtimeEvent(kind="audio", pcm=chunk, rate=self.output_rate, turn=turn))
            else:
                events.append(RealtimeEvent(kind="turn_complete", turn=turn))
        return events

    def _backend(self, message: Dict[str, Any]) -> List[RealtimeEvent]:
        event = message.get("event") or {}
        delegation = str(message.get("delegation_id") or "")
        kind = str(event.get("type") or "")
        if kind == "response.created":
            self._delegations.discard(delegation)
            self._backend_requested = False
            self._backend_responses.add(str((event.get("response") or {}).get("id") or ""))
            return []
        if kind == "response.output_item.done":
            item = event.get("item") or {}
            if item.get("type") != "function_call":
                return []
            call_id = str(item.get("call_id") or "")
            try:
                args = json.loads(item.get("arguments") or "{}")
            except ValueError:
                args = None
            self._waiting_calls.add(call_id)
            return [
                RealtimeEvent(
                    kind="tool_call",
                    call_id=call_id,
                    name=str(item.get("name") or ""),
                    args=args if isinstance(args, dict) else None,
                    turn=delegation,
                )
            ]
        if kind in ("response.completed", "response.failed", "response.incomplete"):
            self._delegations.discard(delegation)
            response = event.get("response") or {}
            self._backend_responses.discard(str(response.get("id") or ""))
            events: List[RealtimeEvent] = []
            usage = _usage(response)
            if usage is not None:
                events.append(RealtimeEvent(kind="usage", usage=usage))
            if kind != "response.completed":
                error = response.get("error") or response.get("incomplete_details") or kind
                events.append(RealtimeEvent(kind="error", message=f"{self.description} backend: {error}", fatal=False))
            return events
        if kind == "error":
            code, text = _error_text(event)
            return [RealtimeEvent(kind="error", message=f"{self.description} backend: {text or code}", fatal=False)]
        return []

    def _voice_usage(self, message: Dict[str, Any]) -> List[RealtimeEvent]:
        usage = message.get("usage") or {}
        seconds = float(usage.get("seconds") or 0.0) if isinstance(usage, dict) else 0.0
        # The server reports a running total; the session adds events up, so it gets the increase.
        delta = max(0.0, seconds - self._voice_seconds)
        self._voice_seconds = max(self._voice_seconds, seconds)
        return [RealtimeEvent(kind="usage", usage={"voice_seconds": delta})] if delta else []

    def _closed(self, message: Dict[str, Any]) -> List[RealtimeEvent]:
        self.close_reason = str(message.get("reason") or "")
        usage = message.get("usage") or {}
        if usage.get("seconds") is not None:
            self._final_usage = {"voice_seconds": float(usage["seconds"])}
            for name in ("active_seconds", "paused_seconds"):
                if name in usage:
                    self._final_usage[name] = float(usage[name])
        self._session_closed.set()
        if self._closing:
            return []
        # The server ended the session (its time limit, a safety filter, a lost upstream connection).
        self._closing = True
        return [
            RealtimeEvent(kind="error", message=f"{self.description} ended the session ({self.close_reason})", fatal=False),
            RealtimeEvent(kind="go_away"),
        ]


class OpenAILive(LiveProtocol, WebSocketAdapter):
    """GPT-Live on the primary WebSocket with A-law or wideband PCM."""

    def __init__(self, config: Config, model: str = "", voice: str = "", *, telephone: bool = True, url: str = LIVE_URL):
        LiveProtocol.__init__(self, config, model, voice, telephone)
        WebSocketAdapter.__init__(self, url, {"Authorization": f"Bearer {self._key}"})

    def fresh(self):
        return type(self)(self.config, self.model, self.voice, telephone=self.telephone, url=self._url)

    async def connect(self, instructions: str, tools: List[ToolSpec], history: Sequence[Tuple[str, str]] = ()) -> None:
        session = self._config(instructions, tools, history)
        session["audio"]["format"] = live_audio_format(self.telephone)
        await self._open()
        await self._send_raw({"type": "session.start", "event_id": "start", "session": session})
        while True:
            message = await self._recv_json()
            if message.get("type") == "session.started":
                self._session_started(message)
                break
            if message.get("type") == "error":
                _, text = _error_text(message)
                raise RuntimeError(f"{self.description} rejected the session: {text}")
        self._start_reader()
        await self._seed_backend(history)

    def _handle(self, message: Dict[str, Any]) -> List[RealtimeEvent]:
        if message.get("type") == "session.output_audio.delta":
            data = base64.b64decode(message.get("delta") or "")
            return self._audio_events(alaw_decode(data) if self.telephone else data)
        return super()._handle(message)

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        if rate != self.input_rate:
            raise ValueError(f"{self.description} expects microphone audio at {self.input_rate} Hz; got {rate} Hz")
        if pcm:
            payload = alaw_encode(pcm) if self.telephone else pcm
            await self._send_json({"type": "session.input_audio.append", "audio": base64.b64encode(payload).decode("ascii")})

    async def close(self) -> Optional[Dict[str, float]]:
        try:
            return await self._end_session()
        finally:
            await WebSocketAdapter.close(self)


def _data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
