"""OpenAI Realtime (GA) and xAI Grok Voice adapters: the same event protocol over a raw WebSocket.

Protocol, as used here:
  connect   wss://<host>/v1/realtime?model=<model>  with  Authorization: Bearer <key>
            server: session.created  ->  client: session.update  ->  server: session.updated
  audio in  input_audio_buffer.append {audio: base64}; the server VAD commits turns and
            creates responses by itself (semantic_vad on OpenAI, server_vad on xAI)
  audio out response.output_audio.delta {response_id, item_id, content_index, delta}
            (xAI also documents response.audio.delta), transcript in
            response.output_audio_transcript.delta, end of turn in response.done (+ usage)
  barge-in  input_audio_buffer.speech_started; the client sends response.cancel and
            conversation.item.truncate {item_id, content_index, audio_end_ms} for audio it never played
  tools     response.function_call_arguments.done {call_id, name, arguments}; the client answers
            conversation.item.create {type: function_call_output, call_id, output} and, when the
            model should react to the result, response.create
  images    conversation.item.create {type: message, role: user, content: [{type: input_image,
            image_url: data:image/jpeg;base64,...}]}  (OpenAI only)
  text      conversation.item.create {type: message, role: user, content: [{type: input_text, text}]}
            and response.create (a written turn the model answers aloud)

Formats: with telephone=True both directions use G.711 A-law at 8 kHz ({"type": "audio/pcma"}),
which is what the camera backchannel plays anyway; otherwise 24 kHz PCM. A-law is decoded
here, so the session always handles s16le.

Differences handled per provider: OpenAI's GA session (session.type "realtime",
audio.input.turn_detection, audio.output.voice, far/near-field noise reduction) versus
xAI's flat session (voice and turn_detection at the top level). xAI documents no image
input, so vision is refused before connecting.

Sources (checked 2026-10-25):
  https://developers.openai.com/api/docs/guides/realtime-websocket
  https://developers.openai.com/api/docs/guides/realtime-conversations
  https://developers.openai.com/api/reference/resources/realtime/client-events
  https://developers.openai.com/api/reference/resources/realtime/server-events
  https://developers.openai.com/api/docs/models/gpt-realtime-2.1-mini
  https://docs.x.ai/developers/model-capabilities/audio/voice-agent
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlencode

from ..config import Config
from ..errors import ConfigError
from . import RealtimeEvent, ToolSpec, require_api_key
from .audio import alaw_decode, alaw_encode
from .continuity import history_context, recent_history
from .transport import WebSocketAdapter

TELEPHONE_RATE = 8000
WIDEBAND_RATE = 24000
AUDIO_DELTA_EVENTS = ("response.output_audio.delta", "response.audio.delta")
TRANSCRIPT_DELTA_EVENTS = ("response.output_audio_transcript.delta", "response.audio_transcript.delta")
USER_TRANSCRIPT_EVENTS = ("conversation.item.input_audio_transcription.completed",)
# Errors that only say a cancel or truncate raced with the end of a response.
BENIGN_ERROR_CODES = ("response_cancel_not_active",)
MAX_TRACKED_RESPONSES = 64


@dataclass(frozen=True)
class ProviderInfo:
    url: str
    default_model: str
    key_attr: str
    key_env: str
    supports_images: bool
    ga_session: bool
    # A search the provider runs itself ({"type": "web_search"} next to the functions).
    web_search: bool = False


PROVIDERS: Dict[str, ProviderInfo] = {
    "openai": ProviderInfo(
        url="wss://api.openai.com/v1/realtime",
        default_model="gpt-realtime-2.1-mini",
        key_attr="openai_api_key",
        key_env="OPENAI_API_KEY",
        supports_images=True,
        ga_session=True,
    ),
    "xai": ProviderInfo(
        url="wss://api.x.ai/v1/realtime",
        default_model="grok-voice-latest",
        key_attr="xai_api_key",
        key_env="XAI_API_KEY",
        supports_images=False,
        ga_session=False,
        web_search=True,
    ),
}


def audio_format(telephone: bool) -> Dict[str, Any]:
    return {"type": "audio/pcma"} if telephone else {"type": "audio/pcm", "rate": WIDEBAND_RATE}


def function_tool(tool: ToolSpec) -> Dict[str, Any]:
    return {"type": "function", "name": tool.name, "description": tool.description, "parameters": tool.parameters}


def session_update_message(
    provider: str, instructions: str, tools: List[ToolSpec], voice: str = "", telephone: bool = True
) -> Dict[str, Any]:
    info = PROVIDERS[provider]
    fmt = audio_format(telephone)
    if info.ga_session:
        output: Dict[str, Any] = {"format": fmt}
        if voice:
            output["voice"] = voice
        session: Dict[str, Any] = {
            "type": "realtime",
            "instructions": instructions,
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    "format": fmt,
                    "turn_detection": {"type": "semantic_vad", "create_response": True, "interrupt_response": True},
                    # The camera microphone hears the room from a distance; a laptop microphone is close.
                    "noise_reduction": {"type": "far_field" if telephone else "near_field"},
                    # The person's own words: a spoken PIN is checked against them, the conversation memory
                    # keeps them, and REC (which can close this socket) carries them on.
                    "transcription": {"model": "gpt-transcribe"},
                },
                "output": output,
            },
        }
    else:
        session = {
            "instructions": instructions,
            "turn_detection": {"type": "server_vad"},
            "audio": {"input": {"format": fmt}, "output": {"format": fmt}},
        }
        if voice:
            session["voice"] = voice
    built_in: List[Dict[str, Any]] = [{"type": "web_search"}] if info.web_search else []
    if tools or built_in:
        session["tools"] = built_in + [function_tool(tool) for tool in tools]
        session["tool_choice"] = "auto"
    return {"type": "session.update", "session": session}


def _usage(response: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None
    return {
        "input_tokens": int(usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
    }


def _error_text(message: Dict[str, Any]) -> tuple[str, str]:
    error = message.get("error")
    if not isinstance(error, dict):
        return "", str(error or message)
    return str(error.get("code") or ""), str(error.get("message") or error.get("type") or error)


class OpenAICompatRealtime(WebSocketAdapter):
    """OpenAI Realtime GA or xAI Grok Voice session."""

    def __init__(
        self,
        config: Config,
        provider: str,
        model: str = "",
        voice: str = "",
        *,
        telephone: bool = True,
        url: Optional[str] = None,
    ):
        if provider not in PROVIDERS:
            raise ConfigError(f"Unknown OpenAI-compatible realtime provider: {provider}. Use one of: {', '.join(PROVIDERS)}")
        info = PROVIDERS[provider]
        key = require_api_key(getattr(config, info.key_attr), info.key_env, provider)
        self.name = provider
        self.description = {"openai": "OpenAI Realtime", "xai": "xAI Grok Voice"}[provider]
        self.model = (model or info.default_model).strip()
        if provider == "openai" and self.model.startswith("gpt-live"):
            raise ConfigError(f"{self.model} is a GPT-Live model, which has its own API: use --provider openai-live")
        self.voice = voice.strip()
        self.telephone = telephone
        self.supports_images = info.supports_images
        # The bridge decides when a tool result makes the model speak (response.create): body tools stay.
        self.body_language = True
        self.seeds_history = True
        # A tool result starts a new response here, so a turn cannot be kept silent this way.
        self.silent_turns = False
        self.opening_audio_seconds = None
        self.web_search = info.web_search
        self.input_rate = TELEPHONE_RATE if telephone else WIDEBAND_RATE
        self.output_rate = self.input_rate
        super().__init__(f"{url or info.url}?{urlencode({'model': self.model})}", {"Authorization": f"Bearer {key}"})
        self._active_response = ""
        # A response.create sent and not yet answered (response.created or an error): another waits as pending.
        self._response_asked = False
        self._server_interrupted = False
        self._response_pending = False
        self._response_audio: Dict[str, bool] = {}
        self._call_responses: Dict[str, str] = {}
        # [item_id, content_index, samples received] of the newest audio content part.
        self._audio_item: Optional[List[Any]] = None

    async def connect(self, instructions: str, tools: List[ToolSpec], history: Sequence[Tuple[str, str]] = ()) -> None:
        await self._open()
        await self._expect("session.created")
        await self._send_raw(session_update_message(self.name, instructions, tools, self.voice, self.telephone))
        await self._expect("session.updated")
        self._start_reader()
        if history:
            await self._add_text(history_context(recent_history(history)))

    async def _expect(self, event_type: str) -> None:
        while True:
            message = await self._recv_json()
            kind = message.get("type")
            if kind == event_type:
                return
            if kind == "error":
                _, text = _error_text(message)
                raise RuntimeError(f"{self.description} rejected the session: {text}")

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        if rate != self.input_rate:
            raise ValueError(f"{self.description} expects microphone audio at {self.input_rate} Hz; got {rate} Hz")
        if not pcm:
            return
        payload = alaw_encode(pcm) if self.telephone else pcm
        await self._send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(payload).decode("ascii")})

    async def send_image(self, jpeg: bytes, *, context: str = "") -> None:
        if not self.supports_images:
            raise RuntimeError(f"{self.description} does not accept images")
        data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        content = ([{"type": "input_text", "text": context}] if context else []) + [
            {"type": "input_image", "image_url": data_url}
        ]
        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": content},
            }
        )

    async def _add_text(self, text: str) -> None:
        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]},
            }
        )

    async def send_text(self, text: str) -> None:
        await self._add_text(text)
        await self._respond()

    async def _respond(self) -> None:
        """One response at a time: while one runs or was just asked for, the next is asked once it ends."""
        if self._active_response or self._response_asked:
            self._response_pending = True
        else:
            self._response_asked = True
            await self._send_json({"type": "response.create"})

    async def send_tool_result(self, call_id: str, name: str, result: Dict[str, Any], silent: bool) -> None:
        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": call_id, "output": json.dumps(result, ensure_ascii=False)},
            }
        )
        response_id = self._call_responses.pop(call_id, "")
        # A silent body action needs no new response, unless the model only called the tool and said nothing.
        if silent and self._response_audio.get(response_id, False):
            return
        await self._respond()

    async def cancel(self, unplayed_seconds: float) -> None:
        if self._active_response and not self._server_interrupted:
            await self._send_json({"type": "response.cancel"})
        self._server_interrupted = False
        self._response_pending = False
        if self._audio_item is not None:
            item_id, content_index, samples = self._audio_item
            played_ms = max(0, int(samples * 1000 / self.output_rate - unplayed_seconds * 1000))
            self._audio_item = None
            await self._send_json(
                {
                    "type": "conversation.item.truncate",
                    "item_id": item_id,
                    "content_index": content_index,
                    "audio_end_ms": played_ms,
                }
            )

    def resumable(self) -> bool:
        return False

    async def resume(self) -> None:
        raise RuntimeError(f"{self.description} sessions cannot be resumed")

    # --- server events -----------------------------------------------------------------

    async def _after_handle(self) -> None:
        if self._response_pending and not (self._active_response or self._response_asked):
            self._response_pending = False
            await self._respond()

    def _handle(self, message: Dict[str, Any]) -> List[RealtimeEvent]:
        kind = str(message.get("type", ""))
        if kind in AUDIO_DELTA_EVENTS:
            return self._audio_delta(message)
        if kind in TRANSCRIPT_DELTA_EVENTS:
            text = str(message.get("delta") or "")
            return (
                [RealtimeEvent(kind="transcript", text=text, role="assistant", turn=str(message.get("response_id", "")))]
                if text
                else []
            )
        if kind in USER_TRANSCRIPT_EVENTS:
            text = str(message.get("transcript") or "").strip()
            return [RealtimeEvent(kind="transcript", text=text, role="user")] if text else []
        if kind == "response.created":
            response = message.get("response") or {}
            self._active_response = str(response.get("id") or "response")
            self._response_asked = False
            return []
        if kind == "input_audio_buffer.speech_started":
            if self._active_response:
                # interrupt_response=true: the server cancels the response itself.
                self._server_interrupted = True
            return [RealtimeEvent(kind="interrupted", turn=self._active_response)]
        if kind == "response.function_call_arguments.done":
            return [self._tool_call(message)]
        if kind == "response.done":
            return self._response_done(message)
        if kind == "error":
            code, text = _error_text(message)
            if code in BENIGN_ERROR_CODES:
                return []  # a late cancel's answer: a response.create asked meanwhile is still coming
            self._response_asked = False  # a response.create it refused is no longer coming
            return [RealtimeEvent(kind="error", message=f"{self.description}: {text}", fatal=False)]
        return []

    def _audio_delta(self, message: Dict[str, Any]) -> List[RealtimeEvent]:
        data = base64.b64decode(message.get("delta") or "")
        if not data:
            return []
        pcm = alaw_decode(data) if self.telephone else data
        response_id = str(message.get("response_id") or self._active_response)
        item_id = str(message.get("item_id") or "")
        content_index = int(message.get("content_index") or 0)
        samples = len(pcm) // 2
        if self._audio_item is not None and self._audio_item[:2] == [item_id, content_index]:
            self._audio_item[2] += samples
        else:
            self._audio_item = [item_id, content_index, samples]
        self._response_audio[response_id] = True
        return [RealtimeEvent(kind="audio", pcm=pcm, rate=self.output_rate, turn=response_id)]

    def _tool_call(self, message: Dict[str, Any]) -> RealtimeEvent:
        call_id = str(message.get("call_id") or "")
        self._call_responses[call_id] = str(message.get("response_id") or self._active_response)
        try:
            args = json.loads(message.get("arguments") or "{}")
        except ValueError:
            args = None
        return RealtimeEvent(
            kind="tool_call",
            call_id=call_id,
            name=str(message.get("name") or ""),
            args=args if isinstance(args, dict) else None,
            turn=self._call_responses[call_id],
        )

    def _response_done(self, message: Dict[str, Any]) -> List[RealtimeEvent]:
        response = message.get("response") or {}
        response_id = str(response.get("id") or self._active_response)
        self._active_response = ""
        self._server_interrupted = False
        while len(self._response_audio) > MAX_TRACKED_RESPONSES:
            del self._response_audio[next(iter(self._response_audio))]
        events: List[RealtimeEvent] = []
        usage = _usage(response)
        if usage is not None:
            events.append(RealtimeEvent(kind="usage", usage=usage))
        if response.get("status") == "failed":
            details = response.get("status_details") or {}
            error = details.get("error") if isinstance(details, dict) else None
            text = (error or {}).get("message") if isinstance(error, dict) else None
            events.append(
                RealtimeEvent(kind="error", message=f"{self.description} response failed: {text or details}", fatal=False)
            )
        events.append(RealtimeEvent(kind="turn_complete", turn=response_id))
        return events
