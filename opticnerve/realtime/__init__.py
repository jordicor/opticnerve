"""Low-latency realtime voice conversations through the camera (speech-to-speech models).

A realtime conversation streams audio both ways over WebSocket or WebRTC:

  camera mic -> AudioStream -> gate + half duplex -> provider -> VoiceBus -> camera speaker

Modules:
  audio          VoiceBus (continuous audio to the camera speaker through go2rtc),
                 LocalSpeaker (laptop speaker for home tests) and G.711 A-law helpers
  transport      the JSON-over-WebSocket plumbing the adapters share
  gemini         Google Gemini Live adapter
  openai_compat  OpenAI Realtime (GA) and xAI Grok Voice adapters
  openai_live    OpenAI GPT-Live adapter (a live voice that delegates tools to a Responses backend)
  elevenlabs     ElevenLabs Agents adapter (their speech chain around a chosen LLM, Claude by default)
  tools          the body actions the model may call (express, gesture, move, look...)
  budget         minutes spent per day, so a forgotten session cannot run up a bill
  session        voice gate, half duplex, barge-in, timers and the daily budget

Every provider adapter has the same small async interface (connect, send_audio,
send_image, send_tool_result, cancel, events, resumable, resume, close) and yields
the normalized RealtimeEvent below, so the session never sees provider JSON.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Protocol, Sequence, Tuple
from urllib.parse import urlparse

from ..config import REALTIME_PROVIDERS, REALTIME_TRANSPORTS, Config, is_loopback_url
from ..errors import ConfigError
from ..proc import uv_sync_hint

VISION_MODES = ("off", "on-demand")
EVENT_KINDS = (
    "audio",
    "speech_started",
    "transcript_start",
    "transcript",
    "transcript_stop",
    "tool_call",
    "interrupted",
    "interaction_active",
    "interaction_idle",
    "turn_complete",
    "paused",
    "resumed",
    "usage",
    "error",
    "go_away",
)
WEBSOCKETS_HINT = f"Missing websockets. Install the optional extra: {uv_sync_hint('realtime')}"
CONNECT_TIMEOUT_SECONDS = 15.0
MAX_MESSAGE_BYTES = 16 * 1024 * 1024


@dataclass
class VisionState:
    """Image sharing for one live run. A mode change invalidates captures already in progress; ``on_change``
    hears the new mode (a 'live' tells the other places, places.mark_vision)."""

    mode: str = "off"
    revision: int = field(default=0, init=False)
    on_change: Optional[Callable[[str], None]] = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.mode not in VISION_MODES:
            raise ConfigError(f"Unknown vision mode: {self.mode}. Use one of: {', '.join(VISION_MODES)}")

    def set_enabled(self, enabled: bool) -> None:
        mode = "on-demand" if enabled else "off"
        if mode != self.mode:
            self.invalidate_captures()
            self.mode = mode
            if self.on_change is not None:
                self.on_change(mode)

    def invalidate_captures(self) -> None:
        self.revision += 1

    def allows(self, revision: int) -> bool:
        return self.mode == "on-demand" and self.revision == revision

    def require(self, revision: int) -> None:
        if not self.allows(revision):
            raise ConfigError(f"Image sharing is {self.mode}. This visual action has no current permission.")


@dataclass(frozen=True)
class RealtimeEvent:
    """One provider event, normalized.

    audio          pcm (s16le mono) at rate, belonging to model turn ``turn``
    speech_started a new microphone utterance, even if the previous interaction is still active
    transcript_start/stop  a caption stream identified by ``turn`` and ``role``, not a microphone boundary
    transcript     text fragment said by role ("user" or "assistant")
    tool_call      call_id, name and args (None when the model sent unparsable arguments)
    interrupted    the provider heard the user start speaking (and stopped its turn, if any)
    interaction_active  the provider is still working between spoken segments or during a tool call
    interaction_idle    the continuous provider finished processing a request
    turn_complete  the model turn ``turn`` is finished
    paused/resumed standby started / inference is ready on the same connection
    usage          provider usage counters (tokens) in ``usage``
    error          ``message``; ``fatal`` False for errors the session may only log
    go_away        the provider will close the connection in ``time_left`` seconds
    """

    kind: str
    pcm: bytes = b""
    rate: int = 0
    text: str = ""
    role: str = ""
    call_id: str = ""
    name: str = ""
    args: Optional[Dict[str, Any]] = None
    turn: str = ""
    usage: Optional[Dict[str, Any]] = None
    message: str = ""
    fatal: bool = True
    time_left: Optional[float] = None

    def __post_init__(self) -> None:
        if self.kind not in EVENT_KINDS:
            raise ValueError(f"Unknown realtime event kind: {self.kind}")


@dataclass(frozen=True)
class ToolSpec:
    """One function the model may call.

    parameters is a JSON-schema object (types in lowercase, no additionalProperties),
    the subset every provider accepts. body_action marks actions that run on the body
    while the model keeps talking: the session answers them before the head moves, and
    OpenAI-compatible providers get that result without
    a new response.
    """

    name: str
    description: str
    parameters: Dict[str, Any]
    body_action: bool = False

    def __post_init__(self) -> None:
        if _schema_has(self.parameters, "additionalProperties"):
            raise ValueError(f"Tool {self.name}: ElevenLabs Agents rejects additionalProperties in tool parameters")


def _schema_has(schema: Any, key: str) -> bool:
    if isinstance(schema, dict):
        return key in schema or any(_schema_has(value, key) for value in schema.values())
    if isinstance(schema, list):
        return any(_schema_has(value, key) for value in schema)
    return False


class RealtimeProvider(Protocol):
    """What RealtimeSession needs from a provider adapter."""

    name: str
    model: str
    input_rate: int
    output_rate: int
    supports_images: bool
    # For a delegated voice, the current speaker's (utterance ID, transcript) for a tool's delegation.
    delegated_utterance: Optional[Callable[[str], Optional[Tuple[int, str]]]]
    # False when the model's function calls cannot wait (Gemini extended thinking): every body-action
    # result would start another reply, so it gets no gesture tools and the head moves by itself.
    body_language: bool
    # The bridge's skip_turn keeps a turn silent: the session drops what the model says after it in that turn
    # (its turn ids last until the turn completes). ElevenLabs agents have a built-in skip_turn instead.
    silent_turns: bool
    # At most this much of the voice heard before connecting is sent when the conversation opens (its last
    # seconds); None sends all of it.
    opening_audio_seconds: Optional[float]
    # The provider searches the web itself (a built-in tool the bridge only switches on).
    web_search: bool

    # Takes the lines of earlier conversations as real turns before this one (connect's history).
    seeds_history: bool
    context_updates: bool
    renewable: bool
    # Monotonic deadline supplied by the provider, not the user's conversation limit.
    session_deadline: Optional[float]

    def fresh(self) -> "RealtimeProvider":
        """A disconnected adapter with identical configuration, for planned renewal only."""
        ...

    def renewal_ready(self) -> bool: ...

    async def connect(self, instructions: str, tools: List[ToolSpec], history: Sequence[Tuple[str, str]] = ()) -> None:
        """``history``: (role, text) lines, only for a provider that seeds_history."""
        ...

    async def send_audio(self, pcm: bytes, rate: int) -> None: ...

    async def send_image(self, jpeg: bytes, *, context: str = "") -> None: ...

    def discard_pending_images(self) -> int:
        """Drop pictures still waiting inside the adapter and return their count."""
        ...

    async def send_text(self, text: str) -> None:
        """A written user turn the model answers aloud (the pet opens a conversation itself)."""
        ...

    async def send_context(self, text: str) -> None:
        """Application state for the next response; does not request a spoken turn."""
        ...

    async def send_tool_result(self, call_id: str, name: str, result: Dict[str, Any], silent: bool) -> None: ...

    async def cancel(self, unplayed_seconds: float) -> None: ...

    def events(self) -> AsyncIterator[RealtimeEvent]: ...

    def resumable(self) -> bool: ...

    async def resume(self) -> None: ...

    async def close(self) -> Optional[Dict[str, float]]:
        """End the event stream after queued events and return any final cumulative counters."""
        ...


def require_websockets_connect():
    """websockets' asyncio client (websockets >= 13)."""
    try:
        from websockets.asyncio.client import connect
    except ImportError as exc:
        raise RuntimeError(WEBSOCKETS_HINT) from exc
    return connect


def validate_ws_url(url: str) -> str:
    """Provider endpoints must use TLS; plain ws:// is only accepted on this machine (tests, local proxies)."""
    scheme = urlparse(url).scheme
    if scheme == "wss" or (scheme == "ws" and is_loopback_url(url)):
        return url
    raise ConfigError(f"Realtime endpoint must use wss:// (ws:// only on 127.0.0.1/localhost); got {url}")


def require_api_key(value: str, variable: str, provider: str) -> str:
    if not value:
        raise ConfigError(f"Missing {variable} for the {provider} realtime provider. Add it to the bridge home .env")
    return value


def require_proactive_video(provider: RealtimeProvider) -> None:
    """Validate the opt-in before opening devices or starting a paid conversation."""
    if not getattr(provider, "supports_proactive_video", False):
        if getattr(provider, "name", "") == "openai-live":
            raise ConfigError("Proactive vision with OpenAI Live requires gpt-live-1.2 over --transport webrtc")
        raise ConfigError(
            "Proactive vision requires Gemini Live 1, Gemini Live Duplex 1, Gemini 4 Live, or OpenAI GPT-Live 1.2 over WebRTC"
        )


def create_provider(
    config: Config,
    name: str,
    *,
    model: str = "",
    voice: str = "",
    vision: str = "off",
    telephone: bool = True,
    transport: str = "websocket",
    standby_seconds: Optional[int] = None,
    wake_threshold: Optional[float] = None,
    speech_eagerness: str = "",
    language: Optional[str] = None,
) -> RealtimeProvider:
    """Build the adapter for one provider; fails before any network traffic on bad config.

    telephone=True selects G.711 A-law at 8 kHz both ways where the provider supports
    it (the camera backchannel is G.711 at 8 kHz anyway); False keeps wideband PCM for a
    laptop speaker and microphone. Without ``voice`` the persona's voice for this provider is used
    (persona.json realtime_voices), so every conversation sounds the same.

    ``language`` is for an ElevenLabs agent, whose speech recognition and voice follow it: spoken_languages.AUTO
    or one of its AGENT_LANGUAGES (None: the configured language). Other providers speak what their instructions say.
    """
    if name not in REALTIME_PROVIDERS:
        raise ConfigError(f"Unknown realtime provider: {name}. Use one of: {', '.join(REALTIME_PROVIDERS)}")
    if transport not in REALTIME_TRANSPORTS:
        raise ConfigError(f"Unknown realtime transport: {transport}. Use websocket or webrtc")
    if transport == "webrtc" and name != "openai-live":
        raise ConfigError("WebRTC requires --provider openai-live")
    eagerness = (speech_eagerness or config.realtime_speech_eagerness).strip().lower()
    if eagerness:
        from .openai_live import validate_speech_eagerness

        validate_speech_eagerness(eagerness)
        if name != "openai-live":
            raise ConfigError("OPTICNERVE_REALTIME_SPEECH_EAGERNESS / --speech-eagerness requires --provider openai-live")
    if standby_seconds is not None:
        if transport != "webrtc":
            raise ConfigError("OPTICNERVE_REALTIME_STANDBY_SECONDS requires --transport webrtc")
        if type(standby_seconds) is not int or not 5 <= standby_seconds <= 60:
            raise ConfigError("OPTICNERVE_REALTIME_STANDBY_SECONDS must be a whole number from 5 to 60")
    if wake_threshold is not None:
        if standby_seconds is None:
            raise ConfigError("OPTICNERVE_REALTIME_WAKE_THRESHOLD requires OPTICNERVE_REALTIME_STANDBY_SECONDS")
        if not 0 <= wake_threshold <= 1:
            raise ConfigError("OPTICNERVE_REALTIME_WAKE_THRESHOLD must be within 0..1")
    if not voice:
        from ..personas import active_persona

        voice = active_persona(config).realtime_voices.get(name, "")
    if vision not in VISION_MODES:
        raise ConfigError(f"Unknown vision mode: {vision}. Use one of: {', '.join(VISION_MODES)}")
    provider: RealtimeProvider
    if name == "gemini":
        from .gemini import GEMINI_LIVE_DUPLEX_1, GeminiLive

        if (model or "").strip() == GEMINI_LIVE_DUPLEX_1:
            from .gemini_duplex import GeminiLiveDuplex

            provider = GeminiLiveDuplex(config, voice)
        else:
            provider = GeminiLive(config, model, voice)
    elif name == "elevenlabs":
        from .elevenlabs import ElevenLabsAgent

        provider = ElevenLabsAgent(config, model, voice, telephone=telephone, language=language)
    elif transport == "webrtc":
        from .openai_live_webrtc import OpenAILiveWebRTC

        provider = OpenAILiveWebRTC(config, model, voice, telephone, standby_seconds, wake_threshold, speech_eagerness=eagerness)
    elif name == "openai-live":
        from .openai_live import OpenAILive

        provider = OpenAILive(config, model, voice, telephone=telephone, speech_eagerness=eagerness)
    else:
        from .openai_compat import OpenAICompatRealtime

        provider = OpenAICompatRealtime(config, name, model, voice, telephone=telephone)
    if vision != "off" and not provider.supports_images:
        raise ConfigError(f"The {name} realtime model does not accept images; use --vision off")
    return provider
