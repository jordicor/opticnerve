"""Authenticated browser/Android audio sessions using the existing voice providers."""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import math
import secrets
import ssl
import time
import wave
from contextlib import AsyncExitStack, suppress
from dataclasses import replace
from http import HTTPStatus
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import urlsplit

from .. import __version__
from ..config import Config
from ..errors import ConfigError
from ..image_edit import image_editor
from ..launcher import cli_name
from ..live import VOICE_VOLUME_FILE, VoiceVolume
from ..paths import camera_runtime_file
from ..realtime import VisionState, create_provider, require_proactive_video
from ..realtime.gemini import DEFAULT_GEMINI_MODEL, GEMINI_LIVE_1, GEMINI_LIVE_DUPLEX_1, PROACTIVE_VIDEO_MODELS
from ..realtime.openai_live import DEFAULT_LIVE_MODEL, GPT_LIVE_1_1, GPT_LIVE_1_2, supports_live_video
from ..realtime.session import RealtimeSession
from ..security import mask_secret
from ..spoken_languages import AUTO, LANGUAGES, configured
from .acoustics import AudioCheck
from .app_help import HelpLibrary
from .audio import MIC_PACKET, PhoneMicrophone, PhoneSpeaker
from .audio_routes import RoutedSpeech, audio_state
from .contract import PROTOCOL_VERSION, require_protocol
from .preferences import ConversationPreferences, Reviews, read_custom, review, reviewer_for
from .recording_voice import RecordingState, stable_recording
from .remote import PhonePeer, execute_command, gateway_capabilities
from .suggestions import Suggestions
from .tools import CompanionTools
from .voice_confirmation import VoiceCommandPolicy

ASSETS = {
    "/": ("index.html", "text/html"),
    "/client.js": ("client.js", "text/javascript"),
    "/audio-worklet.js": ("audio-worklet.js", "text/javascript"),
    "/contract.json": ("contract.json", "application/json"),
}


def no_name_recognizer() -> str:
    return (
        "Companion voice needs local-whisper or local-http to recognize its name. "
        f"Run '{cli_name()} setup --hearing' and select local speech recognition."
    )


# The phone says why it ended a voice (End conversation, a call, a missing headset) in a short line.
MAX_STOP_REASON_CHARS = 300


def prepare_attention(config, language):
    """``language``: the code the name recognizer hears the conversation's language by (None: it detects it)."""
    from ..live import Attention, local_transcriber
    from ..personas import active_persona, pet_name

    transcribe = local_transcriber(config, language)
    if transcribe is None:
        raise ConfigError(no_name_recognizer())
    name = pet_name(config, active_persona(config))
    # Warm the existing recognizer before microphone streaming starts.
    language = "es" if config.language == "es" else "en"
    with files("opticnerve").joinpath("data", "hearing", f"check.{language}.wav").open("rb") as source:
        with wave.open(source) as clip:
            transcribe(clip.readframes(clip.getnframes()), clip.getframerate())
    return name, Attention(None, name, transcribe)


def pairing_token(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("x", encoding="ascii") as handle:
            handle.write(secrets.token_urlsafe(32))
    token = path.read_text(encoding="ascii").strip()
    if len(token) < 32 or len(token) > 128 or not token.isascii() or any(char.isspace() for char in token):
        raise ConfigError(f"Invalid companion token file: {path}; remove it to generate a new token")
    return token


def server_tls(host: str, certificate: str | None, key: str | None):
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError as exc:
        raise ConfigError("Bind to an explicit IP address or localhost") from exc
    if bool(certificate) != bool(key):
        raise ConfigError("Provide both --tls-cert and --tls-key")
    if not certificate:
        if not loopback:
            raise ConfigError("Companion connections outside localhost require HTTPS: provide --tls-cert and --tls-key")
        return None
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(certificate, key)
    return context


def export_pairing(path: Path, url: str, token: str):
    parsed = urlsplit(url)
    if (
        parsed.scheme != "wss"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path != "/session"
    ):
        raise ConfigError("Use a trusted wss://server:port/session URL for the pairing file")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"url": url, "token": token}), encoding="utf-8")


PROVIDER_LABELS = {
    "gemini": "Gemini Live",
    "openai": "OpenAI Realtime",
    "openai-live": "OpenAI Live",
    "xai": "Grok Voice",
}
# A camera whose state is late for this long ends the session; shorter gaps are cellular jitter.
STALE_CAMERA_SECONDS = 10.0
# The server reports the camera state, or that it is late, this often; the phone gives up after ten quiet seconds.
HEARTBEAT_SECONDS = 1.0


class SessionClosed(Exception):
    """The phone ended the camera session itself (stop, or its socket closed cleanly)."""


class VoiceStopped(Exception):
    """The phone ended the voice (End conversation, or its audio failed) while the voice was starting."""


def companion_brains(config: Config, agent_llms: list[dict]) -> list[dict]:
    """The voice brains a phone may pick, as its selector groups them: a family (Gemini Live, GPT-Live, ElevenLabs
    Agent), then for an agent its vendor (Claude, GPT...) and model. The configured one comes first (the phone's
    default), then the live voices whose keys exist, then ``agent_llms`` (elevenlabs.agent_llms)."""
    from ..realtime.elevenlabs import DEFAULT_LLM, llm_label, llm_vendor

    allow_images = config.share_images
    webrtc_video = find_spec("aiortc") is not None and find_spec("av") is not None
    brains: list[dict] = []

    def add(provider: str, model: str, vision: bool):
        vision = vision and allow_images
        if provider == "elevenlabs":
            family, vendor, choice, label = "ElevenLabs Agent", llm_vendor(model), llm_label(model, False), llm_label(model)
        else:
            family, vendor, choice, label = PROVIDER_LABELS[provider], "", model, PROVIDER_LABELS[provider]
        detail = family if provider == "elevenlabs" else model
        if provider == "gemini" and model == DEFAULT_GEMINI_MODEL:
            label, detail = "Gemini 4 Live", "Fast voice turns"
            choice = f"{label} (fast turns)"
        elif provider == "gemini" and model == GEMINI_LIVE_1:
            label, detail = "Gemini Live 1", "Voice turns in 70+ languages"
            choice = f"{label} (70+ languages)"
        elif provider == "gemini" and model == GEMINI_LIVE_DUPLEX_1:
            label, detail = "Gemini Live Duplex 1", "Continuous voice, optimized for English. May skip camera actions."
            choice = f"{label} (continuous, best in English)"
        elif provider == "openai-live" and model == GPT_LIVE_1_2:
            label = "GPT-Live 1.2"
            detail = "Full-duplex voice and live video" if (webrtc_video and allow_images) else "Full-duplex voice"
            choice = f"{label} (full-duplex)"
        elif provider == "openai-live" and model == GPT_LIVE_1_1:
            label, detail = "GPT-Live 1.1", "Full-duplex voice"
            choice = f"{label} (full-duplex)"
        brain = {
            "id": f"{provider}:{model}",
            "provider": provider,
            "model": model,
            "family": family,
            "vendor": vendor,
            "choice": choice,
            "label": label,
            "detail": detail,
            "vision": vision,
            "proactive_video": allow_images
            and (
                (provider == "gemini" and model in (*PROACTIVE_VIDEO_MODELS, GEMINI_LIVE_DUPLEX_1))
                or (provider == "openai-live" and supports_live_video(model) and webrtc_video)
            ),
        }
        if brain["id"] not in {known["id"] for known in brains}:
            brains.append(brain)

    defaults = {"gemini": DEFAULT_GEMINI_MODEL, "openai-live": DEFAULT_LIVE_MODEL, "elevenlabs": DEFAULT_LLM}
    configured = config.realtime_provider
    agent_vision = {llm["llm"]: llm["vision"] for llm in agent_llms}
    # The configured model was asked for on purpose: it is offered even if ElevenLabs no longer lists it.
    add(
        configured,
        config.realtime_model or defaults.get(configured, ""),
        agent_vision.get(config.realtime_model or DEFAULT_LLM, True) if configured == "elevenlabs" else configured != "xai",
    )
    if config.gemini_api_key:
        add("gemini", DEFAULT_GEMINI_MODEL, True)
        add("gemini", GEMINI_LIVE_1, True)
        add("gemini", GEMINI_LIVE_DUPLEX_1, True)
    if config.openai_api_key:
        add("openai-live", GPT_LIVE_1_2, True)
        add("openai-live", GPT_LIVE_1_1, True)
    for llm in agent_llms:
        add("elevenlabs", llm["llm"], llm["vision"])
    return brains


def review_message(identity, verdict):
    return {
        "type": "custom_instructions_review",
        "id": identity,
        "ok": True,
        "accepted": verdict.accepted,
        "reason": verdict.reason,
    }


def review_failed(identity, error):
    return {"type": "custom_instructions_review", "id": identity, "ok": False, "error": error}


class CompanionServer:
    def __init__(
        self,
        config: Config,
        token: str,
        camera_factory,
        *,
        provider_factory=None,
        review=None,
        brains=None,
        web_search=None,
        max_minutes: float = 10,
        idle_timeout: float = 90,
    ):
        """``web_search`` (question, language) -> a short answer (brains.chatgpt.web_answer) gives web_search to the
        brains without a search of their own; None leaves them without one."""
        if not math.isfinite(max_minutes) or not max_minutes > 0 or not 0 < idle_timeout <= 3600:
            raise ConfigError("Companion sessions need a finite positive limit in minutes and idle timeout of 0..3600 seconds")
        self.config = config
        self.token = token
        self.camera_factory = camera_factory
        self.provider_factory = provider_factory or self._provider
        # (brain, text) -> Verdict: the check of custom instructions.
        self.review = review or self._review
        if brains is None:
            from ..realtime.elevenlabs import agent_llms

            # Read once at startup, at home: the agent LLMs ElevenLabs runs now.
            brains = companion_brains(config, agent_llms(config) if config.elevenlabs_api_key else [])
        self.brains = brains
        if not self.brains:
            raise ConfigError("The companion needs at least one voice brain")
        self.web_search = web_search
        # The product's guide for its AI, read once at startup so a broken article fails at home.
        self.guide = HelpLibrary.load(Path(config.product_help), config.product_app_languages) if config.product_help else None
        # Verdicts on custom instructions already checked, read now so a broken file fails at home.
        self.reviews = Reviews()
        # The image model that draws suggestion pictures, chosen by the owner; a missing key fails at home.
        self.suggestion_editor = image_editor(config)
        self.max_minutes = max_minutes
        self.idle_timeout = idle_timeout
        self._active = False

    def _provider(self, vision, brain, language, *, coaching: bool = False):
        """``language``: AUTO or a spoken_languages code, the language the conversation is held in."""
        config = self.config
        # Thinking belongs to the configured model. A different Gemini choice uses its own default.
        if (
            config.realtime_thinking
            and brain["provider"] == "gemini"
            and (config.realtime_provider != "gemini" or brain["model"] != (config.realtime_model or DEFAULT_GEMINI_MODEL))
        ):
            config = replace(config, realtime_thinking="")
        if config.realtime_speech_eagerness and brain["provider"] != self.config.realtime_provider:
            config = replace(config, realtime_speech_eagerness="")
        transport = (
            "webrtc"
            if coaching and brain["provider"] == "openai-live" and supports_live_video(brain["model"])
            else (self.config.realtime_transport if brain["provider"] == self.config.realtime_provider else "websocket")
        )
        provider = create_provider(
            config,
            brain["provider"],
            model=brain["model"],
            # The configured voice belongs to the configured provider; another one speaks with its default.
            voice=self.config.realtime_voice if brain["provider"] == self.config.realtime_provider else "",
            vision=vision,
            telephone=False,
            transport=transport,
            language=AUTO if language == AUTO else LANGUAGES[language].agent,
        )
        provider.supports_images = provider.supports_images and brain["vision"]
        return provider

    def _searcher(self, preferences):
        """web_search for one conversation, answering in the language the phone chose (or the question's)."""
        if self.web_search is None:
            return None
        language = "the language of the question" if preferences.language is None else preferences.language.name
        return lambda question: self.web_search(question, language)

    async def _review(self, brain, text):
        """The check of custom instructions, by the model fixed for this brain (preferences.REVIEWERS)."""
        return await review(reviewer_for(brain), self.config, text, self._review_agent)

    def _review_agent(self, reviewer):
        return create_provider(
            replace(self.config, realtime_speech_eagerness=""),
            "elevenlabs",
            model=reviewer.model,
            vision="off",
            telephone=False,
            language=configured(self.config.language).agent,
        )

    def check(self):
        """Fail before listening, not outdoors at the first conversation: the name recognizer and every offered
        brain's configuration (keys, model, voice, transport, images), without opening any network connection."""
        from ..live import local_transcriber

        if local_transcriber(self.config, self.config.language) is None:
            raise ConfigError(no_name_recognizer())
        for brain in self.brains:
            for language in (AUTO, configured(self.config.language).code):
                provider = self._provider("on-demand" if brain["vision"] else "off", brain, language)
                if brain.get("proactive_video"):
                    coaching = (
                        self._provider("on-demand", brain, language, coaching=True)
                        if brain["provider"] == "openai-live"
                        else provider
                    )
                    require_proactive_video(coaching)

    def _brain(self, identity):
        if identity is None:
            return self.brains[0]
        for brain in self.brains:
            if brain["id"] == identity:
                return brain
        raise ValueError("Unknown companion brain")

    def _safe_error(self, error):
        return mask_secret(str(error) or type(error).__name__, [self.token, *self.config.secret_values()])[:800]

    async def http_request(self, connection, request):
        from websockets.datastructures import Headers
        from websockets.http11 import Response

        path = urlsplit(request.path).path
        if path == "/session":
            origin = request.headers.get("Origin")
            if origin is not None and urlsplit(origin).netloc != request.headers.get("Host"):
                return connection.respond(HTTPStatus.FORBIDDEN, "Cross-origin companion connections are refused")
            return None
        if path not in ASSETS:
            return connection.respond(HTTPStatus.NOT_FOUND, "Not found")
        asset, mime = ASSETS[path]
        content = files("opticnerve.companion").joinpath("web", asset).read_bytes()
        if asset == "client.js":
            marker = b"__OPTICNERVE_PROTOCOL_VERSION__"
            if content.count(marker) != 1:
                raise RuntimeError("The browser client must declare exactly one protocol version placeholder")
            content = content.replace(marker, str(PROTOCOL_VERSION).encode("ascii"))
        headers = Headers(
            {
                "Content-Type": mime + "; charset=utf-8",
                "Content-Length": str(len(content)),
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'unsafe-inline'; "
                "img-src 'self' blob: data:; connect-src 'self'; frame-ancestors 'none'",
                "Permissions-Policy": "microphone=(self), camera=()",
            }
        )
        return Response(200, "OK", headers, content)

    async def handle(self, websocket):
        peer = None
        claimed = False
        try:
            if urlsplit(websocket.request.path).path != "/session":
                await websocket.close(1008, "Use /session")
                return
            raw = await asyncio.wait_for(websocket.recv(), 10)
            if not isinstance(raw, str) or len(raw) > 1024:
                raise ConfigError("Send the companion authentication message first")
            auth = json.loads(raw)
            if (
                not isinstance(auth, dict)
                or auth.get("type") != "auth"
                or auth.get("role") not in ("browser", "gateway")
                or not isinstance(auth.get("token"), str)
                or not hmac.compare_digest(auth["token"].encode(), self.token.encode())
            ):
                await websocket.close(1008, "Invalid companion credentials")
                return
            require_protocol(auth.get("version"))
            camera_capabilities = gateway_capabilities(auth.get("camera")) if auth["role"] == "gateway" else None
            if self._active:
                await websocket.close(1008, "A companion session already owns this camera")
                return
            self._active = claimed = True
            await websocket.send(json.dumps({"type": "protocol", "version": PROTOCOL_VERSION, "engine_version": __version__}))
            if auth["role"] == "gateway":
                # The phone opens its physical camera only after verifying our
                # contract. Do not issue the initial status RPC until it is ready.
                try:
                    # First pairing includes separate bounded Bluetooth, user
                    # approval, Wi-Fi and video startup stages on the phone.
                    raw = await asyncio.wait_for(websocket.recv(), 180)
                except TimeoutError as exc:
                    raise ConfigError("The phone did not finish connecting its camera within 180 seconds") from exc
                if not isinstance(raw, str) or len(raw) > 1024:
                    raise ConfigError("Expected the gateway camera_ready message")
                opened = json.loads(raw)
                if not isinstance(opened, dict) or opened.get("type") != "camera_ready":
                    raise ConfigError("Expected the gateway camera_ready message")
                require_protocol(opened.get("version"))
            peer = PhonePeer(websocket)
            if auth["role"] == "gateway":
                peer.camera_capabilities = camera_capabilities
            await self._connected(peer, auth["role"])
        except Exception as exc:
            detail = self._safe_error(exc)
            print(f"[companion] {detail}", flush=True)
            with suppress(Exception):
                await websocket.send(json.dumps({"type": "error", "message": detail}))
                await websocket.close(1011, "Companion session ended")
        finally:
            if peer is not None:
                peer.close()
            if claimed:
                self._active = False

    async def _connected(self, peer: PhonePeer, role: str):
        """One camera session. Voice periods come and go inside it: a voice failure, a goodbye or the time
        limit ends only the voice, so a recording keeps running; the camera, the phone link or Stop end it all."""
        start = asyncio.Event()
        audio_ready = asyncio.Event()
        # End conversation from the phone: it ends the voice at any stage, also while it is still starting.
        stop_voice = asyncio.Event()
        stopped_because = {"reason": ""}
        start_options = {}
        state = {
            "camera": None,
            "mic": None,
            "out": None,
            "session": None,
            "voices": 0,
            "remaining": self.max_minutes,
            "audio_routes": None,
        }
        controls: set[asyncio.Task] = set()
        recording = RecordingState()

        async def control(message):
            identity = message.get("id")
            if not isinstance(identity, str) or len(identity) > 64:
                raise ValueError("Camera control needs a short request id")
            try:
                camera = state["camera"]
                if camera is None:
                    raise RuntimeError("Camera is still connecting")
                command = message.get("command")
                result = await asyncio.to_thread(execute_command, camera, command, message.get("arguments", {}))
                if command in {"start_recording", "stop_recording"}:
                    recording.observe(stable_recording(result), time.monotonic())
                await peer.send({"type": "control_result", "id": identity, "ok": True, "result": result})
            except Exception as exc:
                await peer.send({"type": "control_result", "id": identity, "ok": False, "error": self._safe_error(exc)})

        def reap_controls():
            for task in list(controls):
                if task.done():
                    task.result()
                    controls.remove(task)
            for task in list(checks):
                if task.done():
                    if not task.cancelled():
                        task.result()
                    checks.remove(task)

        checks: set[asyncio.Task] = set()

        async def check_custom(message):
            """Custom instructions saved on the phone, checked now rather than when a conversation starts."""
            identity = message.get("id")
            if not isinstance(identity, str) or len(identity) > 64:
                raise ValueError("A custom instructions check needs a short request id")
            try:
                text = read_custom(message.get("text"))
                if not text:
                    raise ValueError("There are no custom instructions to check")
                # Never the server's first brain by default: the text goes to the provider of the brain the phone picked.
                if not isinstance(message.get("brain"), str):
                    raise ValueError("A custom instructions check needs the voice brain that will follow them")
                brain = self._brain(message["brain"])
                verdict = await self.reviews.verdict(text, reviewer_for(brain), lambda: self.review(brain, text))
            except Exception as exc:
                await peer.send(review_failed(identity, self._safe_error(exc)))
                return
            await peer.send(review_message(identity, verdict))

        async def receive():
            async for raw in peer.websocket:
                if isinstance(raw, bytes):
                    if not raw or raw[0] != MIC_PACKET:
                        raise ValueError("Unexpected microphone packet")
                    if state["mic"] is not None:
                        state["mic"].feed(raw[1:])
                    elif not state["voices"]:
                        raise ValueError("Microphone audio before any conversation")
                    # Otherwise these are the last packets of a voice that has just ended.
                    continue
                message = json.loads(raw)
                if not isinstance(message, dict):
                    raise ValueError("Companion messages must be JSON objects")
                kind = message.get("type")
                if kind == "camera_response" and role == "gateway":
                    peer.resolve(message)
                elif kind == "recording_state" and role == "gateway":
                    value = message.get("recording")
                    if not peer.camera_capabilities["can_record"] or type(value) is not bool:
                        raise ValueError("Invalid native recording state from the phone")
                    recording.observe(value, time.monotonic())
                elif kind == "start":
                    if start.is_set() or (voice is not None and not voice.done()):
                        raise ValueError("A voice conversation is already running")
                    vision = message.get("vision", "off")
                    VisionState(vision)
                    if not self.config.share_images and vision != "off":
                        raise ValueError("Image sharing is disabled on this server (OPTICNERVE_SHARE_IMAGES=false)")
                    start_options.update(vision=vision, brain=self._brain(message.get("brain")))
                    coaching = message.get("pocket_coaching", False)
                    if type(coaching) is not bool:
                        raise ValueError("pocket_coaching must be a boolean")
                    if coaching and (
                        role != "gateway"
                        or not self.config.share_images
                        or vision != "on-demand"
                        or not start_options["brain"].get("proactive_video", False)
                    ):
                        raise ValueError(
                            "Pocket visual coaching needs the Android gateway, image sharing, and a compatible model"
                        )
                    start_options["pocket_coaching"] = coaching
                    start_options["command_policy"] = (
                        VoiceCommandPolicy.read(message.get("command_policy")) if role == "gateway" else VoiceCommandPolicy()
                    )
                    start_options["preferences"] = ConversationPreferences.read(message)
                    # A voice_stop that arrived after the previous voice ended does not touch this one.
                    stop_voice.clear()
                    start.set()
                elif kind == "audio_ready":
                    if state["mic"] is not None:
                        if role == "gateway":
                            state["audio_routes"] = audio_state(message.get("state"))
                        state["mic"].arm()
                        audio_ready.set()
                    elif not state["voices"]:
                        raise ValueError("Audio confirmation before any conversation")
                    # Otherwise the voice it confirms ended while the confirmation was on its way.
                elif kind == "audio_routes" and role == "gateway":
                    routes = audio_state(message.get("state"))
                    current = state["audio_routes"]
                    if (
                        state["mic"] is not None
                        and current is not None
                        and current["session"] == routes["session"]
                        and routes["observed_ns"] >= current["observed_ns"]
                    ):
                        state["audio_routes"] = routes
                        if state["session"] is not None:
                            state["session"].audio_routes_changed(routes)
                elif kind == "playback":
                    # Late playback reports can follow the end of a voice.
                    if state["out"] is not None:
                        state["out"].playback(message.get("epoch"), message.get("queued_ms"), message.get("received_ms"))
                elif kind == "voice_stop":
                    reason = message.get("reason")
                    if not isinstance(reason, str) or not reason.strip() or len(reason) > MAX_STOP_REASON_CHARS:
                        raise ValueError("voice_stop needs the phone's short reason")
                    stopped_because["reason"] = reason.strip()
                    stop_voice.set()
                    if state["session"] is not None:
                        state["session"].request_stop()
                elif kind == "control":
                    reap_controls()
                    if controls and message.get("command") != "stop":
                        await peer.send(
                            {"type": "control_result", "id": message.get("id"), "ok": False, "error": "Camera is busy"}
                        )
                    elif len(controls) >= 2:
                        raise RuntimeError("Too many camera commands")
                    else:
                        task = asyncio.create_task(control(message))
                        controls.add(task)
                elif kind == "review_custom_instructions":
                    reap_controls()
                    # The newest text replaces one still being checked.
                    for task in checks:
                        task.cancel()
                    checks.add(asyncio.create_task(check_custom(message)))
                elif kind == "stop":
                    if state["session"] is not None:
                        state["session"].request_stop()
                    return
                else:
                    raise ValueError("Unknown or out-of-order companion message")
            raise RuntimeError("Phone disconnected")

        receiver = asyncio.create_task(receive())
        monitor = voice = None

        async def health():
            """Camera state every second, and a heartbeat every second even while a status request hangs: the
            phone ends a session whose server goes quiet, and a status may wait up to eight seconds for its reply."""
            fresh_at = time.monotonic()
            probe = None
            try:
                while True:
                    reap_controls()
                    began = time.monotonic()
                    if probe is None:
                        probed_at = began
                        probe = asyncio.create_task(asyncio.to_thread(state["camera"].status))
                    await asyncio.wait((probe,), timeout=HEARTBEAT_SECONDS)
                    if not probe.done():
                        late = time.monotonic() - fresh_at
                        if late > STALE_CAMERA_SECONDS:
                            raise RuntimeError(
                                f"No fresh camera state for {STALE_CAMERA_SECONDS:g} s: the camera does not answer"
                            )
                        await peer.send({"type": "camera_late", "seconds": round(late, 1)})
                        continue
                    finished, probe = probe, None
                    try:
                        camera_state = finished.result()
                    except RuntimeError as exc:
                        late = time.monotonic() - fresh_at
                        if late > STALE_CAMERA_SECONDS:
                            raise RuntimeError(f"No fresh camera state for {STALE_CAMERA_SECONDS:g} s: {exc}") from exc
                        await peer.send({"type": "camera_late", "seconds": round(late, 1)})
                    else:
                        fresh_at = time.monotonic()
                        recording.observe(stable_recording(camera_state), probed_at)
                        await peer.send({"type": "camera_status", "state": camera_state})
                    await asyncio.sleep(max(0.0, HEARTBEAT_SECONDS - (time.monotonic() - began)))
            finally:
                if probe is not None:
                    # Its worker thread ends with the camera request's own timeout.
                    probe.cancel()

        async def wait_for_start():
            waiter = asyncio.create_task(start.wait())
            try:
                done, _ = await asyncio.wait((waiter, receiver, monitor), return_when=asyncio.FIRST_COMPLETED)
                if receiver in done:
                    await receiver
                    raise SessionClosed()
                if monitor in done:
                    await monitor
            finally:
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)

        async def watch_microphone(mic):
            while True:
                await asyncio.sleep(1)
                mic.level()

        async def unless_stopped(step):
            """One step of starting a voice; End conversation from the phone abandons it."""
            step = asyncio.ensure_future(step)
            stopped = asyncio.create_task(stop_voice.wait())
            try:
                await asyncio.wait((step, stopped), return_when=asyncio.FIRST_COMPLETED)
            except asyncio.CancelledError:
                # The voice itself was cancelled: its step must not run on alone (a review keeps a paid connection).
                step.cancel()
                raise
            finally:
                stopped.cancel()
            if not step.done():
                # A step running in a worker thread finishes there; its result is no longer needed.
                step.cancel()
                await asyncio.gather(step, return_exceptions=True)
                raise VoiceStopped()
            return step.result()

        notices: set[asyncio.Task] = set()

        def vision_changed(mode):
            # The vision_settings tool runs on this loop: the phone shows the setting the model now has.
            task = asyncio.get_running_loop().create_task(peer.send({"type": "vision", "vision": mode}))
            notices.add(task)

            def sent(task):
                notices.discard(task)
                if not task.cancelled() and task.exception() is not None:
                    print(f"[companion] vision notice not sent: {self._safe_error(task.exception())}", flush=True)

            task.add_done_callback(sent)

        async def run_voice():
            """One voice period; returns why it ended. Its failures end only the voice."""
            pump = listening = conversation = None
            try:
                if stop_voice.is_set():
                    raise VoiceStopped()
                vision = VisionState(start_options["vision"], on_change=vision_changed)
                # How loud the voice plays, below the phone's own volume: speaker_volume changes it and it is kept.
                volume = VoiceVolume(camera_runtime_file(VOICE_VOLUME_FILE, self.config.camera_profile))
                brain = start_options["brain"]
                preferences = start_options["preferences"]
                if preferences.custom:
                    # Resolve this brain's reviewer even on a cache hit, before any conversation follows the text.
                    try:
                        verdict = await unless_stopped(
                            self.reviews.verdict(
                                preferences.custom, reviewer_for(brain), lambda: self.review(brain, preferences.custom)
                            )
                        )
                    except VoiceStopped:
                        raise
                    except Exception as exc:
                        # The phone shows beside them why they are still unchecked.
                        await peer.send(review_failed("start", self._safe_error(exc)))
                        raise
                    # The phone shows the verdict beside the instructions too.
                    await peer.send(review_message("start", verdict))
                    if not verdict.accepted:
                        return f"Custom instructions not accepted: {verdict.reason} Change them in the app's settings."
                heard = preferences.language or configured(self.config.language)
                name, attention = await unless_stopped(asyncio.to_thread(prepare_attention, self.config, heard.whisper))
                coaching = start_options["pocket_coaching"]

                def make_provider():
                    if self.provider_factory == self._provider:
                        return self._provider(vision.mode, brain, preferences.language_code, coaching=coaching)
                    return self.provider_factory(vision.mode, brain, preferences.language_code)

                provider = make_provider()
                mic = state["mic"] = PhoneMicrophone(provider.input_rate)
                out = state["out"] = PhoneSpeaker(provider.output_rate, volume)
                audio_ready.clear()
                state["audio_routes"] = None
                await peer.send({"type": "audio_config", "input_rate": provider.input_rate, "output_rate": provider.output_rate})
                try:
                    await unless_stopped(asyncio.wait_for(audio_ready.wait(), 20))
                except TimeoutError as exc:
                    raise RuntimeError("Phone did not finish starting the conversation in time") from exc
                pump = asyncio.create_task(out.pump(peer.send))
                listening = asyncio.create_task(watch_microphone(mic))
                loop = asyncio.get_running_loop()
                while True:
                    deadline = asyncio.timeout(None)
                    remaining = state["remaining"]

                    def prepare(playback, deadline=deadline):
                        # Waiting for the name is free; bound startup and cleanup once it is heard.
                        loop.call_soon_threadsafe(deadline.reschedule, loop.time() + session.remaining_minutes * 60 + 90)
                        asyncio.run_coroutine_threadsafe(peer.send({"type": "talking", "name": name}), loop).result(5)
                        playback()

                    async def recording_standby():
                        deadline.reschedule(None)
                        await peer.send({"type": "listening", "name": name, "brain": brain["id"]})

                    # No await between this check and the new session: a voice_stop either came before it or
                    # will find the session to stop.
                    if stop_voice.is_set():
                        raise VoiceStopped()
                    voice_ids = {}
                    if provider.name == "elevenlabs":
                        voice_id = provider.voice
                        if preferences.language is None:
                            voice_id, voice_ids = provider.shared_voice, provider.voice_ids
                    elif preferences.language is None:
                        voice_id, voice_ids = self.config.elevenlabs_voice_id, self.config.elevenlabs_voice_ids
                    else:
                        voice_id = self.config.default_elevenlabs_voice(preferences.language.agent)
                    speech = (
                        RoutedSpeech(self.config, state["camera"], out, voice_id, voice_ids=voice_ids)
                        if (state["camera"].routes_voice and self.config.elevenlabs_api_key and (voice_id or voice_ids))
                        else None
                    )
                    session = state["session"] = RealtimeSession(
                        self.config,
                        provider,
                        state["camera"],
                        mic,
                        out,
                        vision=vision,
                        proactive_vision=start_options["pocket_coaching"],
                        gate="voice",
                        # The phone's communication audio cancels the voice it plays, so people can interrupt.
                        echo_cancelled=True,
                        attention=attention,
                        name_only=True,
                        recording=recording if state["camera"].can_record else None,
                        recording_standby=recording_standby,
                        next_provider=make_provider,
                        prepare=prepare,
                        max_minutes=remaining,
                        idle_timeout=self.idle_timeout,
                        daily_budget_minutes=self.config.realtime_daily_minutes,
                        picture=state["camera"].picture,
                        searcher=self._searcher(preferences),
                        companion=CompanionTools(
                            state["camera"],
                            name,
                            routed_speech=speech,
                            audio_routes=state["audio_routes"],
                            command_policy=start_options["command_policy"],
                            guide=self.guide,
                            preferences=preferences,
                            suggestions=Suggestions(self.suggestion_editor, state["camera"].show_suggestion)
                            if self.suggestion_editor is not None and state["camera"].routes_voice
                            else None,
                            audio_check=AudioCheck(mic, out, state["camera"].audio_input, state["camera"].audio_input_mode)
                            if state["camera"].routes_voice
                            else None,
                        ),
                        volume=volume,
                    )

                    async def bounded_conversation(session=session, deadline=deadline):
                        async with deadline:
                            return await session.run()

                    conversation = asyncio.create_task(bounded_conversation())
                    await peer.send({"type": "listening", "name": name, "brain": brain["id"]})
                    done, _ = await asyncio.wait((conversation, pump, listening), return_when=asyncio.FIRST_COMPLETED)
                    if conversation not in done:
                        session.request_stop()
                    summary = await asyncio.wait_for(conversation, 15)
                    conversation = None
                    state["session"] = None
                    state["remaining"] -= summary["seconds"] / 60
                    for task in (pump, listening):
                        if task.done():
                            await task
                    if stop_voice.is_set():
                        return stopped_because["reason"]
                    if summary["reason"] not in ("end_conversation", "idle_timeout"):
                        return summary["reason"]
                    if state["remaining"] <= 0:
                        return "The conversation time limit is used up"
                    await peer.send({"type": "conversation_ended", "summary": summary})
                    # A goodbye rearms the name; a new provider holds the next conversation.
                    provider = make_provider()
            except VoiceStopped:
                return stopped_because["reason"]
            except Exception as exc:
                return self._safe_error(exc)
            finally:
                if conversation is not None and not conversation.done():
                    session.request_stop()
                    try:
                        await asyncio.wait_for(asyncio.shield(conversation), 10)
                    except (Exception, asyncio.CancelledError):
                        conversation.cancel()
                for task in (pump, listening, conversation):
                    if task is not None and not task.done():
                        task.cancel()
                await asyncio.gather(
                    *(task for task in (pump, listening, conversation) if task is not None), return_exceptions=True
                )
                if state["mic"] is not None:
                    state["mic"].close()
                if state["out"] is not None:
                    state["out"].close()
                state.update(mic=None, out=None, session=None)

        async def shutdown():
            # Also abandons a voice that is still starting, instead of waiting for its setup.
            stopped_because["reason"] = "the camera session ended"
            stop_voice.set()
            if state["session"] is not None:
                state["session"].request_stop()
            if voice is not None and not voice.done():
                try:
                    await asyncio.wait_for(asyncio.shield(voice), 12)
                except (Exception, asyncio.CancelledError):
                    voice.cancel()
            tasks = [task for task in (voice, receiver, monitor, *controls, *checks) if task is not None]
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        try:
            async with AsyncExitStack() as stack:
                camera = await stack.enter_async_context(self.camera_factory(peer, role))
                # Stop the voice and its commands before releasing the physical camera.
                stack.push_async_callback(shutdown)
                state["camera"] = camera
                if role == "browser" and camera.can_record:
                    loop = asyncio.get_running_loop()
                    camera.on_recording_state = lambda value, at: loop.call_soon_threadsafe(recording.observe, value, at)
                    stack.callback(setattr, camera, "on_recording_state", None)
                monitor = asyncio.create_task(health())
                await peer.send(
                    {
                        "type": "ready",
                        "version": PROTOCOL_VERSION,
                        "engine_version": __version__,
                        "can_record": camera.can_record,
                        "can_track": camera.can_track,
                        "can_settings": camera.can_settings,
                        "camera": role,
                        "max_minutes": self.max_minutes,
                        "brains": self.brains,
                    }
                )
                while True:
                    # The voice limit counts conversations only, never camera-only standby.
                    await wait_for_start()
                    start.clear()
                    state["voices"] += 1
                    if state["remaining"] <= 0:
                        await peer.send({"type": "voice_ended", "reason": "The conversation time limit is used up"})
                        continue
                    voice = asyncio.create_task(run_voice())
                    done, _ = await asyncio.wait((voice, receiver, monitor), return_when=asyncio.FIRST_COMPLETED)
                    if receiver in done:
                        await receiver
                        raise SessionClosed()
                    if monitor in done:
                        await monitor
                    reason = await voice
                    voice = None
                    print(f"[companion] voice ended: {reason}", flush=True)
                    await peer.send(
                        {"type": "voice_ended", "reason": reason, "remaining_minutes": round(max(0, state["remaining"]), 2)}
                    )
        except SessionClosed:
            return
        finally:
            # Also handles a failed camera open, before the cleanup callback was installed.
            if not receiver.done():
                receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)

    async def serve(self, host="127.0.0.1", port=8765, tls=None):
        from websockets.asyncio.server import serve

        async with serve(
            self.handle,
            host,
            port,
            ssl=tls,
            process_request=self.http_request,
            max_size=2 * 1024 * 1024,
            max_queue=16,
            ping_interval=10,
            ping_timeout=10,
        ):
            print(f"[companion] Listening on {'https' if tls else 'http'}://{host}:{port}", flush=True)
            await asyncio.Future()
