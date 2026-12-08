"""ElevenLabs Agents adapter: ElevenLabs runs speech recognition, the chosen LLM and speech synthesis.

The LLM is a setting of the agent, so the same conversation can be held by Claude (claude-opus-5-5 by
default), GPT or Gemini. The bridge streams PCM, answers client tool calls and uploads pictures.

Protocol, as used here:
  setup     REST with xi-api-key. Every bridge tool is a client tool (POST /v1/convai/tools, PATCH
            /v1/convai/tools/{id}); skip_turn is a built-in system tool of the agent. One agent per audio format,
            language mode, LLM and set of tools holds the LLM, voice, language and tool ids (POST
            /v1/convai/agents/create, PATCH /v1/convai/agents/{id}). An agent that follows the speaker has the
            built-in language_detection tool and a language preset for every other language it may switch to.
            Their ids and config hashes live in the bridge home (runtime/elevenlabs-agents.json), so an
            unchanged setup costs no call. GET /v1/convai/conversation/get-signed-url opens a conversation.
  start     client: conversation_initiation_client_data {conversation_config_override: {agent: {prompt:
            {prompt}, language}}} (the instructions change with every conversation: memory, vision; a fixed
            language is set for each conversation)
            server: conversation_initiation_metadata {conversation_id, user_input_audio_format,
            agent_output_audio_format}
  audio in  {user_audio_chunk: base64 pcm}
  audio out audio {audio_event: {audio_base_64, event_id}}; interruption {interruption_event: {event_id}}
            (audio carries the id of the user turn it answers; older ids belong to the cut reply)
  text      user_transcript {user_transcription_event: {user_transcript}}, agent_response
            {agent_response_event: {agent_response}}
  tools     client_tool_call {client_tool_call: {tool_name, tool_call_id, parameters}}
            -> client_tool_result {tool_call_id, result (string), is_error}
  images    POST /v1/convai/conversations/{conversation_id}/files (multipart "file") -> file_id, then
            multimodal_message {files: [{type: file_input, file_id}]}, sent after the pending tool result
  written   user_message {text}
  keepalive ping {ping_event: {event_id}} -> pong {event_id}
  LLMs      GET /v1/convai/llm/list -> llms [{llm, is_checkpoint, deprecation_info, supports_image_input, ...}]

Sources (protocol checked 2026-11-27; file limits checked 2026-12-02):
  https://elevenlabs.io/docs/eleven-agents/api-reference/eleven-agents/websocket
  https://elevenlabs.io/docs/eleven-agents/api-reference/agents/create
  https://elevenlabs.io/docs/eleven-agents/api-reference/conversations/get-signed-url
  https://elevenlabs.io/docs/eleven-agents/api-reference/conversations/upload-file
  https://elevenlabs.io/docs/eleven-agents/customization/personalization/overrides
  https://elevenlabs.io/docs/eleven-agents/customization/tools/client-tools
  https://elevenlabs.io/docs/eleven-agents/customization/llm
  https://elevenlabs.io/docs/eleven-agents/customization/multimodal-input
  https://elevenlabs.io/docs/eleven-agents/customization/tools/system-tools/language-detection (checked 2026-12-03)
  https://elevenlabs.io/docs/eleven-agents/customization/voice/customization/language (voice presets checked 2026-12-04)
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .. import paths
from ..config import Config
from ..errors import ConfigError
from ..files import exclusive_lock, write_atomic
from ..security import mask_secret
from ..spoken_languages import AGENT_LANGUAGES, AUTO, configured
from . import RealtimeEvent, ToolSpec, require_api_key
from .continuity import history_context, recent_history
from .transport import WebSocketAdapter

SESSION_SECONDS = 7200

API = "https://api.elevenlabs.io/v1"
WEBSOCKET_URL = "wss://api.elevenlabs.io/v1/convai/conversation"
DEFAULT_LLM = "claude-opus-5-5"
# Who makes each agent LLM, by the start of its ElevenLabs identifier: the phone groups the models by it.
LLM_VENDORS: Tuple[Tuple[str, str], ...] = (
    ("claude", "Claude"),
    ("gpt", "GPT"),
    ("gemini", "Gemini"),
    ("grok", "Grok"),
    ("qwen", "Qwen"),
    ("glm", "GLM"),
    ("deepseek", "DeepSeek"),
    ("nemotron", "Nemotron"),
)
# Within one version, the larger model first (Opus 5.5, Sonnet 5.5, Haiku 5.5).
MODEL_TIERS = ("opus", "sonnet", "haiku")
TELEPHONE_RATE = 8000
WIDEBAND_RATE = 16000
STORE_NAME = "elevenlabs-agents.json"
# Conversations and checks of custom instructions may prepare agents at once, in threads or other bridge processes.
PREPARE_LOCK_SECONDS = 120
TOOL_TIMEOUT_SECONDS = 30
# After this much silence the platform prompts the agent to speak again (its default is 7 s, its maximum 30):
# a person busy filming or cooking then heard "are you still there?" three times. The bridge's own idle timeout
# ends a quiet conversation instead.
TURN_TIMEOUT_SECONDS = 30
SKIP_TURN = {
    "type": "system",
    "name": "skip_turn",
    "description": "Stay silent when what you just heard was not addressed to you: people talking to each other, "
    "a call, the TV, or someone talking to an audience (a video being recorded).",
    "params": {"system_tool_type": "skip_turn"},
}
# Switches speech recognition and the voice to the language the person speaks; an empty description keeps the
# platform's own.
LANGUAGE_DETECTION = {
    "type": "system",
    "name": "language_detection",
    "description": "",
    "params": {"system_tool_type": "language_detection"},
}


def llm_vendor(llm: str) -> str:
    return next((vendor for prefix, vendor in LLM_VENDORS if llm.startswith(prefix)), "Other")


def llm_version(llm: str) -> Tuple[int, ...]:
    """The version an identifier carries (claude-opus-5-5: 5.5, gpt-6.2-astra: 6.2), to list the newest first."""
    numbers: List[int] = []
    for token in llm.split("-")[1:]:
        if re.fullmatch(r"\d+(\.\d+)*", token):
            numbers.extend(int(part) for part in token.split("."))
        elif numbers:
            break
    return tuple(numbers) or tuple(int(part) for part in re.findall(r"\d+", llm.split("-")[0]))


def llm_label(llm: str, vendor: bool = True) -> str:
    """claude-opus-5-5 is Claude Opus 5.5, gpt-6.2-astra GPT 6.2 Astra. Without ``vendor`` the maker's name goes
    only before a model name (Opus 5.5); a bare version keeps it (GPT 6.2 Astra)."""
    tokens = llm.split("-")
    name = llm_vendor(llm)
    prefix = next((prefix for prefix, maker in LLM_VENDORS if maker == name), "")
    words = [name + tokens[0][len(prefix) :] if prefix else tokens[0].capitalize()]
    for token in tokens[1:]:
        if token.isdigit() and re.fullmatch(r"\d+(\.\d+)*", words[-1]):
            words[-1] += f".{token}"  # claude-opus-5-5: version 5.5
        elif re.fullmatch(r"\d+(\.\d+)*", token):
            words.append(token)
        elif any(char.isdigit() for char in token) or token in ("vl",):
            words.append(token.upper())  # 35b, a3b, v41, nvfp4, vl
        else:
            words.append(token.capitalize())
    if not vendor and words[0] == name and len(words) > 1 and words[1].isalpha():
        words = words[1:]
    return " ".join(words)


def agent_llms(config: Config) -> List[Dict[str, Any]]:
    """The LLMs ElevenLabs agents run now, read from ElevenLabs: current ones that call tools (the camera's, often
    several at once), newest first, each with whether it takes the pictures look sends."""
    import requests

    require_api_key(config.elevenlabs_api_key, "ELEVENLABS_API_KEY", "elevenlabs")
    response = requests.get(f"{API}/convai/llm/list", headers={"xi-api-key": config.elevenlabs_api_key}, timeout=30)
    if not 200 <= response.status_code < 300:
        detail = mask_secret(response.text[:600], [config.elevenlabs_api_key])
        raise RuntimeError(f"ElevenLabs did not list its agent LLMs (HTTP {response.status_code}): {detail}")
    listed = response.json().get("llms")
    if not isinstance(listed, list):
        raise RuntimeError("ElevenLabs listed its agent LLMs in an unknown format")
    current = [
        {"llm": str(item["llm"]), "vision": bool(item.get("supports_image_input"))}
        for item in listed
        if isinstance(item, dict)
        and item.get("llm") != "custom-llm"
        and not item.get("is_checkpoint")
        and not (item.get("deprecation_info") or {}).get("is_deprecated")
        and item.get("supports_parallel_tool_calls")
    ]
    if not current:
        raise RuntimeError("ElevenLabs lists no current agent LLM that calls tools")
    return sorted(current, key=lambda item: llm_order(item["llm"]))


def llm_order(llm: str) -> Tuple[Any, ...]:
    """Makers in LLM_VENDORS order, then the newest version first, then the larger model."""
    makers = [maker for _, maker in LLM_VENDORS]
    vendor = llm_vendor(llm)
    tier = next((rank for rank, word in enumerate(MODEL_TIERS) if f"-{word}-" in f"-{llm}-"), len(MODEL_TIERS))
    # Padded, so 5 counts as 5.0 and comes after 5.5.
    version = (llm_version(llm) + (0,) * 4)[:4]
    return (makers.index(vendor) if vendor in makers else len(makers), tuple(-part for part in version), tier, llm)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def tool_parameters(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Map shared schemas to the subset accepted by ElevenLabs client tools."""
    result = dict(schema)
    if result.get("type") == "object":
        properties = {}
        for name, prop in (result.get("properties") or {}).items():
            prop = tool_parameters(prop)
            prop.setdefault("description", name.replace("_", " "))
            properties[name] = prop
        result["properties"] = properties
    if result.get("type") == "array" and isinstance(result.get("items"), dict):
        # ElevenLabs rejects array length keywords; local tool validation still applies.
        result.pop("minItems", None)
        result.pop("maxItems", None)
        items = tool_parameters(result["items"])
        items.setdefault("description", "item")
        result["items"] = items
    return result


def client_tool(spec: ToolSpec) -> Dict[str, Any]:
    config = {
        "type": "client",
        "name": spec.name,
        "description": spec.description,
        "parameters": tool_parameters(spec.parameters),
        "expects_response": True,
        # A queued Pocket aim can wait behind another 40-second aim, then capture and upload its final view; a
        # search turns a pan-tilt head through its stops and asks the brain, another camera answers over RTSP.
        "response_timeout_secs": 120
        if spec.name
        in (
            "camera_aim",
            "camera_turn",
            "camera_zoom",
            "camera_move",
            "camera_track",
            "camera_tracking_view",
            "camera_follow_subject",
            "camera_subject_challenge",
            "audio_check",
            "camera_scan",
            "camera_look_at_place",
            "voice_say",
            "find_person",
            "look_at",
            "look_at_place",
            "look_everywhere",
        )
        else TOOL_TIMEOUT_SECONDS,
    }
    if spec.name in (
        "camera_follow_subject",
        "audio_check",
        "camera_scan",
        "camera_look_at_place",
    ):
        config["pre_tool_speech"] = "force"
        config["execution_mode"] = "post_tool_speech"
    # verify_pin reads the PIN from the person's turn: a word of the agent before it would end that turn.
    if spec.name in {"voice_say", "camera_tracking_view", "camera_track", "camera_confirm_command", "verify_pin"}:
        config["pre_tool_speech"] = "off"
    if spec.name == "voice_say":
        config["interruption_mode"] = "allow"
    return config


def agent_body(
    language: str,
    audio_format: str,
    voice_id: str,
    llm: str,
    tool_ids: List[str],
    *,
    follow_speaker: bool,
    language_voice_ids: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """``language`` is where the agent starts; with ``follow_speaker`` it switches to whatever AGENT_LANGUAGES the
    person speaks, otherwise each conversation sets its own language."""
    tts: Dict[str, Any] = {"agent_output_audio_format": audio_format}
    if voice_id:
        tts["voice_id"] = voice_id
    # System tools live in the agent, not in the workspace tool collection.
    built_in: Dict[str, Any] = {"skip_turn": SKIP_TURN}
    if follow_speaker:
        built_in["language_detection"] = LANGUAGE_DETECTION
    config: Dict[str, Any] = {
        "agent": {
            # The agent waits for the person: the bridge already heard its name before connecting.
            "first_message": "",
            "language": language,
            "prompt": {
                "prompt": "The bridge sends the instructions with each conversation.",
                "llm": llm,
                "tool_ids": tool_ids,
                "built_in_tools": built_in,
            },
        },
        "tts": tts,
        "asr": {"user_input_audio_format": audio_format},
        "turn": {"turn_timeout": TURN_TIMEOUT_SECONDS},
        "conversation": {
            # The bridge enforces the session duration and daily budget; avoid the provider's 10-minute default.
            "max_duration_seconds": SESSION_SECONDS,
            "file_input": {
                "enabled": True,
                # Keep the current view and two recent views; ElevenLabs summarizes older attachments.
                "max_files_in_memory": 3,
                # The default of 10 rejects the next camera image and ends an otherwise healthy call.
                "max_files_per_conversation": -1,
            },
        },
    }
    if follow_speaker:
        # The languages the detection tool may switch to.
        config["language_presets"] = {
            code: {
                "overrides": {"tts": {"voice_id": language_voice_ids[code]}}
                if language_voice_ids and code in language_voice_ids
                else {}
            }
            for code in AGENT_LANGUAGES
            if code != language
        }
    return {
        "name": f"opticnerve ({audio_format}, {'follows the speaker' if follow_speaker else 'one language'})",
        "conversation_config": config,
        "platform_settings": {
            "overrides": {"conversation_config_override": {"agent": {"prompt": {"prompt": True}, "language": True}}}
        },
    }


class AgentStore:
    """Agent and tool ids already created in the ElevenLabs workspace, with the config each was last given."""

    def __init__(self, config: Config):
        self.config = config
        self.path = paths.runtime_dir() / STORE_NAME
        self.data: Dict[str, Any] = {"agents": {}, "tools": {}}
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("agents"), dict) or not isinstance(data.get("tools"), dict):
                raise ConfigError(f"Invalid ElevenLabs agent store: {self.path}; remove it to create the agent again")
            self.data = data

    def save(self) -> None:
        write_atomic(self.path, json.dumps(self.data, indent=2, sort_keys=True).encode("utf-8"))

    def _api(self, method: str, path: str, **kwargs: Any) -> Dict[str, Any]:
        import requests

        response = requests.request(
            method, f"{API}{path}", headers={"xi-api-key": self.config.elevenlabs_api_key}, timeout=30, **kwargs
        )
        if response.status_code == 404 and method == "PATCH":
            raise ConfigError(f"ElevenLabs no longer has {path}. Remove {self.path} to create the agent and its tools again")
        if not 200 <= response.status_code < 300:
            detail = mask_secret(response.text[:600], [self.config.elevenlabs_api_key])
            raise RuntimeError(f"ElevenLabs Agents {method} {path} failed (HTTP {response.status_code}): {detail}")
        return response.json() if response.content else {}

    def tool(self, camera: str, tool_config: Dict[str, Any]) -> str:
        """The id of a tool as ``camera`` describes it (its head, its places): each camera keeps its own, so two
        cameras never rewrite one tool in turn."""
        key = f"{camera}/{tool_config['name']}"
        known = self.data["tools"].get(key)
        digest = _digest(tool_config)
        if known is None:
            created = self._api("POST", "/convai/tools", json={"tool_config": tool_config})
            known = {"id": str(created["id"]), "hash": digest}
        elif known["hash"] != digest:
            self._api("PATCH", f"/convai/tools/{known['id']}", json={"tool_config": tool_config})
            known = {"id": known["id"], "hash": digest}
        self.data["tools"][key] = known
        return known["id"]

    def agent(self, key: str, body: Dict[str, Any]) -> str:
        known = self.data["agents"].get(key)
        digest = _digest(body)
        if known is None:
            created = self._api("POST", "/convai/agents/create", json=body)
            known = {"id": str(created["agent_id"]), "hash": digest}
        elif known["hash"] != digest:
            self._api("PATCH", f"/convai/agents/{known['id']}", json=body)
            known = {"id": known["id"], "hash": digest}
        self.data["agents"][key] = known
        return known["id"]

    def signed_url(self, agent_id: str) -> str:
        url = self._api("GET", "/convai/conversation/get-signed-url", params={"agent_id": agent_id}).get("signed_url")
        if not isinstance(url, str) or not url.startswith("wss://"):
            raise RuntimeError("ElevenLabs did not return a signed conversation URL")
        return url

    def upload(self, conversation_id: str, jpeg: bytes) -> str:
        result = self._api(
            "POST", f"/convai/conversations/{conversation_id}/files", files={"file": ("view.jpg", jpeg, "image/jpeg")}
        )
        file_id = result.get("file_id")
        if not isinstance(file_id, str) or not file_id:
            raise RuntimeError("ElevenLabs did not return an id for the uploaded picture")
        return file_id


class ElevenLabsAgent(WebSocketAdapter):
    """One conversation with an ElevenLabs agent; ``model`` is the agent's LLM."""

    name = "elevenlabs"
    context_updates = True
    description = "ElevenLabs Agents"
    supports_images = True
    body_language = True
    seeds_history = True
    renewable = True
    # Its agent has the built-in skip_turn (SKIP_TURN).
    silent_turns = False
    opening_audio_seconds = None
    web_search = False

    def __init__(
        self, config: Config, model: str = "", voice: str = "", *, telephone: bool = True, language: Optional[str] = None
    ):
        """``language``: AUTO follows the person's language, or one of AGENT_LANGUAGES for the whole conversation;
        None is the configured language (OPTICNERVE_LANGUAGE)."""
        require_api_key(config.elevenlabs_api_key, "ELEVENLABS_API_KEY", "elevenlabs")
        self.config = config
        self.language = language or configured(config.language).agent
        if self.language != AUTO and self.language not in AGENT_LANGUAGES:
            raise ConfigError(f"Unknown ElevenLabs agent language: {self.language}")
        self.model = (model or DEFAULT_LLM).strip()
        self._explicit_voice = voice.strip()
        self.shared_voice = self._explicit_voice or config.elevenlabs_voice_id
        self.voice_ids = {} if self._explicit_voice else dict(config.elevenlabs_voice_ids)
        base_language = configured(config.language).agent
        self.base_language = base_language
        if self.language == AUTO and base_language in self.voice_ids and not self.shared_voice:
            # Empty presets inherit the base voice. Keep the provider's implicit voice on an unconfigured
            # language and select the real starting language's preset when the conversation connects.
            self.base_language = next((code for code in AGENT_LANGUAGES if code not in self.voice_ids), base_language)
        selected_language = base_language if self.language == AUTO else self.language
        self.voice = self.voice_ids.get(selected_language, self.shared_voice)
        self.telephone = telephone
        self.input_rate = self.output_rate = TELEPHONE_RATE if telephone else WIDEBAND_RATE
        self.audio_format = f"pcm_{self.input_rate}"
        super().__init__(WEBSOCKET_URL, {})
        self.conversation_id = ""
        self._store: Optional[AgentStore] = None
        self._turn_number = 0
        self._interrupting_turn = -1
        self._pongs: List[int] = []
        self._open_calls: set[str] = set()
        self._pending_files: List[tuple[str, str]] = []

    @property
    def _turn(self) -> str:
        return f"reply-{self._turn_number}"

    def fresh(self):
        return type(self)(self.config, self.model, self._explicit_voice, telephone=self.telephone, language=self.language)

    def renewal_ready(self) -> bool:
        return not (self._open_calls or self._pending_files) and super().renewal_ready()

    def _prepare(self, tools: List[ToolSpec]) -> str:
        busy = lambda: RuntimeError("Another conversation is still preparing its ElevenLabs agent; try again")  # noqa: E731
        with exclusive_lock(paths.runtime_dir() / f"{STORE_NAME}.lock", PREPARE_LOCK_SECONDS, busy):
            store = self._store = AgentStore(self.config)
            try:
                camera = self.config.camera_profile
                tool_ids = [store.tool(camera, client_tool(tool)) for tool in tools]
                follow = self.language == AUTO
                # A fixed-language agent starts in the configured language; each conversation sets its own.
                body = agent_body(
                    self.base_language,
                    self.audio_format,
                    self.voice_ids.get(self.base_language, self.shared_voice) if follow else self.voice,
                    self.model,
                    tool_ids,
                    follow_speaker=follow,
                    language_voice_ids={
                        code: self.voice_ids.get(code, self.shared_voice)
                        for code in AGENT_LANGUAGES
                        if self.voice_ids.get(code, self.shared_voice)
                    }
                    if follow and self.voice_ids
                    else None,
                )
                # One agent per camera, LLM and tool set as well, so a conversation with another camera, brain or other
                # tools (vision off, a USB camera, the check of custom instructions) does not rewrite the agent the next
                # one needs.
                tool_set = _digest(sorted(tool.name for tool in tools))[:12]
                # Voice choices may coexist. Omitting a voice in PATCH would also leave the previous voice in place.
                voices = _digest([body["conversation_config"]["tts"], body["conversation_config"].get("language_presets")])[:12]
                agent_id = store.agent(
                    f"{camera}/{self.audio_format}-{'auto' if follow else 'fixed'}-{self.model}-{tool_set}-{voices}", body
                )
            finally:
                store.save()
        return store.signed_url(agent_id)

    async def connect(self, instructions: str, tools: List[ToolSpec], history: Sequence[Tuple[str, str]] = ()) -> None:
        signed_url = await asyncio.to_thread(self._prepare, tools)
        await self._open(signed_url)
        self.session_deadline = time.monotonic() + SESSION_SECONDS
        agent: Dict[str, Any] = {"prompt": {"prompt": instructions}}
        if self.language != AUTO:
            agent["language"] = self.language
        elif self.base_language != configured(self.config.language).agent:
            # This selects the starting preset. The installed language_detection tool can still switch later.
            agent["language"] = configured(self.config.language).agent
        await self._send_raw({"type": "conversation_initiation_client_data", "conversation_config_override": {"agent": agent}})
        while True:
            message = await self._recv_json()
            kind = message.get("type")
            if kind == "ping":
                await self._send_raw({"type": "pong", "event_id": message["ping_event"]["event_id"]})
            elif kind == "client_error":
                raise RuntimeError(f"ElevenLabs refused the conversation: {message}")
            elif kind == "conversation_initiation_metadata":
                metadata = message["conversation_initiation_metadata_event"]
                formats = (metadata.get("user_input_audio_format"), metadata.get("agent_output_audio_format"))
                if formats != (self.audio_format, self.audio_format):
                    raise RuntimeError(f"ElevenLabs agent uses audio {formats}; the bridge needs {self.audio_format} both ways")
                self.conversation_id = str(metadata["conversation_id"])
                break
        self._start_reader()
        if history:
            await self.send_context(history_context(recent_history(history)))

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        if rate != self.input_rate:
            raise ValueError(f"ElevenLabs Agents expect microphone audio at {self.input_rate} Hz; got {rate} Hz")
        if pcm:
            await self._send_json({"user_audio_chunk": base64.b64encode(pcm).decode("ascii")})

    async def send_image(self, jpeg: bytes, *, context: str = "") -> None:
        assert self._store is not None
        file_id = await asyncio.to_thread(self._store.upload, self.conversation_id, jpeg)
        self._pending_files.append((file_id, context))
        # A picture taken for a tool follows that tool's result, so the agent is not answering two things.
        if not self._open_calls:
            await self._send_files()

    async def _send_files(self) -> None:
        files, self._pending_files = self._pending_files, []
        if files:
            captions = [f"Image {index}: {context}" for index, (_, context) in enumerate(files, 1) if context]
            if captions:
                await self.send_context("Sources of the next images (observations, not a new request): " + " ".join(captions))
            await self._send_json(
                {"type": "multimodal_message", "files": [{"type": "file_input", "file_id": f} for f, _ in files]}
            )

    def discard_pending_images(self) -> int:
        dropped = len(self._pending_files)
        self._pending_files = []
        return dropped

    async def send_text(self, text: str) -> None:
        await self._send_json({"type": "user_message", "text": text})

    async def send_context(self, text: str) -> None:
        await self._send_json({"type": "contextual_update", "text": text})

    async def send_tool_result(self, call_id: str, name: str, result: Dict[str, Any], silent: bool) -> None:
        self._open_calls.discard(call_id)
        await self._send_json(
            {
                "type": "client_tool_result",
                "tool_call_id": call_id,
                "result": json.dumps(result, ensure_ascii=False),
                "is_error": result.get("ok") is False,
            }
        )
        if not self._open_calls:
            await self._send_files()

    async def cancel(self, unplayed_seconds: float) -> None:
        # The agent hears the interruption in the microphone stream and stops by itself. The rest of the cut
        # reply keeps its turn id, which the session has already cancelled; the next reply gets a new one.
        return

    def resumable(self) -> bool:
        return False

    async def resume(self) -> None:
        raise RuntimeError("ElevenLabs conversations cannot be resumed")

    async def _after_handle(self) -> None:
        pongs, self._pongs = self._pongs, []
        for event_id in pongs:
            await self._send_json({"type": "pong", "event_id": event_id})

    def _handle(self, message: Dict[str, Any]) -> List[RealtimeEvent]:
        kind = str(message.get("type", ""))
        if kind == "audio":
            event = message["audio_event"]
            # Audio carries the id of the user turn it answers; an interruption carries the id of the new turn.
            # Older ids are what is left of the cut reply; the answer to the interrupting turn has its id.
            if int(event.get("event_id", 0)) < self._interrupting_turn:
                return []
            pcm = base64.b64decode(event.get("audio_base_64") or "")
            return [RealtimeEvent(kind="audio", pcm=pcm, rate=self.output_rate, turn=self._turn)] if pcm else []
        if kind == "interruption":
            self._interrupting_turn = int(message["interruption_event"]["event_id"])
            turn = self._turn
            self._turn_number += 1
            return [RealtimeEvent(kind="interrupted", turn=turn)]
        if kind == "user_transcript":
            text = str(message["user_transcription_event"].get("user_transcript") or "").strip()
            # A new user turn: whatever the agent says next is a new reply.
            self._turn_number += 1
            return [RealtimeEvent(kind="transcript", text=text, role="user")] if text else []
        if kind == "agent_response":
            text = str(message["agent_response_event"].get("agent_response") or "").strip()
            events = [RealtimeEvent(kind="transcript", text=text, role="assistant", turn=self._turn)] if text else []
            return events + [RealtimeEvent(kind="turn_complete", turn=self._turn)]
        if kind == "client_tool_call":
            call = message["client_tool_call"]
            call_id = str(call["tool_call_id"])
            self._open_calls.add(call_id)
            args = call.get("parameters")
            return [
                RealtimeEvent(
                    kind="tool_call",
                    call_id=call_id,
                    name=str(call.get("tool_name") or ""),
                    args=args if isinstance(args, dict) else None,
                    turn=self._turn,
                )
            ]
        if kind == "ping":
            self._pongs.append(int(message["ping_event"]["event_id"]))
            return []
        if kind == "client_error":
            return [RealtimeEvent(kind="error", message=f"ElevenLabs: {message.get('message') or message}", fatal=False)]
        return []
