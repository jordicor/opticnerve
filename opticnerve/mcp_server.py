"""MCP server: any MCP-capable agent (Claude Code, Claude Desktop, Codex, Cursor) uses the camera as its body.

The transport is stdio only, so the server is reachable just by the local agent process
that launched it. It loads the config once, keeps one PTZ connection for its whole life
and runs one physical action at a time. Gesture, emotion, sound and phrase names are
enums in the tool input schemas, generated at startup from the loaded data, so the agent
cannot invent them.

The tool logic lives in CameraBody, independent of the MCP SDK (optional extra "mcp");
build_server wraps it into an MCPServer.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

from . import __version__, memory, paths
from .brains.ollama import CONVERSE_MOVE_MAX_SECONDS
from .config import Config
from .devices import capabilities
from .errors import ConfigError
from .expressions import express as express_emotion
from .gestures import load_gestures, play_gesture
from .images import read_snapshot_image
from .media import listen as record_audio
from .media import parse_media_source, snapshot
from .memory import ABOUT, MAX_FACT_CHARS, MEMORY_TOOL_GUIDANCE, Audience
from .personas import active_persona, pet_name
from .phrases import load_phrases, phrase_play
from .proc import audio_duration_seconds, run_capture, run_checked, uv_sync_hint
from .ptz import DIRECTIONS, PtzSession, create_ptz
from .security import mask_secret, sanitize
from .sounds import SOUND_NAMES, sound_path, wav_duration_seconds
from .sounds import play_sound as play_sound_clip
from .speaker import SpeakerPacer
from .stt import (
    require_stt_runtime_config,
    resolve_optional_stt_url,
    resolve_stt_backend,
    stt_backend_is_configured,
    stt_transcribe,
    temporary_wav,
)
from .tapo_native import native_credentials, native_set_privacy
from .voice import speak_text

SERVER_NAME = "tapo"
MOVE_MIN_SECONDS = 0.1
MOVE_SPEED = 0.5
SAY_MAX_CHARS = 300
LISTEN_MIN_SECONDS = 1.0
LISTEN_MAX_SECONDS = 15.0
LOOK_QUALITIES = ("sub", "main")
LOOK_MAX_WIDTH = 1280
IMAGE_TIMEOUT_SECONDS = 20
SLEEP_GESTURE = "fall-asleep"
WAKE_GESTURE = "wake-up"
LANGUAGE_NAMES = {"en": "English", "es": "Spanish"}
MCP_CLIENTS = ("claude-code", "codex", "claude-desktop", "grok-build")
# Platforms where GUI apps (Claude Desktop) do not get the login shell's PATH.
GUI_PATH_PLATFORMS = ("darwin",)
# Expected failures reported to the agent as tool errors; anything else is a bug the SDK
# reports generically while logging the traceback to stderr.
TOOL_ERRORS = (ConfigError, RuntimeError, OSError)


def require_mcp() -> None:
    try:
        import mcp.server.mcpserver  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(f"Missing the MCP SDK. Install the optional extra: {uv_sync_hint('mcp')}") from exc


def require_choice(value: str, choices: Sequence[str], what: str) -> None:
    if value not in choices:
        raise ConfigError(f"Unknown {what}: {value}. Available: {', '.join(sorted(choices))}")


def pytapo_installed() -> bool:
    return importlib.util.find_spec("pytapo") is not None


def privacy_unavailable_reason(config: Config) -> Optional[str]:
    """Why sleep/wake cannot toggle privacy mode, or None when they can."""
    if config.is_usb_camera:
        return "this USB body has no remotely controlled privacy shutter"
    if not pytapo_installed():
        return f"privacy mode needs pytapo: {uv_sync_hint('native')}"
    try:
        config.require_camera()
        native_credentials(config, config.native_auth)
    except ConfigError as exc:
        return str(exc)
    return None


def image_width(path: Path) -> int:
    output = run_capture(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width", "-of", "csv=p=0", str(path)],
        timeout=IMAGE_TIMEOUT_SECONDS,
    ).strip()
    try:
        return int(output)
    except ValueError as exc:
        raise RuntimeError(f"Could not read the image width of {path}: {output!r}") from exc


def limit_image_width(path: Path, max_width: int) -> None:
    """Downscale a JPEG in place when it is wider than max_width (keeps the aspect ratio)."""
    if image_width(path) <= max_width:
        return
    scaled = path.with_name(f"{path.stem}-scaled{path.suffix}")
    try:
        run_checked(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(path),
                "-vf",
                f"scale={max_width}:-2",
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(scaled),
            ],
            timeout=IMAGE_TIMEOUT_SECONDS,
        )
        scaled.replace(path)
    finally:
        scaled.unlink(missing_ok=True)


class CameraBody:
    """What the MCP tools do, with the catalogs loaded once at startup."""

    def __init__(self, config: Config, dry_run: bool, session: Optional[PtzSession] = None):
        self.config = config
        self.dry_run = dry_run
        self._usb_body = None
        if config.is_usb_camera and session is None:
            from .body import Body

            self._usb_body = Body(config, muted=True)
            self.session = self._usb_body.ptz
        else:
            self.session = session or create_ptz(config)
        self.persona = active_persona(config)
        self.pet_name = pet_name(config, self.persona)
        self.gestures = load_gestures()
        self.emotions = self.persona.emotions
        self.sound_names: Tuple[str, ...] = tuple(SOUND_NAMES)
        self.phrases = load_phrases(config)
        self.privacy_unavailable = privacy_unavailable_reason(config)
        self._action_lock = threading.Lock()
        # Never record the pet's own voice, and never cut a line short with the next clip.
        self.speaker = SpeakerPacer()
        self._validate_emotions()

    def _validate_emotions(self) -> None:
        for emotion in self.emotions.values():
            if emotion.gesture not in self.gestures:
                raise ConfigError(
                    f"Persona '{self.persona.name}' emotion '{emotion.name}' uses unknown gesture '{emotion.gesture}'"
                )
            if emotion.sound not in self.sound_names:
                raise ConfigError(f"Persona '{self.persona.name}' emotion '{emotion.name}' uses unknown sound '{emotion.sound}'")

    def _sound_seconds(self, name: str) -> float:
        return wav_duration_seconds(sound_path(self.config, name))

    def look(self, quality: str) -> Tuple[bytes, str, Dict[str, Any]]:
        require_choice(quality, LOOK_QUALITIES, "look quality")
        if self._usb_body is not None:
            from .pet.pictures import fresh_frame, jpeg
            from .pet.senses import require_vision

            cv2, _ = require_vision()
            frame = fresh_frame(self._usb_body)[1]
            width = min(frame.shape[1], 640 if quality == "sub" else LOOK_MAX_WIDTH)
            frame = cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])), interpolation=cv2.INTER_AREA)
            return jpeg(frame), "image/jpeg", {"body": "POCKET3", "source": self.config.video_source, "quality": quality}
        stream = self.config.sensor_stream if quality == "sub" else self.config.rtsp_stream
        source = parse_media_source(self.config.video_source, "video")
        path = paths.runtime_dir() / f"mcp-look-{uuid.uuid4().hex}.jpg"
        try:
            snapshot(self.config, str(path), stream)
            if quality == "main":
                limit_image_width(path, LOOK_MAX_WIDTH)
            _, data, mime_type = read_snapshot_image(path)
        finally:
            path.unlink(missing_ok=True)
        info = {
            "taken_at": self.config.now().isoformat(timespec="seconds"),
            "quality": quality,
            "stream": stream,
            "source": mask_secret(source.original),
        }
        return data, mime_type, info

    def inspect_detail(self, factor: float) -> bytes:
        if self.dry_run:
            raise ConfigError("Digital zoom moves the lens control; run without --dry-run to inspect details")
        if self._usb_body is None:
            raise ConfigError("This body does not support digital zoom")
        with self._action_lock:
            return self._usb_body.inspect_detail(factor)

    def close(self) -> None:
        if self._usb_body is not None:
            self._usb_body.close()
        else:
            self.session.close()

    def move(self, direction: str, seconds: float) -> Dict[str, Any]:
        require_choice(direction, tuple(DIRECTIONS), "direction")
        # Clamp like the converse brain, so a misbehaving agent cannot drive the head to its limit.
        clamped = max(MOVE_MIN_SECONDS, min(float(seconds), CONVERSE_MOVE_MAX_SECONDS))
        result: Dict[str, Any] = {"direction": direction, "seconds": clamped, "speed": MOVE_SPEED}
        if clamped != seconds:
            result["clamped_from"] = seconds
        if self.dry_run:
            return {"dry_run": True, **result}
        with self._action_lock:
            self.session.move(direction, clamped, MOVE_SPEED)
        return {"moved": True, **result}

    def gesture(self, name: str) -> Dict[str, Any]:
        require_choice(name, tuple(self.gestures), "gesture")
        if self.dry_run:
            return play_gesture(self.config, name, True)
        with self._action_lock:
            started = time.monotonic()
            result = play_gesture(self.config, name, False, session=self.session)
        return {**result, "elapsed_seconds": round(time.monotonic() - started, 3)}

    def express(self, emotion: str) -> Dict[str, Any]:
        require_choice(emotion, tuple(self.emotions), "emotion")
        if self.dry_run:
            return express_emotion(self.config, emotion, dry_run=True)
        spec = self.emotions[emotion]
        with self._action_lock:
            self.speaker.wait()
            started = time.monotonic()
            result = express_emotion(self.config, emotion, session=self.session)
            # The sound started right away; the gesture that followed took its own time.
            self.speaker.playing(self._sound_seconds(spec.sound), started)
        return {
            "emotion": result["emotion"],
            "gesture": result["gesture"],
            "sound": result["sound"],
            "duration_seconds": result["gesture_result"]["duration_seconds"],
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }

    def say(self, text: str) -> Dict[str, Any]:
        line = text.strip()
        if not line:
            raise ConfigError("say needs non-empty text")
        if len(line) > SAY_MAX_CHARS:
            raise ConfigError(f"say text is limited to {SAY_MAX_CHARS} characters")
        if self.dry_run:
            return {"dry_run": True, "would_say": line, "speech": self.config.speech}
        with self._action_lock:
            self.speaker.wait()
            result = speak_text(self.config, line, self.persona.voice, None)
            seconds = audio_duration_seconds(result["audio"])
            self.speaker.playing(seconds)
        return {"said": line, "speech": result["speech"], "audio_seconds": round(seconds, 3)}

    def play_sound(self, name: str) -> Dict[str, Any]:
        require_choice(name, self.sound_names, "sound")
        if self.dry_run:
            return {"dry_run": True, "would_play_sound": name}
        with self._action_lock:
            self.speaker.wait()
            play_sound_clip(self.config, name)
            seconds = self._sound_seconds(name)
            self.speaker.playing(seconds)
        return {"played_sound": name, "audio_seconds": round(seconds, 3)}

    def play_phrase(self, name: str) -> Dict[str, Any]:
        require_choice(name, tuple(self.phrases), "phrase")
        text = self.phrases[name]
        if self.dry_run:
            return {"dry_run": True, "would_play_phrase": name, "text": text, "speech": self.config.speech}
        with self._action_lock:
            self.speaker.wait()
            result = phrase_play(self.config, name, False, None)
            seconds = audio_duration_seconds(result["audio"])
            self.speaker.playing(seconds)
        return {"played_phrase": name, "text": text, "speech": result["speech"], "audio_seconds": round(seconds, 3)}

    def _record_audio(self, seconds: float, out: Optional[str] = None) -> Path:
        # Keep other tools from starting playback until recording finishes.
        with self._action_lock:
            self.speaker.wait()
            return record_audio(self.config, out, seconds, None)

    def listen(self, seconds: float, transcribe: bool) -> Dict[str, Any]:
        if not LISTEN_MIN_SECONDS <= seconds <= LISTEN_MAX_SECONDS:
            raise ConfigError(f"listen seconds must be in [{LISTEN_MIN_SECONDS}, {LISTEN_MAX_SECONDS}]")
        if not transcribe:
            return {"seconds": seconds, "audio": str(self._record_audio(seconds))}
        backend = resolve_stt_backend(self.config, None)
        stt_url = resolve_optional_stt_url(self.config, None)
        try:
            require_stt_runtime_config(self.config, backend, stt_url)
        except ConfigError as exc:
            raise ConfigError(
                f"listen cannot transcribe: {exc}. Set it in {paths.env_file()} and restart the MCP server, "
                "or call listen with transcribe=false to get the recorded WAV instead."
            ) from exc
        with temporary_wav("mcp-listen-") as wav_path:
            self._record_audio(seconds, str(wav_path))
            transcript = stt_transcribe(self.config, backend, wav_path, self.config.language, stt_url)
        result: Dict[str, Any] = {
            "seconds": seconds,
            "backend": transcript.backend,
            "language": self.config.language,
            "text": transcript.text,
        }
        if not transcript.text:
            result["note"] = "No speech recognized."
        return result

    def ptz_status(self) -> Any:
        return self.session.status()

    def list_presets(self) -> List[Dict[str, str]]:
        return self.session.presets()

    def goto_preset(self, name: str) -> Dict[str, Any]:
        if self.dry_run:
            return {"dry_run": True, "would_goto_preset": name}
        with self._action_lock:
            token = self.session.goto_preset(name)
        return {"preset": name, "token": token}

    def stop(self) -> Dict[str, Any]:
        if self.dry_run:
            return {"dry_run": True, "would_stop": True}
        # Deliberately outside the action lock: stopping must not queue behind a gesture.
        self.session.stop()
        return {"stopped": True}

    def sleep(self) -> Dict[str, Any]:
        if self.dry_run:
            return {
                "dry_run": True,
                "gesture": play_gesture(self.config, SLEEP_GESTURE, True),
                "would_enable_privacy_mode": self.privacy_unavailable is None,
                **self._privacy_note(),
            }
        with self._action_lock:
            gesture = play_gesture(self.config, SLEEP_GESTURE, False, session=self.session)
            result: Dict[str, Any] = {"asleep": True, "gesture": gesture, **self._privacy_note()}
            if self.privacy_unavailable is None:
                result["privacy_mode"] = native_set_privacy(self.config, True, self.config.native_auth)["privacy"]
        return result

    def wake(self) -> Dict[str, Any]:
        if self.dry_run:
            return {
                "dry_run": True,
                "would_disable_privacy_mode": self.privacy_unavailable is None,
                "gesture": play_gesture(self.config, WAKE_GESTURE, True),
                **self._privacy_note(),
            }
        with self._action_lock:
            result: Dict[str, Any] = {"awake": True, **self._privacy_note()}
            if self.privacy_unavailable is None:
                result["privacy_mode"] = native_set_privacy(self.config, False, self.config.native_auth)["privacy"]
            result["gesture"] = play_gesture(self.config, WAKE_GESTURE, False, session=self.session)
        return result

    def _privacy_note(self) -> Dict[str, str]:
        if self.privacy_unavailable is None:
            return {}
        return {"note": f"Gesture only, the camera keeps streaming: {self.privacy_unavailable}."}

    def status(self) -> Dict[str, Any]:
        backend = resolve_stt_backend(self.config, None)
        stt_url = resolve_optional_stt_url(self.config, None)
        return {
            "persona": self.persona.name,
            "persona_display_name": self.persona.display_name,
            "pet_name": self.pet_name,
            "language": self.config.language,
            "speech": self.config.speech,
            "dry_run": self.dry_run,
            "camera": {
                "body": capabilities(self.config).name,
                "digital_zoom": capabilities(self.config).digital_zoom,
                "speaker_camera": self.config.speaker_camera,
                "profile": self.config.camera_profile or None,
                "host": self.config.host or None,
                "rtsp": self.config.masked_rtsp_url(self.config.sensor_stream) if self.config.host else None,
                "video_source": mask_secret(self.config.video_source),
                "audio_source": mask_secret(self.config.audio_source),
            },
            "privacy_mode_available": self.privacy_unavailable is None,
            "stt": {"backend": backend, "configured": stt_backend_is_configured(self.config, backend, stt_url)},
            "gestures": sorted(self.gestures),
            "emotions": sorted(self.emotions),
            "sounds": list(self.sound_names),
            "phrases": sorted(self.phrases),
        }

    def gesture_catalog(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": name,
                "description": str(spec.get("description", "")),
                "duration_seconds": round(
                    sum(float(step.get("seconds", 0.0)) + float(step.get("pause", 0.0)) for step in spec["steps"]), 3
                ),
            }
            for name, spec in sorted(self.gestures.items())
        ]

    def emotion_catalog(self) -> List[Dict[str, str]]:
        return [
            {"emotion": item.name, "gesture": item.gesture, "sound": item.sound, "description": item.description}
            for item in self.emotions.values()
        ]

    def persona_card(self) -> Dict[str, Any]:
        return {
            **self.persona.public_dict(),
            "pet_name": self.pet_name,
            "language": self.config.language,
            "speech": self.config.speech,
            "prompt": self.persona.prompt(self.config.language, self.pet_name),
            "phrases": self.phrases,
        }

    # The MCP client is the owner's own agent: it reads and keeps what the owner may.
    def remember(self, text: str, about: str) -> Dict[str, Any]:
        fact = memory.remember(Audience.owner(self.config), text, about, dry_run=self.dry_run).as_dict()
        if self.dry_run:
            return {"dry_run": True, "would_remember": fact}
        return {"remembered": fact}

    def recall(self, query: str = "") -> Dict[str, Any]:
        audience = Audience.owner(self.config)
        if not query.strip():
            return {"memory": memory.memory_block(audience)}
        return {"facts": [fact.as_dict() for fact in memory.recall(audience, query, dry_run=self.dry_run)]}

    def forget(self, fact_id: str) -> Dict[str, Any]:
        result = memory.forget(Audience.owner(self.config), fact_id, dry_run=self.dry_run)
        if self.dry_run:
            return {"dry_run": True, "would_forget": result["forgot"]}
        return result


def server_instructions(body: CameraBody) -> str:
    persona = body.persona
    lines = [
        capabilities(body.config).instructions(body.config),
        f"This server is the body of {body.pet_name}, a camera pet ({persona.display_name}): {persona.description}",
        "look = see (a JPEG of the camera view); listen = hear; say, play_phrase and play_sound = make sound through "
        "the camera speaker; express = show a feeling (sound + gesture); gesture, move and goto_preset = move the head; "
        "sleep / wake = close / open the eyes.",
        f"Language: {LANGUAGE_NAMES[body.config.language]}. Speech mode: {body.config.speech}.",
        "Physical actions run one at a time. Head moves are open-loop: look again to check where the camera points.",
        "Always tell people before you listen to them.",
        "remember / recall / forget = your long-term memory of your owner, this place and yourself (text only, shared "
        "by every persona): call recall at the start of a conversation. " + MEMORY_TOOL_GUIDANCE,
        "The persona card (personality prompt and phrases) and the emotion and gesture catalogs are in the resources "
        "tapo://persona, tapo://emotions and tapo://gestures.",
    ]
    if body.config.product_instructions:
        lines.append(body.config.product_instructions)
    if body.dry_run:
        lines.append(
            "DRY RUN: physical tools, remember and forget only report what they would do; "
            "look, listen and the read-only tools are real."
        )
    return "\n".join(lines)


def _choices(values: Sequence[str], what: str) -> Any:
    if not values:
        raise ConfigError(f"The MCP server needs at least one {what}")
    return Literal[tuple(values)]


def _catalog_text(items: Dict[str, str]) -> str:
    return "; ".join(f"{name}: {text}" if text else name for name, text in items.items())


def build_server(body: CameraBody) -> Any:
    """An MCPServer whose tools drive the body; run it with .run("stdio")."""
    require_mcp()
    from mcp.server.mcpserver import Image, MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations
    from pydantic import Field

    server = MCPServer(SERVER_NAME, instructions=server_instructions(body), version=__version__, log_level="WARNING")
    config = body.config

    def guard(action: Callable[[], Any]) -> Any:
        try:
            return action()
        except TOOL_ERRORS as exc:
            raise ToolError(mask_secret(str(exc))) from exc

    def run(action: Callable[[], Any]) -> Any:
        return sanitize(guard(action))

    def add(fn: Callable[..., Any], description: str, read_only: bool, destructive: bool = False, **params: Any) -> None:
        # Parameter types are attached here because the enums come from the data loaded at startup.
        fn.__annotations__.update(params)
        server.add_tool(
            fn,
            description=description,
            annotations=ToolAnnotations(read_only_hint=read_only, destructive_hint=destructive),
            structured_output=False,
        )

    def look(quality="sub"):
        data, mime_type, info = guard(lambda: body.look(quality))
        return [Image(data=data, format=mime_type.split("/", 1)[1]), sanitize(info)]

    def move(direction, seconds=0.5):
        return run(lambda: body.move(direction, seconds))

    def inspect_detail(factor=2.0):
        return Image(data=guard(lambda: body.inspect_detail(factor)), format="jpeg")

    def gesture(name):
        return run(lambda: body.gesture(name))

    def express(emotion):
        return run(lambda: body.express(emotion))

    def say(text):
        return run(lambda: body.say(text))

    def play_sound(name):
        return run(lambda: body.play_sound(name))

    def play_phrase(name):
        return run(lambda: body.play_phrase(name))

    def listen(seconds=5.0, transcribe=True):
        return run(lambda: body.listen(seconds, transcribe))

    def ptz_status():
        return run(body.ptz_status)

    def list_presets():
        return run(body.list_presets)

    def goto_preset(name):
        return run(lambda: body.goto_preset(name))

    def stop():
        return run(body.stop)

    def sleep():
        return run(body.sleep)

    def wake():
        return run(body.wake)

    def status():
        return run(body.status)

    def remember(text, about):
        return run(lambda: body.remember(text, about))

    def recall(query=""):
        return run(lambda: body.recall(query))

    def forget(fact_id):
        return run(lambda: body.forget(fact_id))

    speech_note = (
        "Speech mode 'voice': the words are spoken with an ElevenLabs voice."
        if config.speech == "voice"
        else f"Speech mode 'babble': {body.pet_name} answers with cute creature sounds shaped by the text; "
        "the words themselves are not understandable."
    )
    language = LANGUAGE_NAMES[config.language]
    if capabilities(config).digital_zoom:
        add(
            inspect_detail,
            "Inspect the centered subject using digital zoom and restore the wide view. Returns a JPEG.",
            False,
            factor=Annotated[float, Field(ge=1, le=4, allow_inf_nan=False)],
        )
    privacy = (
        ", then turn on the camera privacy mode, so video and audio stop streaming."
        if body.privacy_unavailable is None
        else f". Privacy mode is not available here ({body.privacy_unavailable}), so the camera keeps streaming."
    )

    add(
        look,
        "See through the camera: returns a JPEG snapshot of what the camera points at right now, plus the capture "
        "time and source. quality 'sub' (default) is a small, fast frame, enough to recognize people and objects; "
        f"use 'main' (full sensor, downscaled to at most {LOOK_MAX_WIDTH} px wide) only to read small details. "
        "Read-only. While asleep (privacy mode) it fails until you call wake.",
        True,
        quality=Annotated[_choices(LOOK_QUALITIES, "look quality"), Field(description="sub (fast, default) or main (detailed).")],
    )
    add(
        move,
        "Turn the camera head in one direction for a short moment at a fixed gentle speed. "
        f"seconds is clamped to {MOVE_MIN_SECONDS}-{CONVERSE_MOVE_MAX_SECONDS}. Moves are open-loop and the head stops at "
        "its mechanical ends: call look afterwards to see where it points.",
        False,
        direction=Annotated[_choices(tuple(DIRECTIONS), "direction"), Field(description="left, right, up or down.")],
        seconds=Annotated[
            float,
            Field(
                description=f"Move duration in seconds ({MOVE_MIN_SECONDS}-{CONVERSE_MOVE_MAX_SECONDS}).",
                allow_inf_nan=False,
            ),
        ],
    )
    gesture_descriptions = {name: str(spec.get("description", "")) for name, spec in sorted(body.gestures.items())}
    add(
        gesture,
        "Play a named body-language gesture (a short sequence of head movements). Blocks until it finishes and "
        "returns its duration. To show a feeling prefer express, which adds a matching sound. Gestures: "
        + _catalog_text(gesture_descriptions),
        False,
        name=Annotated[_choices(tuple(gesture_descriptions), "gesture"), Field(description="Gesture name.")],
    )
    emotion_descriptions = {item.name: item.description for item in body.emotions.values()}
    add(
        express,
        f"Show an emotion of {body.pet_name}: plays its sound on the camera speaker and its gesture. Blocks until "
        "the gesture finishes and returns its duration. Emotions: " + _catalog_text(emotion_descriptions),
        False,
        emotion=Annotated[_choices(tuple(emotion_descriptions), "emotion"), Field(description="Emotion name.")],
    )
    add(
        say,
        f"Say a short line out loud through the camera speaker (at most {SAY_MAX_CHARS} characters, in {language}). "
        f"{speech_note} The speaker is telephone quality: keep lines short. Returns when playback starts; the next "
        "sound waits for this one to finish.",
        False,
        text=Annotated[
            str,
            Field(min_length=1, max_length=SAY_MAX_CHARS, description=f"What to say, in {language}."),
        ],
    )
    add(
        play_sound,
        "Play a short non-verbal sound effect on the camera speaker. Returns when playback starts. Sounds: "
        + ", ".join(body.sound_names),
        False,
        name=Annotated[_choices(body.sound_names, "sound"), Field(description="Sound name.")],
    )
    add(
        play_phrase,
        f"Say one of {body.pet_name}'s pre-written lines (instant, cached audio). Returns when playback starts. "
        "Phrases: " + "; ".join(f'{name}: "{text}"' for name, text in sorted(body.phrases.items())),
        False,
        name=Annotated[_choices(tuple(sorted(body.phrases)), "phrase"), Field(description="Phrase name.")],
    )
    add(
        listen,
        f"Record {LISTEN_MIN_SECONDS:g}-{LISTEN_MAX_SECONDS:g} seconds from the camera microphone. With transcribe=true "
        "(default) it returns the transcribed text, and fails without recording when no speech-to-text backend is "
        "configured (status shows stt.configured); with transcribe=false it returns the path of the recorded WAV file, "
        "which is kept. Before listening to people, tell them you are listening (for example with "
        "say or play_phrase), so nobody is recorded without knowing. Read-only: the camera does not move.",
        True,
        seconds=Annotated[
            float,
            Field(
                ge=LISTEN_MIN_SECONDS,
                le=LISTEN_MAX_SECONDS,
                description=f"Recording length in seconds ({LISTEN_MIN_SECONDS:g}-{LISTEN_MAX_SECONDS:g}).",
            ),
        ],
        transcribe=Annotated[
            bool, Field(description="true: return the text (needs a speech-to-text backend); false: return the WAV path.")
        ],
    )
    add(
        ptz_status,
        "Read the PTZ status and position reported by the camera over ONVIF (some firmware reports no position). Read-only.",
        True,
    )
    add(list_presets, "List the PTZ positions saved in the camera (name and token). Read-only.", True)
    add(
        goto_preset,
        "Turn the head to a PTZ position saved in the camera, by the name or token returned by list_presets.",
        False,
        name=Annotated[str, Field(min_length=1, description="Preset name or token from list_presets.")],
    )
    add(
        stop,
        "Stop any head movement immediately, cancelling a move or gesture that is still running. Moves and gestures "
        "stop by themselves; use this only when the head must stop now or keeps moving.",
        False,
    )
    add(sleep, f"Close the eyes: play the {SLEEP_GESTURE} gesture{privacy} Call wake to open them again.", False)
    add(
        wake,
        f"Open the eyes after sleep: turn the camera privacy mode off when available, then play the {WAKE_GESTURE} gesture.",
        False,
    )
    add(
        status,
        "Who you are in this body and what it can do: persona, pet name, language, speech mode, camera host and the "
        "available gestures, emotions, sounds and phrases. Read-only.",
        True,
    )
    add(
        remember,
        f"Keep one short fact (at most {MAX_FACT_CHARS} characters) in {body.pet_name}'s long-term memory, kept across "
        f"conversations and personas; returns it with its id. {MEMORY_TOOL_GUIDANCE} Here the person is your owner. "
        "Refused when the same fact is already kept.",
        False,
        text=Annotated[
            str,
            Field(min_length=1, max_length=MAX_FACT_CHARS, description="The fact, for example: likes green tea."),
        ],
        about=Annotated[
            _choices(ABOUT, "about"), Field(description="Whom the fact is about: person (your owner), place or pet.")
        ],
    )
    add(
        recall,
        f"Read {body.pet_name}'s long-term memory. Without a query: what it knows about your owner, this place and itself "
        "(the newest first, with ids for forget, where each fact came from, and a few stats). With a query: the facts "
        "that match those words, older ones included.",
        True,
        query=Annotated[str, Field(description="A few words to search for; empty for the whole memory block.")],
    )
    add(
        forget,
        "Erase one fact by its id (from recall), only when the user asks you to forget it: the fact, the older versions "
        "it replaced and the conversation lines it came from.",
        False,
        destructive=True,
        fact_id=Annotated[str, Field(min_length=1, description="Fact id from recall, like jordi-5 or place-3.")],
    )

    def json_text(data: Any) -> str:
        return json.dumps(sanitize(data), indent=2, ensure_ascii=False)

    @server.resource("tapo://gestures", name="gestures", description="Gesture catalog.", mime_type="application/json")
    def gestures_resource() -> str:
        return json_text(body.gesture_catalog())

    @server.resource(
        "tapo://emotions", name="emotions", description="Emotion table of the persona.", mime_type="application/json"
    )
    def emotions_resource() -> str:
        return json_text(body.emotion_catalog())

    @server.resource(
        "tapo://persona",
        name="persona",
        description="Persona card: personality prompt and phrases.",
        mime_type="application/json",
    )
    def persona_resource() -> str:
        return json_text(body.persona_card())

    return server


def serve_stdio(config: Config, dry_run: bool) -> None:
    body = CameraBody(config, dry_run)
    try:
        build_server(body).run("stdio")
    finally:
        body.close()


def server_launch_command(global_args: Sequence[str], dry_run: bool, module: str = "opticnerve") -> List[str]:
    """Launch the installed bridge with the interpreter and extras that generated this entry; ``module`` is the
    product's package when a product made it (its profile, persona and instructions come with it)."""
    return [sys.executable, "-m", module, *global_args, "mcp", *(["--dry-run"] if dry_run else [])]


def shell_join(args: Sequence[str]) -> str:
    return subprocess.list2cmdline(list(args)) if os.name == "nt" else shlex.join(args)


def client_registration(client: str, name: str, launch: Sequence[str]) -> str:
    """The exact command (Claude Code, Codex) or JSON snippet (Claude Desktop) that registers the server."""
    if not name or not all(char.isalnum() or char in "-_" for char in name):
        raise ConfigError(f"MCP server name must use only letters, digits, '-' and '_'; got {name!r}")
    if client == "claude-code":
        return shell_join(["claude", "mcp", "add", "--transport", "stdio", name, "--", *launch])
    if client == "codex":
        return shell_join(["codex", "mcp", "add", name, "--", *launch])
    if client == "grok-build":
        return shell_join(["grok", "mcp", "add", name, "--", *launch])
    if client == "claude-desktop":
        return json.dumps({"mcpServers": {name: desktop_server_entry(launch)}}, indent=2)
    raise ConfigError(f"Unknown MCP client: {client}. Use one of: {', '.join(MCP_CLIENTS)}")


def desktop_server_entry(launch: Sequence[str]) -> Dict[str, Any]:
    """Claude Desktop starts servers without the shell PATH, so the command must be absolute.

    On macOS it also lacks the PATH directories of ffmpeg and ffprobe, which the server
    runs; the entry carries this shell's PATH there.
    """
    command = shutil.which(launch[0])
    if command is None:
        raise ConfigError(
            f"Cannot find '{launch[0]}' on PATH; Claude Desktop needs its absolute path. "
            "Run mcp-config from a terminal where it works."
        )
    entry: Dict[str, Any] = {"command": command, "args": list(launch[1:])}
    if sys.platform in GUI_PATH_PLATFORMS:
        entry["env"] = {"PATH": os.environ.get("PATH", "")}
    return entry
