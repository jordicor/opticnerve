"""Local conversation brain: one turn with an Ollama model that drives the body through tools."""

from __future__ import annotations

import argparse
import base64
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from .. import memory, paths
from ..config import Config
from ..errors import ConfigError
from ..expressions import express
from ..gestures import load_gestures, play_gesture
from ..images import MAX_SNAPSHOT_BYTES, read_snapshot_image, validate_snapshot_image_path
from ..media import MediaSource, parse_media_source, snapshot, validate_source_file
from ..memory import ABOUT, MAX_FACT_CHARS, MEMORY_TOOL_GUIDANCE, Audience
from ..personas import Persona, active_persona, pet_name
from ..phrases import load_phrases, phrase_play
from ..proc import audio_duration_seconds, now_stamp
from ..ptz import ptz_move
from ..security import mask_secret, sanitize
from ..speaker import SpeakerPacer
from ..tool_args import number_arg, object_arguments, string_arg
from ..voice import speak_text

CONVERSE_MAX_STEPS = 6
CONVERSE_MAX_TOOL_CALLS = 6
CONVERSE_MOVE_MAX_SECONDS = 2.0
CONVERSE_MAX_LOOK_CALLS = 2
CONVERSE_MAX_IMAGES = 3
OLLAMA_SHOW_TIMEOUT_SECONDS = 30
FALLBACK_PHRASE = "didnt-understand"


@dataclass(frozen=True)
class ConverseImage:
    data_base64: str
    mime_type: str
    byte_count: int
    source: Dict[str, Any]
    path: Optional[Path] = None
    temporary_path: Optional[Path] = None

    def public_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "mime_type": self.mime_type,
            "bytes": self.byte_count,
            "source": sanitize(self.source),
            "temporary": self.temporary_path is not None,
        }
        if self.path is not None:
            result["path"] = mask_secret(str(self.path))
        return result


def ollama_model_capabilities(
    config: Config,
    ollama_url: Optional[str] = None,
    model: Optional[str] = None,
) -> List[str]:
    base = (ollama_url or config.ollama_url).rstrip("/")
    selected_model = model or config.ollama_model
    try:
        response = requests.post(
            f"{base}/api/show",
            json={"model": selected_model},
            timeout=OLLAMA_SHOW_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Ollama capability probe failed: {mask_secret(str(exc))}") from exc
    if response.status_code >= 400:
        raise RuntimeError(f"Ollama capability probe returned {response.status_code}: {mask_secret(response.text[:500])}")
    try:
        data = response.json()
    except ValueError as exc:
        raise RuntimeError("Ollama capability probe returned invalid JSON") from exc
    raw_capabilities = data.get("capabilities") if isinstance(data, dict) else None
    if raw_capabilities is None:
        return []
    if not isinstance(raw_capabilities, list):
        raise RuntimeError("Ollama capability probe returned an invalid capabilities field")
    return sorted({str(item).strip().lower() for item in raw_capabilities if str(item).strip()})


def resolve_converse_vision(
    config: Config,
    mode: str,
    ollama_url: Optional[str],
    model: Optional[str],
) -> Dict[str, Any]:
    if mode == "off":
        return {"mode": mode, "enabled": False, "capabilities": [], "reason": "disabled"}
    if mode == "on":
        return {"mode": mode, "enabled": True, "capabilities": None, "reason": "forced"}
    if mode != "auto":
        raise ConfigError(f"Unknown vision mode: {mode}")
    try:
        capabilities = ollama_model_capabilities(config, ollama_url, model)
    except RuntimeError as exc:
        return {
            "mode": mode,
            "enabled": False,
            "capabilities": [],
            "reason": str(exc),
        }
    missing = [name for name in ("vision", "tools") if name not in capabilities]
    if missing:
        return {
            "mode": mode,
            "enabled": False,
            "capabilities": capabilities,
            "reason": f"model does not report: {', '.join(missing)}",
        }
    return {"mode": mode, "enabled": True, "capabilities": capabilities, "reason": "supported"}


def prevalidate_converse_visual_inputs(config: Config, opts: argparse.Namespace) -> None:
    include_snapshot = bool(getattr(opts, "snapshot", False))
    snapshot_file = getattr(opts, "snapshot_file", None)
    if include_snapshot and snapshot_file:
        raise ConfigError("--snapshot and --snapshot-file cannot be used together")
    if (include_snapshot or snapshot_file) and getattr(opts, "vision", "auto") == "off":
        raise ConfigError("--snapshot/--snapshot-file cannot be used with --vision off")
    if snapshot_file:
        validate_snapshot_image_path(Path(snapshot_file), MAX_SNAPSHOT_BYTES)
    if include_snapshot:
        source = parse_media_source(getattr(opts, "video_source", None) or config.video_source, "video")
        if source.kind == "camera":
            config.require_camera()
        else:
            validate_source_file(source)


def converse_image_from_file(path: Path) -> ConverseImage:
    resolved, data, mime_type = read_snapshot_image(path, MAX_SNAPSHOT_BYTES)
    return ConverseImage(
        data_base64=base64.b64encode(data).decode("ascii"),
        mime_type=mime_type,
        byte_count=len(data),
        source={"kind": "snapshot-file"},
        path=resolved,
    )


def converse_source_metadata(source: MediaSource) -> Dict[str, Any]:
    result: Dict[str, Any] = {"kind": source.kind, "media": source.media}
    if source.original.startswith("profile:"):
        result["profile"] = source.original.split(":", 1)[1]
    return result


def converse_capture_image(
    config: Config,
    stream: Optional[str],
    video_source: Optional[str],
) -> ConverseImage:
    source = parse_media_source(video_source or config.video_source, "video")
    output = paths.runtime_dir() / f"converse-snapshot-{now_stamp()}.jpg"
    try:
        snapshot(config, str(output), stream, video_source)
        resolved, data, mime_type = read_snapshot_image(output, MAX_SNAPSHOT_BYTES)
    except BaseException:
        try:
            output.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return ConverseImage(
        data_base64=base64.b64encode(data).decode("ascii"),
        mime_type=mime_type,
        byte_count=len(data),
        # Do not expose file paths or URL query tokens in converse's public JSON.
        source=converse_source_metadata(source),
        temporary_path=resolved,
    )


def ollama_chat(
    config: Config,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    ollama_url: Optional[str] = None,
    model: Optional[str] = None,
    thinking: bool = False,
) -> Dict[str, Any]:
    base = (ollama_url or config.ollama_url).rstrip("/")
    selected_model = model or config.ollama_model
    payload: Dict[str, Any] = {
        "model": selected_model,
        "messages": messages,
        "tools": tools,
        "stream": False,
        # Boolean thinking is supported consistently by Qwen-family Ollama models.
        "think": thinking,
        # Keep the model resident so the pet answers instantly instead of paying
        # a cold reload after Ollama's idle unload.
        "keep_alive": config.ollama_keep_alive,
    }
    try:
        response = requests.post(f"{base}/api/chat", json=payload, timeout=120)
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Ollama request to {mask_secret(base)}/api/chat failed: {mask_secret(str(exc))}. "
            f"Is Ollama up and is the model pulled? Try: ollama pull {selected_model}"
        ) from exc
    if response.status_code >= 400:
        raise RuntimeError(
            f"Ollama error {response.status_code}: {mask_secret(response.text[:500])}. "
            f"Is Ollama up and is the model pulled? Try: ollama pull {selected_model}"
        )
    data = response.json()
    message = data.get("message")
    if not isinstance(message, dict):
        raise RuntimeError(f"Ollama returned no message: {json.dumps(data)[:500]}")
    return message


def converse_tools(
    phrase_names: List[str],
    gesture_names: List[str],
    include_look: bool = False,
    emotion_names: Optional[List[str]] = None,
    voice_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    phrase_csv = ", ".join(phrase_names) or "(none)"
    gesture_csv = ", ".join(gesture_names) or "(none)"
    speak_properties: Dict[str, Any] = {
        "text": {"type": "string", "description": "What to say aloud, in the conversation language."},
    }
    if voice_names and len(voice_names) > 1:
        speak_properties["voice"] = {
            "type": "string",
            "enum": voice_names,
            "description": "Voice style; omit for the default voice.",
        }
    tools: List[Dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "speak",
                "description": "Say a short free-form line out loud through the camera speaker.",
                "parameters": {
                    "type": "object",
                    "properties": speak_properties,
                    "required": ["text"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "play_phrase",
                "description": (f"Play one pre-made line by name (faster and cheaper than speak). Valid names: {phrase_csv}."),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "enum": phrase_names,
                            "description": "One of the pre-made phrase names.",
                        }
                    },
                    "required": ["name"],
                },
            },
        },
    ]
    if emotion_names:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "express",
                    "description": (
                        f"Show a feeling with body language and a little sound. Valid emotions: {', '.join(emotion_names)}."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {"emotion": {"type": "string", "enum": emotion_names}},
                        "required": ["emotion"],
                    },
                },
            }
        )
    tools.extend(
        [
            {
                "type": "function",
                "function": {
                    "name": "do_gesture",
                    "description": (
                        f"Perform a short pan-tilt body-language gesture with the camera head. Valid names: {gesture_csv}."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "enum": gesture_names,
                                "description": "One of the available gesture names.",
                            }
                        },
                        "required": ["name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "move",
                    "description": "Nudge the camera head in a direction for a moment.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "direction": {
                                "type": "string",
                                "enum": ["left", "right", "up", "down"],
                            },
                            "seconds": {
                                "type": "number",
                                "description": "How long to move, between 0.1 and 2 (clamped to this range).",
                            },
                        },
                        "required": ["direction"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "remember",
                    "description": (
                        f"Keep one short fact in your long-term memory, for the next conversations. {MEMORY_TOOL_GUIDANCE}"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": {
                                "type": "string",
                                "description": (
                                    f"The fact, at most {MAX_FACT_CHARS} characters, in the conversation language "
                                    "(for example: likes green tea)."
                                ),
                            },
                            "about": {"type": "string", "enum": list(ABOUT), "description": "Whom the fact is about."},
                        },
                        "required": ["text", "about"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "recall",
                    "description": "Search your long-term memory for older facts that are not in what you were given.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string", "description": "A few words of what you look for."}},
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "forget",
                    "description": (
                        "Erase one fact by its id when the person it is about, whoever told it, or your owner asks you to forget it."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "fact_id": {"type": "string", "description": "The fact id shown in your memory, like jordi-5."},
                        },
                        "required": ["fact_id"],
                    },
                },
            },
        ]
    )
    if include_look:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "look",
                    "description": (
                        "Capture one fresh image from the configured camera/video source and inspect it. "
                        "Use only when the current scene matters or after moving when you need to verify "
                        "the new view; do not call it routinely."
                    ),
                    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
                },
            }
        )
    return tools


def converse_system_prompt(
    persona_prompt: str,
    phrase_names: List[str],
    gesture_descriptions: Dict[str, str],
    vision_enabled: bool = False,
    memory_text: str = "",
) -> str:
    gestures = "; ".join(f"{name}: {text}" for name, text in gesture_descriptions.items()) or "(none)"
    if vision_enabled:
        vision_guidance = (
            "Only state visual details that appear in an attached image. If the question depends on the current "
            "scene and you have no recent image, call look. Do not call look routinely. After move or do_gesture "
            "the previous image may be stale; finish that round and call look in the next one if you need to check. "
            f"You can call look at most {CONVERSE_MAX_LOOK_CALLS} times per turn."
        )
    else:
        vision_guidance = (
            "You have no image this turn. Do not invent or state visual details; if asked what you see, "
            "briefly explain that you cannot see right now."
        )
    prompt = (
        f"{persona_prompt}\n\n"
        "You have a body: you can speak, play pre-made phrases, express feelings, make gestures and move your head. "
        "You also have a long-term memory (remember, recall and forget). "
        "Decide your actions by calling the available tools, then give a short spoken reply. "
        "When the user asks for only one action or for silence, skip any extra persona gestures or sounds. "
        f"Use at most {CONVERSE_MAX_TOOL_CALLS} tool calls per turn.\n"
        f"Pre-made phrases: {', '.join(phrase_names) or '(none)'}.\n"
        f"Gestures: {gestures}.\n"
        f"{vision_guidance}\n"
        "When you have finished acting, answer with your final spoken line as plain text (no tool call)."
    )
    return f"{prompt}\n\n{memory_text}" if memory_text else prompt


def converse_run_tool(
    config: Config,
    name: str,
    arguments: Dict[str, Any],
    stream_name: Optional[str],
    default_voice: Optional[str],
    dry_run: bool,
    speaker: SpeakerPacer,
    audience: Audience,
) -> str:
    if name == "speak":
        text = string_arg(arguments, "text").strip()
        if not text:
            return "[error] speak needs non-empty text"
        requested = str(arguments.get("voice") or "").strip()
        if requested and config.speech == "voice" and requested not in config.voice_aliases():
            return f"[error] unknown voice {requested} (valid: {', '.join(sorted(config.voice_aliases()))})"
        voice = requested or default_voice
        if dry_run:
            return f"[dry-run] speak ({voice or 'default'}): {text}"
        speaker.wait()
        spoken = speak_text(config, text, voice, stream_name)
        speaker.playing(audio_duration_seconds(spoken["audio"]))
        return f"spoke: {text}"
    if name == "play_phrase":
        phrase = string_arg(arguments, "name").strip()
        phrases = load_phrases(config)
        if phrase not in phrases:
            return f"[error] unknown phrase {phrase} (valid: {', '.join(sorted(phrases)) or '(none)'})"
        if dry_run:
            return f"[dry-run] play_phrase {phrase}"
        speaker.wait()
        played = phrase_play(config, phrase, False, stream_name)
        speaker.playing(audio_duration_seconds(played["audio"]))
        return f"played phrase {phrase}"
    if name == "express":
        emotion = string_arg(arguments, "emotion").strip()
        if dry_run:
            return f"[dry-run] expressed {express(config, emotion, dry_run=True)['emotion']}"
        speaker.wait()
        started = time.monotonic()
        result = express(config, emotion, stream_name=stream_name)
        # The sound started right away; the gesture that followed took its own time.
        speaker.playing(result["sound_result"]["duration"], started)
        return f"expressed {result['emotion']}"
    if name == "do_gesture":
        gesture = string_arg(arguments, "name").strip()
        gestures = load_gestures()
        if gesture not in gestures:
            return f"[error] unknown gesture {gesture} (valid: {', '.join(sorted(gestures)) or '(none)'})"
        if dry_run:
            return f"[dry-run] gesture {gesture}"
        play_gesture(config, gesture, False)
        return f"did gesture {gesture}"
    if name == "move":
        direction = string_arg(arguments, "direction").strip()
        if direction not in ("left", "right", "up", "down"):
            return f"[error] unknown direction {direction} (valid: left, right, up, down)"
        # Clamp to the advertised range so a misbehaving model cannot drive the camera to its limit.
        seconds = max(0.1, min(number_arg(arguments, "seconds", 1.0), CONVERSE_MOVE_MAX_SECONDS))
        if dry_run:
            return f"[dry-run] move {direction} {seconds}s"
        ptz_move(config, direction, seconds, 0.5)
        return f"moved {direction} {seconds}s"
    if name == "remember":
        fact = memory.remember(audience, string_arg(arguments, "text"), string_arg(arguments, "about"), dry_run=dry_run)
        if dry_run:
            return f"[dry-run] would remember [{fact.id}] {fact.text}"
        return f"remembered [{fact.id}] {fact.text}"
    if name == "recall":
        facts = memory.recall(audience, string_arg(arguments, "query"), dry_run=dry_run)
        return "; ".join(f"[{fact.id}] {fact.text}" for fact in facts) or "nothing found"
    if name == "forget":
        fact = memory.forget(audience, string_arg(arguments, "fact_id"), dry_run=dry_run)["forgot"]
        if dry_run:
            return f"[dry-run] would forget [{fact['id']}] {fact['text']}"
        return f"forgot [{fact['id']}] {fact['text']}"
    return f"[error] unknown tool {name}"


def converse_context(config: Config) -> Dict[str, Any]:
    persona: Persona = active_persona(config)
    phrases = load_phrases(config)
    gestures = load_gestures()
    return {
        "persona": persona,
        "phrases": phrases,
        "gesture_descriptions": {name: str(spec.get("description", "")) for name, spec in gestures.items()},
        "persona_prompt": persona.prompt(config.language, pet_name(config, persona)),
    }


def converse(config: Config, user_text: str, opts: argparse.Namespace, *, chatgpt=None) -> Dict[str, Any]:
    user_text = (user_text or "").strip()
    if not user_text:
        raise ConfigError("converse needs non-empty user text")

    prevalidate_converse_visual_inputs(config, opts)
    rtsp_stream = getattr(opts, "stream", None)
    speaker_stream = getattr(opts, "speaker_stream", None)
    default_voice = getattr(opts, "voice", None)
    dry_run = bool(getattr(opts, "dry_run", False))
    no_speak = bool(getattr(opts, "no_speak", False))
    ollama_url = getattr(opts, "ollama_url", None)
    model = getattr(opts, "model", None)
    video_source = getattr(opts, "video_source", None)
    vision_mode = getattr(opts, "vision", "auto")
    thinking = getattr(opts, "thinking", "off") == "on"

    vision = chatgpt.vision if chatgpt else resolve_converse_vision(config, vision_mode, ollama_url, model)
    initial_requested = bool(getattr(opts, "snapshot", False) or getattr(opts, "snapshot_file", None))
    if initial_requested and not vision["enabled"]:
        reason = vision.get("reason") or "vision is unavailable"
        raise ConfigError(
            f"Cannot attach the requested snapshot: {reason}. "
            "Use a model that reports vision+tools, or pass --vision on to force it."
        )

    context = converse_context(config)
    phrase_names = list(context["phrases"])
    persona: Persona = context["persona"]
    voice_names = sorted(config.voice_aliases()) if config.speech == "voice" else []
    tools = converse_tools(
        phrase_names,
        list(context["gesture_descriptions"]),
        bool(vision["enabled"]),
        emotion_names=sorted(persona.emotions),
        voice_names=voice_names,
    )
    # Typed words come from whoever runs the command, the owner; heard ones from anyone in the room.
    audience = (
        Audience.owner(config) if getattr(opts, "text", None) is not None else Audience(config.place, config.camera_profile)
    )
    memory_text = memory.memory_block(audience)
    system_prompt = converse_system_prompt(
        context["persona_prompt"],
        phrase_names,
        context["gesture_descriptions"],
        bool(vision["enabled"]),
        memory_text,
    )
    if config.product_instructions:
        system_prompt += f"\n\n{config.product_instructions}"

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
    ]
    actions: List[Dict[str, Any]] = []
    snapshots: List[Dict[str, Any]] = []
    temporary_paths: List[Path] = []
    speaker = SpeakerPacer()
    final_text = ""
    truncated = True
    look_calls = 0
    image_count = 0
    tool_call_count = 0

    try:
        initial_image: Optional[ConverseImage] = None
        snapshot_file = getattr(opts, "snapshot_file", None)
        if snapshot_file:
            initial_image = converse_image_from_file(Path(snapshot_file))
        elif getattr(opts, "snapshot", False):
            initial_image = converse_capture_image(config, rtsp_stream, video_source)

        user_message: Dict[str, Any] = {"role": "user", "content": user_text}
        if initial_image is not None:
            user_message["images"] = [initial_image.data_base64]
            image_count += 1
            if initial_image.temporary_path is not None:
                temporary_paths.append(initial_image.temporary_path)
            snapshots.append({"origin": "initial", **initial_image.public_dict()})
        messages.append(user_message)

        for _ in range(CONVERSE_MAX_STEPS):
            if chatgpt:
                message = chatgpt.reply(messages, tools)
            else:
                message = ollama_chat(config, messages, tools, ollama_url, model, thinking=thinking)
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                final_text = str(message.get("content", "")).strip()
                truncated = not bool(final_text)
                break
            messages.append(message)
            for call in tool_calls:
                tool_call_count += 1
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict):
                    function = {}
                name = str(function.get("name", "")).strip()
                arguments: Any = function.get("arguments")
                arguments_error: Optional[str] = None
                try:
                    arguments = object_arguments(arguments)
                except ConfigError as exc:
                    # Reported to the model, which can correct the call.
                    arguments_error = str(exc)

                tool_image: Optional[ConverseImage] = None
                snapshot_metadata: Optional[Dict[str, Any]] = None
                if name == "look":
                    look_calls += 1
                if tool_call_count > CONVERSE_MAX_TOOL_CALLS:
                    result = f"[error] tool-call limit reached ({CONVERSE_MAX_TOOL_CALLS} per turn)"
                elif arguments_error is not None:
                    result = f"[error] {name}: {arguments_error}"
                elif name == "look":
                    if not vision["enabled"]:
                        result = "[error] look is unavailable because vision is disabled"
                    elif look_calls > CONVERSE_MAX_LOOK_CALLS:
                        result = f"[error] look limit reached ({CONVERSE_MAX_LOOK_CALLS} per turn)"
                    elif image_count >= CONVERSE_MAX_IMAGES:
                        result = f"[error] image limit reached ({CONVERSE_MAX_IMAGES} per turn)"
                    else:
                        try:
                            tool_image = converse_capture_image(config, rtsp_stream, video_source)
                            if tool_image.temporary_path is not None:
                                temporary_paths.append(tool_image.temporary_path)
                            image_count += 1
                            snapshot_metadata = {"origin": "look", **tool_image.public_dict()}
                            snapshots.append(snapshot_metadata)
                            result = "Fresh snapshot captured; inspect the attached image."
                        except (ConfigError, RuntimeError, ValueError, OSError) as exc:
                            result = f"[error] look: {mask_secret(str(exc))}"
                else:
                    try:
                        result = converse_run_tool(
                            config, name, arguments, speaker_stream, default_voice, dry_run, speaker, audience
                        )
                    except (ConfigError, RuntimeError, ValueError, OSError) as exc:
                        result = f"[error] {name}: {mask_secret(str(exc))}"

                action: Dict[str, Any] = {"name": name, "arguments": arguments, "result": result}
                if snapshot_metadata is not None:
                    action["snapshot"] = snapshot_metadata
                actions.append(action)

                # tool_name (and id when present) lets the model correlate results to calls
                # when several tool_calls arrive in one assistant turn.
                tool_message: Dict[str, Any] = {"role": "tool", "tool_name": name, "content": result}
                call_id = call.get("id") if isinstance(call, dict) else None
                if call_id:
                    tool_message["tool_call_id"] = call_id
                if tool_image is not None:
                    tool_message["images"] = [tool_image.data_base64]
                messages.append(tool_message)

        # Surface the persona's "I did not understand" line for loop exhaustion or an empty answer.
        if truncated and not final_text:
            final_text = context["phrases"].get(FALLBACK_PHRASE, "...")

        spoke = False
        if final_text and not dry_run and not no_speak:
            # Do not cut off a line or phrase a tool just played.
            speaker.wait()
            speak_text(config, final_text, default_voice, speaker_stream)
            spoke = True
        if not dry_run:
            memory.count("conversation")

        vision_result = dict(vision)
        vision_result.update({"images": image_count, "look_calls": look_calls})
        return {
            **({"provider": "chatgpt", "model": chatgpt.model} if chatgpt else {}),
            "user": user_text,
            "persona": persona.name,
            "language": config.language,
            "actions": actions,
            "snapshots": snapshots,
            "reply": final_text,
            "spoke": spoke,
            "truncated": truncated,
            "thinking": "on" if thinking else "off",
            "vision": vision_result,
            "memory_prompt_chars": len(memory_text),
        }
    finally:
        for path in temporary_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
