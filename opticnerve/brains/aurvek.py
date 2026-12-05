from __future__ import annotations

import base64
import hashlib
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from .. import paths
from ..config import Config
from ..errors import ConfigError
from ..images import MAX_SNAPSHOT_BYTES, read_snapshot_image, validate_snapshot_image_path
from ..media import parse_media_source, snapshot, validate_source_file
from ..proc import audio_duration_seconds
from ..security import mask_secret, sanitize
from ..speaker import SpeakerPacer
from ..voice import speak_text

AURVEK_MESSAGE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}$")


MAX_AURVEK_SNAPSHOTS = 4


MAX_AURVEK_SNAPSHOT_BYTES = MAX_SNAPSHOT_BYTES


MAX_AURVEK_ACTIONS = 5


MAX_AURVEK_ACTION_TEXT_CHARS = 2000


class AurvekError(RuntimeError):
    def __init__(self, code: str, message: str, status_code: Optional[int] = None, payload: Optional[Dict[str, Any]] = None):
        self.code = code
        self.message = message
        self.status_code = status_code
        self.payload = payload or {}
        status = f" {status_code}" if status_code is not None else ""
        super().__init__(f"Aurvek error{status} [{code}]: {message}")


def aurvek_request(
    config: Config,
    method: str,
    path: str,
    *,
    json_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    config.require_aurvek()
    token = config.aurvek_resolved_device_token()
    url = f"{config.aurvek_base_url}{path}"
    try:
        response = requests.request(
            method,
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
            },
            json=json_payload,
            timeout=config.aurvek_timeout,
        )
    except requests.RequestException as exc:
        raise AurvekError("request_failed", mask_secret(str(exc))) from exc

    try:
        payload = response.json()
    except ValueError as exc:
        body = mask_secret(response.text[:500])
        raise AurvekError(
            "invalid_response",
            f"Aurvek returned non-JSON response: {body}",
            response.status_code,
        ) from exc

    if not isinstance(payload, dict):
        raise AurvekError(
            "invalid_response",
            "Aurvek response must be a JSON object",
            response.status_code,
            {"response": payload},
        )

    if response.status_code >= 400 or payload.get("success") is False:
        code = mask_secret(str(payload.get("error") or "http_error"))
        message = mask_secret(str(payload.get("message") or payload.get("detail") or response.reason or "Aurvek request failed"))
        raise AurvekError(code, message, response.status_code, sanitize(payload))

    return payload


def aurvek_get_device(config: Config) -> Dict[str, Any]:
    return aurvek_request(config, "GET", "/api/devices/me")


def aurvek_check(config: Config) -> Dict[str, Any]:
    data = aurvek_get_device(config)
    device = data.get("device")
    if not isinstance(device, dict):
        raise AurvekError("invalid_response", "Aurvek /api/devices/me response is missing device", None, sanitize(data))
    conversation_id = device.get("conversation_id")
    return {
        "success": True,
        "base_url": mask_secret(config.aurvek_base_url),
        "configured_slug": config.aurvek_device_slug or None,
        "device": sanitize(device),
        "conversation_id": conversation_id,
        "bound": conversation_id is not None,
        "capabilities": sanitize(device.get("capabilities") or {}),
    }


def aurvek_post_message(
    config: Config,
    *,
    message_id: str,
    text: str,
    metadata: Optional[Dict[str, Any]] = None,
    snapshot: Any = None,
    snapshots: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "message_id": message_id,
        "text": text,
        "metadata": metadata or {},
    }
    if snapshot is not None:
        payload["snapshot"] = snapshot
    if snapshots is not None:
        payload["snapshots"] = snapshots
    return aurvek_request(config, "POST", "/api/devices/messages", json_payload=payload)


def validate_aurvek_snapshot_path(path: Path) -> None:
    validate_snapshot_image_path(path, MAX_AURVEK_SNAPSHOT_BYTES)


def prevalidate_aurvek_snapshots(*, include_snapshot: bool, snapshot_files: Optional[List[str]]) -> None:
    requested_count = len(snapshot_files or []) + (1 if include_snapshot else 0)
    if requested_count > MAX_AURVEK_SNAPSHOTS:
        raise ConfigError(f"Aurvek accepts at most {MAX_AURVEK_SNAPSHOTS} snapshots per message")
    for item in snapshot_files or []:
        validate_aurvek_snapshot_path(Path(item))


def aurvek_snapshot_payload(path: Path) -> Dict[str, str]:
    resolved, data, detected_mime = read_snapshot_image(path, MAX_AURVEK_SNAPSHOT_BYTES)
    return {
        "data_base64": base64.b64encode(data).decode("ascii"),
        "mime_type": detected_mime,
        "filename": resolved.name,
    }


def build_aurvek_snapshots(
    config: Config,
    *,
    include_snapshot: bool,
    snapshot_files: Optional[List[str]],
    stream: Optional[str],
    video_source: Optional[str],
    capture_message_id: str,
) -> List[Dict[str, str]]:
    """Image payloads for one message; a fresh capture is cached under its message id until Aurvek accepts it."""
    prevalidate_aurvek_snapshots(include_snapshot=include_snapshot, snapshot_files=snapshot_files)
    payloads: List[Dict[str, str]] = []
    for item in snapshot_files or []:
        payloads.append(aurvek_snapshot_payload(Path(item)))
    if include_snapshot:
        image = cached_aurvek_snapshot_path(capture_message_id)
        if image.exists():
            try:
                validate_aurvek_snapshot_path(image)
            except (ConfigError, RuntimeError):
                image.unlink(missing_ok=True)
        if not image.exists():
            snapshot(config, str(image), stream, video_source)
        payloads.append(aurvek_snapshot_payload(image))
    return payloads


def cached_aurvek_snapshot_path(message_id: str) -> Path:
    """Where the capture for a message waits for a retry with the same message id."""
    safe_id = re.sub(r"[^A-Za-z0-9_.:-]+", "-", message_id).strip(".:-")[:120] or "snapshot"
    cache_dir = paths.runtime_dir() / "aurvek-snapshots"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{safe_id}.jpg"


def discard_cached_aurvek_snapshot(message_id: str) -> None:
    """Delete the cached capture once Aurvek accepted its message, so no photo of the room stays behind."""
    cached_aurvek_snapshot_path(message_id).unlink(missing_ok=True)


def prevalidate_aurvek_snapshot_capture(
    config: Config, *, include_snapshot: bool, stream: Optional[str], video_source: Optional[str]
) -> None:
    if not include_snapshot:
        return
    source = parse_media_source(video_source or config.video_source, "video")
    if source.kind == "camera":
        config.require_camera()
    else:
        validate_source_file(source)


def new_aurvek_message_id(prefix: str = "tapo") -> str:
    safe_prefix = re.sub(r"[^A-Za-z0-9_-]+", "-", prefix.strip())[:32].strip("-") or "tapo"
    return f"{safe_prefix}-{uuid.uuid4().hex}"


def validate_aurvek_message_id(message_id: str) -> str:
    selected = message_id.strip()
    if not AURVEK_MESSAGE_ID_RE.fullmatch(selected):
        raise ConfigError("Aurvek message_id must be 1-160 chars: letters, numbers, dot, underscore, colon or dash")
    return selected


def derive_aurvek_child_message_id(parent_message_id: str, suffix: str, index: int) -> str:
    digest = hashlib.sha256(parent_message_id.encode("utf-8")).hexdigest()[:16]
    safe_suffix = re.sub(r"[^A-Za-z0-9_-]+", "-", suffix.strip())[:24].strip("-") or "child"
    return validate_aurvek_message_id(f"tapo-{safe_suffix}-{digest}-{index}")


def prepare_aurvek_text_turn(config: Config, text: str, message_id: Optional[str]) -> tuple[str, str]:
    user_text = text.strip()
    if not user_text:
        raise ConfigError("Aurvek text must be non-empty")
    selected_message_id = validate_aurvek_message_id(
        (message_id or "").strip() or new_aurvek_message_id(config.aurvek_device_slug or config.camera_profile)
    )
    return user_text, selected_message_id


def aurvek_send_text(
    config: Config,
    text: str,
    *,
    message_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    snapshots: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    user_text, selected_message_id = prepare_aurvek_text_turn(config, text, message_id)
    try:
        data = aurvek_post_message(
            config,
            message_id=selected_message_id,
            text=user_text,
            metadata={
                "source": "aurvek-send",
                "camera_profile": config.camera_profile,
                "device_slug": config.aurvek_device_slug or None,
                "snapshot_count": len(snapshots or []),
                **(metadata or {}),
            },
            snapshots=snapshots or None,
        )
    except AurvekError as exc:
        raise AurvekError(
            exc.code,
            f"{exc.message} (message_id={selected_message_id})",
            exc.status_code,
            {**sanitize(exc.payload), "message_id": selected_message_id},
        ) from exc
    discard_cached_aurvek_snapshot(selected_message_id)
    return {
        "message_id": selected_message_id,
        "conversation_id": data.get("conversation_id"),
        "reply": sanitize(data.get("reply", "")),
        "actions": sanitize(data.get("actions") or []),
        "duplicate": bool(data.get("duplicate", False)),
        "raw": sanitize(data),
    }


def paced_speak(
    config: Config, speaker: SpeakerPacer, text: str, voice: Optional[str], stream_name: Optional[str]
) -> Dict[str, Any]:
    """Speak one line after the previous clip finished (go2rtc would cut it off)."""
    speaker.wait()
    result = speak_text(config, text, voice, stream_name)
    speaker.playing(audio_duration_seconds(result["audio"]))
    return result


def execute_aurvek_actions(
    config: Config,
    actions: Any,
    *,
    parent_message_id: Optional[str],
    voice: Optional[str],
    stream_name: Optional[str],
    rtsp_stream: Optional[str],
    video_source: Optional[str],
    no_speak: bool,
    dry_run: bool,
    skip_physical: bool,
    speaker: SpeakerPacer,
) -> List[Dict[str, Any]]:
    if not isinstance(actions, list):
        return []
    results: List[Dict[str, Any]] = []
    for index, action in enumerate(actions[:MAX_AURVEK_ACTIONS]):
        if not isinstance(action, dict):
            results.append({"index": index, "status": "ignored", "reason": "action_not_object"})
            continue
        action_type = str(action.get("type") or "").strip().lower()
        if action_type == "speak":
            text = str(action.get("text") or "").strip()[:MAX_AURVEK_ACTION_TEXT_CHARS]
            if not text:
                results.append({"index": index, "type": "speak", "status": "ignored", "reason": "empty_text"})
                continue
            if no_speak:
                results.append({"index": index, "type": "speak", "status": "skipped", "reason": "no_speak", "text": text})
                continue
            if skip_physical:
                results.append({"index": index, "type": "speak", "status": "skipped", "reason": "duplicate", "text": text})
                continue
            if dry_run:
                results.append(
                    {
                        "index": index,
                        "type": "speak",
                        "status": "dry_run",
                        "voice": voice or "default",
                        "text": text,
                    }
                )
                continue
            results.append(
                {
                    "index": index,
                    "type": "speak",
                    "status": "done",
                    "result": paced_speak(config, speaker, text, voice, stream_name),
                }
            )
            continue
        if action_type == "snapshot":
            reason = str(action.get("reason") or "").strip()[:200]
            if dry_run:
                results.append({"index": index, "type": "snapshot", "status": "dry_run", "reason": reason or None})
                continue
            base_parent_id = parent_message_id or new_aurvek_message_id(config.aurvek_device_slug or config.camera_profile)
            snapshot_message_id = derive_aurvek_child_message_id(base_parent_id, "snapshot", index)
            cached_image = cached_aurvek_snapshot_path(snapshot_message_id)
            if skip_physical:
                try:
                    validate_aurvek_snapshot_path(cached_image)
                except (ConfigError, RuntimeError):
                    results.append(
                        {
                            "index": index,
                            "type": "snapshot",
                            "status": "skipped",
                            "reason": "duplicate_missing_cached_snapshot",
                            "message_id": snapshot_message_id,
                        }
                    )
                    continue
                snapshots = [aurvek_snapshot_payload(cached_image)]
            else:
                snapshots = build_aurvek_snapshots(
                    config,
                    include_snapshot=True,
                    snapshot_files=None,
                    stream=rtsp_stream,
                    video_source=video_source,
                    capture_message_id=snapshot_message_id,
                )
            followup_text = "Snapshot captured for the previous Aurvek snapshot action."
            if reason:
                followup_text = f"{followup_text} Reason: {reason}"
            followup = aurvek_send_text(
                config,
                followup_text,
                message_id=snapshot_message_id,
                metadata={
                    "source": "aurvek-action-snapshot",
                    "parent_message_id": parent_message_id,
                    "action_index": index,
                    "reason": reason or None,
                },
                snapshots=snapshots,
            )
            results.append(
                {
                    "index": index,
                    "type": "snapshot",
                    "status": "done",
                    "message_id": snapshot_message_id,
                    "duplicate_parent": bool(skip_physical),
                    "followup": followup,
                    "reason": reason or None,
                }
            )
            continue
        results.append({"index": index, "type": action_type or None, "status": "ignored", "reason": "unsupported_type"})
    if isinstance(actions, list) and len(actions) > MAX_AURVEK_ACTIONS:
        results.append(
            {
                "status": "ignored",
                "reason": "too_many_actions",
                "ignored_count": len(actions) - MAX_AURVEK_ACTIONS,
            }
        )
    return results


def aurvek_converse(
    config: Config,
    user_text: str,
    *,
    message_id: Optional[str],
    voice: Optional[str],
    stream_name: Optional[str],
    rtsp_stream: Optional[str],
    video_source: Optional[str],
    no_speak: bool,
    dry_run: bool,
    snapshots: Optional[List[Dict[str, str]]] = None,
    speaker: Optional[SpeakerPacer] = None,
) -> Dict[str, Any]:
    pacer = speaker or SpeakerPacer()
    data = aurvek_send_text(
        config,
        user_text,
        message_id=message_id,
        metadata={"source": "aurvek-converse"},
        snapshots=snapshots,
    )
    reply = str(data.get("reply") or "").strip()
    duplicate = bool(data.get("duplicate", False))
    action_results = execute_aurvek_actions(
        config,
        data.get("actions") or [],
        parent_message_id=str(data.get("message_id") or message_id or ""),
        voice=voice,
        stream_name=stream_name,
        rtsp_stream=rtsp_stream,
        video_source=video_source,
        no_speak=no_speak,
        dry_run=dry_run,
        skip_physical=duplicate,
        speaker=pacer,
    )
    followup_replies = [
        str(result.get("followup", {}).get("reply") or "").strip()
        for result in action_results
        if isinstance(result, dict) and isinstance(result.get("followup"), dict)
    ]
    final_reply = next((item for item in reversed(followup_replies) if item), reply)
    has_speak_action = any(
        isinstance(result, dict)
        and result.get("type") == "speak"
        and result.get("status") in {"done", "dry_run", "skipped"}
        and result.get("reason") != "empty_text"
        for result in action_results
    )
    speak_result: Optional[Dict[str, Any]] = None
    spoke = any(
        isinstance(result, dict) and result.get("type") == "speak" and result.get("status") == "done" for result in action_results
    )
    if has_speak_action:
        speak_result = {
            "skipped": True,
            "reason": "handled_by_action",
        }
    elif duplicate and final_reply and not no_speak:
        speak_result = {
            "skipped": True,
            "reason": "duplicate",
            "text": final_reply,
        }
    elif final_reply and not no_speak:
        if dry_run:
            speak_result = {
                "dry_run": True,
                "voice": voice or "default",
                "text": final_reply,
            }
        else:
            speak_result = paced_speak(config, pacer, final_reply, voice, stream_name)
            spoke = True
    return {
        **data,
        "user": user_text,
        "final_reply": final_reply,
        "spoke": spoke,
        "speak": sanitize(speak_result),
        "action_results": sanitize(action_results),
    }


def aurvek_result_had_physical_output(result: Dict[str, Any]) -> bool:
    if result.get("spoke"):
        return True
    speak = result.get("speak")
    if isinstance(speak, dict) and not speak.get("dry_run") and not speak.get("skipped"):
        return True
    for action in result.get("action_results") or []:
        if isinstance(action, dict) and action.get("status") == "done" and action.get("type") in {"speak", "snapshot"}:
            return True
    return False
