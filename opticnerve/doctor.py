"""Diagnosis: what works, what is missing, and the exact next step to fix each problem.

Every check returns {"id", "status", "message", "fix"}: status is ok, warn, fail or
skip, and fix is the next command or setting to change. Offline checks only look at
this computer and the configuration. Live checks also talk to the camera and services
over the network; each one reports its own error instead of raising, because reporting
failures is the whole point of the command. Messages are masked before they leave.

Severity: fail means something you need or explicitly configured is broken; warn means
an optional part (speaker, hearing, extras, local brain) is not ready yet.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import requests

from . import paths, secret_store
from .config import ELEVENLABS_VOICE_ID_RE, STT_BACKENDS, Config, tapo_source_secret, tapo_source_url
from .discovery import is_valid_host
from .errors import ConfigError
from .gestures import GESTURES_FILE, load_gestures
from .launcher import cli_name
from .media import probe
from .personas import Persona, load_persona, pet_name
from .proc import chocolatey_shim, chocolatey_shim_fix, uv_sync_hint
from .ptz import get_onvif_services
from .security import mask_secret, sanitize
from .speaker import go2rtc_auth
from .voice import ELEVENLABS_API

Check = Dict[str, str]
STATUSES = ("ok", "warn", "fail", "skip")
LABELS = {"ok": "[ OK ]", "warn": "[WARN]", "fail": "[FAIL]", "skip": "[SKIP]"}
MIN_PYTHON = (3, 11)
TCP_TIMEOUT_SECONDS = 3.0
HTTP_TIMEOUT_SECONDS = 5.0
GO2RTC_VERSION_TIMEOUT_SECONDS = 10
CAMERA_ACCOUNT = (
    "the Camera Account from the Tapo app (camera -> Settings -> Advanced Settings -> Camera Account), not your TP-Link login"
)


def setup_fix() -> str:
    return f"{cli_name()} setup"


def network_fix() -> str:
    return (
        "Check OPTICNERVE_HOST is the camera's current IP (Tapo app -> camera -> Settings -> Device Info, "
        f"or: {cli_name()} discover) and that this computer is on the same network or VPN"
    )


CONFIG_CHECK_IDS = ("camera", "persona", "speech", "go2rtc-bin", "speaker", "stt")
CAMERA_LIVE_IDS = ("rtsp-port", "onvif-port", "rtsp", "onvif")
SERVICE_LIVE_IDS = ("go2rtc-api", "elevenlabs", "ollama", "stt-health")
EXTRAS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("vision", ("cv2", "numpy"), "local motion, person and face sensing"),
    ("native", ("pytapo",), "privacy mode, the status LED and native detection"),
    ("mcp", ("mcp",), "the MCP server for AI agents"),
    ("wake", ("openwakeword",), "the offline wake word"),
)
WAKE_ENGINE_MODULES = {"openwakeword": "openwakeword", "porcupine": "pvporcupine"}
STT_CLOUD_KEYS = {"elevenlabs": "ELEVENLABS_API_KEY", "openai": "OPENAI_API_KEY", "deepgram": "DEEPGRAM_API_KEY"}
UNAUTHORIZED_MARKERS = ("401", "unauthorized", "not authorized", "notauthorized")


def check(check_id: str, status: str, message: str, fix: str = "") -> Check:
    if status not in STATUSES:
        raise ValueError(f"Unknown check status: {status}")
    return {"id": check_id, "status": status, "message": message, "fix": fix}


def skipped(check_ids: Sequence[str], reason: str) -> List[Check]:
    return [check(check_id, "skip", reason) for check_id in check_ids]


def ffmpeg_install_command(platform: Optional[str] = None) -> str:
    selected = platform or sys.platform
    if selected == "win32":
        return "winget install --id Gyan.FFmpeg -e"
    if selected == "darwin":
        return "brew install ffmpeg"
    return "sudo apt install ffmpeg (or your distribution's ffmpeg package)"


def managed_go2rtc_binary() -> Path:
    """Where 'opticnerve go2rtc install' puts go2rtc."""
    return paths.home() / "bin" / ("go2rtc.exe" if os.name == "nt" else "go2rtc")


def _describe_error(exc: Exception) -> str:
    if isinstance(exc, requests.Timeout):
        return f"no answer within {HTTP_TIMEOUT_SECONDS:g} s"
    if isinstance(exc, requests.ConnectionError):
        return "connection refused or host unreachable"
    return f"{type(exc).__name__}: {exc}"


def _looks_unauthorized(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in UNAUTHORIZED_MARKERS)


def _get_json(url: str, headers: Optional[Dict[str, str]] = None, auth: Optional[Tuple[str, str]] = None) -> Any:
    response = requests.get(url, headers=headers or {}, auth=auth, timeout=HTTP_TIMEOUT_SECONDS)
    if response.status_code >= 400:
        raise requests.HTTPError(f"HTTP {response.status_code}: {response.text[:200]}", response=response)
    return response.json()


# --- Offline checks -------------------------------------------------------------


def check_python(version: Optional[Sequence[int]] = None) -> Check:
    selected = tuple(version or sys.version_info[:3])
    text = ".".join(str(part) for part in selected)
    if selected[:2] < MIN_PYTHON:
        return check(
            "python",
            "fail",
            f"Python {text} is too old; opticnerve needs 3.11 or newer",
            "uv python install 3.12 (or install Python 3.12 from https://www.python.org/downloads/)",
        )
    return check("python", "ok", f"Python {text}")


def check_executable(name: str) -> Check:
    found = shutil.which(name)
    if not found:
        return check(name, "fail", f"{name} is not on PATH (needed for video, audio and the speaker)", ffmpeg_install_command())
    shim = chocolatey_shim(name)
    if shim is not None:
        message = f"{name} on PATH is a Chocolatey shim ({shim}): stopping it would leave the real {name} running"
        return check(name, "fail", message, chocolatey_shim_fix(name, shim))
    return check(name, "ok", found)


def check_home() -> Check:
    home = paths.home()
    env = paths.env_file()
    if not home.is_dir():
        return check("home", "warn", f"Bridge home {home} does not exist yet", setup_fix())
    if not env.is_file():
        return check("home", "warn", f"No .env in the bridge home {home}", setup_fix())
    if os.name == "posix" and (home.stat().st_mode | env.stat().st_mode) & 0o077:
        return check(
            "home",
            "warn",
            f"Other users of this computer can read the bridge home {home}: your settings, passwords kept in files, "
            "the house diary, conversations and captures",
            f"chmod -R go-rwx {home}",
        )
    return check("home", "ok", str(env))


def check_config_load(load_config: Callable[[], Config]) -> Tuple[Check, Optional[Config]]:
    try:
        config = load_config()
    except ConfigError as exc:
        return check("config", "fail", str(exc), f"Fix that value in {paths.env_file()} or in your environment"), None
    profile = f", camera profile '{config.camera_profile}'" if config.camera_profile else ""
    store = secret_store.selected_store()
    message = (
        f"persona {config.persona}, language {config.language}, speech {config.speech}{profile}, secrets in the {store} store"
    )
    return check("config", "ok", message), config


def check_camera(config: Config) -> Check:
    if config.is_usb_camera:
        try:
            config.require_camera()
        except ConfigError as exc:
            return check("camera", "fail", str(exc), "Set the Pocket 3 USB sources in cameras.json")
        return check("camera", "ok", f"Pocket 3 USB: {config.usb_video_device}; webcam mode required")
    if config.camera_profile:
        where = f"camera profile '{config.camera_profile}' in {paths.cameras_file()}"
        fix = f"Complete camera profile '{config.camera_profile}' in {paths.cameras_file()} (host, user, password_file)"
    else:
        where = str(paths.env_file())
        fix = setup_fix()
    fields = (
        ("OPTICNERVE_HOST", config.host),
        ("OPTICNERVE_CAMERA_USER", config.camera_user),
        ("OPTICNERVE_CAMERA_PASSWORD", config.camera_password),
    )
    missing = [name for name, value in fields if not value]
    if missing:
        return check("camera", "fail", f"Missing {', '.join(missing)} ({where})", fix)
    if not is_valid_host(config.host):
        return check(
            "camera",
            "fail",
            f"OPTICNERVE_HOST must be a bare IP address or hostname, got {config.host!r}",
            "Set OPTICNERVE_HOST to the camera IP, e.g. OPTICNERVE_HOST=192.168.1.50 (Tapo app -> camera -> Settings -> Device Info)",
        )
    return check(
        "camera",
        "ok",
        f"{config.host} as {config.camera_user}, a {config.camera_model} (RTSP {config.rtsp_port}, ONVIF {config.onvif_port}; {where})",
    )


def _sound_names() -> Tuple[str, ...]:
    from .sounds import SOUND_NAMES

    return tuple(SOUND_NAMES)


def check_persona(config: Config, gestures: Optional[Dict[str, Any]]) -> Tuple[Check, Optional[Persona]]:
    try:
        persona = load_persona(config.persona)
    except ConfigError as exc:
        return check(
            "persona", "fail", str(exc), f"Set OPTICNERVE_PERSONA to an available persona ({cli_name()} persona-list)"
        ), None
    try:
        persona.prompt(config.language, "")
        phrases = persona.phrases(config.language)
    except ConfigError as exc:
        languages = ", ".join(persona.public_dict()["languages"]) or "(none)"
        return check(
            "persona",
            "fail",
            str(exc),
            f"Add the missing file to {persona.folder}, or set OPTICNERVE_LANGUAGE to one of: {languages}",
        ), persona
    sound_names = _sound_names()
    problems = [
        f"emotion '{emotion.name}' uses unknown sound '{emotion.sound}'"
        for emotion in persona.emotions.values()
        if emotion.sound not in sound_names
    ]
    if gestures is not None:
        problems.extend(
            f"emotion '{emotion.name}' uses unknown gesture '{emotion.gesture}'"
            for emotion in persona.emotions.values()
            if emotion.gesture not in gestures
        )
    if problems:
        return check(
            "persona",
            "fail",
            "; ".join(problems),
            f"Edit {persona.folder / 'persona.json'}: gestures from '{cli_name()} gesture-list', "
            f"sounds from: {', '.join(sound_names)}",
        ), persona
    return check(
        "persona",
        "ok",
        f"{persona.name} named {pet_name(config, persona)}, language {config.language}: "
        f"{len(phrases)} phrases, {len(persona.emotions)} emotions",
    ), persona


def check_gestures() -> Tuple[Check, Optional[Dict[str, Any]]]:
    user_file = paths.user_override_file(GESTURES_FILE)
    try:
        gestures = load_gestures()
    except ConfigError as exc:
        return check("gestures", "fail", str(exc), f"Fix or remove {user_file}"), None
    source = f"packaged + {user_file}" if user_file.exists() else "packaged"
    return check("gestures", "ok", f"{len(gestures)} gestures ({source})"), gestures


def check_speech(config: Config, persona: Optional[Persona]) -> Check:
    if config.speech == "babble":
        return check("speech", "ok", "babble: creature sounds generated locally, no API key needed")
    missing = [
        name
        for name, value in (
            ("ELEVENLABS_API_KEY", config.elevenlabs_api_key),
            (f"ELEVENLABS_VOICE_ID_{config.language.upper()} or ELEVENLABS_VOICE_ID", config.default_elevenlabs_voice()),
        )
        if not value
    ]
    if missing:
        return check(
            "speech",
            "fail",
            f"OPTICNERVE_SPEECH=voice needs {' and '.join(missing)}",
            f"Set {' and '.join(missing)} in {paths.env_file()} (pick a voice: {cli_name()} voices --remote), "
            "or set OPTICNERVE_SPEECH=babble",
        )
    for name, value in (
        ("ElevenLabs speaking voice", config.default_elevenlabs_voice()),
        ("ELEVENLABS_VOICE_EXCITED_ID", config.elevenlabs_voice_excited_id),
    ):
        if value and not ELEVENLABS_VOICE_ID_RE.fullmatch(value):
            return check(
                "speech",
                "fail",
                f"{name} must be a 20-character ElevenLabs voice id, got {value!r}",
                f"Copy the voice id from: {cli_name()} voices --remote",
            )
    alias = persona.voice if persona else "default"
    try:
        voice_id = config.resolve_voice_id(alias)
    except ConfigError as exc:
        return check(
            "speech",
            "fail",
            f"The persona uses voice '{alias}': {exc}",
            f"Set the ElevenLabs voice for '{alias}' (ELEVENLABS_VOICE_ID / ELEVENLABS_VOICE_EXCITED_ID) in {paths.env_file()}",
        )
    return check("speech", "ok", f"voice: ElevenLabs voice {voice_id}, model {config.elevenlabs_model_id}")


def _go2rtc_version(binary: Path) -> Tuple[bool, str]:
    try:
        completed = subprocess.run(
            [str(binary), "-version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=GO2RTC_VERSION_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"{binary} does not run on this computer ({exc}); wrong OS or CPU build?"
    lines = (completed.stdout or completed.stderr or "").strip().splitlines()
    if completed.returncode != 0 or not lines:
        return False, f"'{binary} -version' failed with exit code {completed.returncode}"
    return True, lines[0].strip()


def check_go2rtc_binary(config: Config) -> Check:
    if config.go2rtc_bin:
        binary = paths.resolve_home_path(config.go2rtc_bin)
        fix = (
            f"Point OPTICNERVE_GO2RTC_BIN to a go2rtc build for this OS and CPU, or clear it and run: {cli_name()} go2rtc install"
        )
        if not binary.is_file():
            return check("go2rtc-bin", "fail", f"OPTICNERVE_GO2RTC_BIN does not exist: {binary}", fix)
    else:
        binary = managed_go2rtc_binary()
        fix = f"{cli_name()} go2rtc install"
        if not binary.is_file():
            return check("go2rtc-bin", "warn", f"go2rtc is not installed ({binary}); the camera speaker needs it", fix)
    runs, detail = _go2rtc_version(binary)
    if not runs:
        return check("go2rtc-bin", "fail", detail, fix)
    return check("go2rtc-bin", "ok", f"{detail} ({binary})")


def check_speaker(config: Config) -> Check:
    from .devices import speaker_config

    try:
        config = speaker_config(config)
    except ConfigError as exc:
        return check("speaker", "fail", str(exc), "Set speaker_camera to a Tapo profile")
    if config.go2rtc_tapo_url:
        return check("speaker", "ok", "two-way audio through the exact go2rtc source in OPTICNERVE_GO2RTC_TAPO_URL")
    if not config.tapo_cloud_password:
        return check(
            "speaker",
            "warn",
            "No OPTICNERVE_CLOUD_PASSWORD, so the camera speaker stays silent: Tapo's two-way audio only works "
            "through its own protocol, protected by your TP-Link account password",
            f"{setup_fix()} (it asks for it), or: {cli_name()} secrets set OPTICNERVE_CLOUD_PASSWORD",
        )
    try:
        secret = tapo_source_secret(config.tapo_cloud_password, config.go2rtc_tapo_auth)
        tapo_source_url(config.host or "camera", secret, config.go2rtc_tapo_auth, config.tapo_cloud_user)
    except ConfigError as exc:
        return check(
            "speaker",
            "fail",
            str(exc),
            "Set OPTICNERVE_GO2RTC_TAPO_AUTH to plain (default), md5, sha256, raw, or account together with OPTICNERVE_CLOUD_USER",
        )
    return check(
        "speaker",
        "ok",
        f"two-way audio through go2rtc tapo:// (auth {config.go2rtc_tapo_auth}, stream {config.go2rtc_stream})",
    )


def check_stt(config: Config) -> Check:
    backend = config.stt_backend
    if backend not in STT_BACKENDS:
        return check(
            "stt",
            "fail",
            f"Unknown OPTICNERVE_STT_BACKEND={backend!r}",
            f"Set OPTICNERVE_STT_BACKEND to one of: {', '.join(STT_BACKENDS)}",
        )
    fallback = " (fallback to other configured backends on)" if config.stt_fallback_enabled else ""
    if backend == "local-whisper":
        profile = config.whisper_profile
        if not profile or _missing_modules(("faster_whisper",)):
            return check("stt", "fail", "Local Whisper is not set up", f"Run '{cli_name()} setup --hearing'")
        return check("stt", "ok", f"Local Whisper {profile.model} on {profile.device} ({profile.compute_type}){fallback}")
    if backend == "local-http":
        if not config.stt_url:
            return check(
                "stt",
                "warn",
                "Hearing is off: the local-http STT backend needs OPTICNERVE_STT_URL",
                f"Run '{cli_name()} setup --hearing' to use this computer's CPU or GPU, "
                "a transcription server on your network, or a cloud provider",
            )
        if urlparse(config.stt_url).scheme not in {"http", "https"}:
            return check(
                "stt",
                "fail",
                f"OPTICNERVE_STT_URL must start with http:// or https://, got {mask_secret(config.stt_url)!r}",
                "Set OPTICNERVE_STT_URL=http://<host>:8000/v1/audio/transcriptions",
            )
        return check("stt", "ok", f"local-http at {mask_secret(config.stt_url)}{fallback}")
    key_name = STT_CLOUD_KEYS[backend]
    key_value = {"elevenlabs": config.elevenlabs_api_key, "openai": config.openai_api_key, "deepgram": config.deepgram_api_key}[
        backend
    ]
    if not key_value:
        return check(
            "stt",
            "fail",
            f"OPTICNERVE_STT_BACKEND={backend} needs {key_name}",
            f"Set {key_name} in {paths.env_file()}, or choose another OPTICNERVE_STT_BACKEND",
        )
    return check("stt", "ok", f"{backend} (cloud: audio clips are sent to {backend}){fallback}")


def _missing_modules(modules: Sequence[str]) -> List[str]:
    return [name for name in modules if importlib.util.find_spec(name) is None]


def check_onvif_library() -> Check:
    if _missing_modules(["onvif"]):
        return check("onvif-lib", "fail", "onvif-zeep is not installed (needed to move the camera)", uv_sync_hint())
    return check("onvif-lib", "ok", "onvif-zeep installed")


def check_extras(config: Optional[Config]) -> List[Check]:
    results: List[Check] = []
    for extra, modules, purpose in EXTRAS:
        check_id = f"extra-{extra}"
        fix = uv_sync_hint(extra)
        engine = config.wake_engine if config is not None and extra == "wake" else ""
        if engine in WAKE_ENGINE_MODULES:
            missing = _missing_modules([WAKE_ENGINE_MODULES[engine]])
            if missing:
                results.append(check(check_id, "fail", f"OPTICNERVE_WAKE_ENGINE={engine} needs {', '.join(missing)}", fix))
            else:
                results.append(check(check_id, "ok", f"{engine} installed for OPTICNERVE_WAKE_ENGINE={engine}"))
            continue
        missing = _missing_modules(modules)
        if missing:
            results.append(check(check_id, "warn", f"Optional extra '{extra}' not installed (needed for {purpose})", fix))
        else:
            results.append(check(check_id, "ok", f"Optional extra '{extra}' installed ({purpose})"))
    return results


def offline_checks(load_config: Callable[[], Config]) -> Tuple[List[Check], Optional[Config]]:
    results = [check_python(), check_executable("ffmpeg"), check_executable("ffprobe"), check_home()]
    config_result, config = check_config_load(load_config)
    results.append(config_result)
    gestures_result, gestures = check_gestures()
    if config is None:
        results.extend(skipped(CONFIG_CHECK_IDS[:2], "configuration did not load (see 'config')"))
        results.append(gestures_result)
        results.extend(skipped(CONFIG_CHECK_IDS[2:], "configuration did not load (see 'config')"))
    else:
        persona_result, persona = check_persona(config, gestures)
        results.extend(
            [
                check_camera(config),
                persona_result,
                gestures_result,
                check_speech(config, persona),
                check_go2rtc_binary(config),
                check_speaker(config),
                check_stt(config),
            ]
        )
    results.append(check_onvif_library())
    results.extend(check_extras(config))
    return results, config


# --- Live checks ----------------------------------------------------------------


def check_tcp(check_id: str, label: str, host: str, port: int) -> Check:
    try:
        with socket.create_connection((host, port), timeout=TCP_TIMEOUT_SECONDS):
            pass
    except OSError as exc:
        return check(check_id, "fail", f"Cannot reach the camera {label} port {host}:{port} ({exc})", network_fix())
    return check(check_id, "ok", f"{host}:{port} accepts connections")


def describe_streams(info: Dict[str, Any]) -> str:
    parts: List[str] = []
    for stream in info.get("streams") or []:
        kind = stream.get("codec_type")
        if kind == "video":
            parts.append(f"video {stream.get('codec_name')} {stream.get('width')}x{stream.get('height')}")
        elif kind == "audio":
            parts.append(f"audio {stream.get('codec_name')} {stream.get('sample_rate')} Hz")
    return ", ".join(parts) or "no streams reported"


def check_rtsp(config: Config) -> Check:
    try:
        info = probe(config, None)
    except Exception as exc:
        text = str(exc)
        if _looks_unauthorized(text):
            fix = f"Use {CAMERA_ACCOUNT} as OPTICNERVE_CAMERA_USER and OPTICNERVE_CAMERA_PASSWORD: {setup_fix()}"
        else:
            fix = f"Check the camera is online and OPTICNERVE_RTSP_STREAM ({config.rtsp_stream}) exists; {network_fix()}"
        return check("rtsp", "fail", f"ffprobe could not open {config.masked_rtsp_url()}: {text}", fix)
    return check("rtsp", "ok", f"{config.rtsp_stream}: {describe_streams(info)}")


def check_onvif(config: Config) -> Check:
    try:
        _ptz, profile = get_onvif_services(config)
    except Exception as exc:
        text = f"{type(exc).__name__}: {exc}"
        if _looks_unauthorized(text):
            fix = f"Use {CAMERA_ACCOUNT} as OPTICNERVE_CAMERA_USER and OPTICNERVE_CAMERA_PASSWORD: {setup_fix()}"
        else:
            fix = (
                f"Check OPTICNERVE_ONVIF_PORT ({config.onvif_port}; Tapo uses 2020). The Tapo app may turn off "
                "ONVIF/RTSP access while Tapo Care cloud recording and microSD recording are both on"
            )
        return check("onvif", "fail", f"ONVIF login or PTZ service failed: {text}", fix)
    return check("onvif", "ok", f"ONVIF media profile {getattr(profile, 'token', '?')} with PTZ service")


def camera_live_checks(config: Config) -> List[Check]:
    """Network reachability, RTSP (ffprobe) and ONVIF of the configured camera."""
    if config.is_usb_camera:
        from .ptz import create_ptz

        results = skipped(CAMERA_LIVE_IDS, "USB body: no RTSP or ONVIF")
        try:
            with create_ptz(config) as session:
                status = session.status()
            results.append(check("usb-controls", "ok", f"Pocket 3 controls: {status}"))
        except (ConfigError, RuntimeError, OSError) as exc:
            results.append(
                check("usb-controls", "fail", str(exc), "Connect Pocket 3, select webcam mode; install the pocket3 extra")
            )
        return results
    if not (config.host and config.camera_user and config.camera_password):
        return skipped(CAMERA_LIVE_IDS, "camera config is incomplete (see 'camera')")
    rtsp_port = check_tcp("rtsp-port", "RTSP", config.host, config.rtsp_port)
    onvif_port = check_tcp("onvif-port", "ONVIF", config.host, config.onvif_port)
    rtsp = check_rtsp(config) if rtsp_port["status"] == "ok" else check("rtsp", "skip", "RTSP port unreachable (see 'rtsp-port')")
    onvif = (
        check_onvif(config)
        if onvif_port["status"] == "ok"
        else check("onvif", "skip", "ONVIF port unreachable (see 'onvif-port')")
    )
    return [rtsp_port, onvif_port, rtsp, onvif]


def check_go2rtc_api(config: Config) -> Check:
    from .devices import speaker_config

    config = speaker_config(config)
    restart = f"{cli_name()} go2rtc stop, then {cli_name()} go2rtc start"
    try:
        auth = go2rtc_auth(config)
        info = _get_json(f"{config.go2rtc_url}/api", auth=auth)
        streams = _get_json(f"{config.go2rtc_url}/api/streams", auth=auth)
    except Exception as exc:
        if getattr(getattr(exc, "response", None), "status_code", None) == 401:
            return check(
                "go2rtc-api",
                "warn",
                f"go2rtc at {config.go2rtc_url} asks for a password the bridge does not have; the camera speaker needs it",
                f"Run go2rtc with the bridge's config: {restart}",
            )
        return check(
            "go2rtc-api",
            "warn",
            f"go2rtc is not reachable at {config.go2rtc_url} ({_describe_error(exc)}); the camera speaker needs it",
            f"{cli_name()} go2rtc start",
        )
    version = info.get("version", "?") if isinstance(info, dict) else "?"
    if not isinstance(streams, dict) or config.go2rtc_stream not in streams:
        return check(
            "go2rtc-api",
            "warn",
            f"go2rtc {version} is running but has no stream '{config.go2rtc_stream}'",
            f"Run go2rtc with the bridge's config: {restart}",
        )
    return check("go2rtc-api", "ok", f"go2rtc {version} at {config.go2rtc_url} with stream '{config.go2rtc_stream}'")


def check_elevenlabs(config: Config) -> Check:
    if not config.elevenlabs_api_key:
        return check("elevenlabs", "skip", "ELEVENLABS_API_KEY is not set")
    keys_page = "https://elevenlabs.io/app/settings/api-keys"
    try:
        response = requests.get(
            f"{ELEVENLABS_API}/user",
            headers={"xi-api-key": config.elevenlabs_api_key},
            timeout=HTTP_TIMEOUT_SECONDS,
        )
        if response.status_code == 401 and "missing_permissions" in response.text:
            return check(
                "elevenlabs",
                "warn",
                "ELEVENLABS_API_KEY was accepted but lacks the 'User: Read' permission, so it cannot be verified",
                f"Optional: allow 'User: Read' for this key at {keys_page}",
            )
        if response.status_code in {401, 403}:
            return check(
                "elevenlabs",
                "fail",
                f"ElevenLabs rejected ELEVENLABS_API_KEY (HTTP {response.status_code})",
                f"Create a key at {keys_page} and set ELEVENLABS_API_KEY in {paths.env_file()}",
            )
        if response.status_code >= 400:
            return check(
                "elevenlabs",
                "fail",
                f"ElevenLabs error {response.status_code}: {response.text[:200]}",
                "Try again later; see https://status.elevenlabs.io",
            )
        subscription = response.json().get("subscription") or {}
    except Exception as exc:
        return check(
            "elevenlabs",
            "fail",
            f"ElevenLabs is not reachable ({_describe_error(exc)})",
            "Check this computer's internet connection",
        )
    used = subscription.get("character_count", "?")
    limit = subscription.get("character_limit", "?")
    return check("elevenlabs", "ok", f"key valid ({subscription.get('tier', '?')} plan, {used}/{limit} characters used)")


def check_ollama(config: Config) -> Check:
    model = config.ollama_model
    try:
        data = _get_json(f"{config.ollama_url}/api/tags")
        names = {str(item.get("name") or item.get("model")) for item in data.get("models") or [] if isinstance(item, dict)}
    except Exception as exc:
        return check(
            "ollama",
            "warn",
            f"Ollama is not reachable at {config.ollama_url} ({_describe_error(exc)}); the local 'converse' brain needs it",
            f"Install Ollama (https://ollama.com), then: ollama pull {model}; or set OPTICNERVE_OLLAMA_URL",
        )
    if model not in names and f"{model}:latest" not in names:
        return check("ollama", "warn", f"Ollama is running but model {model} is not pulled", f"ollama pull {model}")
    return check("ollama", "ok", f"Ollama at {config.ollama_url} has {model}")


def check_stt_health(config: Config) -> Check:
    if config.stt_backend != "local-http" or not config.stt_url:
        return check("stt-health", "skip", "no HTTP transcription server configured")
    from .stt import stt_health_url

    url = stt_health_url(config.stt_url.rstrip("/"))
    try:
        body = _get_json(url)
    except requests.HTTPError as exc:
        if exc.response is not None and exc.response.status_code in (404, 405):
            return check(
                "stt-health",
                "skip",
                f"This server does not expose a health endpoint. Check it with '{cli_name()} stt-check --audio FILE'.",
            )
        return check("stt-health", "warn", f"The STT health check failed: {_describe_error(exc)}", "Check OPTICNERVE_STT_URL")
    except Exception as exc:
        return check(
            "stt-health",
            "warn",
            f"The STT server at {url} does not answer ({_describe_error(exc)}); hearing will not work",
            f"Start it on the STT computer: {cli_name()} stt-server (needs: {uv_sync_hint('stt-server')}), or fix OPTICNERVE_STT_URL",
        )
    model = body.get("model") if isinstance(body, dict) else None
    return check("stt-health", "ok", f"STT server healthy at {url}" + (f" (model {model})" if model else ""))


def live_checks(config: Config) -> List[Check]:
    return camera_live_checks(config) + [
        check_go2rtc_api(config),
        check_elevenlabs(config),
        check_ollama(config),
        check_stt_health(config),
    ]


# --- Report ---------------------------------------------------------------------


def redact(checks: List[Check], secrets: Sequence[str]) -> List[Check]:
    cleaned: List[Check] = []
    for item in sanitize(checks):
        for key in ("message", "fix"):
            for secret in secrets:
                item[key] = item[key].replace(secret, "***")
        cleaned.append(item)
    return cleaned


def summarize(checks: List[Check]) -> Dict[str, int]:
    return {status: sum(1 for item in checks if item["status"] == status) for status in STATUSES}


def run_doctor(load_config: Callable[[], Config], live: bool = False) -> Dict[str, Any]:
    checks, config = offline_checks(load_config)
    if live:
        if config is None:
            checks.extend(skipped(CAMERA_LIVE_IDS + SERVICE_LIVE_IDS, "configuration did not load (see 'config')"))
        else:
            checks.extend(live_checks(config))
    cleaned = redact(checks, config.secret_values() if config else [])
    return {"home": str(paths.home()), "checks": cleaned, "summary": summarize(cleaned)}


def format_check(item: Check, width: int) -> str:
    line = f"{LABELS[item['status']]} {item['id']:<{width}}  {item['message']}"
    if item["fix"] and item["status"] in {"warn", "fail"}:
        line += f" -> fix: {item['fix']}"
    return line


def format_report(report: Dict[str, Any], live: bool) -> str:
    width = max(len(item["id"]) for item in report["checks"])
    lines = [f"Bridge home: {report['home']}"]
    lines.extend(format_check(item, width) for item in report["checks"])
    summary = report["summary"]
    lines.append(f"{summary['ok']} ok, {summary['warn']} warn, {summary['fail']} fail, {summary['skip']} skipped")
    if not live:
        lines.append(f"Run '{cli_name()} doctor --live' to also test the camera and services over the network.")
    return "\n".join(lines)
