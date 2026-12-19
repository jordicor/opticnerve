from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote, urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv

from . import paths, secret_store
from .errors import ConfigError
from .launcher import cli_name
from .local_whisper import WhisperProfile
from .proc import now_stamp
from .secret_store import CAMERA_PASSWORD, profile_secret_name, read_secret_file
from .security import mask_secret
from .spoken_languages import AGENT_LANGUAGES

AURVEK_DEVICE_TOKEN_RE = re.compile(r"^avd_[A-Za-z0-9_-]+$")
ELEVENLABS_VOICE_ID_RE = re.compile(r"^[A-Za-z0-9]{20}$")
STT_BACKENDS = ("local-http", "elevenlabs", "openai", "deepgram", "local-whisper")
DEFAULT_STT_BACKEND = "local-http"
LANGUAGES = ("en", "es")
SPEECH_MODES = ("babble", "voice")
NATIVE_AUTH_MODES = ("admin-cloud", "camera", "cloud-account")
REALTIME_PROVIDERS = ("gemini", "openai", "openai-live", "xai", "elevenlabs")
# The image models that draw the companion's suggestion pictures (show_suggestion); off leaves the tool out.
SUGGESTION_PROVIDERS = ("off", "gemini", "openai", "elevenlabs")
REALTIME_TRANSPORTS = ("websocket", "webrtc")
REALTIME_SPEECH_EAGERNESS = ("low", "medium", "high")
# The Responses model GPT-Live hands tools and pictures to (openai-live).
DEFAULT_REALTIME_BACKEND_MODEL = "gpt-6-luna"
QUIET_HOURS_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)-([01]\d|2[0-3]):([0-5]\d)$")
TRUE_VALUES = {"1", "true", "yes", "on"}
FALSE_VALUES = {"0", "false", "no", "off", ""}
# Shorter values are not masked in messages: they would blank out ordinary words.
MIN_SECRET_LENGTH = 4


def validate_elevenlabs_voice_ids(value: object, source: str) -> Dict[str, str]:
    """Language-specific voices use the same language codes as ElevenLabs Agents."""
    if not isinstance(value, dict):
        raise ConfigError(f"{source} must map language codes to ElevenLabs voice IDs")
    for language, voice_id in value.items():
        if language not in AGENT_LANGUAGES:
            raise ConfigError(f"{source}: unknown ElevenLabs language {language!r}; use codes such as en or es")
        if not isinstance(voice_id, str) or not ELEVENLABS_VOICE_ID_RE.fullmatch(voice_id):
            raise ConfigError(f"{source}: {language} needs a 20-character ElevenLabs voice ID")
    return dict(value)


def elevenlabs_voice_ids_from_environment() -> Dict[str, str]:
    prefix = "ELEVENLABS_VOICE_ID_"
    return validate_elevenlabs_voice_ids(
        {
            name[len(prefix) :].lower(): value.strip()
            for name, value in os.environ.items()
            if name.startswith(prefix) and value.strip()
        },
        "ELEVENLABS_VOICE_ID_<LANGUAGE>",
    )


def _load_profile_file(path: Path, kind: str) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{kind} profile file must be a JSON object: {path}")
    profiles: Dict[str, Dict[str, Any]] = {}
    for name, profile in raw.items():
        if str(name).startswith("_"):
            continue
        if not isinstance(profile, dict):
            raise ConfigError(f"{kind} profile '{name}' must be a JSON object")
        profiles[str(name)] = profile
    return profiles


def load_camera_profiles() -> Dict[str, Dict[str, Any]]:
    return _load_profile_file(paths.cameras_file(), "Camera")


def selected_camera_profile(profile_name: Optional[str]) -> tuple[str, Dict[str, Any]]:
    """None: the profile of OPTICNERVE_CAMERA_PROFILE, if any. "": the camera of the .env itself."""
    selected = (os.getenv("OPTICNERVE_CAMERA_PROFILE", "") if profile_name is None else profile_name).strip()
    if not selected:
        return "", {}
    profiles = load_camera_profiles()
    if selected not in profiles:
        available = ", ".join(sorted(profiles)) or "(none)"
        raise ConfigError(f"Unknown camera profile: {selected}. Available: {available}")
    return selected, profiles[selected]


def camera_profile_list() -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for name, profile in load_camera_profiles().items():
        result.append(
            {
                "name": name,
                "model": str(profile.get("model") or "C210").upper(),
                "video_source": profile.get("video_source", "camera"),
                "audio_source": profile.get("audio_source", "camera"),
                "speaker_camera": profile.get("speaker_camera"),
                "host": profile.get("host"),
                "user": profile.get("user") or profile.get("camera_user"),
                "password_file": profile.get("password_file"),
                "rtsp_stream": profile.get("rtsp_stream", "stream1"),
                "rtsp_port": profile.get("rtsp_port", 554),
                "onvif_port": profile.get("onvif_port", 2020),
                "go2rtc_stream": profile.get("go2rtc_stream"),
            }
        )
    return result


def load_source_profiles() -> Dict[str, Dict[str, Any]]:
    return _load_profile_file(paths.sources_file(), "Source")


def source_profile_list() -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for name, profile in load_source_profiles().items():
        result.append(
            {
                "name": name,
                "media": profile.get("media", "any"),
                "source": mask_secret(str(profile.get("source", ""))),
                "description": profile.get("description"),
            }
        )
    return result


def profile_text(profile: Dict[str, Any], key: str, env_name: str, default: str = "") -> str:
    if key in profile and profile[key] is not None:
        return str(profile[key]).strip()
    return os.getenv(env_name, default).strip()


def profile_first_text(profile: Dict[str, Any], keys: List[str], env_name: str, default: str = "") -> str:
    for key in keys:
        if key in profile and profile[key] is not None:
            return str(profile[key]).strip()
    return os.getenv(env_name, default).strip()


def profile_float(profile: Dict[str, Any], key: str, env_name: str, default: str, low: float, high: float) -> float:
    if key not in profile:
        return env_float_range(env_name, default, low, high)
    try:
        value = float(profile.get(key, os.getenv(env_name, default)))
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"{key} must be a number from {low:g} to {high:g}") from exc
    if not low <= value <= high:
        raise ConfigError(f"{key} must be from {low:g} to {high:g}; got {value}")
    return value


def profile_int(profile: Dict[str, Any], key: str, env_name: str, default: str) -> int:
    raw = profile[key] if key in profile and profile[key] is not None else os.getenv(env_name, default)
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{env_name} / profile '{key}' must be an integer, got {raw!r}") from exc


def profile_password(name: str, profile: Dict[str, Any], secret: Callable[[str], str]) -> str:
    """The Camera Account password of the selected camera: the profile's own, else the default camera's."""
    if "password" in profile:
        raise ConfigError(
            f"Camera profile '{name}' has a 'password' in {paths.cameras_file()}. Passwords do not go in that file: "
            f"name a password_file there, or keep it in the keyring (opticnerve --camera {name} secrets set {CAMERA_PASSWORD})."
        )
    if profile.get("password_file"):
        return read_secret_file(paths.resolve_home_path(str(profile["password_file"])), "Camera password_file")
    return (secret(profile_secret_name(name)) if name else "") or secret(CAMERA_PASSWORD)


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return boolean_value(raw, name)


def boolean_value(raw: str, name: str) -> bool:
    value = raw.strip().lower()
    if value in TRUE_VALUES:
        return True
    if value in FALSE_VALUES:
        return False
    raise ConfigError(f"{name} must be a boolean (true/false), got {raw!r}")


DEFAULT_PLACE = "home"
# A place names its memory folder (places/<place>/), the same on every file system.
PLACE_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def camera_place(selected_profile: str, profile: Dict[str, Any]) -> str:
    """The place a camera is in (a house, an office): a profile's "place" (default: its name), OPTICNERVE_PLACE
    for the camera of the .env (default: home), in lowercase. People are members of places."""
    if selected_profile:
        raw = profile.get("place", selected_profile)
        where = f"camera profile '{selected_profile}'"
    else:
        raw = os.getenv("OPTICNERVE_PLACE", DEFAULT_PLACE).strip() or DEFAULT_PLACE
        where = "OPTICNERVE_PLACE"
    place = raw.strip().lower() if isinstance(raw, str) else ""
    if not PLACE_NAME.match(place):
        raise ConfigError(f"The place in {where} must be letters, digits, '-' and '_' (up to 64); got {raw!r}")
    return place


MAX_ROOM_CHARS = 40


def camera_room(selected_profile: str, profile: Dict[str, Any], place: str) -> str:
    """The room a camera watches (the living room, the kitchen), the name the other cameras of its place
    know it by: a profile's "room" (default: its name), OPTICNERVE_ROOM for the camera of the .env (default: its
    place)."""
    if selected_profile:
        raw = profile.get("room", selected_profile)
        where = f"camera profile '{selected_profile}'"
    else:
        raw = os.getenv("OPTICNERVE_ROOM", "").strip() or place
        where = "OPTICNERVE_ROOM"
    room = " ".join(raw.split()) if isinstance(raw, str) else ""
    if not room or len(room) > MAX_ROOM_CHARS or not room.isprintable():
        raise ConfigError(f"The room in {where} must be a short name (up to {MAX_ROOM_CHARS} characters); got {raw!r}")
    return room


def camera_places() -> List[str]:
    """The places of every camera configured here: the .env camera's and each profile's."""
    places = {camera_place("", {})}
    places.update(camera_place(name, profile) for name, profile in load_camera_profiles().items())
    return sorted(places)


def capability_on(env_name: str, key: str, selected_profile: str, profile: Dict[str, Any]) -> bool:
    """A capability of AGENTS.md rule 5 that the owner can switch off for every camera (``env_name``
    false) or at one camera (its profile's ``key``: false): recognizing enrolled people, learning, being
    reached from another place."""
    if not env_bool(env_name, True):
        return False
    value = profile.get(key, True)
    if not isinstance(value, bool):
        raise ConfigError(f"{key} in camera profile '{selected_profile}' must be true or false; got {value!r}")
    return value


def env_float(name: str, default: str) -> float:
    raw = os.getenv(name, default)
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


def env_float_range(name: str, default: str, low: float, high: float) -> float:
    value = env_float(name, default)
    if not low <= value <= high:
        raise ConfigError(f"{name} must be within {low:g}..{high:g}; got {value:g}")
    return value


def env_choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    value = os.getenv(name, default).strip().lower() or default
    if value not in choices:
        raise ConfigError(f"{name} must be one of: {', '.join(choices)}; got {value!r}")
    return value


def env_optional_int(name: str) -> Optional[int]:
    """None when the variable is empty; otherwise a whole number."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be empty or a whole number, got {raw!r}") from exc


def env_optional_float(name: str) -> Optional[float]:
    """None when the variable is empty; otherwise a number."""
    raw = os.getenv(name, "").strip()
    return env_float(name, raw) if raw else None


def normalize_config_media_spec(spec: str) -> str:
    """Make file:/loop-file: paths written in .env relative to the bridge home."""
    for prefix in ("loop-file:", "file:"):
        if spec.startswith(prefix):
            return prefix + str(paths.resolve_home_path(spec[len(prefix) :].strip()))
    return spec


def parse_time_zone(name: Any, where: str) -> Optional[ZoneInfo]:
    """An IANA time zone ("Europe/Madrid"), or None (missing or empty) for this computer's own."""
    if name is None:
        return None
    if not isinstance(name, str):
        raise ConfigError(f"The time zone in {where} must be an IANA name such as Europe/Madrid; got {name!r}")
    name = name.strip()
    if not name:
        return None
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ConfigError(
            f"Unknown time zone {name!r} in {where}: use an IANA name such as Europe/Madrid. On Windows the time zone "
            "database comes with the tzdata package of the project dependencies (uv sync --inexact)."
        ) from exc


def parse_instant(text: Any, where: Any) -> datetime:
    """A time the bridge stored (ISO 8601 with its UTC offset, as Config.now() writes it); ``where`` names the file."""
    try:
        moment = datetime.fromisoformat(text)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where}: {text!r} is not an ISO 8601 time") from exc
    if moment.utcoffset() is None:
        raise ConfigError(
            f"{where}: the time {text!r} has no UTC offset, so it cannot be placed (it was written before each camera "
            "kept the clock of its own place). Add the offset of the camera's place to it, for example "
            "2026-11-21T23:55:00+01:00."
        )
    return moment


def parse_quiet_hours(name: str) -> Optional[tuple[int, int]]:
    """Parse "HH:MM-HH:MM" into (start_minute, end_minute) of the day; may wrap past midnight."""
    return quiet_hours_value(os.getenv(name, "").strip(), name)


def quiet_hours_value(raw: str, name: str) -> Optional[tuple[int, int]]:
    if not raw:
        return None
    match = QUIET_HOURS_RE.fullmatch(raw)
    if not match:
        raise ConfigError(f"{name} must look like 23:00-08:00; got {raw!r}")
    start = int(match.group(1)) * 60 + int(match.group(2))
    end = int(match.group(3)) * 60 + int(match.group(4))
    if start == end:
        raise ConfigError(f"{name} start and end must differ; got {raw!r}")
    return start, end


def is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").strip().lower()
    if host in {"localhost"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class Config:
    camera_profile: str
    camera_model: str
    place: str
    room: str
    recognize_people: bool
    learn_from_talk: bool
    # The owner may look at and turn this camera from another place (places.py).
    reachable: bool
    host: str
    camera_user: str
    camera_password: str
    rtsp_port: int
    onvif_port: int
    rtsp_stream: str
    sensor_stream: str
    output_dir: Path
    go2rtc_url: str
    go2rtc_stream: str
    go2rtc_audio_codec: str
    speaker_volume: float
    mic_gain_db: float
    go2rtc_bin: str
    go2rtc_lan: bool
    tapo_cloud_password: str
    tapo_cloud_user: str
    go2rtc_tapo_auth: str
    go2rtc_tapo_url: str
    native_auth: str
    persona: str
    language: str
    pet_name: str
    speech: str
    quiet_hours: Optional[tuple[int, int]]
    # Where the camera is: its clock decides quiet hours and dates what it does (None: this computer's zone).
    time_zone: Optional[ZoneInfo]
    pet_max_moves_per_hour: int
    elevenlabs_api_key: str
    elevenlabs_voice_id: str
    elevenlabs_voice_excited_id: str
    elevenlabs_model_id: str
    elevenlabs_output_format: str
    elevenlabs_music_model_id: str
    elevenlabs_music_output_format: str
    elevenlabs_stt_model_id: str
    openai_api_key: str
    openai_stt_model: str
    deepgram_api_key: str
    deepgram_stt_model: str
    gemini_api_key: str
    xai_api_key: str
    realtime_provider: str
    realtime_model: str
    realtime_voice: str
    realtime_thinking: str
    realtime_backend_model: str
    realtime_transport: str
    realtime_standby_seconds: Optional[int]
    realtime_wake_threshold: Optional[float]
    realtime_max_minutes: float
    realtime_daily_minutes: float
    ollama_url: str
    ollama_model: str
    ollama_keep_alive: str
    stt_backend: str
    stt_fallback_enabled: bool
    stt_url: str
    stt_http_model: str
    whisper_profile: Optional[WhisperProfile]
    audio_source: str
    video_source: str
    wake_engine: str
    wake_model_path: str
    wake_threshold: float
    wake_inference_framework: str
    wake_vad_threshold: float
    wake_speex: bool
    picovoice_access_key: str
    porcupine_keyword_path: str
    porcupine_keyword: str
    porcupine_model_path: str
    porcupine_sensitivity: float
    aurvek_base_url: str
    aurvek_device_slug: str
    aurvek_device_token: str
    aurvek_device_token_file: str
    aurvek_timeout: float
    mind_api_key: str
    usb_video_device: str = ""
    speaker_camera: Optional[str] = None
    product_instructions: str = ""
    # The folder of the product's help articles for its AI; empty without a product guide.
    product_help: str = ""
    # The languages of the product app's screens, in English (English first); set with product_help.
    product_app_languages: tuple[str, ...] = ()
    # Who draws the companion's suggestion pictures (SUGGESTION_PROVIDERS) and with which model (empty: its default).
    suggestion_provider: str = "off"
    suggestion_model: str = ""
    realtime_speech_eagerness: str = ""
    # Explicit language choices, with product defaults filled in by its launcher.
    elevenlabs_voice_ids: Dict[str, str] = field(default_factory=dict)
    panorama: bool = True
    keep_sounds: bool = False
    share_images: bool = True
    # The configured inner mind used when live starts without an explicit choice.
    panel_mind: Optional[str] = None
    telegram_bot_token: str = field(default="", repr=False)

    @property
    def is_usb_camera(self) -> bool:
        return self.camera_model == "POCKET3"

    @classmethod
    def load(cls, profile_name: Optional[str] = None) -> "Config":
        from .mind.brain import MIND_BRAINS

        load_dotenv(paths.env_file())
        secret = secret_store.reader()
        selected_profile, profile = selected_camera_profile(profile_name)

        output_dir = paths.resolve_home_path(os.getenv("OPTICNERVE_OUTPUT_DIR", "captures").strip() or "captures")

        return cls(
            usb_video_device=str(profile.get("usb_video_device", "")).strip(),
            speaker_camera=str(profile["speaker_camera"]) if "speaker_camera" in profile else None,
            camera_profile=selected_profile,
            # Which measured lens and head model the panorama uses (mind/camera_model.py MODELS).
            camera_model=profile_text(profile, "model", "OPTICNERVE_CAMERA_MODEL", "C210").upper() or "C210",
            place=camera_place(selected_profile, profile),
            room=camera_room(selected_profile, profile, camera_place(selected_profile, profile)),
            recognize_people=capability_on("OPTICNERVE_RECOGNIZE_PEOPLE", "recognize_people", selected_profile, profile),
            learn_from_talk=capability_on("OPTICNERVE_LEARN_FROM_TALK", "learn_from_talk", selected_profile, profile),
            reachable=capability_on("OPTICNERVE_REACHABLE", "reachable", selected_profile, profile),
            host=profile_text(profile, "host", "OPTICNERVE_HOST"),
            camera_user=profile_first_text(profile, ["user", "camera_user"], "OPTICNERVE_CAMERA_USER"),
            camera_password=profile_password(selected_profile, profile, secret),
            rtsp_port=profile_int(profile, "rtsp_port", "OPTICNERVE_RTSP_PORT", "554"),
            onvif_port=profile_int(profile, "onvif_port", "OPTICNERVE_ONVIF_PORT", "2020"),
            rtsp_stream=profile_text(profile, "rtsp_stream", "OPTICNERVE_RTSP_STREAM", "stream1") or "stream1",
            sensor_stream=profile_text(profile, "sensor_stream", "OPTICNERVE_SENSOR_STREAM", "stream2") or "stream2",
            output_dir=output_dir,
            go2rtc_url=os.getenv("OPTICNERVE_GO2RTC_URL", "http://127.0.0.1:1984").strip().rstrip("/"),
            # One go2rtc serves every camera, so a profile gets a stream of its own (its name by default).
            go2rtc_stream=(
                str(profile.get("go2rtc_stream") or selected_profile).strip()
                if selected_profile
                else os.getenv("OPTICNERVE_GO2RTC_STREAM", "tapo_cam").strip() or "tapo_cam"
            ),
            go2rtc_audio_codec=os.getenv("OPTICNERVE_GO2RTC_AUDIO_CODEC", "pcma").strip(),
            speaker_volume=env_float_range("OPTICNERVE_SPEAKER_VOLUME", "100", 1, 100) / 100.0,
            mic_gain_db=profile_float(profile, "mic_gain_db", "OPTICNERVE_MIC_GAIN_DB", "0", -20, 30),
            go2rtc_bin=os.getenv("OPTICNERVE_GO2RTC_BIN", "").strip(),
            go2rtc_lan=env_bool("OPTICNERVE_GO2RTC_LAN", False),
            tapo_cloud_password=secret("OPTICNERVE_CLOUD_PASSWORD"),
            tapo_cloud_user=os.getenv("OPTICNERVE_CLOUD_USER", "").strip(),
            go2rtc_tapo_auth=os.getenv("OPTICNERVE_GO2RTC_TAPO_AUTH", "plain").strip().lower() or "plain",
            # A hand-written tapo:// source names one camera: OPTICNERVE_GO2RTC_TAPO_URL is the .env camera's.
            go2rtc_tapo_url=(
                str(profile.get("go2rtc_tapo_url") or "").strip()
                if selected_profile
                else os.getenv("OPTICNERVE_GO2RTC_TAPO_URL", "").strip()
            ),
            native_auth=env_choice("OPTICNERVE_NATIVE_AUTH", "admin-cloud", NATIVE_AUTH_MODES),
            persona=os.getenv("OPTICNERVE_PERSONA", "kawaii").strip().lower() or "kawaii",
            language=env_choice("OPTICNERVE_LANGUAGE", "en", LANGUAGES),
            pet_name=os.getenv("OPTICNERVE_PET_NAME", "").strip(),
            speech=env_choice("OPTICNERVE_SPEECH", "babble", SPEECH_MODES),
            quiet_hours=parse_quiet_hours("OPTICNERVE_QUIET_HOURS"),
            # A profile names its own place's zone; OPTICNERVE_TIMEZONE is the .env camera's.
            time_zone=(
                parse_time_zone(profile.get("timezone"), f"camera profile '{selected_profile}'")
                if selected_profile
                else parse_time_zone(os.getenv("OPTICNERVE_TIMEZONE"), "OPTICNERVE_TIMEZONE")
            ),
            pet_max_moves_per_hour=profile_int({}, "", "OPTICNERVE_PET_MAX_MOVES_PER_HOUR", "30"),
            elevenlabs_api_key=secret("ELEVENLABS_API_KEY").strip(),
            elevenlabs_voice_id=os.getenv("ELEVENLABS_VOICE_ID", "").strip(),
            elevenlabs_voice_ids=elevenlabs_voice_ids_from_environment(),
            elevenlabs_voice_excited_id=os.getenv("ELEVENLABS_VOICE_EXCITED_ID", "").strip(),
            elevenlabs_model_id=os.getenv("ELEVENLABS_MODEL_ID", "eleven_flash_v2_5").strip(),
            elevenlabs_output_format=os.getenv("ELEVENLABS_OUTPUT_FORMAT", "mp3_44100_128").strip(),
            elevenlabs_music_model_id=os.getenv("ELEVENLABS_MUSIC_MODEL_ID", "music_v1").strip(),
            elevenlabs_music_output_format=os.getenv("ELEVENLABS_MUSIC_OUTPUT_FORMAT", "mp3_44100_128").strip(),
            elevenlabs_stt_model_id=os.getenv("ELEVENLABS_STT_MODEL_ID", "scribe_v2").strip(),
            openai_api_key=secret("OPENAI_API_KEY").strip(),
            openai_stt_model=os.getenv("OPENAI_STT_MODEL", "whisper-1").strip() or "whisper-1",
            deepgram_api_key=secret("DEEPGRAM_API_KEY").strip(),
            deepgram_stt_model=os.getenv("DEEPGRAM_STT_MODEL", "nova-2").strip() or "nova-2",
            gemini_api_key=secret("GEMINI_API_KEY").strip(),
            xai_api_key=secret("XAI_API_KEY").strip(),
            realtime_provider=env_choice("OPTICNERVE_REALTIME_PROVIDER", "gemini", REALTIME_PROVIDERS),
            panel_mind=env_choice("OPTICNERVE_MIND", "", ("", *MIND_BRAINS)) or None,
            realtime_model=os.getenv("OPTICNERVE_REALTIME_MODEL", "").strip(),
            realtime_voice=os.getenv("OPTICNERVE_REALTIME_VOICE", "").strip(),
            realtime_thinking=os.getenv("OPTICNERVE_REALTIME_THINKING", "").strip().lower(),
            realtime_backend_model=os.getenv("OPTICNERVE_REALTIME_BACKEND_MODEL", "").strip() or DEFAULT_REALTIME_BACKEND_MODEL,
            realtime_transport=env_choice("OPTICNERVE_REALTIME_TRANSPORT", "websocket", REALTIME_TRANSPORTS),
            realtime_speech_eagerness=env_choice("OPTICNERVE_REALTIME_SPEECH_EAGERNESS", "", ("", *REALTIME_SPEECH_EAGERNESS)),
            # Ranges and combinations are checked by realtime.create_provider, where the transport is known.
            realtime_standby_seconds=env_optional_int("OPTICNERVE_REALTIME_STANDBY_SECONDS"),
            realtime_wake_threshold=env_optional_float("OPTICNERVE_REALTIME_WAKE_THRESHOLD"),
            realtime_max_minutes=env_float("OPTICNERVE_REALTIME_MAX_MINUTES", "30"),
            realtime_daily_minutes=env_float("OPTICNERVE_REALTIME_DAILY_MINUTES", "60"),
            ollama_url=os.getenv("OPTICNERVE_OLLAMA_URL", "http://127.0.0.1:11434").strip().rstrip("/"),
            ollama_model=os.getenv("OPTICNERVE_OLLAMA_MODEL", "qwen3:8b").strip() or "qwen3:8b",
            ollama_keep_alive=os.getenv("OPTICNERVE_OLLAMA_KEEP_ALIVE", "30m").strip() or "30m",
            stt_backend=os.getenv("OPTICNERVE_STT_BACKEND", DEFAULT_STT_BACKEND).strip().lower() or DEFAULT_STT_BACKEND,
            stt_fallback_enabled=env_bool("OPTICNERVE_STT_FALLBACK_ENABLED", False),
            stt_url=os.getenv("OPTICNERVE_STT_URL", "").strip(),
            stt_http_model=os.getenv("OPTICNERVE_STT_HTTP_MODEL", "whisper-1").strip() or "whisper-1",
            whisper_profile=WhisperProfile.from_environment(),
            audio_source=normalize_config_media_spec(profile_text(profile, "audio_source", "OPTICNERVE_AUDIO_SOURCE", "camera")),
            video_source=normalize_config_media_spec(profile_text(profile, "video_source", "OPTICNERVE_VIDEO_SOURCE", "camera")),
            wake_engine=os.getenv("OPTICNERVE_WAKE_ENGINE", "off").strip().lower() or "off",
            wake_model_path=os.getenv("OPTICNERVE_WAKE_MODEL_PATH", "").strip(),
            wake_threshold=env_float("OPTICNERVE_WAKE_THRESHOLD", "0.55"),
            wake_inference_framework=os.getenv("OPTICNERVE_WAKE_INFERENCE_FRAMEWORK", "onnx").strip().lower() or "onnx",
            wake_vad_threshold=env_float("OPTICNERVE_WAKE_VAD_THRESHOLD", "0"),
            wake_speex=env_bool("OPTICNERVE_WAKE_SPEEX", False),
            picovoice_access_key=secret("PICOVOICE_ACCESS_KEY").strip(),
            porcupine_keyword_path=os.getenv("OPTICNERVE_PORCUPINE_KEYWORD_PATH", "").strip(),
            porcupine_keyword=os.getenv("OPTICNERVE_PORCUPINE_KEYWORD", "").strip(),
            porcupine_model_path=os.getenv("OPTICNERVE_PORCUPINE_MODEL_PATH", "").strip(),
            porcupine_sensitivity=env_float("OPTICNERVE_PORCUPINE_SENSITIVITY", "0.55"),
            aurvek_base_url=os.getenv("AURVEK_BASE_URL", "").strip().rstrip("/"),
            aurvek_device_slug=os.getenv("AURVEK_DEVICE_SLUG", "").strip(),
            aurvek_device_token=secret("AURVEK_DEVICE_TOKEN").strip(),
            aurvek_device_token_file=os.getenv("AURVEK_DEVICE_TOKEN_FILE", "").strip(),
            aurvek_timeout=env_float("AURVEK_TIMEOUT", "120"),
            mind_api_key=secret("OPTICNERVE_MIND_API_KEY").strip(),
            telegram_bot_token=secret("TELEGRAM_BOT_TOKEN").strip(),
            panorama=env_bool("OPTICNERVE_PANORAMA", True),
            keep_sounds=env_bool("OPTICNERVE_KEEP_SOUNDS"),
            share_images=env_bool("OPTICNERVE_SHARE_IMAGES", True),
            suggestion_provider=env_choice("OPTICNERVE_SUGGESTION_PROVIDER", "off", SUGGESTION_PROVIDERS),
            suggestion_model=os.getenv("OPTICNERVE_SUGGESTION_MODEL", "").strip(),
        )

    def now(self) -> datetime:
        """The time where this camera is: its wall clock (quiet hours, the diary, the conversation lines and what
        the pet says use it, so a camera in another country keeps its own day), with the UTC offset in force now
        as a fixed offset. Stored with it, two times compare and subtract right across a change of daylight
        saving time and between places."""
        moment = datetime.now(self.time_zone) if self.time_zone else datetime.now().astimezone()
        return moment.replace(tzinfo=timezone(moment.utcoffset()))

    def minute_of_day(self) -> int:
        now = self.now()
        return now.hour * 60 + now.minute

    def require_camera(self) -> None:
        if self.is_usb_camera:
            if not self.usb_video_device or self.video_source != f"webcam:{self.usb_video_device}":
                raise ConfigError("A Pocket 3 profile needs usb_video_device and matching video_source webcam:<device>")
            if not self.audio_source.startswith("mic:"):
                raise ConfigError("A Pocket 3 profile needs audio_source mic:<device>")
            return
        missing = []
        if not self.host:
            missing.append("OPTICNERVE_HOST")
        if not self.camera_user:
            missing.append("OPTICNERVE_CAMERA_USER")
        if not self.camera_password:
            missing.append("OPTICNERVE_CAMERA_PASSWORD")
        if missing:
            raise ConfigError(
                "Missing required camera config: " + ", ".join(missing) + f". Run '{cli_name()} setup' or edit {paths.env_file()}"
            )

    def require_elevenlabs_key(self) -> None:
        if not self.elevenlabs_api_key:
            raise ConfigError("Missing required ElevenLabs config: ELEVENLABS_API_KEY")

    def require_elevenlabs(self) -> None:
        missing = []
        if not self.elevenlabs_api_key:
            missing.append("ELEVENLABS_API_KEY")
        if not self.default_elevenlabs_voice():
            missing.append(
                f"ELEVENLABS_VOICE_ID_{self.language.upper()} or ELEVENLABS_VOICE_ID "
                "(any voice from your ElevenLabs library; see 'voices --remote')"
            )
        if missing:
            raise ConfigError("Missing required ElevenLabs config: " + ", ".join(missing))

    def require_elevenlabs_stt(self) -> None:
        if not self.elevenlabs_api_key:
            raise ConfigError("Missing required ElevenLabs STT config: ELEVENLABS_API_KEY")

    def require_openai_stt(self) -> None:
        if not self.openai_api_key:
            raise ConfigError("Missing required OpenAI STT config: OPENAI_API_KEY")

    def require_deepgram_stt(self) -> None:
        if not self.deepgram_api_key:
            raise ConfigError("Missing required Deepgram STT config: DEEPGRAM_API_KEY")

    def require_aurvek(self) -> None:
        missing = []
        if not self.aurvek_base_url:
            missing.append("AURVEK_BASE_URL")
        token = self.aurvek_resolved_device_token()
        if not token:
            missing.append("AURVEK_DEVICE_TOKEN or AURVEK_DEVICE_TOKEN_FILE")
        if missing:
            raise ConfigError("Missing required Aurvek config: " + ", ".join(missing))
        if not AURVEK_DEVICE_TOKEN_RE.fullmatch(token):
            raise ConfigError("AURVEK_DEVICE_TOKEN must start with avd_ and contain only URL-safe token characters")
        if self.aurvek_timeout <= 0:
            raise ConfigError("AURVEK_TIMEOUT must be greater than 0")
        if urlparse(self.aurvek_base_url).scheme != "https" and not is_loopback_url(self.aurvek_base_url):
            raise ConfigError("AURVEK_BASE_URL must use https:// unless it points to this machine (127.0.0.1/localhost)")

    def aurvek_resolved_device_token(self) -> str:
        if self.aurvek_device_token:
            return self.aurvek_device_token
        if self.aurvek_device_token_file:
            return read_secret_file(paths.resolve_home_path(self.aurvek_device_token_file), "AURVEK_DEVICE_TOKEN_FILE")
        return ""

    def default_elevenlabs_voice(self, language: Optional[str] = None) -> str:
        """A language's own voice, or the explicitly configured shared voice; never another language's ID."""
        return self.elevenlabs_voice_ids.get(language or self.language, self.elevenlabs_voice_id)

    def voice_aliases(self) -> Dict[str, Dict[str, str]]:
        voices: Dict[str, Dict[str, str]] = {}
        default = self.default_elevenlabs_voice()
        if default:
            voices["default"] = {
                "id": default,
                "description": f"Default speaking voice for {self.language}.",
            }
        if self.elevenlabs_voice_excited_id:
            voices["excited"] = {
                "id": self.elevenlabs_voice_excited_id,
                "description": "High-energy voice for excited or dramatic lines (ELEVENLABS_VOICE_EXCITED_ID).",
            }
        return voices

    def resolve_voice_id(self, voice: Optional[str] = None) -> str:
        selected = (voice or "default").strip()
        if selected == "default":
            self.require_elevenlabs()
        else:
            self.require_elevenlabs_key()
        aliases = self.voice_aliases()
        if selected in aliases:
            return aliases[selected]["id"]
        if ELEVENLABS_VOICE_ID_RE.fullmatch(selected):
            return selected
        available = ", ".join(sorted(aliases)) or "(none)"
        raise ConfigError(
            f"Unknown voice '{selected}'. Use a configured alias ({available}) or a 20-character ElevenLabs voice id."
        )

    def rtsp_url(self, stream: Optional[str] = None, password: Optional[str] = None) -> str:
        """The camera's RTSP URL. ``password`` stands in for the URL-encoded Camera Account password:
        a reference that go2rtc expands from its environment, for instance."""
        if self.is_usb_camera:
            raise ConfigError("Pocket 3 is a USB webcam; use its video_source or audio_source instead of RTSP")
        self.require_camera()
        user = quote(self.camera_user, safe="")
        secret = quote(self.camera_password, safe="") if password is None else password
        selected_stream = stream or self.rtsp_stream
        return f"rtsp://{user}:{secret}@{self.host}:{self.rtsp_port}/{selected_stream}"

    def masked_rtsp_url(self, stream: Optional[str] = None) -> str:
        selected_stream = stream or self.rtsp_stream
        user = quote(self.camera_user or "USER", safe="")
        return f"rtsp://{user}:***@{self.host or 'HOST'}:{self.rtsp_port}/{selected_stream}"

    def secret_values(self) -> List[str]:
        """Every configured secret as it may show up in an error or a log (also URL-encoded), longest first."""
        values = [
            self.camera_password,
            self.tapo_cloud_password,
            self.elevenlabs_api_key,
            self.openai_api_key,
            self.deepgram_api_key,
            self.gemini_api_key,
            self.xai_api_key,
            self.picovoice_access_key,
            self.aurvek_device_token,
            self.mind_api_key,
            self.telegram_bot_token,
        ]
        found = {variant for value in values if len(value) >= MIN_SECRET_LENGTH for variant in (value, quote(value, safe=""))}
        return sorted(found, key=len, reverse=True)


def tapo_source_secret(cloud_password: str, auth: str) -> str:
    """The TP-Link account password the way a tapo:// source of this auth mode carries it."""
    if auth in {"plain", "account"}:
        return quote(cloud_password, safe="")
    if auth == "raw":
        # Keep only characters that stay literal in both a URL username and go2rtc's JSON output.
        if quote(cloud_password, safe="!$'()*+,;=") != cloud_password:
            raise ConfigError("This password needs URL encoding. Use OPTICNERVE_GO2RTC_TAPO_AUTH=plain or --tapo-auth plain.")
        return cloud_password
    if auth == "md5":
        return hashlib.md5(cloud_password.encode("utf-8")).hexdigest().upper()
    if auth == "sha256":
        return hashlib.sha256(cloud_password.encode("utf-8")).hexdigest().upper()
    raise ConfigError(f"Unsupported OPTICNERVE_GO2RTC_TAPO_AUTH: {auth}")


def tapo_source_url(host: str, secret: str, auth: str, cloud_user: str = "") -> str:
    """go2rtc's tapo:// source. ``secret`` is tapo_source_secret's result, or a reference go2rtc expands to it."""
    if auth in {"plain", "raw"}:
        return f"tapo://{secret}@{host}"
    if auth == "account":
        if not cloud_user:
            raise ConfigError("Missing OPTICNERVE_CLOUD_USER for account auth mode")
        return f"tapo://{quote(cloud_user, safe='')}:{secret}@{host}"
    if auth in {"md5", "sha256"}:
        return f"tapo://admin:{secret}@{host}"
    raise ConfigError(f"Unsupported OPTICNERVE_GO2RTC_TAPO_AUTH: {auth}")


def ensure_output_dir(config: Config) -> Path:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    return config.output_dir


def default_out(config: Config, suffix: str, prefix: str) -> Path:
    return ensure_output_dir(config) / f"{now_stamp()}-{prefix}{suffix}"


def resolve_out(config: Config, out: Optional[str], suffix: str, prefix: str) -> Path:
    if out:
        path = paths.resolve_cwd_path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    return default_out(config, suffix, prefix)
