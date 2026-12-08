"""Camera speaker output through go2rtc (two-way audio backchannel)."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlparse

import requests

from . import paths
from .config import Config, is_loopback_url, load_camera_profiles, tapo_source_secret, tapo_source_url
from .errors import ConfigError
from .files import write_atomic
from .launcher import cli_name
from .proc import audio_duration_seconds, missing_executable_error
from .security import mask_secret, sanitize

GO2RTC_RTSP_PORT = 8554
# Quieter copies of clips for OPTICNERVE_SPEAKER_VOLUME below 100 %, inside the bridge home runtime folder.
VOLUME_FOLDER = "volume"
VOLUME_TIMEOUT_SECONDS = 60
# go2rtc starts playback a moment after the POST returns; the margin keeps the tail of a line.
SPEAKER_MARGIN_SECONDS = 0.3
# go2rtc answers when playback starts. A process whose relay stops when it ends (a one-shot command in a
# container) waits for the clip to play out instead: see wait_for_playback().
_wait_for_playback = False


def wait_for_playback() -> None:
    """From now on in this process, send_audio_go2rtc returns once its clip has played."""
    global _wait_for_playback
    _wait_for_playback = True


# Realtime conversations publish their live voice into this go2rtc stream, which must
# exist (empty) in go2rtc.yaml because go2rtc only accepts pushes into declared streams.
VOICE_STREAM_SUFFIX = "_voice"
# go2rtc's API can play any source on the camera speaker, and a web page open in a browser on
# this computer can reach a loopback port. So the API asks for a password, also from this
# machine: 'go2rtc start' makes one up, keeps it private in the runtime folder and every
# bridge call sends it (the viewer at http://127.0.0.1:1984 asks for the same pair).
GO2RTC_API_USER = "bridge"
GO2RTC_API_PASSWORD_BYTES = 32
# The generated config names its secrets as ${NAME}: go2rtc expands them from the environment
# that 'go2rtc start' gives it, so the file holds no password (checked against go2rtc 1.9.15).
GO2RTC_API_PASSWORD_ENV = "OPTICNERVE_RELAY_API_PASSWORD"
GO2RTC_CAMERA_PASSWORD_ENV = "OPTICNERVE_RELAY_CAMERA_PASSWORD"
GO2RTC_CLOUD_SECRET_ENV = "OPTICNERVE_RELAY_CLOUD_SECRET"
GO2RTC_TAPO_URL_ENV = "OPTICNERVE_RELAY_TAPO_URL"
# The API also only registers what the bridge and go2rtc's own web viewer use (checked
# against go2rtc 1.9.15's api/allow_paths):
#   /api          version probe ('go2rtc start', doctor) and the viewer's header
#   /api/streams  list, inspect and play on streams (speaker, realtime voice, status, doctor)
#   /             the viewer's pages at http://127.0.0.1:1984 (static files only)
#   /api/ws       the viewer's live video over a WebSocket
# Anything else (reading or rewriting the config, restart, exit, log, ...) is never
# registered and falls through to the static files, which answer 404.
GO2RTC_API_ALLOW_PATHS = ("/", "/api", "/api/streams", "/api/ws")
# ffmpeg: sources run through go2rtc's exec module, which compares the first word of the
# command with this list: the bridge's go2rtc runs "ffmpeg" (its default ffmpeg bin) and
# refuses every other program.
GO2RTC_EXEC_ALLOW_PATHS = ("ffmpeg",)


def go2rtc_unreachable(config: Config, exc: Exception) -> RuntimeError:
    return RuntimeError(
        f"go2rtc is not reachable at {config.go2rtc_url} ({type(exc).__name__}). Start it with: {cli_name()} go2rtc start"
    )


def go2rtc_api_password_path() -> Path:
    return paths.runtime_dir() / "go2rtc.api-password"


def _read_api_password(path: Path) -> str:
    password = path.read_text(encoding="ascii").strip()
    if not password:
        raise RuntimeError(f"{path} is empty. Delete it and restart go2rtc: {cli_name()} go2rtc stop, then go2rtc start")
    return password


def go2rtc_api_password() -> str:
    """The password of the API of the bridge's own go2rtc: made up once, then kept, so the
    bridge processes that are already running still reach a go2rtc that was restarted."""
    path = go2rtc_api_password_path()
    if path.is_file():
        return _read_api_password(path)
    password = secrets.token_urlsafe(GO2RTC_API_PASSWORD_BYTES)
    # Private (0600 on POSIX) from the moment the file exists.
    write_atomic(path, password.encode("ascii"))
    return password


def go2rtc_auth(config: Config) -> Optional[Tuple[str, str]]:
    """What every API call sends: the pair of the go2rtc that 'go2rtc start' runs on this machine (on loopback, or
    with OPTICNERVE_GO2RTC_LAN at a LAN address and its API port, as 'go2rtc start' accepts it). None for a go2rtc
    elsewhere, or one the bridge never started here."""
    from .go2rtc_manager import GO2RTC_API_PORT  # go2rtc_manager imports this module.

    url = config.go2rtc_url
    path = go2rtc_api_password_path()
    started_here = is_loopback_url(url) or (config.go2rtc_lan and urlparse(url).port == GO2RTC_API_PORT)
    if not started_here or not path.is_file():
        return None
    return GO2RTC_API_USER, _read_api_password(path)


def go2rtc_failure(config: Config, response: requests.Response) -> RuntimeError:
    if response.status_code == 401:
        return RuntimeError(
            f"go2rtc at {config.go2rtc_url} asks for a password the bridge does not have. "
            f"Restart it: {cli_name()} go2rtc stop, then {cli_name()} go2rtc start"
        )
    return RuntimeError(f"go2rtc error {response.status_code}: {mask_secret(response.text[:500])}")


def go2rtc_file_path(resolved: Path) -> str:
    """How go2rtc should name a local file it plays.

    go2rtc refuses sources that contain spaces ("source with spaces may be insecure"),
    which a Windows profile such as "C:/Users/John Smith" puts into every bridge home
    path. 'go2rtc start' runs go2rtc inside <home>/runtime, so such files are named
    relative to that folder instead.
    """
    text = str(resolved)
    if not any(char.isspace() for char in text):
        return text
    from .go2rtc_manager import running_record  # go2rtc_manager imports this module.

    try:
        relative = os.path.relpath(resolved, paths.runtime_dir())
    except ValueError:  # Another drive on Windows.
        relative = text
    if any(char.isspace() for char in relative) or running_record() is None:
        raise ConfigError(
            f"go2rtc cannot play files whose path contains spaces: {resolved}. Keep the file inside the bridge home "
            f"and run go2rtc with '{cli_name()} go2rtc start' (it then reads such files by a relative path), "
            f"or use folders without spaces ({paths.HOME_ENV} or --home for the bridge home)."
        )
    return relative


def volume_adjusted_clip(config: Config, path: Path) -> Path:
    """The clip to send at OPTICNERVE_SPEAKER_VOLUME: the file itself at 100 %, else a quieter WAV copy.

    go2rtc plays files through its own ffmpeg and refuses sources with spaces, so a volume
    filter cannot ride along in the source; the copy is made once per file version and volume.
    """
    if config.speaker_volume >= 1.0:
        return path
    stat = path.stat()
    key = hashlib.sha256(f"{path}|{stat.st_mtime_ns}|{stat.st_size}".encode("utf-8")).hexdigest()[:24]
    folder = paths.runtime_dir() / VOLUME_FOLDER
    target = folder / f"{key}-v{round(config.speaker_volume * 100)}.wav"
    if target.is_file():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / f".{target.stem}-{os.getpid()}-{threading.get_ident()}.tmp.wav"
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(path),
        "-af", f"volume={config.speaker_volume:.4f}", "-ac", "1", "-c:a", "pcm_s16le", str(temporary),
    ]  # fmt: skip
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=VOLUME_TIMEOUT_SECONDS)
    except FileNotFoundError as exc:
        raise missing_executable_error("ffmpeg") from exc
    if result.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg could not lower the volume of {path}: {mask_secret(result.stderr.strip()[-400:])}")
    os.replace(temporary, target)
    return target


def send_audio_go2rtc(config: Config, audio_path: str, stream_name: Optional[str]) -> Dict[str, Any]:
    from .devices import speaker_config

    config = speaker_config(config)
    selected_stream = stream_name or config.go2rtc_stream
    if not selected_stream:
        raise ConfigError("Missing OPTICNERVE_GO2RTC_STREAM")

    path = paths.resolve_cwd_path(audio_path)
    if not path.is_file():
        raise RuntimeError(f"Audio file does not exist: {path}")
    resolved = volume_adjusted_clip(config, path.resolve())
    # '#' separates go2rtc source options.
    if "#" in str(resolved):
        raise ConfigError(f"go2rtc cannot play files whose path contains '#': {resolved}")

    # go2rtc reads the file itself, so it must run on this machine and see the same path.
    src = f"ffmpeg:{go2rtc_file_path(resolved)}#audio={config.go2rtc_audio_codec}#input=file"
    lasts = audio_duration_seconds(str(resolved)) if _wait_for_playback else None
    try:
        response = requests.post(
            f"{config.go2rtc_url}/api/streams",
            params={"dst": selected_stream, "src": src},
            auth=go2rtc_auth(config),
            timeout=30,
        )
    except requests.ConnectionError as exc:
        raise go2rtc_unreachable(config, exc) from exc
    if response.status_code >= 400:
        raise go2rtc_failure(config, response)
    if lasts is not None:
        time.sleep(lasts + SPEAKER_MARGIN_SECONDS)
    try:
        return sanitize(response.json())
    except ValueError:
        return {"status": "ok", "response": sanitize(response.text)}


class SpeakerPacer:
    """Keeps clips sent one by one from cutting each other off.

    go2rtc answers when playback starts and replaces the playing clip on every new
    POST, so call wait() before sending a clip and playing() right after.
    """

    def __init__(self, margin_seconds: float = SPEAKER_MARGIN_SECONDS):
        self.margin_seconds = margin_seconds
        self._free_at = 0.0

    def remaining(self) -> float:
        return max(0.0, self._free_at - time.monotonic())

    def wait(self) -> None:
        remaining = self.remaining()
        if remaining > 0:
            time.sleep(remaining)

    def playing(self, seconds: float, started: Optional[float] = None) -> None:
        """A clip of ``seconds`` started at ``started`` (monotonic; default: now)."""
        begin = time.monotonic() if started is None else started
        self._free_at = begin + seconds + self.margin_seconds


def stop_audio_go2rtc(config: Config, stream_name: Optional[str] = None) -> None:
    """Stop any playback on the camera speaker (go2rtc treats an empty src as stop)."""
    from .devices import speaker_config

    config = speaker_config(config)
    try:
        response = requests.post(
            f"{config.go2rtc_url}/api/streams",
            params={"dst": stream_name or config.go2rtc_stream, "src": ""},
            auth=go2rtc_auth(config),
            timeout=10,
        )
    except requests.ConnectionError as exc:
        raise go2rtc_unreachable(config, exc) from exc
    if response.status_code >= 400:
        raise go2rtc_failure(config, response)


def go2rtc_config_path() -> Path:
    return paths.runtime_dir() / "go2rtc.yaml"


def yaml_line(value: str) -> str:
    return json.dumps(value)


def go2rtc_restream_url(config: Config, sub: bool = True) -> str:
    """RTSP URL of go2rtc's local restream, so several local consumers share one camera connection."""
    name = f"{config.go2rtc_stream}_sub" if sub else config.go2rtc_stream
    return f"rtsp://127.0.0.1:{GO2RTC_RTSP_PORT}/{name}"


def voice_stream_name(stream_name: str) -> str:
    return f"{stream_name}{VOICE_STREAM_SUFFIX}"


@dataclass(frozen=True)
class Go2rtcSetup:
    """The config file written for go2rtc and the environment its ${NAME} references need."""

    path: Path
    environment: Dict[str, str]


def _reference(name: str) -> str:
    return f"${{{name}}}"


def camera_label(camera: Config) -> str:
    return f"camera profile '{camera.camera_profile}'" if camera.camera_profile else "the camera of the .env"


def relay_cameras() -> List[Config]:
    """Every camera the bridge's go2rtc serves, so they can all run at the same time: the camera of the .env
    when it has a host, then each profile of cameras.json. go2rtc only connects to a camera while one of its
    streams is in use."""
    env_camera = Config.load("")
    cameras = ([env_camera] if env_camera.host else []) + [Config.load(name) for name in sorted(load_camera_profiles())]
    cameras = [camera for camera in cameras if not camera.is_usb_camera]
    if not cameras:
        raise ConfigError("No camera to serve: set OPTICNERVE_HOST in the bridge home .env or add a profile to cameras.json")
    owners: Dict[str, str] = {}
    for camera in cameras:
        for stream in camera_stream_names(camera.go2rtc_stream):
            if stream in owners:
                raise ConfigError(
                    f"{owners[stream]} and {camera_label(camera)} both need the go2rtc stream '{stream}'. Give each "
                    "camera its own go2rtc_stream (cameras.json; OPTICNERVE_GO2RTC_STREAM for the camera of the .env)."
                )
            owners[stream] = camera_label(camera)
    return cameras


def camera_stream_names(stream: str) -> Tuple[str, str, str]:
    """A camera's go2rtc streams: the main one (speaker), the sub-stream restream and the realtime voice."""
    return stream, f"{stream}_sub", voice_stream_name(stream)


def _camera_stream_lines(
    camera: Config, number: int, mode: str, tapo_auth: Optional[str], environment: Dict[str, str]
) -> List[str]:
    """The streams of one camera in go2rtc.yaml. Its secrets go into ``environment`` under names numbered
    for this camera; the values land inside double-quoted strings of the file, so each one is URL-encoded
    or checked and none can end its string."""
    selected_mode = mode
    if selected_mode == "auto":
        selected_mode = "tapo" if camera.tapo_cloud_password or camera.go2rtc_tapo_url else "rtsp"
    password_name = f"{GO2RTC_CAMERA_PASSWORD_ENV}_{number}"
    environment[password_name] = quote(camera.camera_password, safe="")

    def rtsp(stream: str) -> str:
        return camera.rtsp_url(stream, _reference(password_name))

    def tapo() -> str:
        if camera.go2rtc_tapo_url:
            if any(char in '"\\' or char.isspace() for char in camera.go2rtc_tapo_url):
                raise ConfigError("Its tapo:// source cannot contain quotes, backslashes or spaces: URL-encode them")
            name = f"{GO2RTC_TAPO_URL_ENV}_{number}"
            environment[name] = camera.go2rtc_tapo_url
            return _reference(name)
        if not camera.tapo_cloud_password:
            raise ConfigError("Missing OPTICNERVE_CLOUD_PASSWORD or a hand-written tapo:// source for go2rtc tapo mode")
        auth = tapo_auth or camera.go2rtc_tapo_auth
        name = f"{GO2RTC_CLOUD_SECRET_ENV}_{number}"
        environment[name] = tapo_source_secret(camera.tapo_cloud_password, auth)
        return tapo_source_url(camera.host, _reference(name), auth, camera.tapo_cloud_user)

    sources: List[str] = []
    if selected_mode in {"rtsp", "hybrid"}:
        sources.append(rtsp(camera.rtsp_stream))
    if selected_mode in {"tapo", "hybrid"}:
        sources.append(tapo())
    main, sub, voice = camera_stream_names(camera.go2rtc_stream)
    return [
        f"  {main}:",
        *(f"    - {yaml_line(source)}" for source in sources),
        f"  {sub}:",
        f"    - {yaml_line(rtsp(camera.sensor_stream))}",
        f"  {voice}:",
    ]


def write_go2rtc_config(
    config: Config, mode: str, tapo_auth: Optional[str] = None, cameras: Optional[List[Config]] = None
) -> Go2rtcSetup:
    """go2rtc.yaml for every camera of the bridge home (``cameras``, relay_cameras() when not given);
    ``config`` gives the settings of go2rtc itself (OPTICNERVE_GO2RTC_LAN)."""
    if mode not in {"auto", "rtsp", "tapo", "hybrid"}:
        raise ConfigError(f"Unsupported go2rtc mode: {mode}")
    environment: Dict[str, str] = {}
    stream_lines: List[str] = []
    for number, camera in enumerate(cameras if cameras is not None else relay_cameras(), start=1):
        try:
            stream_lines.extend(_camera_stream_lines(camera, number, mode, tapo_auth, environment))
        except ConfigError as exc:
            raise ConfigError(f"{camera_label(camera)}: {exc}") from exc
    environment[GO2RTC_API_PASSWORD_ENV] = go2rtc_api_password()

    # Loopback-only by default; OPTICNERVE_GO2RTC_LAN opens it to the local network.
    bind = "" if config.go2rtc_lan else "127.0.0.1"
    lines = [
        "api:",
        f'  listen: "{bind}:1984"',
        f"  username: {yaml_line(GO2RTC_API_USER)}",
        f"  password: {yaml_line(_reference(GO2RTC_API_PASSWORD_ENV))}",
        # Without it go2rtc lets this machine in with no password, and a browser here is this machine.
        "  local_auth: true",
        "  allow_paths:",
        *(f"    - {yaml_line(path)}" for path in GO2RTC_API_ALLOW_PATHS),
        "exec:",
        "  allow_paths:",
        *(f"    - {yaml_line(name)}" for name in GO2RTC_EXEC_ALLOW_PATHS),
        "rtsp:",
        f'  listen: "{bind}:{GO2RTC_RTSP_PORT}"',
        "webrtc:",
        f'  listen: "{bind}:8555"',
        "streams:",
        *stream_lines,
        "",
    ]
    path = go2rtc_config_path()
    write_atomic(path, "\n".join(lines).encode("utf-8"))
    return Go2rtcSetup(path, environment)


def go2rtc_status(config: Config) -> Dict[str, Any]:
    try:
        response = requests.get(f"{config.go2rtc_url}/api/streams", auth=go2rtc_auth(config), timeout=10)
    except requests.ConnectionError as exc:
        raise go2rtc_unreachable(config, exc) from exc
    if response.status_code >= 400:
        raise go2rtc_failure(config, response)
    return sanitize(response.json())
