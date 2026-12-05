from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import paths
from .config import Config, ensure_output_dir, load_source_profiles, resolve_out
from .errors import ConfigError
from .proc import DEFAULT_COMMAND_TIMEOUT_SECONDS, missing_executable_error, now_stamp, run_capture, run_checked
from .security import mask_secret, sanitize

RTSP_PROBE_TIMEOUT_SECONDS = 20
SNAPSHOT_TIMEOUT_SECONDS = 20
DSHOW_AUDIO_DEVICE_RE = re.compile(r'"([^"]+)"\s+\(audio\)')


@dataclass(frozen=True)
class MediaSource:
    kind: str
    value: str
    media: str
    original: str

    def public_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "value": mask_secret(self.value),
            "media": self.media,
            "original": mask_secret(self.original),
        }


def is_url_like(value: str) -> bool:
    return "://" in value or value.startswith(("rtmp:", "rtsp:", "http:", "https:"))


def parse_media_source(
    spec: Optional[str],
    media: str,
    default: str = "camera",
    resolve_path: Callable[[str], Path] = paths.resolve_cwd_path,
) -> MediaSource:
    """Parse a source spec. Relative file paths resolve against the current directory,
    except inside sources.json profiles, which resolve against the bridge home."""
    selected = (spec or default or "camera").strip()
    if not selected or selected == "camera":
        return MediaSource(kind="camera", value="", media=media, original=selected or "camera")
    if selected.startswith("profile:"):
        name = selected.split(":", 1)[1].strip()
        profiles = load_source_profiles()
        if name not in profiles:
            available = ", ".join(sorted(profiles)) or "(none)"
            raise ConfigError(f"Unknown source profile: {name}. Available: {available}")
        profile = profiles[name]
        profile_media = str(profile.get("media", "any")).strip().lower() or "any"
        if profile_media not in {"any", media}:
            raise ConfigError(f"Source profile '{name}' is for {profile_media}, not {media}")
        source = str(profile.get("source", "")).strip()
        if not source:
            raise ConfigError(f"Source profile '{name}' is missing 'source'")
        parsed = parse_media_source(source, media, default, paths.resolve_home_path)
        return MediaSource(kind=parsed.kind, value=parsed.value, media=media, original=selected)

    prefixes = ("loop-file:", "file:", "url:", "mic:", "webcam:")
    for prefix in prefixes:
        if selected.startswith(prefix):
            kind = prefix[:-1]
            value = selected[len(prefix) :].strip()
            if not value:
                raise ConfigError(f"{kind} source needs a value")
            if kind == "mic" and media != "audio":
                raise ConfigError("mic sources are audio-only")
            if kind == "webcam" and media != "video":
                raise ConfigError("webcam sources are video-only")
            if kind in {"file", "loop-file"}:
                return MediaSource(kind=kind, value=str(resolve_path(value)), media=media, original=selected)
            return MediaSource(kind=kind, value=value, media=media, original=selected)

    if is_url_like(selected):
        return MediaSource(kind="url", value=selected, media=media, original=selected)
    path = resolve_path(selected)
    if path.exists():
        return MediaSource(kind="file", value=str(path), media=media, original=selected)
    raise ConfigError(
        f"Unknown {media} source: {selected}. Use camera, file:<path>, loop-file:<path>, "
        "url:<url>, profile:<name>" + (", or mic:<device/default>" if media == "audio" else "")
    )


def validate_source_file(source: MediaSource) -> None:
    if source.kind in {"file", "loop-file"}:
        path = Path(source.value)
        if not path.exists():
            raise ConfigError(f"Source file does not exist: {source.value}")
        if not path.is_file():
            raise ConfigError(f"Source path is not a file: {source.value}")


def mac_avfoundation_audio_input(device: str) -> str:
    selected = "0" if device in {"default", ""} else device
    if selected.startswith(":"):
        return selected
    return f":{selected}"


def windows_dshow_audio_devices() -> List[str]:
    try:
        completed = subprocess.run(
            ["ffmpeg", "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
    except FileNotFoundError as exc:
        raise missing_executable_error("ffmpeg") from exc
    return DSHOW_AUDIO_DEVICE_RE.findall(completed.stderr)


def windows_dshow_audio_input(device: str) -> str:
    devices = windows_dshow_audio_devices()
    if not devices:
        raise ConfigError("ffmpeg found no DirectShow audio input devices on this PC")
    if device.isdigit():
        index = int(device)
        if index >= len(devices):
            raise ConfigError(f"mic:{index} is out of range; run 'mic-list' (found {len(devices)} devices)")
        return f"audio={devices[index]}"
    if device in devices:
        return f"audio={device}"
    listed = "; ".join(f"{index}: {name}" for index, name in enumerate(devices))
    raise ConfigError(
        f"Windows has no portable 'default' microphone for ffmpeg; use mic:<index> or mic:<exact name>. Available: {listed}"
    )


def local_mic_devices() -> Dict[str, Any]:
    if sys.platform == "win32":
        return {"backend": "dshow", "devices": windows_dshow_audio_devices(), "usage": "mic:<index> or mic:<exact name>"}
    if sys.platform == "darwin":
        return {
            "backend": "avfoundation",
            "devices": [],
            "usage": 'mic:default or mic:<index>; list them with: ffmpeg -f avfoundation -list_devices true -i ""',
        }
    return {"backend": "pulse", "devices": [], "usage": "mic:default or mic:<pulse source name> (pactl list short sources)"}


def ffmpeg_input_for_source(config: Config, source: MediaSource, stream: Optional[str]) -> List[str]:
    if source.kind == "webcam":
        if sys.platform != "win32":
            raise ConfigError("webcam sources currently require Windows DirectShow")
        return [
            "-f",
            "dshow",
            "-video_size",
            "1920x1080",
            "-framerate",
            "30",
            "-vcodec",
            "mjpeg",
            "-rtbufsize",
            "16M",
            "-i",
            f"video={source.value}",
        ]
    if source.kind == "camera":
        config.require_camera()
        return [
            "-rtsp_transport",
            "tcp",
            "-i",
            config.rtsp_url(stream),
        ]
    if source.kind == "file":
        validate_source_file(source)
        return ["-i", source.value]
    if source.kind == "loop-file":
        validate_source_file(source)
        return ["-stream_loop", "-1", "-i", source.value]
    if source.kind == "url":
        args: List[str] = []
        if source.value.startswith("rtsp:"):
            args.extend(["-rtsp_transport", "tcp"])
        args.extend(["-i", source.value])
        return args
    if source.kind == "mic":
        if sys.platform == "darwin":
            return ["-f", "avfoundation", "-i", mac_avfoundation_audio_input(source.value)]
        if sys.platform == "win32":
            return ["-f", "dshow", "-i", windows_dshow_audio_input(source.value)]
        return ["-f", "pulse", "-i", source.value]
    raise ConfigError(f"Unsupported source kind: {source.kind}")


def base_ffmpeg_command_for_source(
    config: Config,
    source: MediaSource,
    stream: Optional[str],
) -> List[str]:
    return ["ffmpeg", "-hide_banner", "-loglevel", "error"] + ffmpeg_input_for_source(config, source, stream)


def describe_ffmpeg_input(config: Config, source: MediaSource, stream: Optional[str]) -> str:
    if source.kind == "camera":
        return f"ffmpeg -hide_banner -loglevel error -rtsp_transport tcp -i {config.masked_rtsp_url(stream)}"
    return mask_secret(" ".join(base_ffmpeg_command_for_source(config, source, stream)))


def snapshot(config: Config, out: Optional[str], stream: Optional[str], video_source: Optional[str] = None) -> Path:
    output = resolve_out(config, out, ".jpg", "snapshot")
    source = parse_media_source(video_source or config.video_source, "video")
    cmd = base_ffmpeg_command_for_source(config, source, stream) + [
        "-y",
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(output),
    ]
    run_checked(cmd, timeout=SNAPSHOT_TIMEOUT_SECONDS)
    return output


def record(config: Config, out: Optional[str], seconds: float, stream: Optional[str], video_source: Optional[str] = None) -> Path:
    output = resolve_out(config, out, ".mp4", "clip")
    source = parse_media_source(video_source or config.video_source, "video")
    cmd = base_ffmpeg_command_for_source(config, source, stream) + ["-y", "-t", str(seconds), "-map", "0:v:0", "-map", "0:a?"]
    if source.kind == "camera":
        cmd.extend(["-c:v", "copy", "-c:a", "aac"])
    else:
        cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac"])
    cmd.extend(["-movflags", "+faststart", str(output)])
    run_checked(cmd, timeout=max(DEFAULT_COMMAND_TIMEOUT_SECONDS, seconds + 20))
    return output


def mic_gain_args(config: Config) -> List[str]:
    """ffmpeg filter for OPTICNERVE_MIC_GAIN_DB; nothing at 0 dB."""
    return ["-af", f"volume={config.mic_gain_db:g}dB"] if config.mic_gain_db else []


def listen(config: Config, out: Optional[str], seconds: float, stream: Optional[str], audio_source: Optional[str] = None) -> Path:
    output = resolve_out(config, out, ".wav", "audio")
    source = parse_media_source(audio_source or config.audio_source, "audio")
    cmd = base_ffmpeg_command_for_source(config, source, stream) + [
        "-y",
        "-t",
        str(seconds),
        "-vn",
        *mic_gain_args(config),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output),
    ]
    run_checked(cmd, timeout=max(DEFAULT_COMMAND_TIMEOUT_SECONDS, seconds + 20))
    return output


def probe(config: Config, stream: Optional[str]) -> Dict[str, Any]:
    config.require_camera()
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-rtsp_transport",
        "tcp",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        config.rtsp_url(stream),
    ]
    return sanitize(json.loads(run_capture(cmd, timeout=RTSP_PROBE_TIMEOUT_SECONDS)))


def make_pack(config: Config, seconds: float, stream: Optional[str]) -> Path:
    pack_dir = ensure_output_dir(config) / f"{now_stamp()}-pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    files: Dict[str, str] = {}

    image_path = snapshot(config, str(pack_dir / "snapshot.jpg"), stream)
    files["snapshot"] = str(image_path)

    video_path = record(config, str(pack_dir / "clip.mp4"), seconds, stream)
    files["video"] = str(video_path)

    try:
        audio_path = listen(config, str(pack_dir / "audio.wav"), min(seconds, 15), stream)
        files["audio"] = str(audio_path)
    except Exception as exc:
        files["audio_error"] = str(exc)

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "camera_host": config.host,
        "stream": stream or config.rtsp_stream,
        "seconds": seconds,
        "files": files,
    }
    manifest_path = pack_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
