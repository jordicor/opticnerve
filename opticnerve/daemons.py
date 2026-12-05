from __future__ import annotations

import sys
import tempfile
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Optional

from . import paths
from .body import body_lease
from .brains.aurvek import aurvek_converse, aurvek_result_had_physical_output, new_aurvek_message_id
from .config import Config
from .errors import ConfigError
from .media import describe_ffmpeg_input, listen, parse_media_source, validate_source_file
from .proc import print_json
from .security import mask_secret
from .speaker import SpeakerPacer
from .stt import (
    require_stt_runtime_config,
    resolve_optional_stt_url,
    resolve_stt_backend,
    stt_public_config,
    stt_transcribe,
    wav_vad_stats,
)
from .transcript import append_transcript, prune_transcript
from .wake import WakeOptions, create_wake_detector


def listen_daemon(
    config: Config,
    segment_seconds: float,
    window_minutes: float,
    backend: Optional[str],
    stt_url: Optional[str],
    language: Optional[str],
    stream: Optional[str],
    audio_source: Optional[str],
    dry_run: bool,
    use_vad: bool,
    vad_threshold: float,
    vad_min_ratio: float,
    wake_options: WakeOptions,
) -> None:
    selected_backend = resolve_stt_backend(config, backend)
    effective_stt_url = resolve_optional_stt_url(config, stt_url)
    source = parse_media_source(audio_source or config.audio_source, "audio")

    if dry_run:
        # Dry-run must be runnable without a camera or STT server, so it only reports the
        # resolved config and never validates the live preconditions below.
        print_json(
            {
                **stt_public_config(config, selected_backend, effective_stt_url),
                "segment_seconds": segment_seconds,
                "window_minutes": window_minutes,
                "stt_language": language,
                "vad": {
                    "enabled": use_vad,
                    "threshold": vad_threshold,
                    "min_voiced_ratio": vad_min_ratio,
                },
                "wake_word": wake_options.public_dict(),
                "stream": stream or config.rtsp_stream,
                "audio_source": source.public_dict(),
                "ffmpeg_input": describe_ffmpeg_input(config, source, stream),
                "transcript": str(paths.transcript_file(config.camera_profile)),
                "dry_run": True,
            }
        )
        return

    require_stt_runtime_config(config, selected_backend, effective_stt_url)
    if source.kind == "camera":
        config.require_camera()
    paths.runtime_dir().mkdir(parents=True, exist_ok=True)
    wake_detector = create_wake_detector(wake_options)
    wake_label = wake_options.engine if wake_detector else "off"
    print(f"listen-daemon started (backend={selected_backend}, wake={wake_label}); Ctrl-C to stop", file=sys.stderr)
    try:
        try:
            while True:
                # v1 captures one segment per iteration; there is a small gap between segments.
                # A gapless ffmpeg segment-muxer pipeline is a future improvement.
                # Use a unique temp name so sub-second --segment-seconds cannot collide on a stamp.
                wav_handle = tempfile.NamedTemporaryFile(dir=paths.runtime_dir(), prefix="listen-", suffix=".wav", delete=False)
                wav_handle.close()
                wav_path = Path(wav_handle.name)
                try:
                    # Inside the try: Ctrl-C usually lands while ffmpeg records, and the segment must not stay.
                    listen(config, str(wav_path), segment_seconds, stream, audio_source)
                    if use_vad:
                        vad = wav_vad_stats(wav_path, vad_threshold, vad_min_ratio)
                        if not vad["speech_like"]:
                            print(
                                f"[{datetime.now().isoformat(timespec='seconds')}] skipped silent segment "
                                f"(rms={vad['rms']}, voiced_ratio={vad['voiced_ratio']})",
                                file=sys.stderr,
                            )
                            prune_transcript(config.camera_profile, window_minutes)
                            continue
                    if wake_detector is not None:
                        wake = wake_detector.detect_path(wav_path)
                        if not wake["detected"]:
                            if wake["engine"] == "openwakeword":
                                detail = f"max={wake['max_score']} label={wake['max_label']}"
                            else:
                                detail = f"detections={wake['detection_count']}"
                            print(
                                f"[{datetime.now().isoformat(timespec='seconds')}] skipped non-wake segment "
                                f"(engine={wake['engine']}, {detail})",
                                file=sys.stderr,
                            )
                            prune_transcript(config.camera_profile, window_minutes)
                            continue
                        print(
                            f"[{datetime.now().isoformat(timespec='seconds')}] wake detected "
                            f"({wake['engine']}, detections={wake['detection_count']})",
                            file=sys.stderr,
                        )
                    text = stt_transcribe(config, selected_backend, wav_path, language, effective_stt_url).text
                    if append_transcript(config.camera_profile, text):
                        print(f"[{datetime.now().isoformat(timespec='seconds')}] {text}", file=sys.stderr)
                    prune_transcript(config.camera_profile, window_minutes)
                finally:
                    wav_path.unlink(missing_ok=True)
        except KeyboardInterrupt:
            print("listen-daemon stopped", file=sys.stderr)
    finally:
        if wake_detector is not None:
            wake_detector.close()


def aurvek_daemon(
    config: Config,
    segment_seconds: float,
    window_minutes: float,
    backend: Optional[str],
    stt_url: Optional[str],
    language: Optional[str],
    stream: Optional[str],
    audio_source: Optional[str],
    dry_run: bool,
    use_vad: bool,
    vad_threshold: float,
    vad_min_ratio: float,
    wake_options: WakeOptions,
    voice: Optional[str],
    no_speak: bool,
    action_dry_run: bool,
    video_source: Optional[str],
    cooldown_seconds: float,
) -> None:
    selected_backend = resolve_stt_backend(config, backend)
    effective_stt_url = resolve_optional_stt_url(config, stt_url)
    source = parse_media_source(audio_source or config.audio_source, "audio")

    if dry_run:
        print_json(
            {
                **stt_public_config(config, selected_backend, effective_stt_url),
                "segment_seconds": segment_seconds,
                "window_minutes": window_minutes,
                "stt_language": language,
                "vad": {
                    "enabled": use_vad,
                    "threshold": vad_threshold,
                    "min_voiced_ratio": vad_min_ratio,
                },
                "wake_word": wake_options.public_dict(),
                "stream": stream or config.rtsp_stream,
                "audio_source": source.public_dict(),
                "video_source": parse_media_source(video_source or config.video_source, "video").public_dict(),
                "ffmpeg_input": describe_ffmpeg_input(config, source, stream),
                "transcript": str(paths.transcript_file(config.camera_profile)),
                "aurvek": {
                    "base_url": mask_secret(config.aurvek_base_url),
                    "device_slug": config.aurvek_device_slug or None,
                },
                "speech": {
                    "voice": voice or "default",
                    "no_speak": no_speak,
                    "action_dry_run": action_dry_run,
                    "cooldown_seconds": cooldown_seconds,
                },
                "dry_run": True,
            }
        )
        return

    config.require_aurvek()
    require_stt_runtime_config(config, selected_backend, effective_stt_url)
    if source.kind == "camera":
        config.require_camera()
    else:
        validate_source_file(source)
    if not no_speak and not action_dry_run and config.speech == "voice":
        config.require_elevenlabs()
    if cooldown_seconds < 0:
        raise ConfigError("--cooldown-seconds must be >= 0")
    with ExitStack() as stack:
        if not (no_speak or action_dry_run):
            stack.enter_context(body_lease(config))
        speaker = SpeakerPacer()
        wake_detector = create_wake_detector(wake_options)
        if wake_detector is not None:
            stack.callback(wake_detector.close)
        wake_label = wake_options.engine if wake_detector else "off"
        print(f"aurvek-daemon started (backend={selected_backend}, wake={wake_label}); Ctrl-C to stop", file=sys.stderr)
        try:
            while True:
                wav_handle = tempfile.NamedTemporaryFile(
                    dir=paths.runtime_dir(), prefix="aurvek-daemon-", suffix=".wav", delete=False
                )
                wav_handle.close()
                wav_path = Path(wav_handle.name)
                try:
                    listen(config, str(wav_path), segment_seconds, stream, audio_source)
                    if use_vad:
                        vad = wav_vad_stats(wav_path, vad_threshold, vad_min_ratio)
                        if not vad["speech_like"]:
                            print(
                                f"[{datetime.now().isoformat(timespec='seconds')}] skipped silent segment "
                                f"(rms={vad['rms']}, voiced_ratio={vad['voiced_ratio']})",
                                file=sys.stderr,
                            )
                            prune_transcript(config.camera_profile, window_minutes)
                            continue
                    if wake_detector is not None:
                        wake = wake_detector.detect_path(wav_path)
                        if not wake["detected"]:
                            if wake["engine"] == "openwakeword":
                                detail = f"max={wake['max_score']} label={wake['max_label']}"
                            else:
                                detail = f"detections={wake['detection_count']}"
                            print(
                                f"[{datetime.now().isoformat(timespec='seconds')}] skipped non-wake segment "
                                f"(engine={wake['engine']}, {detail})",
                                file=sys.stderr,
                            )
                            prune_transcript(config.camera_profile, window_minutes)
                            continue
                        print(
                            f"[{datetime.now().isoformat(timespec='seconds')}] wake detected "
                            f"({wake['engine']}, detections={wake['detection_count']})",
                            file=sys.stderr,
                        )
                    text = stt_transcribe(config, selected_backend, wav_path, language, effective_stt_url).text
                    if append_transcript(config.camera_profile, text):
                        print(f"[{datetime.now().isoformat(timespec='seconds')}] {text}", file=sys.stderr)
                    prune_transcript(config.camera_profile, window_minutes)
                    if not text:
                        continue
                    message_id = new_aurvek_message_id(config.aurvek_device_slug or config.camera_profile)
                    result = aurvek_converse(
                        config,
                        text,
                        message_id=message_id,
                        voice=voice,
                        stream_name=None,
                        rtsp_stream=stream,
                        video_source=video_source,
                        no_speak=no_speak,
                        dry_run=action_dry_run,
                        speaker=speaker,
                    )
                    print_json(
                        {
                            "ts": datetime.now().isoformat(timespec="seconds"),
                            "message_id": result.get("message_id"),
                            "conversation_id": result.get("conversation_id"),
                            "reply": result.get("final_reply") or result.get("reply"),
                            "actions": result.get("action_results") or [],
                            "spoke": result.get("spoke"),
                        }
                    )
                    if aurvek_result_had_physical_output(result):
                        # go2rtc returns as soon as playback starts, so wait for the audio itself
                        # plus the cooldown; otherwise the next segment hears the camera talking.
                        wait_seconds = speaker.remaining() + cooldown_seconds
                        print(
                            f"[{datetime.now().isoformat(timespec='seconds')}] waiting {wait_seconds:.1f}s after output",
                            file=sys.stderr,
                        )
                        time.sleep(wait_seconds)
                finally:
                    wav_path.unlink(missing_ok=True)
        except KeyboardInterrupt:
            print("aurvek-daemon stopped", file=sys.stderr)
