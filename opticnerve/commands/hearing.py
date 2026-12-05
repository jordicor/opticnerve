"""Listening: transcription, rolling transcript, VAD and wake word."""

from __future__ import annotations

import argparse
from datetime import datetime
from typing import Any

from .. import paths
from ..config import STT_BACKENDS, Config
from ..daemons import listen_daemon
from ..proc import print_json
from ..stt import make_hear, stt_check, transcribe_file, wav_vad_stats
from ..transcript import read_transcript
from ..wake import build_wake_samples, resolve_wake_options, wake_check
from .common import add_audio_source_arg, add_stt_backend_arg, add_stt_language_arg, add_wake_args, command


def cmd_hear(config: Config, args: argparse.Namespace) -> None:
    print_json(
        make_hear(
            config,
            args.seconds,
            args.stream,
            args.audio_source,
            args.transcribe,
            args.backend,
            args.stt_url,
            args.stt_language,
        )
    )


def cmd_transcribe(config: Config, args: argparse.Namespace) -> None:
    path = transcribe_file(
        config,
        args.audio_file,
        args.out,
        args.stt_language,
        args.backend,
        args.stt_url,
        args.diarize,
        not args.no_audio_events,
    )
    print_json({"transcript": str(path), "text": str(path.with_suffix(".txt"))})


def cmd_transcript(config: Config, args: argparse.Namespace) -> None:
    entries = read_transcript(config.camera_profile, args.minutes)
    if args.json:
        print_json(entries)
        return
    for entry in entries:
        timestamp = datetime.fromtimestamp(float(entry["ts"])).strftime("%H:%M:%S")
        print(f"[{timestamp}] {entry['text']}")


def cmd_stt_check(config: Config, args: argparse.Namespace) -> None:
    print_json(stt_check(config, args.backend, args.stt_url, args.audio, args.stt_language))


def cmd_vad_check(args: argparse.Namespace) -> None:
    print_json(wav_vad_stats(paths.resolve_cwd_path(args.audio_file), args.threshold, args.min_voiced_ratio))


def cmd_wake_check(config: Config, args: argparse.Namespace) -> None:
    print_json(wake_check(args.audio_file, resolve_wake_options(config, args, default_engine="openwakeword")))


def cmd_wake_samples_build(config: Config, args: argparse.Namespace) -> None:
    print_json(
        build_wake_samples(
            config,
            args.phrase,
            args.count,
            args.tts_count,
            args.voice,
            args.out_dir,
            args.dry_run,
        )
    )


def cmd_listen_daemon(config: Config, args: argparse.Namespace) -> None:
    listen_daemon(
        config,
        args.segment_seconds,
        args.window_minutes,
        args.backend,
        args.stt_url,
        args.stt_language,
        args.stream,
        args.audio_source,
        args.dry_run,
        not args.no_vad,
        args.vad_threshold,
        args.vad_min_voiced_ratio,
        resolve_wake_options(config, args, default_engine="off"),
    )


def add_daemon_audio_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--segment-seconds", type=float, default=8)
    parser.add_argument("--window-minutes", type=float, default=10)
    parser.add_argument(
        "--backend",
        choices=list(STT_BACKENDS),
        default=None,
        help="STT backend. Defaults to OPTICNERVE_STT_BACKEND; cloud backends use API credits.",
    )
    parser.add_argument("--stt-url", default=None, help="Required for local-http: /v1/audio/transcriptions URL.")
    add_stt_language_arg(parser)
    parser.add_argument("--stream", default=None, help="RTSP stream to listen to.")
    add_audio_source_arg(parser)
    parser.add_argument("--no-vad", action="store_true", help="Disable the local silence gate.")
    parser.add_argument("--vad-threshold", type=float, default=0.012)
    parser.add_argument("--vad-min-voiced-ratio", type=float, default=0.05)
    add_wake_args(parser, allow_off=True)
    parser.add_argument("--dry-run", action="store_true", help="Print resolved config and exit without capturing.")


def register(sub: Any) -> None:
    hear_p = command(sub, "hear", "Record an audio source and optionally transcribe it.", cmd_hear)
    hear_p.add_argument("--seconds", type=float, default=10)
    hear_p.add_argument("--stream", default=None)
    add_audio_source_arg(hear_p)
    hear_p.add_argument("--transcribe", action="store_true")
    add_stt_backend_arg(hear_p)
    hear_p.add_argument("--stt-url", default=None, help="local-http /v1/audio/transcriptions URL.")
    add_stt_language_arg(hear_p)

    transcribe_p = command(sub, "transcribe", "Transcribe an audio/video file with the configured STT backend.", cmd_transcribe)
    transcribe_p.add_argument("audio_file")
    transcribe_p.add_argument("--out", default=None)
    add_stt_backend_arg(transcribe_p)
    transcribe_p.add_argument("--stt-url", default=None, help="local-http /v1/audio/transcriptions URL.")
    add_stt_language_arg(transcribe_p)
    transcribe_p.add_argument("--diarize", action="store_true", help="ElevenLabs-only diarization flag.")
    transcribe_p.add_argument("--no-audio-events", action="store_true", help="ElevenLabs-only audio event tagging flag.")

    transcript_p = command(sub, "transcript", "Read the rolling transcript window.", cmd_transcript)
    transcript_p.add_argument("--minutes", type=float, default=5)
    transcript_p.add_argument("--json", action="store_true", help="Print the list as JSON instead of text.")

    stt_check_p = command(sub, "stt-check", "Check the configured STT backend and optionally transcribe audio.", cmd_stt_check)
    add_stt_backend_arg(stt_check_p)
    stt_check_p.add_argument("--stt-url", default=None, help="Defaults to OPTICNERVE_STT_URL for local-http.")
    stt_check_p.add_argument("--audio", default=None, help="Optional WAV/audio file to transcribe.")
    add_stt_language_arg(stt_check_p)

    vad_check_p = command(sub, "vad-check", "Run the local energy VAD over a WAV file.", cmd_vad_check, needs_config=False)
    vad_check_p.add_argument("audio_file")
    vad_check_p.add_argument("--threshold", type=float, default=0.012)
    vad_check_p.add_argument("--min-voiced-ratio", type=float, default=0.05)

    wake_check_p = command(sub, "wake-check", "Run wake-word detection over a 16 kHz mono PCM WAV.", cmd_wake_check)
    wake_check_p.add_argument("audio_file")
    add_wake_args(wake_check_p, allow_off=False)

    wake_samples_p = command(
        sub,
        "wake-samples-build",
        "Generate synthetic wake-word WAV samples with ElevenLabs.",
        cmd_wake_samples_build,
    )
    wake_samples_p.add_argument("--phrase", required=True, help="Wake word or phrase, e.g. the pet's name.")
    wake_samples_p.add_argument("--count", type=int, default=24, help="Final WAV sample count.")
    wake_samples_p.add_argument("--tts-count", type=int, default=6, help="Number of ElevenLabs base clips to generate.")
    wake_samples_p.add_argument("--voice", default="default", help="Voice alias or id.")
    wake_samples_p.add_argument("--out-dir", default=None, help="Defaults to <home>/datasets/wake/<phrase>.")
    wake_samples_p.add_argument("--dry-run", action="store_true", help="Print the generation plan without calling ElevenLabs.")

    listen_daemon_p = command(
        sub,
        "listen-daemon",
        "Always-on loop: capture audio, gate by VAD/wake word, transcribe into a rolling transcript.",
        cmd_listen_daemon,
    )
    add_daemon_audio_args(listen_daemon_p)
