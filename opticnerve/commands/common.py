"""Shared argparse helpers for command modules.

Each command module exposes ``register(sub)`` and attaches a handler with
``parser.set_defaults(handler=..., needs_config=...)``. Handlers that need the
camera configuration receive ``(config, args)``; the others receive ``(args)``.
A handler may return an int, which becomes the process exit code.
"""

from __future__ import annotations

import argparse
from typing import Any, Callable

from ..config import STT_BACKENDS

Handler = Callable[..., Any]


def command(sub: Any, name: str, help_text: str, handler: Handler, needs_config: bool = True) -> argparse.ArgumentParser:
    parser = sub.add_parser(name, help=help_text, description=help_text)
    parser.set_defaults(handler=handler, needs_config=needs_config)
    return parser


def add_video_source_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--video-source",
        default=None,
        help=(
            "Video source: camera, file:<path>, loop-file:<path>, url:<url>, or profile:<name>. Defaults to OPTICNERVE_VIDEO_SOURCE."
        ),
    )


def add_audio_source_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--audio-source",
        default=None,
        help=(
            "Audio source: camera, mic:<device>, file:<path>, loop-file:<path>, url:<url>, "
            "or profile:<name>. Defaults to OPTICNERVE_AUDIO_SOURCE. See mic-list for local microphones."
        ),
    )


def add_stt_backend_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=list(STT_BACKENDS),
        default=None,
        help="STT backend. Defaults to OPTICNERVE_STT_BACKEND, then local-http.",
    )


def add_stt_language_arg(parser: argparse.ArgumentParser) -> None:
    # Not --language: that global option is the persona language, and argparse would let
    # a subcommand default overwrite it.
    parser.add_argument(
        "--stt-language",
        default=None,
        help="ISO language code for speech-to-text, such as en or es. Defaults to the backend's detection.",
    )


def add_speaker_stream_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--speaker-stream",
        default=None,
        help=(
            "go2rtc stream that owns the camera speaker. Defaults to the camera's own: go2rtc_stream of its profile "
            "(the profile name when left out), OPTICNERVE_GO2RTC_STREAM for the camera of the .env."
        ),
    )


def add_wake_args(parser: argparse.ArgumentParser, allow_off: bool) -> None:
    engine_choices = ["off", "openwakeword", "porcupine"] if allow_off else ["openwakeword", "porcupine"]
    parser.add_argument(
        "--wake-engine",
        choices=engine_choices,
        default=None,
        help="Wake-word backend. Defaults to OPTICNERVE_WAKE_ENGINE; daemons fall back to off, wake-check to openwakeword.",
    )
    parser.add_argument(
        "--wake-model", default=None, help="openWakeWord model path/name. Defaults to OPTICNERVE_WAKE_MODEL_PATH."
    )
    parser.add_argument("--wake-threshold", type=float, default=None, help="openWakeWord activation threshold.")
    parser.add_argument(
        "--wake-inference-framework",
        choices=["onnx", "tflite"],
        default=None,
        help="openWakeWord inference framework.",
    )
    parser.add_argument(
        "--wake-vad-threshold",
        type=float,
        default=None,
        help="Optional openWakeWord/Silero VAD threshold (0 disables it).",
    )
    parser.add_argument(
        "--wake-speex",
        dest="wake_speex",
        action="store_true",
        default=None,
        help="Enable openWakeWord Speex noise suppression when available.",
    )
    parser.add_argument(
        "--no-wake-speex",
        dest="wake_speex",
        action="store_false",
        help="Disable openWakeWord Speex noise suppression.",
    )
    parser.add_argument("--picovoice-access-key", default=None, help="Picovoice AccessKey for Porcupine.")
    parser.add_argument("--porcupine-keyword-path", default=None, help="Custom Porcupine .ppn path.")
    parser.add_argument("--porcupine-keyword", default=None, help="Built-in Porcupine keyword name, for quick tests.")
    parser.add_argument("--porcupine-model-path", default=None, help="Optional Porcupine language/model .pv path.")
    parser.add_argument(
        "--porcupine-sensitivity",
        type=float,
        default=None,
        help="Porcupine sensitivity in [0, 1]. Higher means fewer misses and more false alarms.",
    )
