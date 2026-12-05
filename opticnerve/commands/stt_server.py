"""Optional local STT server command (needs the stt-server extra)."""

from __future__ import annotations

import argparse
from typing import Any

from dotenv import load_dotenv

from .. import paths
from ..local_whisper import WhisperProfile, recommend_profile
from ..proc import uv_sync_hint
from .common import command


def cmd_stt_server(args: argparse.Namespace) -> None:
    try:
        from ..stt_server import ServerSettings, serve
    except ImportError as exc:
        raise RuntimeError(f"Missing STT server dependencies. Install the optional extra: {uv_sync_hint('stt-server')}") from exc
    load_dotenv(paths.env_file())
    profile = WhisperProfile.from_environment()
    if not profile and not (args.device and args.model):
        try:
            profile, reason = recommend_profile(cpu_only=args.device == "cpu")
        except ImportError as exc:
            raise RuntimeError(f"Missing STT server dependencies. Install {uv_sync_hint('stt-server')}.") from exc
        print(f"Hardware recommendation: {reason}.")
    device = args.device or profile.device
    precision = profile.compute_type if profile and profile.device == device else ("int8" if device == "cpu" else "float16")
    serve(
        ServerSettings(
            model=args.model or profile.model,
            device=device,
            compute_type=args.compute_type or precision,
            vad=not args.no_vad,
            beam_size=args.beam_size,
            host=args.host,
            port=args.port,
        )
    )


def register(sub: Any) -> None:
    parser = command(
        sub,
        "stt-server",
        "Run a local faster-whisper STT server with an OpenAI-compatible /v1/audio/transcriptions API.",
        cmd_stt_server,
        needs_config=False,
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="Bind address. Use 0.0.0.0 to serve your LAN (trusted networks only)."
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", help="Whisper model or path. Defaults to the saved or recommended model.")
    parser.add_argument("--device", help="Use a specific device, e.g. cuda or cpu.")
    parser.add_argument("--compute-type", help="Override the precision, e.g. float16 on GPU or int8 on CPU.")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--no-vad", action="store_true", help="Disable faster-whisper's built-in VAD filter.")
