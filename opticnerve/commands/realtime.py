"""Realtime voice conversations (speech-to-speech models) and the on-site probes that tune them."""

from __future__ import annotations

import argparse
import asyncio
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

from ..config import REALTIME_PROVIDERS, REALTIME_SPEECH_EAGERNESS, REALTIME_TRANSPORTS, Config
from ..errors import ConfigError
from ..launcher import cli_name
from ..proc import print_json
from .common import add_audio_source_arg, add_speaker_stream_arg, add_video_source_arg, command
from .pet import stop_on_signals

DEFAULT_IDLE_TIMEOUT_SECONDS = 60.0
MIC_CHUNK_MS = 20


def check_barge_in(provider: Any, no_barge_in: bool) -> None:
    if no_barge_in and getattr(provider, "continuous", False):
        raise ConfigError("--no-barge-in is unavailable for Gemini Live Duplex 1 because the model controls interruptions")


def add_proactive_vision_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--proactive-vision",
        action="store_true",
        help="Opt in to visual observations with Gemini Live 1, Gemini Live Duplex 1, Gemini 4 Live, or OpenAI GPT-Live 1.2 "
        "over WebRTC. Send up to one camera image per second while image sharing is on and allow useful unprompted comments. "
        "Uses more AI data. Quiet time does not end an active observation session; session and daily limits still apply.",
    )


def add_audio_processing_args(parser: argparse.ArgumentParser) -> None:
    from ..realtime.processing import MODES

    parser.add_argument(
        "--audio-processing", choices=MODES, help="Override this camera's saved audio-processing mode for this run."
    )
    parser.add_argument(
        "--no-barge-in",
        action="store_true",
        help="Prevent interruptions while the pet speaks. Unavailable with Gemini Live Duplex 1.",
    )


def cmd_audio_processing(config: Config, args: argparse.Namespace) -> None:
    from .. import paths
    from ..realtime.processing import SETTINGS_FILE, processing_mode, save_processing_mode

    if args.mode is not None:
        save_processing_mode(config.camera_profile, args.mode)
    print_json(
        {
            "mode": processing_mode(config.camera_profile),
            "path": str(paths.camera_runtime_file(SETTINGS_FILE, config.camera_profile)),
        }
    )


def default_local_mic(config: Config) -> str:
    """The configured mic: source, else this computer's first/default microphone."""
    if config.audio_source.startswith("mic:"):
        return config.audio_source
    return "mic:0" if sys.platform == "win32" else "mic:default"


def cmd_realtime(config: Config, args: argparse.Namespace) -> int:
    from ..body import AudioStream, Body, RecordingBody, body_lease
    from ..brains.chatgpt import plan_searcher
    from ..devices import speaker_config
    from ..pet.pictures import fresh_picture
    from ..probes import load_echo_calibration
    from ..realtime import VisionState, budget, create_provider, require_proactive_video, require_websockets_connect
    from ..realtime.audio import LocalSpeaker, VoiceBus
    from ..realtime.processing import create_processor, processing_mode
    from ..realtime.session import RealtimeSession, voice_tail_seconds
    from ..realtime.tools import LANGUAGE_NAMES

    transport = args.transport or config.realtime_transport
    if not config.share_images and (args.vision != "off" or args.proactive_vision):
        raise ConfigError("The owner turned image sharing off. Use --vision off without --proactive-vision.")
    # Checked again by the session; here it fails before any device is opened.
    budget.require_budget(config.realtime_daily_minutes, budget.today())
    provider = create_provider(
        config,
        args.provider or config.realtime_provider,
        model=args.model or config.realtime_model,
        voice=args.voice or config.realtime_voice,
        vision=args.vision,
        telephone=not args.local_audio,
        transport=transport,
        standby_seconds=config.realtime_standby_seconds,
        wake_threshold=config.realtime_wake_threshold,
        speech_eagerness=args.speech_eagerness or "",
    )
    check_barge_in(provider, args.no_barge_in)
    if args.proactive_vision:
        from ..pet.senses import require_vision

        require_proactive_video(provider)
        require_vision()
    if transport == "websocket":
        require_websockets_connect()
    mode = processing_mode(config.camera_profile, args.audio_processing)
    echo = None if args.local_audio or mode != "off" else load_echo_calibration(config.camera_profile)
    if not args.local_audio and mode == "off" and echo is None and not getattr(provider, "continuous", False):
        print(f"[realtime] no echo calibration yet: run '{cli_name()} probe-echo' on site to tune barge-in", file=sys.stderr)
    audio_source = args.audio_source or (default_local_mic(config) if args.local_audio else None)
    max_minutes = args.max_minutes if args.max_minutes is not None else config.realtime_max_minutes
    output_config = config if args.local_audio else speaker_config(config)
    with ExitStack() as stack:
        processor = create_processor(mode, provider, 1.0 if args.local_audio else output_config.speaker_volume)
        if processor is not None:
            stack.callback(processor.close)
        render = None if processor is None else processor.render
        if not (args.dry_run_body and args.local_audio):
            # The real head (without --dry-run-body) or the camera speaker (without --local-audio)
            # is in use: no pet or game meanwhile. Only a full rehearsal with both flags skips the lock.
            stack.enter_context(body_lease(config, speaker=not args.local_audio))
        if args.dry_run_body:
            body: Any = stack.enter_context(RecordingBody(config, video_source=args.video_source, audio_source=audio_source))
        else:
            body = stack.enter_context(
                Body(
                    config,
                    None if args.local_audio else args.speaker_stream,
                    video_source=args.video_source,
                    audio_source=audio_source,
                    muted=args.local_audio,
                )
            )
        if args.local_audio:
            out: Any = stack.enter_context(LocalSpeaker(provider.output_rate, on_render=render))
        else:
            # Publishes now, so a missing stream fails before the gate; the camera plays it once the gate opens.
            out = stack.enter_context(
                VoiceBus(
                    config, args.speaker_stream, provider.output_rate, tail_seconds=voice_tail_seconds(echo), on_render=render
                )
            )
        mic = stack.enter_context(
            AudioStream(config, audio_source, sample_rate=provider.input_rate, chunk_ms=MIC_CHUNK_MS, processor=processor)
        )
        session = RealtimeSession(
            config,
            provider,
            body,
            mic,
            out,
            searcher=None if provider.web_search else plan_searcher(LANGUAGE_NAMES.get(config.language, config.language)),
            vision=VisionState(args.vision),
            proactive_vision=args.proactive_vision,
            max_minutes=max_minutes,
            idle_timeout=args.idle_timeout,
            daily_budget_minutes=config.realtime_daily_minutes,
            gate=args.gate,
            barge_in=not args.no_barge_in,
            echo=echo,
            local_activity=processor is not None,
            video_source=args.video_source,
            dry_run_body=args.dry_run_body,
            picture=(lambda: fresh_picture(body)) if config.is_usb_camera or args.proactive_vision else None,
        )
        # SIGTERM or SIGHUP end the conversation as Ctrl-C does: the microphone, speaker and provider close.
        with stop_on_signals(SimpleNamespace(stop_from_signal=lambda name: session.request_stop())):
            summary = asyncio.run(session.run())
        if processor is not None:
            summary["audio_processing"] = processor.stats()
            summary["microphone"] = mic.stats()
    if args.dry_run_body:
        summary["body_actions"] = body.actions
    print_json(summary)
    return 0


def cmd_probe_latency(config: Config, args: argparse.Namespace) -> int:
    from ..probes import format_latency, latency_probe

    results = latency_probe(config, repeats=args.repeats)
    if args.json:
        print_json(results)
    else:
        print(format_latency(results))
    return 1 if results["failed"] else 0


def cmd_probe_echo(config: Config, args: argparse.Namespace) -> None:
    from ..probes import echo_probe, format_echo

    result = echo_probe(config, repeats=args.repeats)
    if args.json:
        print_json(result)
    else:
        print(format_echo(result))


def register(sub: Any) -> None:
    from ..realtime.processing import MODES

    processing_p = command(
        sub, "audio-processing", "Show or save this camera's live/realtime microphone processing mode.", cmd_audio_processing
    )
    processing_p.add_argument("mode", nargs="?", choices=MODES)
    realtime_p = command(
        sub,
        "realtime",
        "Talk with the pet through a realtime speech-to-speech model (Gemini Live, OpenAI Realtime, xAI). "
        "Uses the camera speaker and microphone, and may move the head.",
        cmd_realtime,
    )
    realtime_p.add_argument(
        "--provider",
        choices=list(REALTIME_PROVIDERS),
        default=None,
        help="Defaults to OPTICNERVE_REALTIME_PROVIDER, then gemini.",
    )
    realtime_p.add_argument(
        "--transport",
        choices=REALTIME_TRANSPORTS,
        help="Defaults to OPTICNERVE_REALTIME_TRANSPORT or websocket. WebRTC requires openai-live.",
    )
    realtime_p.add_argument(
        "--model", default=None, help="Provider model. Defaults to OPTICNERVE_REALTIME_MODEL, then the provider default."
    )
    realtime_p.add_argument(
        "--voice", default=None, help="Provider voice name. Defaults to OPTICNERVE_REALTIME_VOICE, then the provider default."
    )
    realtime_p.add_argument(
        "--speech-eagerness",
        choices=REALTIME_SPEECH_EAGERNESS,
        default=None,
        help="GPT-Live reply timing during pauses (low, medium, high). Requires --provider openai-live.",
    )
    realtime_p.add_argument(
        "--gate",
        choices=["always", "voice", "manual"],
        default="voice",
        help="When to open the paid session: on a local voice (default), right away, or when Enter is pressed.",
    )
    realtime_p.add_argument(
        "--vision",
        choices=["off", "on-demand"],
        default="off",
        help="Initial image sharing. With Gemini Live or GPT-Live you can change it with a spoken request.",
    )
    realtime_p.add_argument(
        "--local-audio",
        action="store_true",
        help="Use this computer's speaker (ffplay) and microphone instead of the camera's, to try it at home.",
    )
    add_proactive_vision_arg(realtime_p)
    add_audio_source_arg(realtime_p)
    add_audio_processing_args(realtime_p)
    add_video_source_arg(realtime_p)
    add_speaker_stream_arg(realtime_p)
    realtime_p.add_argument(
        "--max-minutes", type=float, default=None, help="Session limit in minutes. Defaults to OPTICNERVE_REALTIME_MAX_MINUTES."
    )
    realtime_p.add_argument(
        "--idle-timeout",
        type=float,
        default=DEFAULT_IDLE_TIMEOUT_SECONDS,
        help=f"End after this many seconds without anyone talking (default {DEFAULT_IDLE_TIMEOUT_SECONDS:g}).",
    )
    realtime_p.add_argument(
        "--dry-run-body",
        action="store_true",
        help="Record the body actions the model asks for instead of moving (memory stays read-only); audio is real.",
    )

    latency_p = command(
        sub,
        "probe-latency",
        "Measure snapshot, first frame, first audio, pan/tilt and speaker start latencies (moves the head a little "
        "and plays a tick).",
        cmd_probe_latency,
    )
    latency_p.add_argument("--repeats", type=int, default=3, help="Snapshots to time (1..10).")
    latency_p.add_argument("--json", action="store_true", help="Print the measurements as JSON.")

    echo_p = command(
        sub,
        "probe-echo",
        "Play test sweeps through the camera speaker and record them with its microphone to measure the echo; "
        "saves echo.json (in the bridge home, or cameras/NAME/ for a camera profile) for realtime conversations.",
        cmd_probe_echo,
    )
    echo_p.add_argument("--repeats", type=int, default=3, help="Sweeps to play (1..10).")
    echo_p.add_argument("--json", action="store_true", help="Print the measurements as JSON.")
