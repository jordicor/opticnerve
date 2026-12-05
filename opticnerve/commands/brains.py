"""Conversation brains and ChatGPT account management."""

from __future__ import annotations

import argparse
from typing import Any

from ..brains import chatgpt_auth
from ..brains.aurvek import (
    aurvek_check,
    aurvek_converse,
    aurvek_send_text,
    build_aurvek_snapshots,
    prepare_aurvek_text_turn,
    prevalidate_aurvek_snapshot_capture,
    prevalidate_aurvek_snapshots,
    validate_aurvek_message_id,
)
from ..brains.chatgpt import ChatGPTConversation
from ..brains.ollama import converse, prevalidate_converse_visual_inputs
from ..config import Config
from ..daemons import aurvek_daemon
from ..errors import ConfigError
from ..proc import print_json
from ..stt import capture_and_transcribe
from ..wake import resolve_wake_options
from .common import (
    add_audio_source_arg,
    add_speaker_stream_arg,
    add_stt_backend_arg,
    add_stt_language_arg,
    add_video_source_arg,
    command,
)
from .hearing import add_daemon_audio_args


def heard_or_typed_text(config: Config, args: argparse.Namespace, prefix: str) -> str:
    if args.text is not None:
        text = args.text.strip()
        if not text:
            raise ConfigError("--text must be non-empty")
        return text
    text = capture_and_transcribe(
        config,
        backend=args.backend,
        stt_url=args.stt_url,
        seconds=args.seconds,
        stream=args.stream,
        audio_source=args.audio_source,
        language=args.stt_language,
        prefix=prefix,
    )
    if not text:
        raise RuntimeError("STT returned empty text; nothing to answer")
    return text


def cmd_converse(config: Config, args: argparse.Namespace) -> None:
    # Validate an explicitly requested image/source before spending time recording audio.
    prevalidate_converse_visual_inputs(config, args)
    chatgpt = None
    if args.provider == "chatgpt":
        if args.ollama_url or args.thinking == "on":
            raise ConfigError("--ollama-url and --thinking on are only available with Ollama.")
        # Confirm account access and model capabilities before opening the microphone.
        chatgpt = ChatGPTConversation(args.model, args.vision)
        if (args.snapshot or args.snapshot_file) and not chatgpt.vision["enabled"]:
            raise ConfigError("The ChatGPT model did not advertise vision. Choose an image model or use --vision on.")
    print_json(converse(config, heard_or_typed_text(config, args, "converse-"), args, chatgpt=chatgpt))


def cmd_chatgpt(args: argparse.Namespace) -> None:
    if args.action == "login":
        result = chatgpt_auth.login(args.account, args.new, not args.no_browser)
    elif args.action == "logout":
        result = chatgpt_auth.logout(args.account)
    elif args.action == "models":
        _, token = chatgpt_auth.access()
        result = [
            {"id": model["slug"], "name": model.get("display_name") or model["slug"]} for model in chatgpt_auth.models(token)
        ]
    else:
        result = chatgpt_auth.status()
    print_json(result)


def cmd_aurvek_check(config: Config, args: argparse.Namespace) -> None:
    print_json(aurvek_check(config))


def cmd_aurvek_send(config: Config, args: argparse.Namespace) -> None:
    text = args.text_option if args.text_option is not None else args.text
    if text is None:
        raise ConfigError("aurvek-send needs text")
    user_text, selected_message_id = prepare_aurvek_text_turn(config, text, args.message_id)
    config.require_aurvek()
    prevalidate_aurvek_snapshots(include_snapshot=args.snapshot, snapshot_files=args.snapshot_file)
    prevalidate_aurvek_snapshot_capture(config, include_snapshot=args.snapshot, stream=None, video_source=args.video_source)
    snapshots = build_aurvek_snapshots(
        config,
        include_snapshot=args.snapshot,
        snapshot_files=args.snapshot_file,
        stream=None,
        video_source=args.video_source,
        capture_message_id=selected_message_id,
    )
    print_json(aurvek_send_text(config, user_text, message_id=selected_message_id, snapshots=snapshots))


def cmd_aurvek_converse(config: Config, args: argparse.Namespace) -> None:
    config.require_aurvek()
    if args.message_id:
        validate_aurvek_message_id(args.message_id)
    prevalidate_aurvek_snapshots(include_snapshot=args.snapshot, snapshot_files=args.snapshot_file)
    prevalidate_aurvek_snapshot_capture(
        config, include_snapshot=args.snapshot, stream=args.stream, video_source=args.video_source
    )
    user_text, selected_message_id = prepare_aurvek_text_turn(
        config, heard_or_typed_text(config, args, "aurvek-converse-"), args.message_id
    )
    snapshots = build_aurvek_snapshots(
        config,
        include_snapshot=args.snapshot,
        snapshot_files=args.snapshot_file,
        stream=args.stream,
        video_source=args.video_source,
        capture_message_id=selected_message_id,
    )
    print_json(
        aurvek_converse(
            config,
            user_text,
            message_id=selected_message_id,
            voice=args.voice,
            stream_name=args.speaker_stream,
            rtsp_stream=args.stream,
            video_source=args.video_source,
            no_speak=args.no_speak,
            dry_run=args.dry_run,
            snapshots=snapshots,
        )
    )


def cmd_aurvek_daemon(config: Config, args: argparse.Namespace) -> None:
    aurvek_daemon(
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
        args.voice,
        args.no_speak,
        args.action_dry_run,
        args.video_source,
        args.cooldown_seconds,
    )


def add_turn_input_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--text", default=None, help="User text input; bypasses STT.")
    add_stt_backend_arg(parser)
    parser.add_argument("--stt-url", default=None, help="local-http /v1/audio/transcriptions URL.")
    parser.add_argument("--seconds", type=float, default=6, help="Seconds of audio to capture when --text is absent.")
    add_stt_language_arg(parser)
    parser.add_argument("--stream", default=None, help="RTSP stream for listening and snapshots.")
    add_audio_source_arg(parser)
    add_video_source_arg(parser)
    add_speaker_stream_arg(parser)
    parser.add_argument("--voice", default=None, help="Voice alias for spoken replies (OPTICNERVE_SPEECH=voice).")
    parser.add_argument("--no-speak", action="store_true", help="Do not speak the final reply.")


def register(sub: Any) -> None:
    auth_p = command(sub, "chatgpt", "Sign in with ChatGPT and manage your personal plan connection.", cmd_chatgpt, False)
    actions = auth_p.add_subparsers(dest="action", required=True)
    login = actions.add_parser("login", help="Sign in with ChatGPT in your browser.")
    registration = login.add_mutually_exclusive_group()
    registration.add_argument("--account", help="Reconnect a saved registration ID from chatgpt status.")
    registration.add_argument("--new", action="store_true", help="Connect another ChatGPT account.")
    login.add_argument("--no-browser", action="store_true", help="Print the local sign-in page without opening a browser.")
    actions.add_parser("status", help="List saved accounts and the active registration.")
    actions.add_parser("models", help="List the models available to the active ChatGPT plan.")
    actions.add_parser("logout", help="Revoke the renewable session.").add_argument("--account", help="Saved registration ID.")

    converse_p = command(
        sub,
        "converse",
        "One conversation turn with Ollama or your ChatGPT plan, using camera tools.",
        cmd_converse,
    )
    add_turn_input_args(converse_p)
    converse_p.add_argument(
        "--provider", choices=("ollama", "chatgpt"), default="ollama", help="Conversation provider (default: ollama)."
    )
    converse_p.add_argument("--model", default=None, help="Select a model from the chosen provider.")
    converse_p.add_argument("--ollama-url", default=None, help="Override the Ollama base URL for this run.")
    converse_p.add_argument(
        "--vision",
        choices=["auto", "on", "off"],
        default="auto",
        help="auto probes model capabilities, on forces images/look, off disables both (default: auto).",
    )
    initial_image = converse_p.add_mutually_exclusive_group()
    initial_image.add_argument("--snapshot", action="store_true", help="Attach one fresh image before the first model call.")
    initial_image.add_argument("--snapshot-file", default=None, help="Attach one existing JPEG, PNG or WebP image.")
    converse_p.add_argument("--thinking", choices=["off", "on"], default="off", help="Pass boolean think mode to Ollama.")
    converse_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the full tool loop and allow read-only snapshots, but record speech, PTZ and memory writes instead of acting.",
    )

    command(sub, "aurvek-check", "Check the Aurvek external-device token and binding.", cmd_aurvek_check)

    aurvek_send_p = command(sub, "aurvek-send", "Send one text message to the Aurvek device conversation.", cmd_aurvek_send)
    aurvek_send_p.add_argument("text", nargs="?", default=None, help="Text to send. Use --text to avoid shell quoting.")
    aurvek_send_p.add_argument("--text", dest="text_option", default=None, help="Text to send; overrides positional text.")
    aurvek_send_p.add_argument("--message-id", default=None, help="Optional idempotency key for retries.")
    aurvek_send_p.add_argument("--snapshot", action="store_true", help="Capture one current snapshot and attach it.")
    aurvek_send_p.add_argument("--snapshot-file", action="append", default=[], help="Attach an existing JPEG/PNG/WebP file.")
    add_video_source_arg(aurvek_send_p)

    aurvek_converse_p = command(
        sub,
        "aurvek-converse",
        "One Aurvek-backed turn: text or STT -> Aurvek -> optional spoken reply.",
        cmd_aurvek_converse,
    )
    add_turn_input_args(aurvek_converse_p)
    aurvek_converse_p.add_argument("--message-id", default=None, help="Optional idempotency key for retries.")
    aurvek_converse_p.add_argument("--snapshot", action="store_true", help="Capture one current snapshot and attach it.")
    aurvek_converse_p.add_argument("--snapshot-file", action="append", default=[], help="Attach an existing JPEG/PNG/WebP file.")
    aurvek_converse_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Send to Aurvek, but record the speech action instead of playing it.",
    )

    aurvek_daemon_p = command(
        sub,
        "aurvek-daemon",
        "Always-on Aurvek loop: audio/VAD/wake -> STT -> Aurvek -> speech/actions.",
        cmd_aurvek_daemon,
    )
    add_daemon_audio_args(aurvek_daemon_p)
    add_video_source_arg(aurvek_daemon_p)
    aurvek_daemon_p.add_argument("--voice", default=None, help="Voice alias for spoken replies.")
    aurvek_daemon_p.add_argument("--no-speak", action="store_true", help="Do not speak replies through the camera.")
    aurvek_daemon_p.add_argument(
        "--cooldown-seconds",
        type=float,
        default=1.0,
        help="Extra pause after each spoken reply, on top of the reply's own duration.",
    )
    aurvek_daemon_p.add_argument(
        "--action-dry-run",
        action="store_true",
        help="Send turns to Aurvek, but do not play audio or capture action snapshots.",
    )
