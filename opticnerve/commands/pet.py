"""The always-on pet: run the behavior engine, list its rules, hatch, and wake it from another shell."""

from __future__ import annotations

import argparse
import signal
from contextlib import ExitStack, contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Union

from ..body import AudioStream, Body, FrameStream, RecordingBody, body_lease
from ..config import Config
from ..errors import ConfigError
from ..launcher import cli_name
from ..media import parse_media_source, validate_source_file
from ..pet.engine import WAKE_PICKUP_SECONDS, PetEngine, StreamInput, hatch, request_wake, wake_request_file
from ..pet.faces import FaceWatch, yunet_detector
from ..pet.pictures import STREAM_LAG_SECONDS
from ..pet.rules import load_rules
from ..pet.senses import AudioSense, SelfGate, VisionSense, VisionSettings
from ..proc import print_json
from .common import add_audio_source_arg, add_speaker_stream_arg, add_video_source_arg, command

PET_FPS = 5.0
# The sensor stream's own size (Tapo stream2): faces need every pixel; other features use a 320 copy.
PET_WIDTH = 640
PET_HEIGHT = 360
DEFAULT_ARRIVE_MINUTES = 5.0
DEFAULT_EMPTY_MINUTES = 3.0
# Besides Ctrl-C: service managers (SIGTERM), a closed terminal (SIGHUP) and Ctrl-Break on Windows.
STOP_SIGNALS = ("SIGTERM", "SIGHUP", "SIGBREAK")

AnyBody = Union[Body, RecordingBody]


def pet_help() -> str:
    return (
        "Run the always-on pet: it watches and listens with cheap local senses (no LLM; frames and audio never leave "
        "this machine) and reacts with gestures, sounds and phrases from data/behaviors.json. Prints one JSON object "
        "per line. "
        "--privacy-sleep (needs OPTICNERVE_QUIET_HOURS and the native extra) turns on the camera's privacy mode while the "
        "pet sleeps during quiet hours; privacy mode stops the camera's video AND audio, so the pet can then be woken "
        f"only by the end of quiet hours or by '{cli_name()} pet-wake', never by noise, light or people. "
        "Stop it with Ctrl-C, SIGTERM, SIGHUP or (Windows) Ctrl-Break: it finishes the current move, raises its head "
        "and turns privacy mode off before exiting. A killed process (SIGKILL, Task Manager) or a closed Windows "
        "console window cannot clean up, and may leave privacy mode on."
    )


def _positive_minutes(value: float, flag: str) -> float:
    if not value > 0:
        raise ConfigError(f"{flag} must be > 0 minutes; got {value}")
    return value * 60.0


def _stream_input(
    name: str, sense: Any, gate: SelfGate, shared: Callable[[], Any], own: Callable[[], Any], owned: bool
) -> StreamInput:
    if owned:
        return StreamInput(name, sense, gate, own, lambda stream: stream.close())
    return StreamInput(name, sense, gate, shared)


def build_senses(
    config: Config,
    body: AnyBody,
    args: argparse.Namespace,
    video_source: str,
    audio_source: str,
    watch: Optional[FaceWatch] = None,
    levels: Any = None,
) -> List[StreamInput]:
    """Vision and hearing inputs; with privacy sleep they own their streams so sleep can release the camera.

    Faces (unless --no-faces) need the YuNet model; every face check goes to ``watch``, and every
    chunk heard to ``levels`` (pet/hearing.SoundLevels)."""
    gate = SelfGate(body)
    senses: List[StreamInput] = []
    if not args.no_video:
        settings = VisionSettings(
            arrive_still_seconds=_positive_minutes(args.arrive_after_minutes, "--arrive-after-minutes"),
            empty_seconds=_positive_minutes(args.empty_after_minutes, "--empty-after-minutes"),
        )
        sense = VisionSense(
            settings,
            face_detector=None if args.no_faces else yunet_detector(),
            watch=watch,
            head=body.still_position,
        )
        senses.append(
            _stream_input(
                "vision",
                sense,
                # Only the pet's own moves hide the picture (not its voice), until the stream shows the head still.
                SelfGate(body, STREAM_LAG_SECONDS, include_speaking=False),
                body.frames,
                lambda: FrameStream(config, video_source, fps=PET_FPS, width=PET_WIDTH, height=PET_HEIGHT),
                args.privacy_sleep,
            )
        )
    if not args.no_audio:
        senses.append(
            _stream_input(
                "audio",
                AudioSense(levels=levels),
                gate,
                body.audio,
                lambda: AudioStream(config, audio_source),
                args.privacy_sleep,
            )
        )
    return senses


def _dry_run_privacy(enabled: bool) -> Dict[str, Any]:
    return {"dry_run": True, "privacy": enabled}


@contextmanager
def stop_on_signals(engine: Any) -> Iterator[None]:
    """Turn STOP_SIGNALS into a normal stop of ``engine`` (its stop_from_signal(name): a pet engine, or a
    conversation's) instead of their default, which kills the process without any cleanup, then put the
    previous handlers back. A signal the parent chose to ignore (nohup ignores SIGHUP) stays ignored."""

    def handler(signum: int, frame: Any) -> None:
        engine.stop_from_signal(signal.Signals(signum).name)

    previous: Dict[int, Any] = {}
    try:
        for name in STOP_SIGNALS:
            signum = getattr(signal, name, None)
            if signum is not None and signal.getsignal(signum) is not signal.SIG_IGN:
                previous[signum] = signal.signal(signum, handler)
        yield
    finally:
        for signum, old in previous.items():
            signal.signal(signum, old)


def cmd_pet(config: Config, args: argparse.Namespace) -> int:
    rules = load_rules(config)
    video_source = args.video_source or config.video_source
    audio_source = args.audio_source or config.audio_source
    for spec, media, disabled in ((video_source, "video", args.no_video), (audio_source, "audio", args.no_audio)):
        if not disabled:
            validate_source_file(parse_media_source(spec, media))
    frame_options: Dict[str, Any] = {"fps": PET_FPS, "width": PET_WIDTH, "height": PET_HEIGHT}
    with ExitStack() as stack:
        if args.dry_run:
            body: AnyBody = RecordingBody(config, video_source=video_source, audio_source=audio_source, **frame_options)
        else:
            config.require_camera()
            stack.enter_context(body_lease(config))
            body = Body(config, args.speaker_stream, video_source=video_source, audio_source=audio_source, **frame_options)
        stack.callback(body.close)
        engine = PetEngine(
            config,
            body,
            rules,
            seed=args.seed,
            senses=build_senses(config, body, args, video_source, audio_source),
            privacy_sleep=args.privacy_sleep,
            set_privacy=_dry_run_privacy if args.dry_run else None,
            verbose=not args.quiet,
            wake_request_file=wake_request_file(config.camera_profile),
        )
        with stop_on_signals(engine):
            summary = engine.run(args.duration)
    return 130 if summary["reason"] == "interrupted" else 0


def cmd_behavior_list(config: Config, args: argparse.Namespace) -> None:
    print_json(load_rules(config).public_dict())


def cmd_hatch(config: Config, args: argparse.Namespace) -> None:
    rules = load_rules(config)
    with ExitStack() as stack:
        if args.dry_run:
            body: AnyBody = RecordingBody(config)
        else:
            config.require_camera()
            stack.enter_context(body_lease(config))
            body = Body(config, args.speaker_stream)
        stack.callback(body.close)
        print_json(hatch(config, body, rules, again=args.again, record=not args.dry_run))


def cmd_pet_wake(config: Config, args: argparse.Namespace) -> None:
    print_json(request_wake(config.camera_profile, args.timeout))


def register(sub: Any) -> None:
    pet_p = command(sub, "pet", pet_help(), cmd_pet)
    pet_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Never move or play anything: actions are only logged (sensors still read the sources; "
        "use loop-file: sources to run fully offline). Privacy mode is only logged too.",
    )
    add_video_source_arg(pet_p)
    add_audio_source_arg(pet_p)
    add_speaker_stream_arg(pet_p)
    pet_p.add_argument("--no-video", action="store_true", help="Do not watch: no lens, light, motion or presence events.")
    pet_p.add_argument("--no-audio", action="store_true", help="Do not listen: no loud-noise or voice events.")
    pet_p.add_argument(
        "--no-faces",
        action="store_true",
        help="Skip face detection (YuNet): no 'face very close' reactions, no looking for or at faces.",
    )
    pet_p.add_argument("--seed", type=int, default=None, help="Seed for the behavior choices, to replay a run exactly.")
    pet_p.add_argument("--duration", type=float, default=None, help="Stop after this many seconds (default: run until Ctrl-C).")
    pet_p.add_argument(
        "--arrive-after-minutes",
        type=float,
        default=DEFAULT_ARRIVE_MINUTES,
        help=f"Stillness before new activity counts as someone arriving (default {DEFAULT_ARRIVE_MINUTES:g}).",
    )
    pet_p.add_argument(
        "--empty-after-minutes",
        type=float,
        default=DEFAULT_EMPTY_MINUTES,
        help=f"Minutes without activity before the room counts as empty (default {DEFAULT_EMPTY_MINUTES:g}).",
    )
    pet_p.add_argument(
        "--privacy-sleep",
        action="store_true",
        help="Switch on the camera's privacy mode while the pet sleeps during OPTICNERVE_QUIET_HOURS (off by default). "
        "The camera then sends no video and no audio, so only the end of quiet hours or pet-wake can wake it.",
    )
    pet_p.add_argument(
        "--quiet",
        action="store_true",
        help="Log only behaviors, actions, state changes and the summary (no per-event, mood or skip lines).",
    )

    command(sub, "behavior-list", "List the pet behavior rules active for the persona, with their triggers.", cmd_behavior_list)

    hatch_p = command(
        sub,
        "hatch",
        "Play the one-time first-boot show (wake up from looking down, look around, chirp, hello, happy) "
        "and record it in <home>/state.json.",
        cmd_hatch,
    )
    hatch_p.add_argument("--dry-run", action="store_true", help="Rehearse without moving or playing; records nothing.")
    hatch_p.add_argument("--again", action="store_true", help="Play the hatching again although it already happened.")
    add_speaker_stream_arg(hatch_p)

    wake_p = command(
        sub,
        "pet-wake",
        "Wake the pet engine running for this camera (--camera or OPTICNERVE_CAMERA_PROFILE, as for 'pet'); works during "
        "privacy sleep and quiet hours, and fails if no engine takes the request.",
        cmd_pet_wake,
    )
    wake_p.add_argument(
        "--timeout",
        type=float,
        default=WAKE_PICKUP_SECONDS,
        help=f"Seconds to wait for a running engine to take the request (default {WAKE_PICKUP_SECONDS:g}).",
    )
