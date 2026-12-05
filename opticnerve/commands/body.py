"""Moving and expressing: PTZ, presets, gestures, emotions, privacy and the status LED."""

from __future__ import annotations

import argparse
from typing import Any

from ..config import Config
from ..expressions import emotion_table, express
from ..gestures import gesture_list, play_gesture
from ..proc import print_json
from ..ptz import (
    MAX_MOVE_SECONDS,
    create_ptz,
    make_patrol_scan,
    make_scan,
    onvif_event_properties,
    onvif_pull_events,
)
from ..tapo_native import (
    native_get_privacy,
    native_set_led,
    native_set_privacy,
    tapo_native_detection_config,
)
from .common import add_speaker_stream_arg, command


def cmd_move(config: Config, args: argparse.Namespace) -> None:
    if args.dry_run:
        print_json({"dry_run": True, "direction": args.direction, "seconds": args.seconds, "speed": args.speed})
        return
    with create_ptz(config) as session:
        session.move(args.direction, args.seconds, args.speed)
    print_json({"moved": args.direction, "seconds": args.seconds, "speed": args.speed})


def cmd_stop(config: Config, args: argparse.Namespace) -> None:
    with create_ptz(config) as session:
        session.stop()
    print_json({"stopped": True})


def cmd_scan(config: Config, args: argparse.Namespace) -> None:
    print(make_scan(config, args.seconds, args.speed, args.stream))


def cmd_patrol(config: Config, args: argparse.Namespace) -> None:
    print_json(
        make_patrol_scan(
            config,
            args.direction,
            args.edge_seconds,
            args.sweep_seconds,
            args.steps,
            args.speed,
            args.stream,
            args.dry_run,
        )
    )


def cmd_preset_list(config: Config, args: argparse.Namespace) -> None:
    with create_ptz(config) as session:
        print_json(session.presets())


def cmd_preset_goto(config: Config, args: argparse.Namespace) -> None:
    with create_ptz(config) as session:
        print_json({"preset": session.goto_preset(args.preset)})


def cmd_ptz_status(config: Config, args: argparse.Namespace) -> None:
    with create_ptz(config) as session:
        print_json(session.status())


def cmd_event_topics(config: Config, args: argparse.Namespace) -> None:
    print_json(onvif_event_properties(config))


def cmd_event_poll(config: Config, args: argparse.Namespace) -> None:
    print_json(onvif_pull_events(config, args.timeout, args.limit))


def cmd_gesture(config: Config, args: argparse.Namespace) -> None:
    print_json(play_gesture(config, args.name, args.dry_run, args.speed_scale))


def cmd_gesture_list(args: argparse.Namespace) -> None:
    print_json(gesture_list())


def cmd_express(config: Config, args: argparse.Namespace) -> None:
    print_json(
        express(
            config,
            args.emotion,
            stream_name=args.speaker_stream,
            dry_run=args.dry_run,
            with_sound=not args.silent,
        )
    )


def cmd_emotion_list(config: Config, args: argparse.Namespace) -> None:
    print_json(
        [
            {"emotion": item.name, "gesture": item.gesture, "sound": item.sound, "description": item.description}
            for item in emotion_table(config).values()
        ]
    )


def cmd_native_detection(config: Config, args: argparse.Namespace) -> None:
    print_json(tapo_native_detection_config(config, args.include_errors, args.auth or config.native_auth))


def cmd_privacy(config: Config, args: argparse.Namespace) -> None:
    auth = args.auth or config.native_auth
    if args.state == "status":
        print_json(native_get_privacy(config, auth))
    else:
        print_json(native_set_privacy(config, args.state == "on", auth))


def cmd_led(config: Config, args: argparse.Namespace) -> None:
    print_json(native_set_led(config, args.state == "on", args.auth or config.native_auth))


def add_native_auth_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--auth",
        choices=["admin-cloud", "camera", "cloud-account"],
        default=None,
        help="pytapo login variant (one attempt). Defaults to OPTICNERVE_NATIVE_AUTH, then admin-cloud.",
    )


def register(sub: Any) -> None:
    move_p = command(sub, "move", "Move the camera head in one direction for a moment.", cmd_move)
    move_p.add_argument("direction", choices=["left", "right", "up", "down"])
    move_p.add_argument("--seconds", type=float, default=0.5, help=f"Duration in (0, {MAX_MOVE_SECONDS}].")
    move_p.add_argument("--speed", type=float, default=0.45, help="Speed in (0, 1].")
    move_p.add_argument("--dry-run", action="store_true", help="Print the move without moving.")

    command(sub, "stop", "Stop any PTZ movement immediately.", cmd_stop)

    scan_p = command(sub, "scan", "Look around with PTZ and take snapshots in each direction.", cmd_scan)
    scan_p.add_argument("--seconds", type=float, default=0.55, help="Base move duration per step.")
    scan_p.add_argument("--speed", type=float, default=0.35)
    scan_p.add_argument("--stream", default=None)

    patrol_p = command(sub, "patrol", "Move to one pan edge, then sweep across taking snapshots.", cmd_patrol)
    patrol_p.add_argument("--direction", choices=["left-to-right", "right-to-left"], default="left-to-right")
    patrol_p.add_argument("--edge-seconds", type=float, default=8.0, help="Seconds to drive into the start edge.")
    patrol_p.add_argument("--sweep-seconds", type=float, default=14.0, help="Seconds for the full sweep across.")
    patrol_p.add_argument("--steps", type=int, default=7, help="Number of snapshots across the sweep.")
    patrol_p.add_argument("--speed", type=float, default=0.35)
    patrol_p.add_argument("--stream", default=None)
    patrol_p.add_argument("--dry-run", action="store_true")

    command(sub, "preset-list", "List ONVIF PTZ presets saved in the camera.", cmd_preset_list)
    preset_goto_p = command(sub, "preset-goto", "Go to an ONVIF PTZ preset by name or token.", cmd_preset_goto)
    preset_goto_p.add_argument("preset")
    command(sub, "ptz-status", "Print the ONVIF PTZ status/position when the camera exposes it.", cmd_ptz_status)
    command(sub, "event-topics", "Print ONVIF event topics (native motion-event support check).", cmd_event_topics)
    event_poll_p = command(sub, "event-poll", "Pull ONVIF events once (native motion-event check).", cmd_event_poll)
    event_poll_p.add_argument("--timeout", type=float, default=5.0)
    event_poll_p.add_argument("--limit", type=int, default=10)

    gesture_p = command(sub, "gesture", "Play a named pan-tilt gesture.", cmd_gesture)
    gesture_p.add_argument("name")
    gesture_p.add_argument("--dry-run", action="store_true", help="Print the resolved plan without moving.")
    gesture_p.add_argument("--speed-scale", type=float, default=1.0, help="Multiply all pan/tilt velocities.")
    command(sub, "gesture-list", "List available gestures.", cmd_gesture_list, needs_config=False)

    express_p = command(sub, "express", "Show an emotion of the active persona (gesture + sound).", cmd_express)
    express_p.add_argument("emotion")
    express_p.add_argument("--silent", action="store_true", help="Only move; skip the sound.")
    express_p.add_argument("--dry-run", action="store_true", help="Print what would happen without moving or playing.")
    add_speaker_stream_arg(express_p)
    command(sub, "emotion-list", "List the emotions of the active persona.", cmd_emotion_list)

    native_p = command(sub, "native-detection", "Read native Tapo detection settings (optional pytapo).", cmd_native_detection)
    add_native_auth_arg(native_p)
    native_p.add_argument("--include-errors", action="store_true")

    privacy_p = command(sub, "privacy", "Tapo privacy mode: stop the camera from streaming video and audio.", cmd_privacy)
    privacy_p.add_argument("state", choices=["on", "off", "status"])
    add_native_auth_arg(privacy_p)

    led_p = command(sub, "led", "Turn the Tapo status LED on or off.", cmd_led)
    led_p.add_argument("state", choices=["on", "off"])
    add_native_auth_arg(led_p)
