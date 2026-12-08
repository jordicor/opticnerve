"""'heard': the recordings of loud noises 'live --keep-sounds' kept, to list, play through the camera or erase."""

from __future__ import annotations

import argparse
from typing import Any

from ..config import Config
from ..errors import ConfigError
from ..launcher import cli_name
from ..pet.hearing import KEEP_DAYS, SoundClips
from ..proc import print_json
from .common import add_speaker_stream_arg, command


def cmd_heard_list(config: Config, args: argparse.Namespace) -> None:
    clips = SoundClips(config.camera_profile)
    entries = clips.entries()
    if args.json:
        print_json({"path": str(clips.folder), "sounds": entries})
        return
    if not entries:
        print(f"No recordings: run '{cli_name()} live --keep-sounds' and the pet keeps its loud noises.")
    for entry in entries:
        print(
            f"{entry['id']}  {entry['at'][:19].replace('T', ' ')}  {entry['seconds']:4.1f} s  "
            f"{entry.get('above_floor_db')} dB above the quiet room"
        )
    print(f"Files: {clips.folder} (kept {KEEP_DAYS} days)")


def cmd_heard_play(config: Config, args: argparse.Namespace) -> None:
    from ..speaker import send_audio_go2rtc

    clips = SoundClips(config.camera_profile)
    entry = clips.get(args.id)
    print_json(
        {"playing": entry["id"], "at": entry["at"], **send_audio_go2rtc(config, str(clips.path(entry)), args.speaker_stream)}
    )


def cmd_heard_clear(config: Config, args: argparse.Namespace) -> None:
    if not args.yes:
        raise ConfigError(f"heard clear erases every kept recording; confirm with: {cli_name()} heard clear --yes")
    from ..body import body_lease

    with body_lease(config):
        print_json({"removed": SoundClips(config.camera_profile).clear()})


def register(sub: Any) -> None:
    heard_p = sub.add_parser(
        "heard",
        help="The recordings of loud noises that 'live --keep-sounds' kept.",
        description=(
            "The recordings of loud noises that 'live --keep-sounds' kept: a few seconds before and after each one, "
            f"never during a conversation, in house/sounds/ of the bridge home for {KEEP_DAYS} days."
        ),
    )
    actions = heard_p.add_subparsers(dest="heard_command", required=True, metavar="<action>")
    list_p = command(actions, "list", "List the kept recordings.", cmd_heard_list)
    list_p.add_argument("--json", action="store_true", help="Print JSON.")
    play_p = command(actions, "play", "Play one recording through the camera speaker. Makes sound.", cmd_heard_play)
    play_p.add_argument("id", help="The recording id from 'heard list'.")
    add_speaker_stream_arg(play_p)
    clear_p = command(actions, "clear", "Erase every kept recording.", cmd_heard_clear)
    clear_p.add_argument("--yes", action="store_true", help="Confirm erasing them.")
