"""'talk': the conversation memory of a place (what was said, its summary and topic), to read or erase."""

from __future__ import annotations

import argparse
from typing import Any

from ..config import Config
from ..errors import ConfigError
from ..launcher import cli_name
from ..proc import print_json
from ..talk import TalkMemory
from .common import command

SHOW_TURNS = 30


def cmd_talk_show(config: Config, args: argparse.Namespace) -> None:
    memory = TalkMemory.of(config)
    if args.json:
        if args.turns < 0:
            raise ConfigError("--turns must be zero or greater")
        print_json({"place": config.place, "path": str(memory.path), **memory.snapshot(args.turns)})
        return
    text = memory.context()
    print(text or f"Nothing said in {config.place} yet: talk with the pet in '{cli_name()} live'.")
    print(f"Place: {config.place} ({memory.path})")


def cmd_talk_clear(config: Config, args: argparse.Namespace) -> None:
    if not args.yes:
        raise ConfigError("talk clear erases what was said in this place and its summary; confirm with: talk clear --yes")
    memory = TalkMemory.of(config)
    print_json({"place": config.place, "lines_removed": memory.clear()})


def register(sub: Any) -> None:
    talk_p = sub.add_parser(
        "talk",
        help="The conversation memory of a place: what was said, its summary and the current topic.",
        description=(
            "The conversation memory of the place of --camera: every line said in conversations there, a rolling "
            "summary and the current topic (places/<place>/memory.db in the bridge home). Each new conversation in the "
            "place starts with it."
        ),
    )
    actions = talk_p.add_subparsers(dest="talk_command", required=True, metavar="<action>")
    show_p = command(actions, "show", "Show what the next conversation will remember.", cmd_talk_show)
    show_p.add_argument("--json", action="store_true", help="Print the stored state and the latest lines as JSON.")
    show_p.add_argument("--turns", type=int, default=SHOW_TURNS, help=f"Lines to print with --json (default {SHOW_TURNS}).")
    clear_p = command(actions, "clear", "Erase the conversation memory of this place.", cmd_talk_clear)
    clear_p.add_argument("--yes", action="store_true", help="Confirm erasing it.")
