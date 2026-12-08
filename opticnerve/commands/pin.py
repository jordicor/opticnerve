"""The owner's spoken PIN (pin.py): set it, see its state, unlock it after too many wrong tries, remove it."""

from __future__ import annotations

import argparse
import getpass
import re
import sys
from typing import Any

from .. import paths, pin, pinpad
from ..config import Config
from ..errors import ConfigError
from ..launcher import cli_name
from ..proc import print_json
from ..secret_store import read_secret_file
from .common import command


def read_new_pin(args: argparse.Namespace) -> str:
    """The new PIN, from a file a human wrote or typed hidden twice; only its digits, MIN to MAX of them."""
    if args.file:
        raw = read_secret_file(paths.resolve_cwd_path(args.file), "--file")
    else:
        if sys.stdin is None or not sys.stdin.isatty():
            raise ConfigError(
                "pin set reads the PIN hidden from a terminal. AI agents and scripts: --file <a file a human wrote>"
            )
        raw = getpass.getpass(f"New PIN ({pin.MIN_DIGITS} to {pin.MAX_DIGITS} digits, typed hidden): ").strip()
        if getpass.getpass("The same PIN again: ").strip() != raw:
            raise ConfigError("The two PINs differ; nothing was saved")
    if not re.fullmatch(r"[0-9]+", raw):
        raise ConfigError(f"A PIN is {pin.MIN_DIGITS} to {pin.MAX_DIGITS} digits, and nothing else")
    return pin.parse_pin(raw)


def cmd_pin_set(args: argparse.Namespace) -> None:
    print_json(pin.set_pin(read_new_pin(args)))


def cmd_pin_status(args: argparse.Namespace) -> None:
    print_json(pin.status())


def cmd_pin_pad(config: Config, args: argparse.Namespace) -> None:
    """Try the PIN on the keypad window, as in a conversation: each try counts, like one said."""
    from ..personas import active_persona, pet_name

    if not pin.current():
        raise ConfigError(f"No PIN is set. Set one with: {cli_name()} pin set")
    if not pinpad.available():
        raise ConfigError("This computer cannot show the keypad: it needs Tk (tkinter) and, on Linux, a display")
    pad = pinpad.PinPad(
        lambda digits: pin.verify(digits),
        language=config.language,
        title=f"{pet_name(config, active_persona(config))} · PIN",
        purpose="test",
    )
    pad.open()
    try:
        # The window closes itself after PAD_SECONDS; one that hangs is not waited for much longer.
        pad.wait(pinpad.PAD_SECONDS + pinpad.READY_SECONDS)
    finally:
        pad.close()
    if pad.error is not None:
        raise pad.error
    print_json({"tries": pad.results})


def cmd_pin_unlock(args: argparse.Namespace) -> None:
    print_json(pin.unlock())


def cmd_pin_clear(args: argparse.Namespace) -> None:
    if not args.yes:
        raise ConfigError(
            f"Removing the PIN leaves your other places to your face alone. Confirm with: {cli_name()} pin clear --yes"
        )
    print_json(pin.clear_pin())


def register(sub: Any) -> None:
    group = sub.add_parser(
        "pin",
        help="Your spoken PIN: what the pet asks before showing you another place or every camera of this one.",
        description=(
            "With a PIN set, the pet asks you to say it, once per conversation, before look_everywhere (every camera "
            "of this place) and look_at_place (seeing or turning the cameras of your other places): a face can be a "
            "photo or a video. Only its salted hash is kept, in the secret store (OPTICNERVE_OWNER_PIN). Whoever is in the "
            f"room hears it, and so does the voice provider. After {pin.TRIES_BEFORE_PAUSE} wrong tries in a row it "
            f"pauses for {pin.PAUSE_MINUTES} minutes; after {pin.TRIES_BEFORE_LOCK} it is locked until 'pin unlock'."
        ),
    )
    actions = group.add_subparsers(dest="pin_action", required=True, metavar="<action>")
    set_p = command(actions, "set", "Set or change the PIN, typed hidden twice (or read from a file).", cmd_pin_set, False)
    set_p.add_argument("--file", default=None, help="UTF-8 text file a human wrote that holds only the PIN.")
    command(
        actions, "status", "Whether a PIN is set, the wrong tries and any pause or lock (never the PIN).", cmd_pin_status, False
    )
    command(actions, "pad", "Open the PIN keypad and try your PIN on it; each try counts, like one said.", cmd_pin_pad)
    command(actions, "unlock", "Forget the wrong tries: the PIN works again after a pause or a lock.", cmd_pin_unlock, False)
    clear_p = command(actions, "clear", "Remove the PIN: your face alone opens your other places again.", cmd_pin_clear, False)
    clear_p.add_argument("--yes", action="store_true", help="Confirm.")
