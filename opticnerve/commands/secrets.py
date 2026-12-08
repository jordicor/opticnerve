"""Passwords and API keys: where they are kept, setting one, moving them all between stores."""

from __future__ import annotations

import argparse
import getpass
import sys
from typing import Any

from .. import paths, secret_store
from ..config import load_camera_profiles
from ..errors import ConfigError
from ..launcher import cli_name
from ..pin import PIN_SECRET
from ..proc import print_json
from ..secret_store import CAMERA_PASSWORD, SECRET_NAMES, STORES, profile_secret_name, read_secret_file
from .common import command


def entry_name(args: argparse.Namespace) -> str:
    """The store entry a command means: the secret itself, or a camera profile's own password with --camera."""
    secret_store.require_known(args.name)
    if args.name == PIN_SECRET:
        # Only its hash is kept, written by pin set; and removing it needs pin clear's confirmation.
        raise ConfigError(f"{PIN_SECRET} is the owner's PIN: use {cli_name()} pin set, or pin clear --yes")
    if not args.camera:
        return args.name
    if args.name != CAMERA_PASSWORD:
        raise ConfigError(f"--camera only goes with {CAMERA_PASSWORD}: every other secret is shared by all cameras")
    profiles = load_camera_profiles()
    if args.camera not in profiles:
        available = ", ".join(sorted(profiles)) or "(none)"
        raise ConfigError(f"Unknown camera profile: {args.camera}. Available: {available}")
    return profile_secret_name(args.camera)


def read_value(args: argparse.Namespace, entry: str) -> str:
    if args.file:
        return read_secret_file(paths.resolve_cwd_path(args.file), "--file")
    if sys.stdin is None or not sys.stdin.isatty():
        raise ConfigError(
            "secrets set reads the value hidden from a terminal. AI agents and scripts: --file <a file a human wrote>"
        )
    value = getpass.getpass(f"{entry} (typed hidden): ").strip()
    if not value:
        raise ConfigError(f"{entry} cannot be empty")
    return value


def cmd_show(args: argparse.Namespace) -> None:
    print_json(secret_store.locations())


def cmd_set(args: argparse.Namespace) -> None:
    entry = entry_name(args)
    store = secret_store.selected_store()
    secret_store.save(entry, read_value(args, entry), store)
    print_json({"saved": entry, "store": store})


def cmd_delete(args: argparse.Namespace) -> None:
    entry = entry_name(args)
    store = secret_store.selected_store()
    print_json({"deleted": secret_store.forget(entry, store), "name": entry, "store": store})


def cmd_move(args: argparse.Namespace) -> None:
    print_json(secret_store.move(args.to))


def register(sub: Any) -> None:
    group = sub.add_parser(
        "secrets",
        help="Passwords and API keys: where they are kept, set one, move them between stores.",
        description=(
            "The bridge keeps its passwords and API keys in one of two stores, chosen by OPTICNERVE_SECRET_STORE: "
            "'file' (the .env in the bridge home, plain text) or 'keyring' (this computer's own password store, "
            "tied to your user: Windows Credential Manager, macOS Keychain, a Linux desktop keyring). "
            "No command here prints a secret."
        ),
    )
    actions = group.add_subparsers(dest="secrets_action", required=True, metavar="<action>")
    names = ", ".join(SECRET_NAMES)

    command(
        actions, "show", "Show the store in use and where each secret is set (never its value).", cmd_show, needs_config=False
    )

    set_p = command(
        actions,
        "set",
        "Save one secret in the store in use; the value is typed hidden or read from a file.",
        cmd_set,
        needs_config=False,
    )
    set_p.add_argument("name", help=f"One of: {names}. With the global --camera NAME: that profile's own {CAMERA_PASSWORD}.")
    set_p.add_argument("--file", default=None, help="UTF-8 text file a human wrote that holds only the value.")

    delete_p = command(actions, "delete", "Remove one secret from the store in use.", cmd_delete, needs_config=False)
    delete_p.add_argument("name", help=f"One of: {names}.")

    move_p = command(
        actions,
        "move",
        "Move every secret of this bridge home into one store and take it out of the other "
        "(the lines in .env, the password files of camera profiles, the keyring entries).",
        cmd_move,
        needs_config=False,
    )
    move_p.add_argument("--to", required=True, choices=list(STORES), help="The store that keeps them from now on.")
