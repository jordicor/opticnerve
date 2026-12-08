"""Pair a family browser or revoke it from the bridge computer."""

from __future__ import annotations

import sys

from .. import people
from ..errors import ConfigError
from ..launcher import cli_name
from ..panel import devices, tls
from ..panel.control import PanelError
from ..proc import print_json
from .common import command


def cmd_pair(config, args):
    origin = "https://" + tls.authority(tls.address(), tls.port())
    if args.owner:
        person = people.panel_owner(args.owner, config.now())
    else:
        name = args.person
        if name is None:
            available = [p for p in people.load_people() if p.at_home(config.place)]
            if not available:
                raise ConfigError(f"Create the first owner with: {cli_name()} panel pair --owner NAME")
            if not sys.stdin.isatty():
                raise ConfigError(f"Name the enrolled person: {cli_name()} panel pair --person NAME")
            print("Enrolled here: " + ", ".join(p.name for p in available))
            name = input("Whose device is this? ").strip()
        person = people.find_person(name)
    try:
        code, _ = devices.invite(person.id, args.label, config.place)
    except PanelError as exc:
        raise ConfigError(exc.message) from exc
    url = f"{origin}/pair#{code}"
    devices.qr_code(url).print_ascii(invert=True)
    print(f"Open {url}\nPairing code: {code} (valid once, for ten minutes).")


def cmd_devices(config, args):
    print_json(devices.list_devices(config.place, zone=config.time_zone))


def cmd_revoke(config, args):
    try:
        devices.revoke(args.device_id, config.place)
    except PanelError as exc:
        raise ConfigError(exc.message) from exc
    print_json({"revoked": args.device_id})


def register(sub):
    group = sub.add_parser("panel", help="Pair and manage browsers for this place's local home panel.")
    actions = group.add_subparsers(dest="panel_command", required=True)
    pair = command(actions, "pair", "Show a one-use link, code and QR for a family device.", cmd_pair)
    person = pair.add_mutually_exclusive_group()
    person.add_argument("--person", help="Name or ID of an enrolled person.")
    person.add_argument("--owner", help="Owner's name. Create the first owner without a face if needed.")
    pair.add_argument("--label", default="Browser", help="A name for this device.")
    command(actions, "devices", "List paired devices.", cmd_devices)
    revoke = command(actions, "revoke", "Immediately revoke a device's access.", cmd_revoke)
    revoke.add_argument("device_id", metavar="ID")
