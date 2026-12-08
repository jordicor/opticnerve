"""First-run setup wizard and LAN camera discovery."""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

from ..config import LANGUAGES
from ..discovery import DEFAULT_TIMEOUT_SECONDS, MAX_TIMEOUT_SECONDS, describe_device, discover
from ..launcher import cli_name
from ..proc import print_json
from ..secret_store import STORES
from ..setup_wizard import run_setup
from .common import command


def cmd_setup(args: argparse.Namespace) -> int:
    return run_setup(args, product=args.product)


def format_discovery(result: Dict[str, Any], timeout: float) -> str:
    devices = result["devices"]
    lines: List[str] = []
    if devices:
        lines.append(f"Found {len(devices)} ONVIF device(s) in {timeout:g} s:")
        lines.extend(f"  {describe_device(device)}" for device in devices)
        lines.append(f"Next: {cli_name()} setup")
    else:
        lines.extend(
            [
                f"No ONVIF camera answered within {timeout:g} s.",
                "  - Find the camera's IP in the Tapo app (your camera -> Settings -> Device Info) or in your router.",
                "  - Wi-Fi client isolation, a VPN or a firewall can block discovery "
                "(Windows may ask to allow Python on private networks).",
                "  - On a computer with several network adapters, pass --interface <this computer's LAN IP>.",
            ]
        )
    if result["ignored"]:
        lines.append(f"Ignored {len(result['ignored'])} answer(s) that were not ONVIF cameras (details: --json).")
    return "\n".join(lines)


def cmd_discover(args: argparse.Namespace) -> None:
    result = discover(args.timeout, args.interface)
    if args.json:
        print_json(result)
    else:
        print(format_discovery(result, args.timeout))


def register(sub: Any) -> None:
    setup_p = command(
        sub,
        "setup",
        "First-run wizard: find the camera, save its credentials in the bridge home and test the connection.",
        cmd_setup,
        needs_config=False,
    )
    setup_p.add_argument(
        "--non-interactive",
        action="store_true",
        help="For AI agents and scripts: no prompts; answers come from flags and secrets from files a human wrote.",
    )
    setup_p.add_argument("--host", default=None, help=f"Camera IP address or hostname (find it with: {cli_name()} discover).")
    setup_p.add_argument(
        "--user",
        default=None,
        help="Camera Account username (Tapo app -> camera -> Settings -> Advanced Settings -> Camera Account).",
    )
    setup_p.add_argument("--password-file", default=None, help="File that holds the Camera Account password.")
    setup_p.add_argument(
        "--cloud-password-file",
        default=None,
        help="Optional file that holds your TP-Link account password, needed for the camera speaker.",
    )
    setup_p.add_argument(
        "--language",
        dest="setup_language",
        choices=list(LANGUAGES),
        default=None,
        help="Pet language. Defaults to the current OPTICNERVE_LANGUAGE, then en.",
    )
    setup_p.add_argument(
        "--persona",
        dest="setup_persona",
        default=None,
        help="Persona pack (kawaii, buddy, serious, ...). Defaults to OPTICNERVE_PERSONA, then the product default (kawaii for Opticnerve).",
    )
    setup_p.add_argument("--pet-name", default=None, help="Your pet's name. Empty uses the product or persona default name.")
    setup_p.add_argument(
        "--secret-store",
        choices=list(STORES),
        default=None,
        help=(
            "Where the passwords are kept: file (the .env in the bridge home) or keyring (this computer's own "
            "password store). Defaults to the current OPTICNERVE_SECRET_STORE, then file."
        ),
    )
    setup_p.add_argument("--no-test", action="store_true", help="Skip the RTSP and ONVIF connection test.")
    setup_p.add_argument(
        "--hearing",
        action="store_true",
        help="Set up speech recognition only. With --non-interactive, install and test the recommended local model.",
    )

    discover_p = command(
        sub,
        "discover",
        "Find ONVIF cameras on the local network (WS-Discovery multicast probe).",
        cmd_discover,
        needs_config=False,
    )
    discover_p.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Seconds to wait for answers, up to {MAX_TIMEOUT_SECONDS:g} (default {DEFAULT_TIMEOUT_SECONDS:g}).",
    )
    discover_p.add_argument("--interface", default=None, help="IPv4 address of this computer's LAN adapter to probe from.")
    discover_p.add_argument("--json", action="store_true", help="Print devices and ignored answers as JSON.")
