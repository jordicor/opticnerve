"""go2rtc, the camera speaker link: install the pinned release, run it in the background, inspect it."""

from __future__ import annotations

import argparse
from typing import Any

from ..config import Config
from ..go2rtc_manager import GO2RTC_VERSION, install, logs, start, status, stop
from ..proc import print_json
from ..speaker import write_go2rtc_config
from .common import command

MODES = ["auto", "rtsp", "tapo", "hybrid"]
OPTICNERVE_AUTH_MODES = ["plain", "raw", "account", "md5", "sha256"]


def cmd_install(config: Config, args: argparse.Namespace) -> None:
    print_json(install(config, args.force))


def cmd_start(config: Config, args: argparse.Namespace) -> None:
    print_json(start(config, args.mode, args.tapo_auth))


def cmd_stop(config: Config, args: argparse.Namespace) -> None:
    print_json(stop(config))


def cmd_status(config: Config, args: argparse.Namespace) -> None:
    print_json(status(config))


def cmd_logs(config: Config, args: argparse.Namespace) -> None:
    print(logs(config, args.lines))


def cmd_config(config: Config, args: argparse.Namespace) -> None:
    setup = write_go2rtc_config(config, args.mode, args.tapo_auth)
    print_json({"config": str(setup.path), "environment": sorted(setup.environment)})


def add_source_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="auto",
        help=(
            "Camera source: rtsp (video only), tapo (two-way audio, needs OPTICNERVE_CLOUD_PASSWORD or OPTICNERVE_GO2RTC_TAPO_URL) "
            "or hybrid (both). auto picks tapo when it is configured, else rtsp."
        ),
    )
    parser.add_argument(
        "--tapo-auth",
        choices=OPTICNERVE_AUTH_MODES,
        default=None,
        help="How the tapo:// source carries the cloud password. Defaults to OPTICNERVE_GO2RTC_TAPO_AUTH, then plain.",
    )


def register(sub: Any) -> None:
    group = sub.add_parser(
        "go2rtc",
        help="Manage go2rtc, which plays audio through the camera speaker.",
        description="Install, start, stop and inspect go2rtc, which plays audio through the camera speaker.",
    )
    actions = group.add_subparsers(dest="go2rtc_action", required=True, metavar="<action>")

    install_p = command(
        actions,
        "install",
        f"Download go2rtc {GO2RTC_VERSION} for this platform into the bridge home (SHA-256 verified).",
        cmd_install,
    )
    install_p.add_argument("--force", action="store_true", help="Reinstall even if the pinned version is already installed.")

    start_p = command(
        actions,
        "start",
        "Write go2rtc.yaml for every camera of the bridge home (the .env camera and each cameras.json profile, so they "
        "run at the same time) and run go2rtc in the background until its API answers. Restart it after adding a camera.",
        cmd_start,
    )
    add_source_args(start_p)

    command(actions, "stop", "Stop the go2rtc started by 'go2rtc start'.", cmd_stop)
    command(actions, "status", "Show the go2rtc binary, process, API and streams (credentials masked).", cmd_status)

    logs_p = command(actions, "logs", "Print the end of the go2rtc log (credentials masked).", cmd_logs)
    logs_p.add_argument("--lines", type=int, default=50, help="Number of lines from the end of the log.")

    config_p = command(
        actions,
        "config",
        "Only write go2rtc.yaml for every camera of the bridge home; print its path and the names of the environment "
        "variables it refers to for their passwords ('go2rtc start' sets them itself).",
        cmd_config,
    )
    add_source_args(config_p)
