"""Diagnosis: offline checks by default, network checks with --live."""

from __future__ import annotations

import argparse
from typing import Any

from ..doctor import format_report, run_doctor
from ..proc import print_json
from .common import command


def cmd_doctor(args: argparse.Namespace) -> int:
    # cli imports every command module, so its config loader can only be imported at call time.
    from ..cli import load_config

    # The configuration is loaded inside the report: a broken .env is a finding, not a crash.
    report = run_doctor(lambda: load_config(args), live=args.live)
    if args.json:
        print_json(report)
    else:
        print(format_report(report, args.live))
    return 1 if report["summary"]["fail"] else 0


def register(sub: Any) -> None:
    doctor_p = command(
        sub,
        "doctor",
        "Check this computer and the configuration (and with --live the camera and services); prints the fix for each problem.",
        cmd_doctor,
        needs_config=False,
    )
    doctor_p.add_argument(
        "--live",
        action="store_true",
        help="Also test the camera (RTSP, ONVIF), go2rtc, ElevenLabs, Ollama and the STT server over the network.",
    )
    doctor_p.add_argument("--json", action="store_true", help="Print the report as JSON (for agents).")
