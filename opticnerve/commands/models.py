"""'models': the pinned model files of the pet's local perception (list, fetch)."""

from __future__ import annotations

import argparse
from typing import Any

from ..models import MODELS, fetch_models, model_status, models_dir
from ..proc import print_json
from .common import command


def cmd_models_list(args: argparse.Namespace) -> None:
    print_json({"dir": str(models_dir()), "models": [model_status(name) for name in sorted(MODELS)]})


def cmd_models_fetch(args: argparse.Namespace) -> None:
    print_json({"dir": str(models_dir()), "models": fetch_models(args.names)})


def register(sub: Any) -> None:
    models_p = sub.add_parser(
        "models",
        help="Model files for local perception (face detection): list them or download the missing ones.",
        description=(
            "Model files for local perception, kept in the bridge home and pinned by SHA-256. 'fetch' downloads "
            "the missing ones from their official source and checks them; nothing is downloaded while the pet runs."
        ),
    )
    actions = models_p.add_subparsers(dest="models_command", required=True, metavar="<action>")
    command(actions, "list", "Show each model, its license and whether it is installed.", cmd_models_list, needs_config=False)
    fetch_p = command(actions, "fetch", "Download and check the missing models.", cmd_models_fetch, needs_config=False)
    fetch_p.add_argument("names", nargs="*", help=f"Models to fetch: {', '.join(sorted(MODELS))} (default: all).")
