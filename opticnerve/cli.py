"""Command-line entry point: opticnerve <command> [options]."""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import traceback
from typing import Iterable, Optional

from . import __version__, launcher, paths
from .commands import COMMAND_MODULES
from .config import LANGUAGES, SPEECH_MODES, Config
from .errors import ConfigError
from .products import ProductProfile
from .security import mask_secret


def build_parser(product: Optional[ProductProfile] = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=product.name if product else "opticnerve",
        description=product.description
        if product
        else "Connect cameras to AI: shared vision, voice, movement, memory and tools.",
    )
    parser.set_defaults(product=product)
    version = f"{product.version} (Opticnerve {__version__})" if product else __version__
    parser.add_argument("--version", action="version", version=f"%(prog)s {version}")
    parser.add_argument(
        "--home",
        default=None,
        help=f"Bridge home with .env, profiles and captures. Defaults to ${paths.HOME_ENV} or the per-user config folder.",
    )
    parser.add_argument("--camera", default=None, help="Camera profile from cameras.json; or set OPTICNERVE_CAMERA_PROFILE.")
    parser.add_argument("--persona", default=None, help="Persona pack for this run (overrides OPTICNERVE_PERSONA).")
    parser.add_argument(
        "--language", choices=list(LANGUAGES), default=None, help="Language for this run (overrides OPTICNERVE_LANGUAGE)."
    )
    parser.add_argument(
        "--speech", choices=list(SPEECH_MODES), default=None, help="babble or voice for this run (overrides OPTICNERVE_SPEECH)."
    )
    parser.add_argument("--debug", action="store_true", help="Show full tracebacks on errors.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    for module in COMMAND_MODULES:
        module.register(sub)
    if product:
        entry = sub.add_parser(
            "start",
            parents=[sub.choices[product.entry_command]],
            add_help=False,
            help=f"Start {product.name}'s {product.toolset} experience.",
        )
        entry.set_defaults(command=product.entry_command)
        parser.epilog = f"Start here: {product.name} start --help. All Opticnerve commands remain available."
    return parser


def load_config(args: argparse.Namespace) -> Config:
    config = Config.load(args.camera)
    overrides = {
        key: value
        for key, value in {"persona": args.persona, "language": args.language, "speech": args.speech}.items()
        if value is not None
    }
    return dataclasses.replace(config, **overrides) if overrides else config


def main(argv: Optional[Iterable[str]] = None, *, product: Optional[ProductProfile] = None, command: Optional[str] = None) -> int:
    """Run one command. ``command`` is what the user types to run this program, when it is not its own name
    (a product's container: its compose command); messages tell them to run that."""
    launcher.use(command or (product.name if product else launcher.DEFAULT))
    # Agents read our JSON through pipes; Windows would otherwise pick a legacy code page.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    if os.name == "posix":
        # The bridge home holds passwords, the house diary, conversations and captures: whatever
        # this run creates (go2rtc and ffmpeg included) is for this user alone.
        os.umask(0o077)
    parser = build_parser(product)
    args = parser.parse_args(argv)
    paths.set_home(args.home)
    config: Optional[Config] = None
    try:
        if args.needs_config:
            config = load_config(args)
            if product:
                config = dataclasses.replace(
                    config,
                    persona=config.persona if args.persona or os.getenv("OPTICNERVE_PERSONA", "").strip() else product.persona,
                    pet_name=config.pet_name or product.default_name,
                    product_instructions=product.instructions[config.language],
                    product_help="" if product.help is None else str(product.help),
                    product_app_languages=product.app_languages,
                    elevenlabs_voice_ids={
                        **(product.elevenlabs_voice_ids if not config.elevenlabs_voice_id else {}),
                        **config.elevenlabs_voice_ids,
                    },
                )
            exit_code = args.handler(config, args)
        else:
            exit_code = args.handler(args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        label, code = ("config error", 2) if isinstance(exc, ConfigError) else ("error", 1)
        # A provider or a library may quote a key or a password back in its message.
        secrets = config.secret_values() if config is not None else []
        detail = "".join(traceback.format_exception(exc)) if args.debug else f"{label}: {exc}"
        print(mask_secret(detail, secrets).rstrip(), file=sys.stderr)
        return code
    return int(exit_code or 0)
