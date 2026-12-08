"""A product run inside a container: nothing else runs the go2rtc relay there, so a command that plays through
the camera speaker starts it first and stops it when it ends.

Startup uses the same argument parser and configuration as the CLI.
"""

import argparse
import os
import sys
import traceback

from . import cli, go2rtc_manager, paths, speaker
from .errors import ConfigError
from .products import ProductProfile
from .security import mask_secret

# Commands that play through the camera speaker without a --speaker-stream option.
ALSO_SPEAKING = {"mcp", "probe-echo", "probe-latency"}
# With --speaker-stream, but nothing plays in a container that just started: nothing to stop.
NOTHING_TO_PLAY = {"stop-audio"}
# Commands that return once go2rtc starts their clip: they wait for it to play out before the relay stops.
ONE_SHOT = {"say", "sound", "babble", "phrase", "send-audio", "play-music", "heard"}


def plays_through_camera(args: argparse.Namespace) -> bool:
    """Whether the command plays through the camera speaker and will this run: not with --mute, this
    computer's speaker (--local-audio), a --dry-run or --no-send."""
    if args.command in NOTHING_TO_PLAY or not (hasattr(args, "speaker_stream") or args.command in ALSO_SPEAKING):
        return False
    return not any(getattr(args, flag, False) for flag in ("mute", "local_audio", "dry_run", "no_send"))


def compose_command(profile: ProductProfile) -> str:
    """What the user types to run one command in the product's container (its compose service has its name)."""
    return f"docker compose run --rm {profile.name}"


def main(profile: ProductProfile, argv=None) -> int:
    if os.name == "posix":
        os.umask(0o077)
    argv = list(sys.argv[1:] if argv is None else argv)
    config = None
    args = None
    relay = False
    try:
        args = cli.build_parser(profile).parse_args(argv)
        if plays_through_camera(args):
            paths.set_home(args.home)
            config = cli.load_config(args)
            if not config.go2rtc_bin:
                go2rtc_manager.install(config)
            go2rtc_manager.start(config)
            relay = True
            if args.command in ONE_SHOT:
                speaker.wait_for_playback()
        return cli.main(argv, product=profile, command=compose_command(profile))
    except Exception as error:
        detail = "".join(traceback.format_exception(error)) if args is not None and args.debug else str(error)
        print(mask_secret(detail, config.secret_values() if config else []), file=sys.stderr)
        return 2 if isinstance(error, ConfigError) else 1
    finally:
        if relay:
            go2rtc_manager.stop(config)
