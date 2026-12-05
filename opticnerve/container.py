"""A product run inside a container: nothing else starts the go2rtc relay there, so a session starts it first.

Startup uses the same argument parser and configuration as the CLI.
"""

import os
import sys
import traceback

from . import cli, go2rtc_manager, paths
from .errors import ConfigError
from .products import ProductProfile
from .security import mask_secret

# Commands that stream from the camera and play through its speaker, so they need the relay.
SESSION_COMMANDS = {"live", "realtime"}


def main(profile: ProductProfile, argv=None) -> int:
    if os.name == "posix":
        os.umask(0o077)
    argv = list(sys.argv[1:] if argv is None else argv)
    config = None
    args = None
    try:
        args = cli.build_parser(profile).parse_args(argv)
        if args.command in SESSION_COMMANDS:
            paths.set_home(args.home)
            config = cli.load_config(args)
            if not config.go2rtc_bin:
                go2rtc_manager.install(config)
            go2rtc_manager.start(config)
    except Exception as error:
        detail = "".join(traceback.format_exception(error)) if args is not None and args.debug else str(error)
        print(mask_secret(detail, config.secret_values() if config else []), file=sys.stderr)
        return 2 if isinstance(error, ConfigError) else 1
    return cli.main(argv, product=profile)
