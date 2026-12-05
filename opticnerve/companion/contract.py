"""Version of the shared phone/browser/server contract, independent of DJI packets."""

import json
from importlib.resources import files

from .. import __version__
from ..errors import ConfigError

PROTOCOL_VERSION = json.loads(files("opticnerve.companion").joinpath("web", "contract.json").read_text())["protocol_version"]


def require_protocol(version) -> None:
    if type(version) is not int or version != PROTOCOL_VERSION:
        raise ConfigError(
            f"Protocol mismatch: client uses {version!r}; Opticnerve {__version__} requires protocol {PROTOCOL_VERSION}. "
            "Install matching app and server releases, then export a new pairing file."
        )
