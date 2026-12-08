"""The command that runs this program as its user types it: what a message tells them to run next.

'opticnerve', a product's own command, or in a product's container the compose command that runs it.
The CLI sets it once, before any message is made (cli.main)."""

from __future__ import annotations

DEFAULT = "opticnerve"

_command = DEFAULT


def use(command: str) -> None:
    global _command
    _command = command


def cli_name() -> str:
    return _command
