"""MCP: run the stdio server and print how to register it in an MCP client (needs the mcp extra)."""

from __future__ import annotations

import argparse
import os
from typing import Any, List

from .. import paths
from ..config import Config
from ..mcp_server import MCP_CLIENTS, SERVER_NAME, client_registration, serve_stdio, server_launch_command
from .common import command

CLIENT_HEADINGS = {
    "claude-code": "# Claude Code: run this command",
    "codex": "# Codex: run this command",
    "grok-build": "# Grok Build: run this command",
    "claude-desktop": "# Claude Desktop: merge into claude_desktop_config.json (Settings > Developer > Edit Config)",
}


def cmd_mcp(config: Config, args: argparse.Namespace) -> None:
    serve_stdio(config, args.dry_run)


def forwarded_global_args(args: argparse.Namespace) -> List[str]:
    """Global options of this invocation that the registered server must also get."""
    forwarded: List[str] = []
    # MCP clients do not inherit the shell environment, so an explicit home is passed on as --home.
    if args.home or os.getenv(paths.HOME_ENV, "").strip():
        forwarded.extend(["--home", str(paths.home())])
    for flag, value in (
        ("--camera", args.camera),
        ("--persona", args.persona),
        ("--language", args.language),
        ("--speech", args.speech),
    ):
        if value:
            forwarded.extend([flag, value])
    return forwarded


def cmd_mcp_config(args: argparse.Namespace) -> None:
    # A product's own package launches the server, so its profile (persona, instructions) comes with it.
    module = "opticnerve" if args.product is None else args.product.name
    launch = server_launch_command(forwarded_global_args(args), args.dry_run, module)
    if args.client:
        print(client_registration(args.client, args.name, launch))
        return
    sections = [f"{CLIENT_HEADINGS[client]}\n{client_registration(client, args.name, launch)}" for client in MCP_CLIENTS]
    print("\n\n".join(sections))


def register(sub: Any) -> None:
    mcp_p = command(
        sub,
        "mcp",
        "Run the MCP server over stdio, so an MCP client (Claude Code, Claude Desktop, Codex, Cursor) uses the camera as its body.",
        cmd_mcp,
    )
    mcp_p.add_argument("--dry-run", action="store_true", help="Physical tools only report what they would do.")

    config_p = command(
        sub,
        "mcp-config",
        "Print the command or JSON snippet that registers the MCP server in an MCP client.",
        cmd_mcp_config,
        needs_config=False,
    )
    config_p.add_argument("--client", choices=list(MCP_CLIENTS), default=None, help="Only this client. Defaults to all of them.")
    config_p.add_argument("--name", default=SERVER_NAME, help=f"Server name in the client. Defaults to {SERVER_NAME}.")
    config_p.add_argument("--dry-run", action="store_true", help="Register the server in dry-run mode.")
