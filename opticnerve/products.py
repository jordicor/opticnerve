"""Small product profiles; devices, tools and runtime remain in Opticnerve."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__
from .config import validate_elevenlabs_voice_ids
from .errors import ConfigError

ENTRY_COMMANDS = {"recording": "companion", "home": "live"}
# The colors a product gives its home panel (opticnerve/panel): the accent and the ink drawn on it.
PANEL_THEME_KEYS = {"accent", "accent_ink"}
HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")


@dataclass(frozen=True)
class ProductProfile:
    name: str
    version: str
    engine_version: str
    description: str
    toolset: str
    persona: str
    default_name: str
    instructions: dict[str, str]
    # The guide its AI looks up (companion/app_help.py): a folder of articles, named relative to the profile file.
    help: Path | None = None
    # The languages of the app's screens, as English names with English first; given with help, which mentions them.
    app_languages: tuple[str, ...] = ()
    elevenlabs_voice_ids: dict[str, str] = field(default_factory=dict)
    # A home product with its own panel: {"theme": {"accent": "#rrggbb", "accent_ink": "#rrggbb"}}.
    # Its start command serves the panel (live --panel) unless told not to.
    panel: dict[str, dict[str, str]] | None = None

    @property
    def entry_command(self) -> str:
        return ENTRY_COMMANDS[self.toolset]

    @classmethod
    def load(cls, path: Path) -> ProductProfile:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["elevenlabs_voice_ids"] = validate_elevenlabs_voice_ids(
            data.get("elevenlabs_voice_ids", {}), f"Invalid product profile: {path}: elevenlabs_voice_ids"
        )
        if data.get("help") is not None:
            if not isinstance(data["help"], str) or not data["help"].strip():
                raise ConfigError(f"Invalid product profile: {path}: help names a folder beside it")
            data["help"] = path.parent / data["help"]
        languages = data.get("app_languages", [])
        if (data.get("help") is None) != (not languages) or not isinstance(languages, list):
            raise ConfigError(f"Invalid product profile: {path}: app_languages lists the app's languages, given with help")
        if languages:
            if (
                not all(isinstance(name, str) and name.strip() for name in languages)
                or languages[0] != "English"
                or len(set(languages)) != len(languages)
            ):
                raise ConfigError(f"Invalid product profile: {path}: app_languages are distinct names, English first")
            data["app_languages"] = tuple(languages)
        panel = data.get("panel")
        if panel is not None:
            theme = panel.get("theme") if isinstance(panel, dict) and set(panel) == {"theme"} else None
            if (
                not isinstance(theme, dict)
                or set(theme) != PANEL_THEME_KEYS
                or not all(isinstance(value, str) and HEX_COLOR.fullmatch(value) for value in theme.values())
            ):
                raise ConfigError(
                    f"Invalid product profile: {path}: panel has only a theme: accent and accent_ink as #rrggbb colors"
                )
            if data["toolset"] != "home":
                raise ConfigError(f"Invalid product profile: {path}: only a home product has a panel")
        profile = cls(**data)
        if profile.help is not None and not profile.help.is_dir():
            raise ConfigError(f"{profile.name}'s help folder is missing: {profile.help}. Reinstall the product.")
        if profile.engine_version != __version__:
            raise ConfigError(
                f"{profile.name} {profile.version} requires Opticnerve {profile.engine_version}; "
                f"installed engine is {__version__}. Reinstall the matching product release."
            )
        if profile.toolset not in ENTRY_COMMANDS or set(profile.instructions) != {"en", "es"}:
            raise ConfigError(f"Invalid product profile: {path}")
        return profile


def run(profile_path: Path, argv=None, *, container: bool = False) -> int:
    """A product's entry point; ``container`` for one run inside a container image (opticnerve.container)."""
    from . import cli
    from . import container as in_container

    try:
        profile = ProductProfile.load(profile_path)
    except ConfigError as error:
        print(f"config error: {error}", file=sys.stderr)
        return 2
    return in_container.main(profile, argv) if container else cli.main(argv, product=profile)
