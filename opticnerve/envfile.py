"""Read and update .env files without losing the user's comments, order or formatting.

Values are written so that python-dotenv (what ``Config.load`` uses) reads them back
unchanged: plain values stay bare, anything else is single-quoted with backslashes
and quotes escaped.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Dict, Iterable, List

from dotenv import dotenv_values
from dotenv.parser import parse_stream

from .errors import ConfigError
from .files import write_atomic

KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
BARE_VALUE_RE = re.compile(r"^[A-Za-z0-9_.,:/@%+-]*$")


def format_env_value(key: str, value: str) -> str:
    if any(char in value for char in "\r\n\0"):
        raise ConfigError(f"{key} cannot contain line breaks or NUL characters")
    if "${" in value:
        # python-dotenv expands ${NAME} even inside quotes and offers no escape for it.
        raise ConfigError(f"{key} cannot contain '${{': the .env loader would expand it as a variable")
    if BARE_VALUE_RE.fullmatch(value):
        return value
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def read_env_file(path: Path) -> Dict[str, str]:
    """Values of an .env file without variable expansion; a missing file has no values."""
    if not path.exists():
        return {}
    return {key: value or "" for key, value in dotenv_values(path, interpolate=False).items()}


def _read_untranslated(path: Path) -> str:
    with path.open(encoding="utf-8", newline="") as handle:
        return handle.read()


def update_env_file(path: Path, updates: Dict[str, str], new_file_header: str = "") -> Path:
    """Set keys in an .env file: existing keys are replaced in place, new ones appended.

    Every other line (comments, blank lines, unrelated keys) is kept byte for byte.
    ``new_file_header`` is written at the top only when the file does not exist yet.
    """
    for key in updates:
        if not KEY_RE.fullmatch(key):
            raise ConfigError(f"Invalid .env key: {key!r}")
    lines = {key: f"{key}={format_env_value(key, value)}" for key, value in updates.items()}

    original = _read_untranslated(path) if path.exists() else new_file_header
    newline = "\r\n" if "\r\n" in original else "\n"
    output: List[str] = []
    replaced = set()
    for binding in parse_stream(io.StringIO(original, newline="")):
        text = binding.original.string
        if binding.key in lines:
            ending = text[len(text.rstrip("\r\n")) :]
            output.append(lines[binding.key] + ending)
            replaced.add(binding.key)
        else:
            output.append(text)
    text = "".join(output)
    appended = [line for key, line in lines.items() if key not in replaced]
    if appended:
        if text and not text.endswith(("\n", "\r")):
            text += newline
        text += newline.join(appended) + newline

    # It holds passwords: private (0600 on POSIX) from the moment the file exists.
    write_atomic(path, text.encode("utf-8"))
    return path


def remove_env_keys(path: Path, keys: Iterable[str]) -> List[str]:
    """Take the lines that set ``keys`` out of an .env file; returns the keys it found.

    A removed line takes the blank lines right above it along; everything else is kept byte
    for byte. A missing file has nothing to remove.
    """
    if not path.exists():
        return []
    unwanted = set(keys)
    kept: List[str] = []
    removed: List[str] = []
    for binding in parse_stream(io.StringIO(_read_untranslated(path), newline="")):
        if binding.key in unwanted:
            removed.append(binding.key)
        else:
            kept.append(binding.original.string)
    if removed:
        write_atomic(path, "".join(kept).encode("utf-8"))
    return removed
