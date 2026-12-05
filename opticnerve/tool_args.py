"""Checks for the arguments a language model passes to a tool call.

Models send null, lists, strings of digits, NaN or a JSON string that is not an
object. Every brain turns a bad argument into a ConfigError, which it reports back to
the model as a tool error it can correct, instead of crashing the turn after earlier
tool calls already moved the head or spoke.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict

from .errors import ConfigError


def shown(value: Any) -> str:
    """A short JSON rendering of a model's value for an error message."""
    return json.dumps(value, ensure_ascii=False, default=str)[:60]


def object_arguments(raw: Any) -> Dict[str, Any]:
    """Tool-call arguments as a dict: an object, a JSON string holding one, or nothing (None, "")."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"the arguments are not valid JSON ({exc.msg})") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"the arguments must be a JSON object; got {shown(raw)}")
    return raw


def string_arg(args: Dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str):
        raise ConfigError(f"'{key}' must be a string; got {shown(value)}")
    return value


def number_arg(args: Dict[str, Any], key: str, default: float) -> float:
    """An optional number; null, booleans, strings, NaN and infinities are refused."""
    if key not in args:
        return default
    value = args[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"'{key}' must be a number; got {shown(value)}")
    try:
        number = float(value)
    except OverflowError:  # A JSON integer with hundreds of digits.
        raise ConfigError(f"'{key}' must be a number; got {shown(value)}") from None
    if not math.isfinite(number):
        raise ConfigError(f"'{key}' must be a number; got {shown(value)}")
    return number
