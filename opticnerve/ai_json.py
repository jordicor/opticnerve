"""Parse model replies with one repair policy; consumers still validate their own fields."""

from typing import Any

from ai_json_cleanroom import validate_loose_json


def parse_ai_json(raw: str) -> Any:
    if not isinstance(raw, str):
        raise ValueError("The AI response must be text")
    result = validate_loose_json(raw)
    if not result.json_valid:
        if result.likely_truncated:
            raise ValueError("The AI response contains truncated JSON")
        codes = ", ".join(sorted({issue.code.value for issue in result.errors}))
        raise ValueError(f"The AI response contains invalid JSON ({codes})")
    span = result.info.get("extraction", {}).get("span")
    if span is not None:
        outside = raw[: span[0]] + raw[span[1] :]
        if any(char in outside for char in "{}[]"):
            raise ValueError("The AI response must contain exactly one JSON value")
    constants = result.info.get("repair", {}).get("counts", {}).get("replace_constants", {})
    if constants.get("nans_infinities", 0):
        raise ValueError("The AI response contains a non-finite number")
    return result.data
