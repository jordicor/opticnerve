from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

# Masks the whole userinfo part of any URL ("user:pass@" and also "pass@", which is
# how go2rtc's tapo:// plain auth embeds the cloud password). Everything up to the last
# "@" before the next whitespace goes: a hand-written source or old config can contain
# a password with "@", "/", "?" or "#". A URL with an "@"
# later in its path or query loses that part too, which is the safe side.
URL_CREDENTIALS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)\S*@")
URL_SECRET_QUERY_RE = re.compile(
    r"(?i)([?&](?:token|access_token|api_key|key|auth|password|secret|signature|sig|credential)=)[^&#\s]+"
)
AURVEK_TOKEN_TEXT_RE = re.compile(r"\bavd_[A-Za-z0-9_-]+\b")


def mask_secret(value: str, secrets: Iterable[str] = ()) -> str:
    masked = URL_CREDENTIALS_RE.sub(r"\1***@", value)
    masked = URL_SECRET_QUERY_RE.sub(r"\1***", masked)
    masked = AURVEK_TOKEN_TEXT_RE.sub("avd_***", masked)
    for secret in secrets:
        masked = masked.replace(secret, "***")
    return masked


def sanitize(data: Any) -> Any:
    if data is None or isinstance(data, (bool, int, float)):
        return data
    if isinstance(data, str):
        return mask_secret(data)
    if isinstance(data, list):
        return [sanitize(item) for item in data]
    if isinstance(data, tuple):
        return [sanitize(item) for item in data]
    if isinstance(data, dict):
        return {key: sanitize(value) for key, value in data.items()}
    if hasattr(data, "tag") and hasattr(data, "attrib"):
        children = [sanitize(child) for child in list(data)]
        text = (data.text or "").strip() if getattr(data, "text", None) else ""
        return {
            "tag": str(data.tag),
            "attributes": {str(key): sanitize(value) for key, value in dict(data.attrib).items()},
            "text": text or None,
            "children": children,
        }
    return mask_secret(str(data))
