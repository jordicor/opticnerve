"""Refuse HTTP request bodies over a size limit before they are read (plain ASGI, no dependencies).

FastAPI parses form bodies before the endpoint runs: Starlette's multipart parser reads
the whole upload and spools it to disk first, so a size check inside the endpoint comes
too late. BodySizeLimit decides from the declared Content-Length alone and answers
without reading the body: 411 when there is none (chunked uploads), 400 when it is not
a single plain number, 413 when it is over the limit. The server (uvicorn) frames the
body by that length, so a client cannot send more than it declared.
"""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable, Iterable, MutableMapping, Optional, Tuple

BODY_METHODS = frozenset({"POST", "PUT", "PATCH"})

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


def body_size_error(headers: Iterable[Tuple[bytes, bytes]], max_bytes: int) -> Optional[Tuple[int, str]]:
    """(HTTP status, detail) when a request with these ASGI headers must be refused, else None."""
    lengths = []
    for name, value in headers:
        lowered = name.lower()
        if lowered == b"transfer-encoding":
            return 411, "Send the upload with a Content-Length header; chunked uploads are not accepted"
        if lowered == b"content-length":
            lengths.append(value.strip())
    if not lengths:
        return 411, "Send the upload with a Content-Length header"
    if len(set(lengths)) != 1 or not lengths[0].isdigit():
        return 400, "Invalid Content-Length header"
    if int(lengths[0]) > max_bytes:
        return 413, f"Request body larger than {max_bytes} bytes"
    return None


class BodySizeLimit:
    """ASGI middleware: requests with a body (POST, PUT, PATCH) must declare at most ``max_bytes``."""

    def __init__(self, app: ASGIApp, max_bytes: int):
        if max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0; got {max_bytes}")
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] in BODY_METHODS:
            error = body_size_error(scope["headers"], self.max_bytes)
            if error is not None:
                await _refuse(send, *error)
                return
        await self.app(scope, receive, send)


async def _refuse(send: Send, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                # The unread body must not be parsed as the next request on this connection.
                (b"connection", b"close"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})
