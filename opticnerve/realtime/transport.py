"""One JSON-over-WebSocket connection to a realtime provider, shared by the adapters.

A reader task turns every server message into normalized RealtimeEvents (through the
adapter's ``_handle``) and puts them on one queue that ``events()`` drains; a final
None ends the iteration. If the provider closes the connection unexpectedly, a fatal
error event with the close code and reason comes first. Nothing reconnects on its own:
only an explicit resume() (Gemini session resumption) opens a new socket.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator, Dict, List, Optional

from ..security import mask_secret
from . import CONNECT_TIMEOUT_SECONDS, MAX_MESSAGE_BYTES, RealtimeEvent, require_websockets_connect, validate_ws_url


def _close_detail(exc: BaseException) -> str:
    frame = getattr(exc, "rcvd", None)
    if frame is None:
        return str(exc) or type(exc).__name__
    reason = f": {frame.reason}" if getattr(frame, "reason", "") else ""
    return f"code {frame.code}{reason}"


def decode_message(raw: Any) -> Dict[str, Any]:
    """Providers send JSON as text frames (OpenAI, xAI) or binary frames (Gemini)."""
    try:
        message = json.loads(raw)
    except ValueError as exc:
        raise RuntimeError(f"Realtime provider sent a message that is not JSON: {str(raw)[:200]!r}") from exc
    if not isinstance(message, dict):
        raise RuntimeError(f"Realtime provider sent a JSON message that is not an object: {str(raw)[:200]!r}")
    return message


class EventStream:
    """One queue for provider events from both control messages and media."""

    description = "realtime provider"
    delegated_utterance = None
    context_updates = False
    renewable = False
    session_deadline: Optional[float] = None

    def fresh(self):
        raise RuntimeError(f"{self.description} does not support fresh-session continuation")

    def renewal_ready(self) -> bool:
        return self._queue is not None and self._queue.empty()

    def discard_pending_images(self) -> int:
        # Most providers transmit pictures immediately.
        return 0

    def __init__(self):
        self._queue: Optional["asyncio.Queue[Optional[RealtimeEvent]]"] = None
        self._closing = False

    def _emit(self, event: Optional[RealtimeEvent]) -> None:
        assert self._queue is not None
        self._queue.put_nowait(event)

    async def events(self) -> AsyncIterator[RealtimeEvent]:
        if self._queue is None:
            raise RuntimeError(f"{self.description} is not connected")
        while True:
            event = await self._queue.get()
            if event is None:
                return
            yield event


class WebSocketAdapter(EventStream):
    """Connection plumbing; subclasses implement connect() and ``_handle``."""

    def __init__(self, url: str, headers: Dict[str, str]):
        super().__init__()
        self._url = validate_ws_url(url)
        self._headers = headers
        self._ws: Any = None
        self._reader: Optional["asyncio.Task[None]"] = None
        self._ready: Optional[asyncio.Event] = None
        self._replacing = False
        self._rotation_requested = False

    # --- for subclasses ----------------------------------------------------------------

    def _handle(self, message: Dict[str, Any]) -> List[RealtimeEvent]:
        raise NotImplementedError

    async def _after_handle(self) -> None:
        """Hook run by the reader after each message, for replies that must wait for one (deferred sends)."""

    async def _open(self, url: Optional[str] = None) -> None:
        connect = require_websockets_connect()
        from websockets.exceptions import InvalidStatus, WebSocketException

        if self._queue is None:
            self._queue = asyncio.Queue()
            self._ready = asyncio.Event()
        try:
            self._ws = await connect(
                url or self._url,
                additional_headers=self._headers,
                open_timeout=CONNECT_TIMEOUT_SECONDS,
                max_size=MAX_MESSAGE_BYTES,
            )
        except InvalidStatus as exc:
            status = getattr(exc.response, "status_code", "?")
            body = getattr(exc.response, "body", b"") or b""
            detail = mask_secret(body.decode("utf-8", errors="replace")[:300]) if isinstance(body, bytes) else ""
            hint = " Check the API key." if status in (401, 403) else ""
            raise RuntimeError(f"{self.description} refused the connection (HTTP {status}).{hint} {detail}".strip()) from exc
        except (OSError, TimeoutError, WebSocketException) as exc:
            raise RuntimeError(f"Could not connect to {self.description}: {mask_secret(str(exc)) or type(exc).__name__}") from exc

    async def _wait_ready(self) -> None:
        if self._ready is None:
            raise RuntimeError(f"{self.description} is not connected")
        if not self._ready.is_set():
            try:
                await asyncio.wait_for(self._ready.wait(), CONNECT_TIMEOUT_SECONDS)
            except TimeoutError as exc:
                raise RuntimeError(f"{self.description} did not come back within {CONNECT_TIMEOUT_SECONDS:g}s") from exc

    async def _send_json(self, message: Dict[str, Any]) -> None:
        """Send once the session is set up; waits while resume() replaces the socket, and sends on the new one what
        the old one closed under (resume clears ready before it closes it, then puts another in its place)."""
        from websockets.exceptions import ConnectionClosed

        while True:
            await self._wait_ready()
            ws = self._ws
            if ws is None:
                raise RuntimeError(f"{self.description} is not connected")
            try:
                await ws.send(json.dumps(message))
                return
            except ConnectionClosed as exc:
                await self._drain_rotation_notice(ws)
                if ws is self._ws and self._ready.is_set():
                    raise RuntimeError(f"{self.description} closed the connection ({_close_detail(exc)})") from exc

    async def _drain_rotation_notice(self, ws: Any) -> None:
        # The WebSocket may process Close before our reader sees the preceding Duplex rotation notice.
        if (
            getattr(self, "continuous", False)
            and ws is self._ws
            and ws.close_code == 1000
            and self._reader is not None
            and self._reader is not asyncio.current_task()
        ):
            await asyncio.shield(self._reader)

    async def _send_raw(self, message: Dict[str, Any]) -> None:
        """Send now (handshake messages, before the session is ready)."""
        from websockets.exceptions import ConnectionClosed

        if self._ws is None:
            raise RuntimeError(f"{self.description} is not connected")
        try:
            await self._ws.send(json.dumps(message))
        except ConnectionClosed as exc:
            raise RuntimeError(f"{self.description} closed the connection ({_close_detail(exc)})") from exc

    async def _recv_json(self, timeout: float = CONNECT_TIMEOUT_SECONDS) -> Dict[str, Any]:
        """Next message during a handshake, before the reader task runs."""
        from websockets.exceptions import ConnectionClosed

        try:
            raw = await asyncio.wait_for(self._ws.recv(), timeout)
        except ConnectionClosed as exc:
            raise RuntimeError(f"{self.description} closed the connection during setup ({_close_detail(exc)})") from exc
        except TimeoutError as exc:
            raise RuntimeError(f"{self.description} did not answer the session setup within {timeout:g}s") from exc
        return decode_message(raw)

    def _start_reader(self) -> None:
        """The handshake is over: start reading and let queued sends through."""
        assert self._ready is not None
        self._reader = asyncio.create_task(self._read_loop(self._ws))
        if not self._rotation_requested:
            self._ready.set()

    async def _replace_socket(self) -> None:
        """Close the current socket without ending events() (session resumption)."""
        self._replacing = True
        if self._ready is not None:
            self._ready.clear()
        try:
            if self._reader is not None:
                self._reader.cancel()
                await asyncio.gather(self._reader, return_exceptions=True)
                self._reader = None
            if self._ws is not None:
                await self._ws.close()
                self._ws = None
        finally:
            self._replacing = False

    # --- public ------------------------------------------------------------------------

    async def close(self) -> None:
        self._closing = True
        if self._reader is not None:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
            self._reader = None
        if self._ws is not None:
            await self._ws.close()
            self._ws = None
        if self._queue is not None:
            self._emit(None)

    # --- internals ---------------------------------------------------------------------

    async def _read_loop(self, ws: Any) -> None:
        from websockets.exceptions import ConnectionClosed, ConnectionClosedOK

        detail = "the connection ended"
        try:
            async for raw in ws:
                for event in self._handle(decode_message(raw)):
                    self._emit(event)
                await self._after_handle()
        except ConnectionClosedOK as exc:
            detail = _close_detail(exc)
        except ConnectionClosed as exc:
            detail = _close_detail(exc)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self._closing or self._replacing:
                return
            self._emit(RealtimeEvent(kind="error", message=f"{self.description}: {mask_secret(str(exc))}", fatal=True))
            self._emit(None)
            return
        if self._closing or self._replacing:
            return
        if self._rotation_requested and ws.close_code == 1000:
            return  # The announcement can reach the session after the old reader exits.
        self._emit(RealtimeEvent(kind="error", message=f"{self.description} closed the connection ({detail})", fatal=True))
        self._emit(None)
