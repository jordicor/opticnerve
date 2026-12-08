"""Alerts while away: short texts to the owner's Telegram chat when the house needs them.

The owner turns them on from the home panel: a bot token (the secret TELEGRAM_BOT_TOKEN), the chat that sent the
bot a one-time code, the kinds to send and when. Only text leaves the computer, never pictures, and about people
no more than "someone I don't know is in the living room".
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import threading
import time
from contextlib import contextmanager
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from . import secret_store, store
from .config import Config
from .errors import ConfigError
from .files import exclusive_lock, write_atomic
from .panel.control import PanelError
from .security import mask_secret

KINDS = ("stranger", "noise", "light")
TOKEN = "TELEGRAM_BOT_TOKEN"
LINK_SECONDS = 600
INTERVAL_SECONDS = 600
LOG = logging.getLogger(__name__)
MESSAGES = {
    "en": {"linked": "Your home alerts are connected.", "test": "This is a test of your home alerts."},
    "es": {"linked": "Ya recibirás aquí los avisos de casa.", "test": "Este es un aviso de prueba de casa."},
}


def _path(place):
    return store.place_path(place).with_name("alerts.json")


def _read(place):
    if not _path(place).is_file():
        return {}
    with _edit(place) as state:
        return state


@contextmanager
def _edit(place):
    path = _path(place)
    path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(path.with_suffix(".lock"), 5, lambda: PanelError("busy", "Alerts are being changed.")):
        original = path.read_bytes() if path.exists() else b"{}"
        state = json.loads(original)
        yield state
        saved = json.dumps(state, ensure_ascii=False).encode()
        if saved != original:
            write_atomic(path, saved)


def settings(place):
    state = _read(place)
    return {
        "chat": state.get("chat"),
        "kinds": {kind: state.get("kinds", {}).get(kind, True) for kind in KINDS},
        "last_error": state.get("last_error"),
    }


def set_kinds(place, kinds):
    with _edit(place) as state:
        state.setdefault("kinds", {}).update(kinds)


def _token():
    try:
        token = secret_store.stored(TOKEN) or os.getenv(TOKEN, "")
    except (OSError, ConfigError, RuntimeError):
        raise PanelError("unavailable", "Could not open the Telegram bot token.") from None
    if not token:
        raise PanelError("unavailable", "Add the Telegram bot token in Settings.")
    return token


def _telegram(token, method, **params):
    request = Request(
        f"https://api.telegram.org/bot{quote(token, safe=':')}/{method}",
        data=json.dumps(params).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=4) as response:
            result = json.load(response)
        if isinstance(result, dict) and result.get("ok") and "result" in result:
            return result["result"]
        status = result.get("error_code") if isinstance(result, dict) else None
    except HTTPError as exc:
        status = exc.code
        exc.close()
    except (OSError, ValueError, HTTPException):
        status = None
    reason = {
        401: "Check the Telegram bot token.",
        404: "Check the Telegram bot token.",
        403: "Allow messages from the bot in Telegram.",
        409: "Another service is receiving this bot's messages.",
        429: "Telegram is busy. Try again later.",
    }.get(status, "Telegram did not complete the request.")
    raise PanelError("unavailable", mask_secret(reason, [token]))


def link(place):
    bot = _telegram(_token(), "getMe")
    if not bot.get("username"):
        raise PanelError("unavailable", "Telegram did not recognize this bot.")
    code = secrets.token_urlsafe(12)
    with _edit(place) as state:
        state["pending"] = {"hash": hashlib.sha256(code.encode()).hexdigest(), "expires": time.time() + LINK_SECONDS}
    return {"code": code, "bot": bot["username"]}


def _send(place, text, *, chat_id=None, kind=None):
    error = None
    # A relink or disabled switch takes effect between sends, including queued guardian alerts.
    with _edit(place) as state:
        linked = state.get("chat_id")
        if linked is None:
            raise PanelError("unavailable", "Link a Telegram chat first.")
        if chat_id is not None and linked != chat_id:
            if kind:
                return
            raise PanelError("busy", "The linked chat changed.")
        if kind and not state.get("kinds", {}).get(kind, True):
            return
        try:
            _telegram(_token(), "sendMessage", chat_id=linked, text=text)
        except PanelError as exc:
            error = exc
        state["last_error"] = error.message if error else None
    if error:
        raise error


def finish_link(place, language):
    pending = _read(place).get("pending")
    if not pending or pending["expires"] <= time.time():
        raise PanelError("not_found", "Get a new link code.")
    # Reading the bot's pending updates must not acknowledge or discard other chats' messages.
    updates = _telegram(_token(), "getUpdates", limit=100, timeout=0)
    for update in updates:
        message = update.get("message", {})
        chat = message.get("chat", {})
        text = message.get("text", "")
        if chat.get("type") != "private" or not text.startswith("/start "):
            continue
        if hashlib.sha256(text[7:].encode()).hexdigest() != pending["hash"]:
            continue
        with _edit(place) as state:
            if state.get("pending") != pending or pending["expires"] <= time.time():
                raise PanelError("not_found", "Get a new link code.")
            del state["pending"]
            state.update(chat_id=chat["id"], chat=chat["first_name"], linked_at=time.time())
        _send(place, MESSAGES[language]["linked"], chat_id=chat["id"])
        return settings(place)
    raise PanelError("not_found", "Send the link code in a private chat with the bot.")


def test_message(place, language):
    _send(place, MESSAGES[language]["test"])


def _due(state, kind):
    last = state.get("last_sent", {}).get(kind)
    return (
        state.get("chat_id") is not None
        and state.get("kinds", {}).get(kind, True)
        and (last is None or time.time() - last >= INTERVAL_SECONDS)
    )


def _deliver(place, kind, text, observed):
    try:
        with _edit(place) as state:
            if not _due(state, kind) or state["linked_at"] > observed:
                return
            chat_id = state["chat_id"]
            state.setdefault("last_sent", {})[kind] = time.time()
        _send(place, text, chat_id=chat_id, kind=kind)
    except PanelError as exc:
        LOG.warning("Telegram alert failed: %s", exc.message)
    except Exception:
        LOG.error("The guardian could not read or save its alert settings.")


def notify(config: Config, kind: str, text: str, guarding: bool) -> None:
    """Send ``text`` (already in the place's language) to the linked chat when the owner wants this ``kind``
    of alert now: alerts linked, the kind on, and ``guarding`` (the place is in Guardian, away included).
    Each kind goes at most once every few minutes. Returns at once: the
    message is sent on its own thread, and a failure is logged and kept for the panel (settings' alerts
    "last_error"), never raised into the caller."""
    if not guarding or kind not in KINDS:
        return
    try:
        if _path(config.place).is_file():
            threading.Thread(
                target=_deliver, args=(config.place, kind, text, time.time()), name="guardian-alert", daemon=True
            ).start()
    except Exception:
        LOG.error("The guardian could not start its alert.")
