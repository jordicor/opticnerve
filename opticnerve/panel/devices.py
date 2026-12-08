"""One-use invitations and paired browsers in this bridge home, shared with the CLI."""

from __future__ import annotations

import hashlib
import json
import secrets
import time
from collections import Counter
from contextlib import contextmanager
from datetime import datetime

from .. import paths, people
from ..errors import ConfigError
from ..files import exclusive_lock, write_atomic
from ..proc import uv_sync_hint
from .control import PanelError, Viewer

CODE_SECONDS = 600
MAX_TRIES = 5
UNLOCK_SECONDS = 300


def qr_code(url: str):
    try:
        from qrcode import QRCode
    except ImportError as exc:
        raise ConfigError(f"The panel needs qrcode. Install it with: {uv_sync_hint('panel')}") from exc
    qr = QRCode()
    qr.add_data(url)
    return qr


def qr_svg(url: str) -> bytes:
    qr = qr_code(url)
    from qrcode.image.svg import SvgPathFillImage

    return qr.make_image(image_factory=SvgPathFillImage).to_string()


class AccessError(Exception):
    def __init__(self, code: str, **details):
        super().__init__(code)
        self.code = code
        self.details = details


def timestamp(seconds: float, zone=None) -> str:
    return datetime.fromtimestamp(seconds, zone).astimezone(zone).isoformat(timespec="seconds")


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@contextmanager
def _state():
    folder = paths.home() / "panel"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / "devices.json"
    with exclusive_lock(folder / "devices.lock", 5, lambda: PanelError("busy", "Device management is busy.")):
        original = path.read_bytes() if path.exists() else None
        try:
            state = json.loads(original) if original is not None else {"devices": {}, "codes": {}, "attempts": {}}
            if not isinstance(state, dict) or not all(isinstance(state.get(k), dict) for k in ("devices", "codes", "attempts")):
                raise ValueError("Invalid device store")
        except (ValueError, UnicodeError) as exc:
            raise ConfigError(f"Cannot read paired devices from {path}. Restore the device file from your backup.") from exc
        yield state
        saved = json.dumps(state, ensure_ascii=False).encode("utf-8")
        if saved != original:
            write_atomic(path, saved)


def eligible(person_id: str, place: str) -> people.Person:
    person = people.person_by_id(person_id)
    if person is not None and person.at_home(place):
        return person
    raise PanelError("not_allowed", "This person does not belong to this place.")


def invite(person_id: str, label: str, place: str) -> tuple[str, float]:
    if not isinstance(label, str) or not label.strip() or len(label) > 80 or not label.isprintable():
        raise ConfigError("Give the device a short, printable label (1 to 80 characters).")
    code = secrets.token_urlsafe(12)
    now = time.time()
    with people.changing(), _state() as state:
        eligible(person_id, place)
        codes = state["codes"] = {key: item for key, item in state["codes"].items() if item["expires"] > now}
        codes[digest(code)] = {"person": person_id, "place": place, "label": label.strip(), "expires": now + CODE_SECONDS}
    return code, now + CODE_SECONDS


def valid_code(code: str, place: str) -> bool:
    with _state() as state:
        item = state["codes"].get(digest(code))
        return bool(item and item["place"] == place and item["expires"] > time.time())


def pair(code: str, client: str, place: str) -> tuple[str, dict, Viewer]:
    now = time.time()
    with _state() as state:
        attempts = state["attempts"] = {ip: row for ip, row in state["attempts"].items() if row["until"] > now}
        failed = attempts.get(client, {"count": 0, "until": now + CODE_SECONDS})
        if failed["count"] >= MAX_TRIES:
            raise PanelError("busy", "Too many pairing attempts. Wait ten minutes.")
        key = digest(code)
        item = state["codes"].get(key)
        if item and item["expires"] > now and item["place"] == place:
            person = eligible(item["person"], place)
            token = secrets.token_urlsafe(32)
            device = {
                "id": secrets.token_hex(8),
                "person": person.id,
                "place": place,
                "label": item["label"],
                "paired_at": now,
                "last_seen": now,
            }
            state["devices"][digest(token)] = device
            del state["codes"][key]
            attempts.pop(client, None)
            return token, device, Viewer(person.id, person.name, person.role)
        failed["count"] += 1
        attempts[client] = failed
    # Commit the failed attempt before reporting it to the browser.
    raise AccessError("not_paired")


def authenticate(token: str, place: str) -> tuple[dict, Viewer]:
    if not token:
        raise AccessError("not_paired")
    with _state() as state:
        device = state["devices"].get(digest(token))
        # A device opens only the place it was paired for, even when its person belongs to several.
        if device is None or device["place"] != place:
            raise AccessError("not_paired")
        person = eligible(device["person"], place)
        now = time.time()
        if now - device["last_seen"] >= 60:
            device["last_seen"] = now
        return device, Viewer(person.id, person.name, person.role)


def grant(token: str, pin_hash: str) -> float:
    until = time.time() + UNLOCK_SECONDS
    with _state() as state:
        device = state["devices"].get(digest(token))
        if device is None:
            raise AccessError("not_paired")
        device.update(pin_version=digest(pin_hash), unlocked_until=until)
    return until


def unlocked_until(device: dict, pin_hash: str) -> float | None:
    until = device.get("unlocked_until", 0)
    if pin_hash and until > time.time() and device.get("pin_version") == digest(pin_hash):
        return until
    return None


def list_devices(place: str, current: str = "", zone=None) -> list[dict]:
    at_home = {person.id: person.name for person in people.load_people() if person.at_home(place)}
    with _state() as state:
        return [
            {
                "id": row["id"],
                "person": at_home[row["person"]],
                "label": row["label"],
                "paired_at": timestamp(row["paired_at"], zone),
                "last_seen": timestamp(row["last_seen"], zone),
                "this": current == row["id"],
            }
            for row in state["devices"].values()
            if row["place"] == place and row["person"] in at_home
        ]


def counts(place: str) -> Counter:
    with _state() as state:
        return Counter(row["person"] for row in state["devices"].values() if row["place"] == place)


def revoke(device_id: str, place: str) -> None:
    with _state() as state:
        for key, row in state["devices"].items():
            if row["id"] == device_id and row["place"] == place:
                eligible(row["person"], place)
                del state["devices"][key]
                return
    raise PanelError("not_found", "There is no such device.")


def revoke_person(person_id: str) -> None:
    if not (paths.home() / "panel" / "devices.json").exists():
        return
    with _state() as state:
        for collection in ("codes", "devices"):
            state[collection] = {key: row for key, row in state[collection].items() if row["person"] != person_id}
