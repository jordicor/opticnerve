"""The owner's spoken PIN: what the pet asks before its owner's most delicate powers.

A face can be a photo, a video on a phone or a TV. With a PIN set (`opticnerve pin set`), seeing every
camera of this place (look_everywhere) and seeing or turning the cameras of another place (look_at_place) also
need the owner to say it in that conversation. Only a salted PBKDF2 hash is kept, in the secret store under
PIN_SECRET, and it is read there each time (current()), so a running 'live' follows `pin set` and `pin clear`;
the model never learns the PIN, only hears what the owner says (as does anyone in the room, and the voice
provider). Wrong tries are counted in the bridge home across cameras, conversations and processes: a pause
after TRIES_BEFORE_PAUSE in a row, and after TRIES_BEFORE_LOCK the PIN is locked until `pin unlock`.

Whatever a conversation heard of a PIN, right or wrong, is kept out of its lines (spoken_digits, mentions): not
in the place's memory, the log or another camera the conversation moves to.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import paths, secret_store
from .errors import ConfigError
from .files import exclusive_lock, write_atomic
from .launcher import cli_name

PIN_SECRET = "OPTICNERVE_OWNER_PIN"
MIN_DIGITS, MAX_DIGITS = 4, 8
ITERATIONS = 600_000
# What a stored hash may say (tests make quicker ones).
MIN_ITERATIONS, MAX_ITERATIONS = 1_000, 10_000_000
SALT_BYTES, DIGEST_BYTES = 16, 32
HASH_PREFIX = "pbkdf2_sha256"
STATE_FILE = "pin.json"
LOCK_SECONDS = 10.0
TRIES_BEFORE_PAUSE = 3
PAUSE_MINUTES = 15
TRIES_BEFORE_LOCK = 6
# The digits as people say them, one by one.
DIGIT_WORDS = {
    **dict.fromkeys(("cero", "zero"), "0"),
    **dict.fromkeys(("uno", "una", "un", "one"), "1"),
    **dict.fromkeys(("dos", "two"), "2"),
    **dict.fromkeys(("tres", "three"), "3"),
    **dict.fromkeys(("cuatro", "four"), "4"),
    **dict.fromkeys(("cinco", "five"), "5"),
    **dict.fromkeys(("seis", "six"), "6"),
    **dict.fromkeys(("siete", "seven"), "7"),
    **dict.fromkeys(("ocho", "eight"), "8"),
    **dict.fromkeys(("nueve", "nine"), "9"),
}
_TOKEN = r"(?:[0-9]+|" + "|".join(sorted(DIGIT_WORDS, key=len, reverse=True)) + r")"
# A run of digits and digit words, as a transcription writes a spoken number ("4 7 2 1", "47-21",
# "cuatro, siete y dos").
DIGIT_RUN = re.compile(rf"\b{_TOKEN}(?:(?:[\s,.;:/-]+|\s+(?:y|and)\s+){_TOKEN})*\b", re.IGNORECASE)
MASK = "••••"


# --- What was said -------------------------------------------------------------------------------


def _run_digits(run: str) -> str:
    return "".join(token if token.isdigit() else DIGIT_WORDS[token.lower()] for token in re.findall(_TOKEN, run, re.I))


def spoken_digits(text: str) -> List[str]:
    """Every number said in ``text``, as digits."""
    return [_run_digits(match.group(0)) for match in DIGIT_RUN.finditer(text)]


def mentions(text: str, attempts: Iterable[str]) -> bool:
    """Whether ``text`` says one of the PINs tried (digits) anywhere."""
    tried = [attempt for attempt in attempts if attempt]
    return any(attempt in digits for digits in spoken_digits(text) for attempt in tried)


def long_number(text: str) -> bool:
    """Whether ``text`` says a number as long as a PIN or longer."""
    return any(len(digits) >= MIN_DIGITS for digits in spoken_digits(text))


def masked(text: str) -> str:
    """``text`` with every number of MIN_DIGITS digits or more hidden (for a log, where a PIN may be said before
    the pet knows it is one)."""
    return DIGIT_RUN.sub(lambda match: MASK if len(_run_digits(match.group(0))) >= MIN_DIGITS else match.group(0), text)


def parse_pin(raw: Any) -> str:
    """The digits of a PIN as said or typed ("4721", "4 7 2 1", "cuatro siete dos uno"); ConfigError otherwise
    (whose message never quotes what was given)."""
    text = raw.strip() if isinstance(raw, str) else ""
    runs = spoken_digits(text)
    leftover = DIGIT_RUN.sub(" ", text).strip(" ,.;:/-")
    if len(runs) != 1 or leftover or not MIN_DIGITS <= len(runs[0]) <= MAX_DIGITS:
        raise ConfigError(f"A PIN is {MIN_DIGITS} to {MAX_DIGITS} digits, and nothing else")
    return runs[0]


# --- The hash --------------------------------------------------------------------------------------


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def hash_pin(pin: str, iterations: int = ITERATIONS) -> str:
    salt = secrets.token_bytes(SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", parse_pin(pin).encode("ascii"), salt, iterations)
    return f"{HASH_PREFIX}${iterations}${_b64(salt)}${_b64(digest)}"


def _parts(stored: str) -> Tuple[int, bytes, bytes]:
    try:
        prefix, cost, salt, digest = stored.split("$")
        iterations = int(cost)
        salt_bytes, digest_bytes = base64.b64decode(salt, validate=True), base64.b64decode(digest, validate=True)
        if (
            prefix != HASH_PREFIX
            or not MIN_ITERATIONS <= iterations <= MAX_ITERATIONS
            or (len(salt_bytes), len(digest_bytes)) != (SALT_BYTES, DIGEST_BYTES)
        ):
            raise ValueError(prefix)
        return iterations, salt_bytes, digest_bytes
    except (ValueError, binascii.Error):
        raise ConfigError(f"{PIN_SECRET} is not a PIN hash. Set the PIN with: {cli_name()} pin set") from None


def checked_hash(stored: str) -> str:
    """``stored`` when empty (no PIN) or a PIN hash; ConfigError otherwise."""
    if stored:
        _parts(stored)
    return stored


def current() -> str:
    """The hash of the PIN the secret store holds now ('' without a PIN): read each time, so a running 'live'
    follows `pin set` and `pin clear`."""
    return checked_hash(secret_store.stored(PIN_SECRET).strip())


def matches(pin: str, stored: str) -> bool:
    iterations, salt, digest = _parts(stored)
    return hmac.compare_digest(hashlib.pbkdf2_hmac("sha256", pin.encode("ascii"), salt, iterations), digest)


# --- Wrong tries --------------------------------------------------------------------------------------


def state_file() -> Path:
    return paths.home() / STATE_FILE


def _locked_state() -> Any:
    """One reader or writer of the PIN and its wrong tries at a time, across processes."""
    folder = paths.home()
    folder.mkdir(parents=True, exist_ok=True)
    return exclusive_lock(folder / f"{STATE_FILE}.lock", LOCK_SECONDS, lambda: RuntimeError("The PIN state is busy; try again"))


def _read() -> Dict[str, Any]:
    path = state_file()
    if not path.is_file():
        return {"failures": 0, "paused_until": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        failures, paused = data["failures"], data["paused_until"]
        if isinstance(failures, bool) or not isinstance(failures, int) or failures < 0:
            raise ValueError(failures)
        if paused is not None and datetime.fromisoformat(paused).tzinfo is None:
            raise ValueError(paused)
    except (ValueError, KeyError, TypeError):
        raise ConfigError(f"Invalid PIN state in {path}; start the count again with: {cli_name()} pin unlock") from None
    return {"failures": failures, "paused_until": paused}


def _write(state: Dict[str, Any]) -> None:
    write_atomic(state_file(), (json.dumps(state) + "\n").encode("utf-8"))


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def status(now: Optional[datetime] = None) -> Dict[str, Any]:
    with _locked_state():
        state, stored = _read(), current()
    now = now or _utc_now()
    paused = state["paused_until"]
    return {
        "set": bool(stored),
        "store": secret_store.selected_store(),
        "failures": state["failures"],
        "locked": state["failures"] >= TRIES_BEFORE_LOCK,
        "paused_until": paused if paused is not None and datetime.fromisoformat(paused) > now else None,
    }


def _next(failures: int) -> Dict[str, Any]:
    """What the next wrong tries bring: how many are left before it, and whether it is a pause or the lock."""
    if failures >= TRIES_BEFORE_PAUSE:
        return {"tries_left": TRIES_BEFORE_LOCK - failures, "then": "lock"}
    return {"tries_left": TRIES_BEFORE_PAUSE - failures, "then": "pause"}


def verify(raw: Any, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Check what the owner said against the PIN the store holds now: {"result": "accepted" (with "hash", the PIN
    it matched) | "wrong" (with what the next wrong tries bring) | "paused" | "locked"}. A wrong try is counted;
    a PIN that is not one (no digits, too short) is a ConfigError and is not."""
    pin = parse_pin(raw)
    now = now or _utc_now()
    with _locked_state():
        stored = current()
        if not stored:
            raise ConfigError(f"No PIN is set. Your owner sets one on the computer: {cli_name()} pin set")
        state = _read()
        if state["failures"] >= TRIES_BEFORE_LOCK:
            return {"result": "locked"}
        paused = state["paused_until"]
        if paused is not None and datetime.fromisoformat(paused) > now:
            left = (datetime.fromisoformat(paused) - now).total_seconds()
            return {"result": "paused", "minutes_left": max(1, round(left / 60))}
        if matches(pin, stored):
            if state["failures"]:
                _write({"failures": 0, "paused_until": None})
            return {"result": "accepted", "hash": stored}
        failures = state["failures"] + 1
        paused = None
        if failures < TRIES_BEFORE_LOCK and failures % TRIES_BEFORE_PAUSE == 0:
            paused = (now + timedelta(minutes=PAUSE_MINUTES)).isoformat(timespec="seconds")
        _write({"failures": failures, "paused_until": paused})
    if failures >= TRIES_BEFORE_LOCK:
        return {"result": "locked"}
    if paused is not None:
        return {"result": "paused", "minutes_left": PAUSE_MINUTES}
    return {"result": "wrong", **_next(failures)}


# --- The owner's commands ------------------------------------------------------------------------------


def set_pin(pin: str) -> Dict[str, Any]:
    """Keep the hash of a new PIN (the old one goes) and forget the wrong tries, in one step for every process."""
    hashed = hash_pin(pin)
    store = secret_store.selected_store()
    with _locked_state():
        secret_store.save(PIN_SECRET, hashed, store)
        state_file().unlink(missing_ok=True)
    return {"pin": "set", "store": store}


def clear_pin() -> Dict[str, Any]:
    store = secret_store.selected_store()
    with _locked_state():
        removed = secret_store.forget(PIN_SECRET, store)
        state_file().unlink(missing_ok=True)
    return {"pin": "cleared" if removed else "not set", "store": store}


def unlock() -> Dict[str, Any]:
    with _locked_state():
        state_file().unlink(missing_ok=True)
    return {"failures": 0, "locked": False}
