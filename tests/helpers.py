from __future__ import annotations

import asyncio
import os
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional
from unittest.mock import patch

from opticnerve import launcher, paths
from opticnerve.errors import ConfigError

CAMERA_ENV = {
    "OPTICNERVE_HOST": "192.0.2.10",
    "OPTICNERVE_CAMERA_USER": "camera-user",
    "OPTICNERVE_CAMERA_PASSWORD": "camera-pass",
}
ISOLATED_PREFIXES = (
    "OPTICNERVE_",
    "ELEVENLABS_",
    "AURVEK_",
    "OPENAI_",
    "TELEGRAM_",
    "ANTHROPIC_",
    "DEEPGRAM_",
    "GEMINI_",
    "PICOVOICE_",
    "XAI_",
)
WAIT_SLICE_SECONDS = 0.01


class AsyncTestCase(unittest.IsolatedAsyncioTestCase):
    """IsolatedAsyncioTestCase without debug-mode stack extraction on every callback."""

    def _setupAsyncioRunner(self) -> None:
        self._asyncioRunner = asyncio.Runner(debug=False)


class FakeKeyring:
    """Stands in for the keyring package behind secret_store: one dict and the errors the bridge catches."""

    class errors:
        class KeyringError(Exception):
            pass

        class PasswordDeleteError(KeyringError):
            pass

    def __init__(self) -> None:
        self.entries: Dict[tuple, str] = {}

    def get_password(self, service: str, name: str) -> Optional[str]:
        return self.entries.get((service, name))

    def set_password(self, service: str, name: str, value: str) -> None:
        self.entries[(service, name)] = value

    def delete_password(self, service: str, name: str) -> None:
        if (service, name) not in self.entries:
            raise self.errors.PasswordDeleteError("no such entry")
        del self.entries[(service, name)]

    def names(self) -> List[str]:
        return sorted(name for _service, name in self.entries)


@contextmanager
def temp_home(env: Optional[Dict[str, str]] = None, keyring: Optional[FakeKeyring] = None) -> Iterator[Path]:
    """Isolated bridge home and environment, so tests never read the developer's real config.

    The operating system's keyring is never reached either: without a ``keyring`` this
    computer has none, as on a headless machine. The command that messages name starts as
    'opticnerve' and is restored afterwards, since cli.main with a product changes it.
    """
    no_keyring = ConfigError("No operating-system keyring answers on this computer (tests)")
    system_keyring = patch(
        "opticnerve.secret_store.system_keyring",
        **({"return_value": keyring} if keyring is not None else {"side_effect": no_keyring}),
    )
    with tempfile.TemporaryDirectory() as raw:
        # The bridge home is resolved (paths.home), so the test gets the same spelling of it: macOS
        # puts temporary folders behind /var -> /private/var, and Windows may give an 8.3 short name.
        directory = str(Path(raw).resolve())
        values = {key: value for key, value in os.environ.items() if not key.startswith(ISOLATED_PREFIXES)}
        values.update(env or {})
        values[paths.HOME_ENV] = directory
        with (
            patch.dict(os.environ, values, clear=True),
            system_keyring,
            patch("opticnerve.launcher._command", launcher.DEFAULT),
        ):
            paths.set_home(None)
            yield Path(directory)


@contextmanager
def ctrl_c_while_main_waits(when: Callable[[], bool]) -> Iterator[List[float]]:
    """Raise one KeyboardInterrupt from the main thread's Event.wait() as soon as ``when()`` holds.

    This is what a Ctrl-C does to code that waits for a worker. Real signals are not used:
    on CPython 3.12 for Windows, delivering SIGINT (even _thread.interrupt_main() with a
    handler that does nothing) while other threads wait with a timeout corrupts the
    interpreter now and then, which would make the whole suite crash at random. Yields a
    list that gets the time of the simulated press.
    """
    original = threading.Event.wait
    pressed: List[float] = []

    def wait(self: threading.Event, timeout: Optional[float] = None) -> bool:
        if threading.current_thread() is not threading.main_thread() or pressed:
            return original(self, timeout)
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if not pressed and when():
                pressed.append(time.monotonic())
                raise KeyboardInterrupt
            remaining = WAIT_SLICE_SECONDS if deadline is None else min(WAIT_SLICE_SECONDS, deadline - time.monotonic())
            if original(self, max(0.0, remaining)):
                return True
            if deadline is not None and time.monotonic() >= deadline:
                return False

    with patch.object(threading.Event, "wait", wait):
        yield pressed


def enroll_owner(name: str) -> Any:
    """Enroll ``name`` as the owner, with one made-up face template."""
    from opticnerve.people import EMBEDDING_SIZE, save_person

    return save_person(name, "owner", [], [[1.0] + [0.0] * (EMBEDDING_SIZE - 1)], datetime(2026, 11, 21).astimezone())


def here_now() -> datetime:
    """This computer's time with its UTC offset: a camera clock (Config.now) for tests that need a real one."""
    return datetime.now().astimezone()


def frozen_datetime(moment: datetime) -> type:
    """A datetime class whose now() is the aware ``moment`` (in ``tz``, or naive local time without one),
    to patch the datetime of a module."""

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return moment.astimezone(tz) if tz else moment.astimezone().replace(tzinfo=None)

    return Frozen


def phone_audio_state(*, observed_ns=1):
    """A phone's confirmed device inventory, without platform objects or hardware."""
    microphone = {
        "key": "input-0000000000000001",
        "name": "Phone microphone",
        "kind": "phone_microphone",
        "device_id": 22,
        "personal_output": False,
    }
    speaker = {
        "key": "output-0000000000000002",
        "name": "Phone speaker",
        "kind": "phone_speaker",
        "device_id": 3,
        "personal_output": False,
    }
    earpiece = {
        "key": "output-0000000000000003",
        "name": "Phone earpiece",
        "kind": "earpiece",
        "device_id": 2,
        "personal_output": True,
    }
    return {
        "session": "12345678-1234-1234-1234-123456789012",
        "epoch": 0,
        "route_revision": 0,
        "observed_ns": observed_ns,
        "input": microphone,
        "output": speaker,
        "inputs": [microphone],
        "outputs": [speaker, earpiece],
    }
