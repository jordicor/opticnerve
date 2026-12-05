"""Filesystem helpers shared across the bridge: atomic private writes and cross-process locks.

Several bridge processes (the MCP server, the pet, a game, a realtime conversation)
read and write the same files in the bridge home. ``write_atomic`` replaces a file in
one step, so a reader never sees half of it and an interrupted write never leaves a
truncated file behind. ``exclusive_lock`` serializes processes on a lock file with the
operating system's own locks (msvcrt on Windows, flock elsewhere), which the OS
releases when the holder dies, so a crash never leaves a stale lock.
"""

from __future__ import annotations

import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Callable, Iterator

LOCK_POLL_SECONDS = 0.02


def write_atomic(path: Path, data: bytes) -> None:
    """Replace ``path`` with ``data`` in one step; on failure the old file stays as it was.

    The temporary file comes from mkstemp, so on POSIX the new file is private to this
    user (mode 0600) from the moment it exists, whatever the umask or the old file's mode.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def try_lock(handle: BinaryIO) -> bool:
    """Take the exclusive lock of an open lock file without waiting; False when someone else holds it.

    The lock belongs to the open handle, so it also excludes other handles of this process.
    """
    handle.seek(0)
    if os.name == "nt":
        import msvcrt

        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except PermissionError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def unlock(handle: BinaryIO) -> None:
    handle.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def exclusive_lock(path: Path, timeout: float, busy: Callable[[], Exception]) -> Iterator[None]:
    """Hold the exclusive lock on the lock file ``path`` (created when missing) for the with block.

    Waits up to ``timeout`` seconds (0 tries once), then raises ``busy()``.
    """
    deadline = time.monotonic() + timeout
    with open(path, "a+b") as handle:
        while not try_lock(handle):
            if time.monotonic() >= deadline:
                raise busy()
            time.sleep(LOCK_POLL_SECONDS)
        try:
            yield
        finally:
            unlock(handle)
