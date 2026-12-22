"""One exclusive lock per pack store, shared by processes and threads.

The operating system owns the lock and releases it when the holder exits, even
if the holder is killed. The file itself is empty, carries no meaning and is
never deleted: deleting it would let two holders lock two different files.
"""

from __future__ import annotations

import errno
import os
import stat
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

LOCK_NAME = "menu-pack.lock"
WAIT_SECONDS = 30.0
_POLL_SECONDS = 0.05

if os.name == "nt":
    import msvcrt

    def _try_lock(descriptor: int) -> bool:
        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        except OSError as error:
            if error.errno == errno.EACCES:  # held elsewhere
                return False
            raise
        return True

    def _unlock(descriptor: int) -> None:
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    # Not lockf: its locks do not exclude threads of the same process, and are
    # lost when that process closes any other descriptor of the file.
    def _try_lock(descriptor: int) -> bool:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    def _unlock(descriptor: int) -> None:
        fcntl.flock(descriptor, fcntl.LOCK_UN)


@contextmanager
def exclusive(store: Path) -> Iterator[None]:
    """Hold the lock of an existing store folder.

    Raises TimeoutError if it stays busy, and OSError if it cannot be locked.
    The body never runs without the lock. The lock is not reentrant.
    """
    path = store / LOCK_NAME
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        deadline = time.monotonic() + WAIT_SECONDS
        while not _try_lock(descriptor):
            if time.monotonic() >= deadline:
                raise TimeoutError("The model pack store is busy")
            time.sleep(_POLL_SECONDS)
        try:
            # A link, or a file replaced while waiting, would not exclude others.
            current = os.lstat(path)
            if (not stat.S_ISREG(current.st_mode)
                    or not os.path.samestat(current, os.fstat(descriptor))):
                raise OSError("The model pack lock file was replaced")
            yield
        finally:
            # Closing alone would not release a copy inherited by a forked child.
            _unlock(descriptor)
    finally:
        os.close(descriptor)
