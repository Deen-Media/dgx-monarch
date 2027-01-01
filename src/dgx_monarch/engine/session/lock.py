"""One engine job on a machine at a time: a lock that goes away with its holder, also when that is killed.

The measuring scripts of this repository take the same file, so a job and a
measurement never run side by side.
"""
from __future__ import annotations

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .refused import cannot

VARIABLE = "ENGINE_LOCK"  # names another file, for tests


def lock_path() -> Path:
    """Return the lock's file: one for each user and machine."""
    if given := os.environ.get(VARIABLE):
        return Path(given)
    folder = Path(f"/run/user/{os.getuid()}")
    return (folder if folder.is_dir() else Path.home() / ".cache") / "dgx-monarch-engine.lock"


@contextmanager
def machine_lock() -> Iterator[None]:
    """Hold the lock while the block runs, or refuse at once. It never waits, and it never removes the file."""
    path = lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    held = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise cannot("engine_busy", "Another engine job or an engine measurement runs on this machine. Wait for "
                                        "its end, or stop it. Nothing of this job was started.") from None
        yield
    finally:
        os.close(held)
