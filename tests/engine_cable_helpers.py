"""Join ranks over the cable's link, with gloo on 127.0.0.1 in the place of NCCL."""
from __future__ import annotations

import os
import socket
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

from dgx_monarch.engine.link import LinkError
from dgx_monarch.engine.link.cable import CableLink

LINK, CABLE = "ENGINE_TEST_LINK", "cable over "  # the value goes on with the route of a gather


def free_port() -> int:
    """Return a port of this machine that nobody has."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def shared_port(folder: Path, rank: int) -> int:
    """Return the port that rank 0 chose, which it leaves in a file."""
    path = folder / "port"
    if rank == 0:
        (folder / "port.part").write_text(str(free_port()))
        os.replace(folder / "port.part", path)
    until = time.monotonic() + 60
    while not path.exists() and time.monotonic() < until:
        time.sleep(0.02)
    return int(path.read_text())


def fail(error: LinkError) -> None:
    """End the process at once, as a session has to when its main thread may hang."""
    print(error, flush=True)
    os._exit(7)


def join(folder: Path, rank: int, world: int, **more) -> CableLink:
    """Meet the other ranks."""
    given = {"gone": fail, "timeout_s": 60.0, "backend": "gloo", "settings": {"NCCL_SOCKET_IFNAME": "lo"}} | more
    return CableLink(rank, world, "127.0.0.1", shared_port(folder, rank), **given)


def join_as_told(folder: Path, rank: int, world: int) -> Callable[[], CableLink] | None:
    """Return how to join if the environment asks for this link, and None if it does not."""
    told = os.environ.get(LINK, "")
    return partial(join, folder, rank, world, route=told.removeprefix(CABLE)) if told.startswith(CABLE) else None
