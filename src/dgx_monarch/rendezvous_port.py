"""Which port a distributed setup gives torch's rendezvous store.

The process of the rank that serves a store holds its port while the group is
up, and after the teardown for as long as anything in it still refers to one of
the groups. So no other fleet can use that port, and one ComfyUI can hold
several fleets: one for each cluster.toml path.
``mesh_safety.bounded_master_port`` gives a driver process 16 ports. Each setup
in the process starts at the one after the last it gave out, whichever fleet
asks, and passes over a port that is taken.
"""
from __future__ import annotations

import errno
import os
import socket
import threading
import weakref
from dataclasses import dataclass
from typing import Any

from . import mesh_safety
from .log import get_logger

log = get_logger("dgx_monarch.mesh")

_PORTS = 16  # what bounded_master_port gives one process id before it repeats


@dataclass
class _Use:
    """The last setup a port was given to."""

    fleet: weakref.ref[Any]
    rank: int             # the rank that serves the port
    joined: bool = False  # every rank joined, so that rank's process did serve it, and no stranger
    last: bool = True     # the fleet was given no other port since


_lock = threading.Lock()
_turn = 0  # where the next setup starts among the ports
_uses: dict[int, _Use] = {}


def _served(port: int, fleet_world: int) -> dict[int, int]:
    """Each port a setup on ``port`` binds and the rank that binds it, as ``mesh_setup.dispatch_setup`` sends them."""
    return {port + 32 + rank: rank for rank in range(fleet_world)} if fleet_world else {port: 0}


def _in_use_here(port: int) -> bool:
    """Whether a store on this box would find ``port`` in use.

    A bind of its own answers, made the way torch's store makes it: every
    address, IPv6 with IPv4 first, then IPv4 alone. It sends nothing and never
    listens, so a fleet that serves the port notices nothing, and one that is
    about to serve it is not kept from it. It says nothing about another box.
    """
    for family, address in ((socket.AF_INET6, "::"), (socket.AF_INET, "")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if family == socket.AF_INET6:
                    probe.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                probe.bind((address, port))
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                return True
    return False


def _taken(handle: Any, port: int, rank: int, in_use_here: bool) -> int:
    """0 when ``rank`` of this fleet can serve ``port``, 2 when it most likely cannot, 1 when nobody here can tell."""
    use = _uses.get(port)
    owner = use.fleet() if use is not None else None
    if use is not None and owner is handle and use.joined and use.rank == rank:
        # Its own process had it. A store it still has there serves the new
        # group too, but one it gave up may be another program's by now.
        return 1 if in_use_here else 0
    if in_use_here:
        return 2
    if use is None or (owner is None and use.joined):
        return 0  # given to nobody, or to a fleet that came up on it and is gone
    return 2 if use.last else 1


def choose(handle: Any, base_port: int, fleet_world: int = 0) -> int:
    """The master port for this fleet's next setup; ``fleet_world`` is the world of a Fleet setup, else 0.

    The fleet's groups are down by now. With no port surely free it is the
    likeliest, and the setup itself then says what is wrong with it.
    """
    global _turn
    with _lock:
        for use in _uses.values():
            if use.fleet() is handle:
                use.last = False
        ports = [mesh_safety.bounded_master_port(base_port, os.getpid(), _turn + step, fleet_world)
                 for step in range(_PORTS)]
        served = [_served(port, fleet_world) for port in ports]
        in_use = {port for port in set().union(*served) if _in_use_here(port)}
        passed = min(range(_PORTS), key=lambda step: max(
            _taken(handle, port, rank, port in in_use) for port, rank in served[step].items()))
        seen = [port for port in sorted(in_use) if any(port in each for each in served[:passed])]
        if seen:
            log.info("rendezvous port %s in use on this box; this setup uses %s",
                     ", ".join(map(str, seen)), ", ".join(map(str, served[passed])))
        _turn = (_turn + passed + 1) % _PORTS
        for port, rank in served[passed].items():
            _uses[port] = _Use(weakref.ref(handle), rank)
        return ports[passed]


def joined(handle: Any, port: int, fleet_world: int = 0) -> None:
    """Every rank joined on ``port``, so this fleet's own processes serve it."""
    with _lock:
        for each in _served(port, fleet_world):
            use = _uses.get(each)
            if use is not None and use.fleet() is handle:
                use.joined = True
