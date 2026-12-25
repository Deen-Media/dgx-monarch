"""Whether a configured host name is this machine, with no render held for a lookup.

``socket.getaddrinfo`` has no timeout and the capacity checks ask several times
a render, so a completed lookup is kept for the process. A lookup that failed
says nothing about the host, so it is repeated after ``RETRY_S``: one resolver
fault while the first mesh attached would otherwise leave this box's own Worker
out of every capacity check until ComfyUI restarted.

A name only ``~/.ssh/config`` knows fails every time, and a working resolver can
take ten seconds to say so. Only the first lookup of a name holds its caller; a
repeated one has its own thread, and the caller waits ``REPEAT_WAIT_S`` at most.
"""
from __future__ import annotations

import ipaddress
import math
import socket
import threading
import time
from dataclasses import dataclass

RETRY_S = 60.0
# A resolver that works again answers a known name well within this, so the check
# that asks gets the right answer and it seldom changes in the middle of a check.
REPEAT_WAIT_S = 0.25
_LOOPBACK = "127.0.0.1"


@dataclass
class _Lookup:
    """One name's addresses; ``retry_at`` is set where the lookup failed.

    It is infinity while a repeated lookup runs, so that a name has one at a time.
    """

    addresses: frozenset[str] = frozenset()
    retry_at: float | None = None
    local: bool = False


def _address_is_local(address: str) -> bool:
    """Whether an address is loopback, or routing to it selects that same address.

    The connectionless UDP probe sends no packet. DNS and hostname comparison
    cannot reliably identify a separately named fabric interface. The probe
    reads 127.0.0.1 as the source for the rest of 127.0.0.0/8, such as Ubuntu's
    ``127.0.1.1 <hostname>``, so loopback is decided first.
    """
    try:
        if ipaddress.ip_address(address).is_loopback:
            return True
        family = socket.AF_INET6 if ":" in address else socket.AF_INET
        with socket.socket(family, socket.SOCK_DGRAM) as probe:
            probe.connect((address, 9))
            return str(probe.getsockname()[0]) == address
    except (OSError, ValueError, IndexError):
        return False


def _look_up(host: str) -> _Lookup:
    """Resolve one name; this box's own hostname stands for loopback."""
    try:
        if host in {socket.gethostname(), socket.getfqdn()}:
            return _Lookup(frozenset({_LOOPBACK}))
        return _Lookup(frozenset(str(info[4][0]) for info in socket.getaddrinfo(host, None)))
    except (OSError, UnicodeError, IndexError):
        return _Lookup(retry_at=time.monotonic() + RETRY_S)


class _LocalHosts:
    """``host_is_local``, with one lookup kept for each configured name."""

    def __init__(self) -> None:
        self._lookups: dict[str, _Lookup] = {}
        self._lock = threading.Lock()

    def __call__(self, name: str | None) -> bool:
        """Whether a configured host resolves to this box.

        An unresolved name returns false so an uncertain locality result cannot
        invent a capacity charge. A yes is kept for the process. After a no the
        known addresses are probed again on each call, which needs no resolver:
        a fabric port without a link can lose its address, so a check made while
        the other box was off must not decide for the session.
        """
        if not isinstance(name, str) or not name.strip():
            return False
        host = name.strip()
        if host in ("localhost", _LOOPBACK, "::1"):
            return True
        known = self._lookups.get(host)
        if known is None:
            known = self._lookups[host] = _look_up(host)
        elif known.retry_at is not None:
            self._repeat(host, known)
        if not known.local:
            known.local = any(_address_is_local(address) for address in known.addresses)
        return known.local

    def _repeat(self, host: str, known: _Lookup) -> None:
        """Repeat a failed lookup that is due; ``known`` keeps its answer until it completes."""
        with self._lock:
            due = known.retry_at  # read once: a repeat that completes clears it without the lock
            if due is None or time.monotonic() < due:
                return
            known.retry_at = math.inf

        def run() -> None:
            again = _look_up(host)
            known.addresses, known.retry_at = again.addresses, again.retry_at

        thread = threading.Thread(target=run, name="dgxm-host-lookup", daemon=True)
        try:
            thread.start()
        except RuntimeError:  # no thread to spare, or the interpreter is exiting
            known.retry_at = time.monotonic() + RETRY_S
            return
        thread.join(REPEAT_WAIT_S)

    def cache_clear(self) -> None:
        self._lookups.clear()


host_is_local = _LocalHosts()
