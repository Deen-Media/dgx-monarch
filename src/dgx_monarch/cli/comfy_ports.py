"""Discover local ComfyUI processes and the addresses to ask for them.

Instances can use custom ports and addresses or run alongside one another.
Diagnostics share this discovery path so each row probes the same candidates.
"""
from __future__ import annotations

import re
import urllib.error
from collections.abc import Iterable

from . import loopback_http
from .comfy_processes import (
    _starting_comfy_candidate,
    argv_flag,
    argv_port,
    command_lines,
    listening_ports,
    looks_like_comfy,
    pids_above,
    process_listens_on,
    runs_comfy,
    same_user,
    takes_any_port,
)
from .comfy_processes import comfy_candidate_count as comfy_candidate_count

HOST_SHAPE = ("--host must be HOST:PORT with the port, such as 127.0.0.1:8188, or an IPv6 "
              "address in brackets such as [::1]:8188, with no user, path or query. Write %25 before a zone "
              "whose name begins with two of the characters 0-9 and a-f")
# A name or IPv4 address, or a bracketed IPv6 address, then the port. The address takes any
# text as its zone id, which names an interface: letters, digits, dot, dash and underscore.
_HOST = re.compile(r"(?:\[([0-9A-Fa-f:.]+(?:%[A-Za-z0-9._-]+)?)\]|[A-Za-z0-9][A-Za-z0-9._-]*):([0-9]{1,5})")

_ALWAYS_ASKED = ("127.0.0.1:8188", "127.0.0.1:8191")  # whatever the process scan finds
# A server that listens on one of these is reached at 127.0.0.1.
_REACHED_AT_LOOPBACK = frozenset({"127.0.0.1", "localhost", "0.0.0.0", ""})  # noqa: S104 (read here, never bound)
_INIT_NODE = "DGXMonarchInit"
_INIT_CATEGORY = "DGX Monarch"
_INIT_OUTPUT = "DGXM_MESH"
_CONFIRM_TIMEOUT_S = 2.0
_TELEMETRY_TIMEOUT_S = 5.0


class ComfyAddresses(dict[str, int | None]):
    """``HOST:PORT`` of each place a local ComfyUI may answer, with the pid that listens there.

    ``gap`` says why the list may miss a ComfyUI, and is empty after a full
    process scan. A caller that acts on "no driver" must read it (``scan_gap``).
    ``foreign`` holds the addresses of a process that is not shown to run under
    this account, whether its sockets could be read or not. It sets the order.
    ``others`` holds those of them that are known from command lines alone,
    because the process hides its sockets. They can be left out of the list.
    ``claimed`` holds the addresses that belong to a ComfyUI process that runs,
    seen to listen there or not. A connection refused there means that it is
    still starting or that it is elsewhere, never that no driver runs.
    """

    gap: str = ""
    foreign: frozenset[str] = frozenset()
    others: frozenset[str] = frozenset()
    claimed: frozenset[str] = frozenset()


def _own_address(ips: set[str], port: int) -> str:
    """One address that reaches a server listening on ``ips``: 127.0.0.1 wherever that does."""
    if ips & _REACHED_AT_LOOPBACK:
        return f"127.0.0.1:{port}"
    ip = min(ips)
    if ip == "::":
        ip = "::1"  # asyncio binds :: for IPv6 alone, so 127.0.0.1 is refused there
    return f"[{ip}]:{port}" if ":" in ip else f"{ip}:{port}"


def _flag_ips(args: list[str]) -> set[str]:
    """What the flags of a ComfyUI tell it to listen on; "" stands for every address."""
    listen = argv_flag(args, "--listen")
    return set(("127.0.0.1" if listen is None else listen).split(","))


def _flag_address(args: list[str]) -> str | None:
    """Where the flags of a ComfyUI say it serves, once it is up; None for a port it refuses."""
    port = argv_port(args)
    return None if port is None else _own_address(_flag_ips(args), port)


def _unplaced(unheard: dict[int, str | None], found: ComfyAddresses, served: set[str]) -> str:
    """Why one of the ``unheard`` ComfyUI may be at an address that is not known here, or "".

    ``unheard`` holds the address in the flags of each ComfyUI that was not seen to listen there, by pid, or
    None for one that took any free port and was not seen to have one at 127.0.0.1. One address has one server,
    so of two ComfyUI set to it only one answers. A helper that a ComfyUI forked has the same command line and
    is none of its own.
    """
    alone: dict[str, int] = {}
    for pid, address in unheard.items():
        if address is None:
            if not pids_above(pid) & set(found.values()):
                return f"ComfyUI (pid {pid}) takes any free port, and the one it serves on is not known"
        elif address in served:
            if not process_listens_on(pid, port_of(address)):
                return f"ComfyUI (pid {pid}) is set to {address}, where another ComfyUI listens"
        elif all(unheard.get(above) != address for above in pids_above(pid)):
            if address in alone:
                return (f"ComfyUI (pid {alone[address]}) and ComfyUI (pid {pid}) are both set to {address}, "
                        "where only one can answer")
            alone[address] = pid
    return ""


def find_comfy_ports() -> ComfyAddresses:
    """Discover where local ComfyUI instances may answer: candidates, not confirmations.

    HTTP consumers confirm a Comfy-specific endpoint before acting; this
    process pass only makes custom ports and addresses available to those probes.

    ComfyUI serves on the port its flags name and on no other. A process that
    listens there is asked nowhere else: a driver with an attached mesh also
    listens for Monarch on the fabric address, and HTTP must not be sent there.
    One that does not is asked at the address of its flags as well: it may be
    starting, in a container, or of an account that hides its sockets.

    The pid lets the @latest resolver use the process's cwd (a relative argv[0]
    must never resolve against doctor's cwd). ``_ALWAYS_ASKED`` is always listed
    (pid None unless found), even without psutil."""
    mine, theirs = ComfyAddresses(), ComfyAddresses()
    served: set[str] = set()
    # Whether this account runs a process that was seen to serve there; of several, one of its own is enough.
    server: dict[str, bool] = {}
    hinted: dict[str, bool] = {}  # the same for an address no process was seen to serve
    unheard: dict[int, str | None] = {}  # ComfyUI processes not seen to listen where their flags say
    try:
        import psutil

        for process, args in command_lines(psutil):
            if args is None:
                mine.gap = "this account may not read the command line of every process"
                continue
            pid = process.info.get("pid")
            itself = runs_comfy(args, pid)
            named = itself or looks_like_comfy(args)
            if not named and not _starting_comfy_candidate(args):
                continue
            own = same_user(process)  # before the sockets, whose read skips a process that has ended by then
            try:
                port, listening = argv_port(args), listening_ports(psutil, process)
            except ProcessLookupError:
                continue
            if not named:
                # Another account's ``python main.py``, its folder hidden too, may be the ComfyUI on a fixed port.
                if listening is None and not own and (flagged := _flag_address(args)) in _ALWAYS_ASKED:
                    hinted.setdefault(flagged, False)
                continue
            if listening and port in listening:
                address = _own_address(listening[port], port)
                mine[address], server[address] = pid, own or server.get(address, False)
                served.add(address)
                continue
            opened = [f"127.0.0.1:{other}" for other in listening or ()]
            mine.update(dict.fromkeys(opened, pid))
            hinted.update({address: own or hinted.get(address, False) for address in opened})
            flagged = _flag_address(args)
            if flagged is None:
                # Its open ports are asked at 127.0.0.1 alone: elsewhere one can be Monarch's, which gets no HTTP.
                asked = _flag_ips(args) & _REACHED_AT_LOOPBACK and any(
                    ips & _REACHED_AT_LOOPBACK for ips in (listening or {}).values())
                if itself and takes_any_port(args) and not asked:
                    unheard[pid] = None
                continue
            if listening is None:
                (mine if own else theirs)[flagged] = pid
            elif itself:
                mine.setdefault(flagged, None)
            if itself or listening is None:
                hinted[flagged] = own or hinted.get(flagged, False)
            if itself:
                unheard[pid] = flagged
        mine.gap = mine.gap or _unplaced(unheard, mine, served)
    except Exception as exc:  # the fixed pair still covers the defaults
        mine.gap = f"the process list could not be read ({type(exc).__name__})"
    found = {**dict.fromkeys(_ALWAYS_ASKED), **theirs, **mine}
    ordered = ComfyAddresses(sorted(found.items(), key=lambda item: (port_of(item[0]), item[0])))
    ordered.gap, ordered.others = mine.gap, frozenset(theirs.keys() - mine.keys())
    # An address with no process in sight is not in it: that is more likely this account's own container.
    ordered.foreign = frozenset(address for address, own in {**hinted, **server}.items() if not own)
    ordered.claimed = frozenset(served.union(filter(None, unheard.values())))
    return ordered


def scan_gap(addresses: Iterable[str]) -> str:
    """Why this list of addresses may miss a ComfyUI, or "" when nothing kept the scan from a full pass."""
    return getattr(addresses, "gap", "")


def port_of(address: str) -> int:
    """The port of a ``HOST:PORT``."""
    return int(address.rpartition(":")[2])


def driver_candidates(addresses: Iterable[str] | None = None) -> tuple[str, ...]:
    """The addresses that status, doctor, gate and top ask, out of ``addresses`` or a new scan.

    Another account's driver that hides its sockets is left out, since its faults are not this account's to mend,
    but not on a port that is always asked: a ComfyUI in a container can be there. Root, which may read them, is
    shown those too. Update and setup check the whole list."""
    found = find_comfy_ports() if addresses is None else addresses
    others: frozenset[str] = getattr(found, "others", frozenset())
    return tuple(address for address in found if address not in others or address in _ALWAYS_ASKED)


def _init_schema(payload: object) -> bool:
    """Validate Comfy's stock one-node object_info response for this pack."""
    if not isinstance(payload, dict) or set(payload) != {_INIT_NODE}:
        return False
    info = payload.get(_INIT_NODE)
    return bool(
        isinstance(info, dict)
        and info.get("name") == _INIT_NODE
        and info.get("category") == _INIT_CATEGORY
        and info.get("output") == [_INIT_OUTPUT]
    )


_ABSENT_ROUTE = frozenset({404, 410})


def route_is_absent(error: BaseException, url: str) -> bool:
    """Whether the probed address itself answered that it has no such route: no driver with this pack.

    urllib follows redirects and raises the last page's error with that page's
    address; a login layer's missing page proves nothing about ``url``.
    """
    return isinstance(error, urllib.error.HTTPError) and error.code in _ABSENT_ROUTE and error.geturl() == url


def _confirmed_driver(candidate: str, *, refused: bool | None = False) -> bool | None:
    """Confirm the pack's Init-node schema through Comfy's object-info endpoint.

    Return ``None`` when the answer proves nothing about the pack: a timeout or
    transport error, an HTTP error other than a missing route (a 401 or 403
    from a login layer, a 429, a 5xx from a busy server), an answer from
    another address after a redirect, an error page included, or a 200 whose
    body is not JSON (a login page served as success, a cut body). A missing
    route (404, 410) answered by the probed address itself and a schema
    mismatch return ``False``. A refused connection returns ``refused``: it
    proves that nothing listens there, which is no driver unless a ComfyUI that
    runs names the address. Callers publishing activity or lease state must
    preserve this distinction.
    """
    import http.client
    import json

    url = loopback_http.api_url(candidate, f"/object_info/{_INIT_NODE}")
    try:
        with loopback_http.urlopen(url, timeout=_CONFIRM_TIMEOUT_S) as response:
            if getattr(response, "geturl", lambda: url)() != url:
                return None
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        return False if route_is_absent(exc, url) else None
    except urllib.error.URLError as exc:
        return refused if isinstance(exc.reason, ConnectionRefusedError) else None
    except (TimeoutError, OSError, http.client.HTTPException):
        return None
    except Exception:
        return None  # an answer that cannot be read shows neither this pack nor its absence
    return _init_schema(payload)


def _live_worker_count(candidate: str) -> int:
    """Optional telemetry ranking; failure leaves confirmation intact."""
    import json

    try:
        with loopback_http.urlopen(loopback_http.api_url(candidate, "/dgxm/telemetry"), timeout=_TELEMETRY_TIMEOUT_S) as response:
            telemetry = json.load(response)
    except Exception:
        return 0
    workers = telemetry.get("workers") if isinstance(telemetry, dict) else None
    if not isinstance(workers, list):
        return 0
    return sum(isinstance(worker, dict) and "status_error" not in worker
               for worker in workers)


def probe_driver(candidate: str) -> int | None:
    """Return live workers for a schema-confirmed pack driver, else ``None``.

    Telemetry is ranking-only: its cold path may time out or answer 503 without
    making an already-confirmed driver disappear.
    """
    if not _confirmed_driver(candidate):
        return None
    return _live_worker_count(candidate)


def checked_host(host: str) -> str:
    """An operator's ``--host`` as given, or ValueError(HOST_SHAPE).

    The value goes into ``http://{host}/...`` URLs, so anything beyond a host
    and a port (a user, a path, a query, white space) is refused rather than
    letting it change the request. The port is required, so no caller has to
    pick a default for a bare host, and only an IPv6 address goes in brackets,
    as the URL parser accepts nothing else there.
    """
    import ipaddress
    from urllib.parse import unquote

    match = _HOST.fullmatch(host) if isinstance(host, str) else None
    if match is None or not 1 <= int(match.group(2)) <= 65535:
        raise ValueError(HOST_SHAPE)
    if match.group(1) is not None:
        asked = unquote(match.group(1))  # as urllib does before it connects: %10 there is a character, not a zone
        try:
            ipaddress.IPv6Address(asked)
        except ValueError:
            raise ValueError(HOST_SHAPE) from None
        if asked.partition("%")[0] != match.group(1).partition("%")[0]:
            raise ValueError(HOST_SHAPE)
    return host


def resolve_driver_host(host: str | None, addresses: Iterable[str]) -> str:
    """Honor an explicit host; otherwise prefer this account's confirmed drivers, then a live mesh.

    ``dgxm gate`` queues a run on the driver named here. Another account's among the
    ``driver_candidates`` is taken only when none of this account answers, also where
    the caller may read every process, as root may."""
    if host:
        return host
    foreign: frozenset[str] = getattr(addresses, "foreign", frozenset())
    live = {asked: workers for asked in driver_candidates(addresses) if (workers := probe_driver(asked)) is not None}
    # The first of equals wins, so the lowest port does.
    return max(live, key=lambda address: (address not in foreign, live[address] > 0), default=_ALWAYS_ASKED[0])


def driver_probe(host: str | None, addresses: Iterable[str]) -> tuple[str | None, bool]:
    """Return a confirmed driver and whether discovery reached a definite answer.

    The second value is True if a driver confirmed or every candidate answered.
    A timeout leaves absence unproven; mutation callers must not treat that as an
    idle host. So does a connection refused at an address that a ComfyUI which
    runs names: it is still starting, or in a container that publishes another
    port. So does a process scan with a ``gap``, unless the operator named the
    ``host`` to ask in its place.
    """
    candidates = [host] if host else []
    candidates.extend(addresses)
    observed = bool(host) or not scan_gap(addresses)
    claimed: frozenset[str] = getattr(addresses, "claimed", frozenset())
    for candidate in dict.fromkeys(candidates):
        confirmed = _confirmed_driver(candidate, refused=None if candidate in claimed else False)
        if confirmed:
            return candidate, True
        observed = observed and confirmed is False
    return None, observed
