"""Discover local ComfyUI processes and the addresses to ask for them.

Instances can use custom ports and addresses or run alongside one another.
Diagnostics share this discovery path so each row probes the same candidates.
"""
from __future__ import annotations

import os
import re
import urllib.error
from collections.abc import Iterable, Iterator
from typing import Any

from . import loopback_http

HOST_SHAPE = ("--host must be HOST:PORT with the port, such as 127.0.0.1:8188, or an IPv6 "
              "address in brackets such as [::1]:8188, with no user, path or query")
# A name or IPv4 address, or a bracketed IPv6 address, then the port.
_HOST = re.compile(r"(?:\[([^\]]+)\]|[A-Za-z0-9][A-Za-z0-9._-]*):([0-9]{1,5})")

_ALWAYS_ASKED = ("127.0.0.1:8188", "127.0.0.1:8191")  # whatever the process scan finds
_INIT_NODE = "DGXMonarchInit"
_INIT_CATEGORY = "DGX Monarch"
_INIT_OUTPUT = "DGXM_MESH"
_CONFIRM_TIMEOUT_S = 2.0
_TELEMETRY_TIMEOUT_S = 5.0


def _has_valid_port_flag(args: list[str]) -> bool:
    """Accept a valid Comfy ``--port N`` or ``--port=N`` argument."""
    return argv_flag(args, "--port") is not None and _argv_port(args) is not None


def looks_like_comfy(cmdline: list) -> bool:
    """Return whether a process is worth a Comfy-specific endpoint probe.

    Most launchers expose ``ComfyUI`` in the checkout path.  The shipped
    ``scripts/comfy-driver.sh`` first changes into that checkout, however, so
    psutil sees only ``python main.py ... --port N``.  Admit that exact bare
    script plus a valid port flag as a *candidate*, not a confirmation: callers
    still require the pack's exact Init-node schema from Comfy's
    ``/object_info/DGXMonarchInit`` endpoint.
    """
    args = [str(a) for a in cmdline or []]
    main_args = [arg for arg in args if arg.endswith("main.py")]
    return bool(main_args) and (
        any("comfy" in arg.lower() for arg in args)
        or ("main.py" in main_args and _has_valid_port_flag(args))
    )


def _holds_comfy_checkout(folder: str) -> bool:
    return os.path.isdir(os.path.join(folder, "comfy")) and os.path.isfile(os.path.join(folder, "nodes.py"))


def comfy_tree(pid: int) -> bool | None:
    """Whether process ``pid`` runs ComfyUI from a ComfyUI checkout, or None when unreadable.

    The script's folder, or the working folder a bare ``main.py`` runs from,
    must hold ``comfy/`` and ``nodes.py`` beside it. ``looks_like_comfy`` admits
    any ``python main.py --port N``, so this tells ComfyUI from another program.
    """
    try:
        import psutil

        process = psutil.Process(pid)
        args = [str(arg) for arg in process.cmdline()]
        cwd = str(process.cwd())
    except Exception:
        return None
    scripts = [arg for arg in args if os.path.basename(arg) == "main.py"]
    folders = {os.path.dirname(os.path.join(cwd, script)) for script in scripts} | {cwd}
    return any(_holds_comfy_checkout(folder) for folder in folders)


class _NeverRaised(Exception):
    """Stands in for a psutil error class that a stub psutil lacks."""


def comfy_candidate_count() -> int | None:
    """Count Comfy-shaped processes, or return unknown on an incomplete scan.

    A zombie, or a process that exits during the scan, cannot be ComfyUI, so
    the scan skips it. A denied read, or a row the scan cannot classify, still
    leaves the count unknown.
    """
    try:
        import psutil

        count = 0
        for _process, args in _command_lines(psutil):
            if args is None:
                return None
            count += looks_like_comfy(args)
    except Exception:
        return None
    return count


def _command_lines(psutil: Any) -> Iterator[tuple[Any, list[str] | None]]:
    """Every live process with its command line, or with None where the read was denied."""
    withheld = object()
    zombie = getattr(psutil, "ZombieProcess", _NeverRaised)
    gone = getattr(psutil, "NoSuchProcess", _NeverRaised)
    denied = getattr(psutil, "AccessDenied", _NeverRaised)
    for process in psutil.process_iter(["cmdline", "pid"], ad_value=withheld):
        command = process.info.get("cmdline", withheld)
        if command is withheld:
            # psutil hands back ad_value for a zombie as well as for a denied
            # read. A zombie exists for an instant whenever any subprocess on
            # the box exits. Read the command line again to tell the two apart.
            try:
                command = process.cmdline()
            except (zombie, gone):
                continue
            except denied:
                yield process, None
                continue
        yield process, [str(arg) for arg in command] if isinstance(command, (list, tuple)) else []


def _tcp_connections(process: Any) -> Iterable[Any]:
    """A process's TCP sockets; psutil before 6.0 names the method ``connections``."""
    read = getattr(process, "net_connections", None) or process.connections
    return read(kind="tcp")


def argv_flag(args: list[str], name: str) -> str | None:
    """The value ComfyUI's argparse takes for a flag: ``name X`` or ``name=X``, the last one given.

    None when the flag is absent, "" when it stands without a value.
    """
    value = None
    for index, arg in enumerate(args):
        if arg == name:
            following = args[index + 1] if index + 1 < len(args) else ""
            value = "" if following.startswith("-") else following
        elif arg.startswith(f"{name}="):
            value = arg[len(name) + 1:]
    return value


def _argv_port(args: list[str]) -> int | None:
    """Return ComfyUI's configured port from argv, default 8188, or None if invalid."""
    value = argv_flag(args, "--port")
    try:
        port = 8188 if value is None else int(value)
    except ValueError:
        return None
    return port if 1 <= port <= 65535 else None


def _same_user(proc: object) -> bool:
    """True only when a process's effective UID matches this account."""
    try:
        uids_fn = getattr(proc, "uids", None)
        uids = uids_fn() if callable(uids_fn) else getattr(proc, "info", {}).get("uids")
    except Exception:
        return False
    if uids is None:
        return False
    effective = getattr(uids, "effective", uids[1] if isinstance(uids, (tuple, list)) and len(uids) > 1 else None)
    return isinstance(effective, int) and effective == os.geteuid()


def process_listens_on(pid: int, port: int) -> bool:
    """True when ``pid``, or a process above or below it, owns a TCP LISTEN socket on ``port``.

    A launcher that waits for ComfyUI and a helper that ComfyUI forked never
    listen themselves; the ComfyUI they belong to does.
    """
    try:
        import psutil

        def listens(process) -> bool:
            try:
                return any(
                    conn.status == psutil.CONN_LISTEN and conn.laddr and conn.laddr.port == port
                    for conn in _tcp_connections(process)
                )
            except Exception:
                return False

        process = psutil.Process(pid)
        return listens(process) or any(map(listens, (*process.parents(), *process.children(recursive=True))))
    except Exception:
        return False


# Python options whose value is the next argument.
_PYTHON_VALUE_OPTIONS = frozenset({"-W", "-X", "--check-hash-based-pycs"})


def _starting_comfy_candidate(cmdline: object) -> bool:
    """Admit a Python process whose own script is ``main.py``, before the checkout and the port are checked.

    A launcher such as ``uv run`` or ``timeout``, a module that starts ComfyUI
    after ``--``, and an editor or pager on the file all name ``main.py`` too,
    and none of them ever opens the port.
    """
    args = [str(a) for a in cmdline or []] if isinstance(cmdline, (list, tuple)) else []
    if not args or not os.path.basename(args[0]).lower().startswith("python"):
        return False
    rest = iter(args[1:])
    for arg in rest:
        if not arg.startswith("-"):
            return os.path.basename(arg) == "main.py"
        if arg in _PYTHON_VALUE_OPTIONS:
            next(rest, None)
        elif arg == "-" or (not arg.startswith(("--", "-W", "-X")) and set(arg) & {"c", "m"}):
            return False  # a program from stdin, or code or a module, not a script
    return False


def starting_comfy_processes() -> tuple[tuple[int, int], ...]:
    """Return ``(port, pid)`` pairs for same-user ComfyUI processes whose port nothing of theirs listens on yet."""
    found: list[tuple[int, int]] = []
    try:
        import psutil

        for proc in psutil.process_iter(["cmdline", "pid"]):
            try:
                cmdline = proc.info.get("cmdline")
                pid = proc.info.get("pid")
                if not isinstance(pid, int) or not _starting_comfy_candidate(cmdline):
                    continue
                if not _same_user(proc):
                    continue
                if any(
                    conn.status == psutil.CONN_LISTEN and conn.laddr
                    for conn in _tcp_connections(proc)
                ):
                    continue
                port = _argv_port([str(arg) for arg in cmdline or []])
                if port is not None and not process_listens_on(pid, port):
                    found.append((port, pid))
            except (psutil.Error, OSError):
                continue
    except Exception:
        pass
    return tuple(sorted(found))


def starting_frontend_verdicts(
    starting: Iterable[tuple[int, int]],
    answered: set[int],
    existing_labels: set[str],
    warn_status: str,
    *,
    listens_on=process_listens_on,
) -> list[tuple[str, str, str]]:
    """Build unobserved frontend-skew verdicts for starting ComfyUI processes."""
    verdicts: list[tuple[str, str, str]] = []
    seen = set(existing_labels)
    for port, pid in starting:
        if port in answered and listens_on(pid, port):
            continue
        label = f"127.0.0.1:{port}"
        if label in seen:
            label = f"{label} (pid {pid})"
        seen.add(label)
        verdicts.append((
            warn_status,
            label,
            f"unobserved: ComfyUI (pid {pid}) is starting and port {port} is not open yet, "
            "so its served frontend is unknown; wait for it to finish starting and re-run doctor",
        ))
    return verdicts


class ComfyAddresses(dict[str, int | None]):
    """``HOST:PORT`` of each place a local ComfyUI may answer, with the pid that listens there.

    ``gap`` says why the list may miss a ComfyUI, and is empty after a full
    process scan. A caller that acts on "no driver" must read it (``scan_gap``).
    ``others`` holds the addresses where only another account's process is known.
    """

    gap: str = ""
    others: frozenset[str] = frozenset()


def _own_address(ips: set[str], port: int) -> str:
    """One address that reaches a server listening on ``ips``: 127.0.0.1 wherever that does."""
    if ips & {"127.0.0.1", "0.0.0.0", ""}:  # noqa: S104 (read here, never bound)
        return f"127.0.0.1:{port}"
    ip = min(ips)
    if ip == "::":
        ip = "::1"  # asyncio binds :: for IPv6 alone, so 127.0.0.1 is refused there
    return f"[{ip}]:{port}" if ":" in ip else f"{ip}:{port}"


def _listen_addresses(psutil: Any, process: Any, args: list[str]) -> tuple[set[str], bool]:
    """Where to ask one ComfyUI-shaped process, and whether it is another account's.

    ComfyUI serves on the port its flags name and on no other. A process that
    listens there is asked nowhere else: a driver with an attached mesh also
    listens for Monarch on the fabric address, and HTTP must not be sent there.
    """
    own = _argv_port(args)
    listening: dict[int, set[str]] = {}
    theirs = False
    try:
        for conn in _tcp_connections(process):
            if conn.status == psutil.CONN_LISTEN and conn.laddr:
                listening.setdefault(conn.laddr.port, set()).add(conn.laddr.ip)
    except (psutil.Error, OSError):
        # Another account's process hides its sockets; its flags still name the address.
        theirs = not _same_user(process)
        if own is not None:
            listen = argv_flag(args, "--listen")
            listening = {own: set(("127.0.0.1" if listen is None else listen).split(","))}
    asked = {_own_address(listening[own], own)} if own in listening else {f"127.0.0.1:{port}" for port in listening}
    return asked, theirs


def find_comfy_ports() -> ComfyAddresses:
    """Discover where local ComfyUI instances may answer: candidates, not confirmations.

    HTTP consumers confirm a Comfy-specific endpoint before acting; this
    process pass only makes custom ports and addresses available to those probes.

    The pid lets the @latest resolver use the process's cwd (a relative argv[0]
    must never resolve against doctor's cwd). ``_ALWAYS_ASKED`` is always listed
    (pid None unless found), even without psutil."""
    mine, theirs = ComfyAddresses(), ComfyAddresses()
    try:
        import psutil

        for process, args in _command_lines(psutil):
            if args is None:
                mine.gap = "this account may not read the command line of every process"
            elif looks_like_comfy(args):
                addresses, foreign = _listen_addresses(psutil, process, args)
                (theirs if foreign else mine).update(dict.fromkeys(addresses, process.info.get("pid")))
    except Exception as exc:  # the fixed pair still covers the defaults
        mine.gap = f"the process list could not be read ({type(exc).__name__})"
    found = {**dict.fromkeys(_ALWAYS_ASKED), **theirs, **mine}
    ordered = ComfyAddresses(sorted(found.items(), key=lambda item: (port_of(item[0]), item[0])))
    ordered.gap, ordered.others = mine.gap, frozenset(theirs.keys() - mine.keys())
    return ordered


def scan_gap(addresses: Iterable[str]) -> str:
    """Why this list of addresses may miss a ComfyUI, or "" when nothing kept the scan from a full pass."""
    return getattr(addresses, "gap", "")


def port_of(address: str) -> int:
    """The port of a ``HOST:PORT``."""
    return int(address.rpartition(":")[2])


def driver_candidates(addresses: Iterable[str] | None = None) -> tuple[str, ...]:
    """The addresses that status, doctor, gate and top ask, out of ``addresses`` or a new scan.

    Another account's driver is left out, since its faults are not this account's to mend, but not on a port
    that is always asked: a ComfyUI in a container can be there. Update and setup check the whole list."""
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


def _confirmed_driver(candidate: str) -> bool | None:
    """Confirm the pack's Init-node schema through Comfy's object-info endpoint.

    Return ``None`` when the answer proves nothing about the pack: a timeout or
    transport error, an HTTP error other than a missing route (a 401 or 403
    from a login layer, a 429, a 5xx from a busy server), an answer from
    another address after a redirect, an error page included, or a 200 whose
    body is not JSON (a login page served as success, a cut body). Connection
    refusal, a missing route (404, 410) answered by the probed address itself,
    and a schema mismatch return ``False``. Callers publishing activity or
    lease state must preserve this distinction.
    """
    import http.client
    import json

    url = f"http://{candidate}/object_info/{_INIT_NODE}"
    try:
        with loopback_http.urlopen(url, timeout=_CONFIRM_TIMEOUT_S) as response:
            if getattr(response, "geturl", lambda: url)() != url:
                return None
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        return False if route_is_absent(exc, url) else None
    except urllib.error.URLError as exc:
        return False if isinstance(exc.reason, ConnectionRefusedError) else None
    except (TimeoutError, OSError, http.client.HTTPException):
        return None
    except Exception:
        return None  # an answer that cannot be read shows neither this pack nor its absence
    return _init_schema(payload)


def _live_worker_count(candidate: str) -> int:
    """Optional telemetry ranking; failure leaves confirmation intact."""
    import json

    try:
        with loopback_http.urlopen(f"http://{candidate}/dgxm/telemetry", timeout=_TELEMETRY_TIMEOUT_S) as response:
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

    match = _HOST.fullmatch(host) if isinstance(host, str) else None
    if match is None or not 1 <= int(match.group(2)) <= 65535:
        raise ValueError(HOST_SHAPE)
    if match.group(1) is not None:
        try:
            ipaddress.IPv6Address(match.group(1))
        except ValueError:
            raise ValueError(HOST_SHAPE) from None
    return host


def resolve_driver_host(host: str | None, addresses: Iterable[str]) -> str:
    """Honor an explicit host; otherwise prefer this account's confirmed drivers, then a live mesh.

    ``dgxm gate`` queues a run on the driver named here. Another account's among the
    ``driver_candidates`` is taken only when none of this account answers."""
    if host:
        return host
    others: frozenset[str] = getattr(addresses, "others", frozenset())
    live = {asked: workers for asked in driver_candidates(addresses) if (workers := probe_driver(asked)) is not None}
    # The first of equals wins, so the lowest port does.
    return max(live, key=lambda address: (address not in others, live[address] > 0), default=_ALWAYS_ASKED[0])


def driver_probe(host: str | None, addresses: Iterable[str]) -> tuple[str | None, bool]:
    """Return a confirmed driver and whether discovery reached a definite answer.

    The second value is True if a driver confirmed or every candidate answered.
    A timeout leaves absence unproven; mutation callers must not treat that as an
    idle host. So does a process scan with a ``gap``, unless the operator named
    the ``host`` to ask in its place.
    """
    candidates = [host] if host else []
    candidates.extend(addresses)
    observed = bool(host) or not scan_gap(addresses)
    for candidate in dict.fromkeys(candidates):
        confirmed = _confirmed_driver(candidate)
        if confirmed:
            return candidate, True
        observed = observed and confirmed is False
    return None, observed
