"""Read the processes of this box: which of them are ComfyUI, what their flags say and where they listen.

No request is sent from here. ``comfy_ports`` turns what this module reads into the addresses to ask.
"""
from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from typing import Any

_PROC = "/proc"


def _has_valid_port_flag(args: list[str]) -> bool:
    """Accept a valid Comfy ``--port N`` or ``--port=N`` argument."""
    return argv_flag(args, "--port") is not None and argv_port(args) is not None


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
    A process in a container names folders of its own file system, which
    ``/proc/PID/root`` opens.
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
    return any(_holds_comfy_checkout(root + folder) for folder in folders for root in ("", f"{_PROC}/{pid}/root"))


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
        for _process, args in command_lines(psutil):
            if args is None:
                return None
            count += looks_like_comfy(args)
    except Exception:
        return None
    return count


def command_lines(psutil: Any) -> Iterator[tuple[Any, list[str] | None]]:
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


def listening_ports(psutil: Any, process: Any) -> dict[int, set[str]] | None:
    """The addresses a process listens on, by port, or None where its sockets may not be read.

    ProcessLookupError when it has ended, so that it is taken for no ComfyUI that runs.
    """
    listening: dict[int, set[str]] = {}
    try:
        for conn in _tcp_connections(process):
            if conn.status == psutil.CONN_LISTEN and conn.laddr:
                listening.setdefault(conn.laddr.port, set()).add(conn.laddr.ip)
    except getattr(psutil, "NoSuchProcess", _NeverRaised) as exc:
        raise ProcessLookupError from exc
    except (psutil.Error, OSError):
        return None
    return listening


# The shortest start of a flag that argparse takes for it. One that is shorter also fits another flag of
# ComfyUI, such as --preview-method or --list-feature-flags, and ComfyUI does not start with it.
_SHORTEST = {"--port": "--po", "--listen": "--liste",
             "--front-end-version": "--front-end-v", "--front-end-root": "--front-end-r"}


def argv_flag(args: list[str], name: str) -> str | None:
    """The value ComfyUI's argparse takes for a flag: ``name X`` or ``name=X``, the last one given.

    None when the flag is absent, "" when it stands without a value. argparse
    also takes the start of a name, such as ``--front-end-v``, as long as it
    fits no other flag.
    """
    value = None
    for index, arg in enumerate(args):
        given, equals, inline = arg.partition("=")
        if not (given.startswith(_SHORTEST[name]) and name.startswith(given)):
            continue
        if equals:
            value = inline
        else:
            following = args[index + 1] if index + 1 < len(args) else ""
            value = "" if following.startswith("-") else following
    return value


def argv_port(args: list[str]) -> int | None:
    """Return ComfyUI's configured port from argv, default 8188, or None if invalid."""
    value = argv_flag(args, "--port")
    try:
        port = 8188 if value is None else int(value)
    except ValueError:
        return None
    return port if 1 <= port <= 65535 else None


def takes_any_port(args: list[str]) -> bool:
    """Whether the flags leave the port to the system, as ``--port 0`` does. Only its open port then tells which."""
    return set(argv_flag(args, "--port") or "") == {"0"}


def same_user(proc: object) -> bool:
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


def pids_above(pid: int) -> set[int]:
    """The processes that ``pid`` descends from; none when they cannot be read."""
    try:
        import psutil

        return {parent.pid for parent in psutil.Process(pid).parents()}
    except Exception:
        return set()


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


def runs_comfy(args: list[str], pid: Any) -> bool:
    """Whether a process is ComfyUI itself, as far as this account can tell, and no launcher or editor beside it.

    This decides without an answer over HTTP, for a ComfyUI that gives none
    yet. The checkout decides. Where the folder may not be read, as with
    another account's process, a command line that names ComfyUI is enough, and
    so is a plain ``python main.py`` with ``--listen`` or ``--port``.
    """
    if not _starting_comfy_candidate(args):
        return False
    tree = comfy_tree(pid)
    if tree is not None:
        return tree
    return any("comfy" in arg.lower() for arg in args) or (
        any(os.path.normpath(arg) == "main.py" for arg in args)
        and any(argv_flag(args, name) is not None for name in ("--listen", "--port")))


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
                if not same_user(proc):
                    continue
                if any(
                    conn.status == psutil.CONN_LISTEN and conn.laddr
                    for conn in _tcp_connections(proc)
                ):
                    continue
                port = argv_port([str(arg) for arg in cmdline or []])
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
    """Build unobserved frontend-skew verdicts for ComfyUI processes whose port is not open."""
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
            f"unobserved: ComfyUI (pid {pid}) runs, but its port {port} is not open here: it is still starting, "
            "or it is in a container that publishes another port. Its served frontend is unknown; if it is "
            "starting, wait until it is up and re-run doctor",
        ))
    return verdicts
