"""Review-bound lifecycle control for an existing owner ComfyUI user unit.

This adapter never installs a unit, invokes a shell, or controls persistent
Monarch Workers. Unsupported unit layouts require an explicit adapter.
"""

from __future__ import annotations

import asyncio
import grp
import ipaddress
import os
import pwd
import re
import shlex
import socket
import stat
import subprocess
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..cli.private_group import has_access_list
from ..cli.proc_identity import LOOP_MODULE
from ..config_schema import DRIVER_UNIT_PATTERN, WORKER_UNITS
from .contracts import StudioError, digest
from .interpreter_trust import verify_python_environment

# Couplings that would carry a stop, restart or start of the driver to another service, or undo a stop:
# the driver's own forward ones, and the reverse ones systemd records on the driver for another service's
# PartOf=, BindsTo=, Requires=, Requisite=, Upholds= and Conflicts=. A Wants= on the driver (WantedBy=),
# such as the Studio unit's own, carries none of these.
_COUPLINGS = ("Conflicts", "PartOf", "BindsTo", "PropagatesStopTo", "Requires", "Wants", "Requisite", "Upholds",
              "OnFailure", "OnSuccess", "ConsistsOf", "BoundBy", "RequiredBy", "RequisiteOf", "UpheldBy", "ConflictedBy")
# Units of any type that would start the driver again after a stop: a socket, timer or path unit that
# triggers it, and a unit whose OnFailure= or OnSuccess= names it.
_STARTERS = ("TriggeredBy", "OnFailureOf", "OnSuccessOf")
_HELPERS = ("ExecStartPre", "ExecStartPost", "ExecStop", "ExecStopPost", "ExecReload", "ExecCondition")
# systemctl prints one line per entry for these: none at all when the unit has no entry, and
# several when it has several. Every other property has exactly one line, also when it is empty.
_ENTRY_LISTS = ("ExecStart", *_HELPERS, "EnvironmentFiles")
_PROPERTIES = (
    "Id", "LoadState", "ActiveState", "SubState", "FragmentPath", "DropInPaths", "NeedDaemonReload",
    "MainPID", "ControlGroup", "User", "Transient", "InvocationID", "UnitFileState", "Restart",
    *_COUPLINGS, *_STARTERS, *_ENTRY_LISTS, "KillMode",
)
# Drop-ins under these directories come with the distribution, such as the
# service.d/10-timeout-abort.conf some ship for every user service.
VENDOR_DIRECTORIES = (Path("/usr/lib/systemd/user"), Path("/usr/local/lib/systemd/user"))
_IDENTITY_LIMIT = 4 * 1024 * 1024
_MARKERS = {"main.py": ("import comfy.options", "import folder_paths"),
            "server.py": ("class PromptServer",), "execution.py": ("class PromptExecutor",),
            "nodes.py": ("NODE_CLASS_MAPPINGS",), "folder_paths.py": ("folder_names_and_paths",)}
_ACTIONS = {"start", "stop", "restart"}


def _refuse(message: str) -> StudioError:
    return StudioError("driver_service_identity", message, 409)


def _unsettled(unit: str, active: str, sub: str, pid: int) -> str:
    """Why a unit that is neither running nor stopped is refused, and the way out."""
    if active == "failed":
        return (f"systemd shows the driver unit {unit} as failed. Read the cause with journalctl --user -u {unit} "
                f"-n 50, run systemctl --user reset-failed {unit}, then review again or start it with "
                f"systemctl --user start {unit}.")
    return (f"The driver unit {unit} is {active} ({sub}) with main process {pid}, so Studio cannot take it as "
            f"running or stopped. Check systemctl --user status {unit} and review again once it is one of the two.")


def validate_unit_name(unit: str) -> None:
    if not DRIVER_UNIT_PATTERN.fullmatch(unit):
        raise _refuse("Select an existing systemd user service by exact unit name.")
    if unit in WORKER_UNITS:
        raise _refuse("Persistent Monarch Worker services cannot be selected as the ComfyUI driver.")


def _others_can_write(info: os.stat_result, where: Path | str | int) -> bool:
    """Write access for anyone but the owner, including POSIX access lists.

    Group write counts only when the group holds another user or the path
    carries a POSIX access list. A group of just the owner (the usual umask 002
    setup) without an access list grants nothing more. ``where`` is a
    descriptor or a path; a path's list is read on the entry it resolves to,
    as a followed stat describes it (a link's own stat reads 0777 and is
    refused above).
    """
    if info.st_mode & 0o002:
        return True
    if not info.st_mode & 0o020:
        return False
    try:
        owner = pwd.getpwuid(info.st_uid).pw_name
        group = grp.getgrgid(info.st_gid)
        members = {entry.pw_name for entry in pwd.getpwall() if entry.pw_gid == info.st_gid} | set(group.gr_mem)
    except KeyError:
        return True
    if members - {owner}:
        return True
    return has_access_list(where if isinstance(where, int) else os.path.realpath(where))


def _record(path: Path, owners: frozenset[int], *, limit: int = _IDENTITY_LIMIT) -> tuple[dict[str, Any], bytes]:
    """The identity record and the bytes of one file, read once through a descriptor that follows no link."""
    try:
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid not in owners or _others_can_write(metadata, path):
            raise _refuse("Driver unit and source files must be regular, owner-controlled files no other user can write.")
        if metadata.st_size > limit:
            raise _refuse("Driver identity file exceeds the supported size limit.")
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        try:
            opened = os.fstat(descriptor)
            chunks: list[bytes] = []
            size = 0
            while chunk := os.read(descriptor, limit + 1 - size):
                chunks.append(chunk)
                size += len(chunk)
                if size > limit:
                    raise _refuse("Driver identity file exceeds the supported size limit.")
        finally:
            os.close(descriptor)
        content = b"".join(chunks)
        after = path.lstat()
        identity = (metadata.st_dev, metadata.st_ino, metadata.st_size, metadata.st_mtime_ns)
        if (identity != (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns)
                or identity != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) or size != metadata.st_size):
            raise _refuse("Driver identity changed while it was being inspected.")
        return {"path": str(path), "device": metadata.st_dev, "inode": metadata.st_ino,
                "mode": metadata.st_mode, "uid": metadata.st_uid, "digest": digest(content.hex())}, content
    except OSError as exc:
        raise _refuse("Driver identity file is unavailable.") from exc


def _direct_command(serialized: str) -> tuple[Path, Path, list[str]]:
    match = re.fullmatch(r"\{\s*path=([^;]+?)\s*;\s*argv\[\]=(.*?)\s*;\s*ignore_errors=no\s*;.*\}", serialized)
    if not match or "} {" in serialized or "\\" in match[2]:
        raise _refuse("Driver ExecStart must be one directly inspectable Python command.")
    executable = Path(match[1])
    try:
        argv = shlex.split(match[2])
    except ValueError as exc:
        raise _refuse("Driver command serialization is ambiguous.") from exc
    if not argv or argv[0] != str(executable) or not executable.is_absolute():
        raise _refuse("Driver command must use an absolute Python executable.")
    if any(argv[index:index + 2] == ["-m", LOOP_MODULE] for index in range(len(argv) - 1)):
        # The Worker service's own form, as setup and the sweep match it. The word "worker"
        # in an account, a folder or an argument (an output directory) makes no Worker.
        raise _refuse("A Worker command cannot be selected as the ComfyUI driver.")
    if not re.fullmatch(r"python(?:3(?:\.\d+)?)?", executable.name):
        raise _refuse("Driver wrappers and arbitrary service commands are unsupported.")
    arguments = argv[1:]
    while arguments and arguments[0] in {"-u", "-B"}:
        arguments = arguments[1:]
    if not arguments:
        raise _refuse("Driver command has no ComfyUI entrypoint.")
    main = Path(arguments[0])
    if not main.is_absolute() or main.name != "main.py":
        raise _refuse("Driver command must invoke an absolute verified ComfyUI main.py.")
    return executable, main, argv


_LISTEN_OPTIONS = ("--listen", "--port", "--tls-keyfile", "--tls-certfile")


def listen_endpoint(argv: list[str]) -> dict[str, Any]:
    """The scheme, addresses and port ComfyUI serves, read from its own argv.

    ComfyUI's defaults apply when an option is absent: 127.0.0.1 and port 8188,
    and a bare --listen means 0.0.0.0 and ::. argparse would also accept an
    abbreviated option, so an abbreviation is refused rather than guessed.
    """
    arguments = argv[1:]
    while arguments and arguments[0] in {"-u", "-B"}:
        arguments = arguments[1:]
    arguments = arguments[1:]  # the verified main.py
    values: dict[str, str] = {}
    index = 0
    while index < len(arguments):
        name, has_value, value = arguments[index].partition("=")
        if name.startswith("--") and name not in _LISTEN_OPTIONS and any(option.startswith(name) for option in _LISTEN_OPTIONS):
            raise _refuse("Driver command abbreviates a listen option; spell --listen, --port and the TLS options in full.")
        if name in _LISTEN_OPTIONS:
            following = arguments[index + 1] if index + 1 < len(arguments) else None
            if not has_value and following is not None and not following.startswith("-"):
                value, index = following, index + 1
            elif not has_value and name != "--listen":
                raise _refuse("Driver command gives a listen option without its value.")
            values[name] = value if has_value or value else "0.0.0.0,::"
        index += 1
    addresses = values.get("--listen", "127.0.0.1").split(",")
    try:
        port = int(values.get("--port", "8188"))
    except ValueError as exc:
        raise _refuse("Driver command gives a port that is not a number.") from exc
    if not 1 <= port <= 65535 or any(not address for address in addresses):
        raise _refuse("Driver command gives an unusable listen address or port.")
    scheme = "https" if values.get("--tls-keyfile") and values.get("--tls-certfile") else "http"
    return {"scheme": scheme, "addresses": addresses, "port": port}


def _bindable(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Whether this host owns the address; binding port 0 sends nothing."""
    family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_DGRAM) as probe:
            probe.bind((str(address), 0))
    except OSError:
        return False
    return True


def _serves(address: str, host: str) -> bool:
    if address.lower() == host:
        return True
    try:
        bound = ipaddress.ip_address(address)
        wanted = ([ipaddress.ip_address("127.0.0.1"), ipaddress.ip_address("::1")] if host == "localhost"
                  else [ipaddress.ip_address(host)])
    except ValueError:
        return False  # A host name other than localhost cannot be proven to reach this unit.
    return any(bound == target or (bound.is_unspecified and bound.version == target.version
                                   and (target.is_loopback or _bindable(target)))
               for target in wanted)


def origin_mismatch(endpoint: dict[str, Any], origin: str) -> str | None:
    """Why this unit does not serve the --driver origin, or None when it does."""
    parts = urlsplit(origin)
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:
        return "The --driver origin has an invalid port."
    host = (parts.hostname or "").lower()
    if (parts.scheme == endpoint["scheme"] and port == endpoint["port"]
            and any(_serves(address, host) for address in endpoint["addresses"])):
        return None
    return (f"The selected driver service serves {endpoint['scheme']} on {', '.join(endpoint['addresses'])} "
            f"port {endpoint['port']}, not the --driver origin; select the unit that runs that driver.")


class DriverService:
    def __init__(self, unit: str, *, origin: str | None = None):
        validate_unit_name(unit)
        self.unit = unit
        # The --driver origin this unit must serve; jobs and reviews track that origin.
        self.origin = origin
        self.uid = os.getuid()
        # The owner's user unit directories, as unit.unit_path finds Studio's own: an absolute
        # $XDG_CONFIG_HOME of this process first, then ~/.config.
        config = os.environ.get("XDG_CONFIG_HOME", "")
        home = Path(pwd.getpwuid(self.uid).pw_dir) / ".config"
        self.owner_roots = tuple(dict.fromkeys(
            [*([Path(config) / "systemd/user"] if os.path.isabs(config) else []), home / "systemd/user"]))

    def _show(self) -> dict[str, str]:
        try:
            result = subprocess.run(
                ["systemctl", "--user", "show", "--no-pager", "--property=" + ",".join(_PROPERTIES), "--", self.unit],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                timeout=5, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise _refuse("The owner user service manager is unavailable.") from exc
        if result.returncode or len(result.stdout) > 131072:
            raise _refuse("The selected driver service cannot be inspected.")
        values: dict[str, list[str]] = {name: [] for name in _ENTRY_LISTS}
        try:
            # systemd prints the properties in its own order, so they are read by name only.
            for line in result.stdout.decode("utf-8").splitlines():
                name, value = line.split("=", 1)
                values.setdefault(name, []).append(value)
        except (UnicodeError, ValueError) as exc:
            raise _refuse("The user service manager returned an unsupported identity record.") from exc
        if set(values) != set(_PROPERTIES) or any(
                len(lines) != 1 for name, lines in values.items() if name not in _ENTRY_LISTS):
            raise _refuse("The user service manager omitted required identity properties.")
        # A line break never matches in _direct_command, so two ExecStart entries cannot read as one command.
        return {name: "\n".join(lines) for name, lines in values.items()}

    def _unit_file(self, value: str, *, dropin: bool = False) -> dict[str, Any]:
        """The record of the unit file or one drop-in; a vendor drop-in may belong to root."""
        path = Path(value)
        vendor = dropin and any(path.is_relative_to(root) for root in VENDOR_DIRECTORIES)
        if (not path.is_absolute() or ".." in path.parts
                or not (vendor or any(path.is_relative_to(root) for root in self.owner_roots))):
            raise _refuse("Only units installed in the current owner's user-service directory are supported.")
        if any(part.is_symlink() for part in [path, *path.parents]):
            raise _refuse("Symlinked service units and drop-ins are unsupported.")
        return _record(path, frozenset({0, self.uid} if vendor else {self.uid}))[0]

    def _process(self, pid: int, argv: list[str], cgroup: str) -> dict[str, Any]:
        root = Path("/proc") / str(pid)
        try:
            if root.stat().st_uid != self.uid:
                raise _refuse("The driver process belongs to another owner.")
            actual = root.joinpath("cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
            groups = root.joinpath("cgroup").read_text().splitlines()
            start = root.joinpath("stat").read_text().rsplit(")", 1)[1].split()[19]
        except (OSError, UnicodeError, IndexError) as exc:
            raise _refuse("The driver process identity is unavailable or changed during inspection.") from exc
        if actual != argv or not cgroup or not any(line.split(":", 2)[-1] == cgroup for line in groups):
            raise _refuse("The running process does not match the reviewed ComfyUI command and service cgroup.")
        return {"pid": pid, "start_ticks": start, "command_digest": digest(actual), "cgroup": cgroup}

    def inspect(self) -> dict[str, Any]:
        fields = self._show()
        if fields["Id"] != self.unit or fields["LoadState"] != "loaded" or fields["Transient"] != "no":
            raise _refuse("Driver unit must be an existing loaded, non-transient owner service.")
        if fields["NeedDaemonReload"] != "no":
            raise _refuse("Driver unit files and the service manager differ; reconcile them before review.")
        if fields["EnvironmentFiles"]:
            raise _refuse("External environment files require an additional reviewed identity binding.")
        if fields["KillMode"] not in {"control-group", "mixed"}:
            raise _refuse("Driver service must retain control over its complete process group.")
        if fields["User"] not in {"", str(self.uid), pwd.getpwuid(self.uid).pw_name}:
            raise _refuse("Driver unit specifies another process owner.")
        if any(fields[name] for name in _HELPERS):
            raise _refuse("Driver lifecycle helper commands require a separately reviewed adapter.")
        for name in _COUPLINGS:
            if any(item.endswith(".service") for item in fields[name].split()):
                raise _refuse("Driver lifecycle is coupled to another service; this adapter cannot control it safely.")
        if any(fields[name].split() for name in _STARTERS):
            raise _refuse("Another unit would start the driver again after a stop: a socket, timer or path unit "
                          "that triggers it, or a unit whose OnFailure= or OnSuccess= names it; this adapter "
                          "cannot control it safely.")
        unit_files = [self._unit_file(fields["FragmentPath"])]
        try:
            drop_ins = shlex.split(fields["DropInPaths"])
        except ValueError as exc:
            raise _refuse("Driver drop-in paths cannot be inspected.") from exc
        unit_files.extend(self._unit_file(path, dropin=True) for path in drop_ins)
        executable, main, argv = _direct_command(fields["ExecStart"])
        endpoint = listen_endpoint(argv)
        mismatch = origin_mismatch(endpoint, self.origin) if self.origin is not None else None
        if mismatch:
            raise _refuse(mismatch)
        interpreter, interpreter_stat, interpreter_env = verify_python_environment(
            executable,
            frozenset({0, self.uid}),
            others_can_write=_others_can_write,
            untrusted_error=_refuse,
            unavailable_error=_refuse,
        )
        source = []
        for filename, markers in _MARKERS.items():
            record, content = _record(main.parent / filename, frozenset({self.uid}))
            text = content.decode(errors="replace")
            if any(marker not in text for marker in markers):
                raise _refuse("Driver entrypoint lacks the required ComfyUI source identity markers.")
            source.append(record)
        try:
            pid = int(fields["MainPID"])
        except ValueError as exc:
            raise _refuse("Driver process identity is unknown.") from exc
        state = (fields["ActiveState"], fields["SubState"])
        if state == ("active", "running") and pid > 0:
            process = self._process(pid, argv, fields["ControlGroup"])
        elif state == ("inactive", "dead") and pid == 0:
            process = None
        else:
            raise _refuse(_unsettled(self.unit, *state, pid))
        config = {"unit": self.unit, "owner_uid": self.uid, "unit_files": unit_files,
                  "source_files": source, "exec_digest": digest(argv), "listen": endpoint,
                  "executable": str(executable), "interpreter": str(interpreter),
                  "interpreter_identity": [interpreter_stat.st_dev, interpreter_stat.st_ino, interpreter_stat.st_mtime_ns],
                  "interpreter_environment": interpreter_env,
                  "service_policy": {name: fields[name] for name in ("UnitFileState", "Restart", "KillMode")}}
        return {"schema_version": 1, "role": "comfyui_driver", "config": config,
                "config_digest": digest(config), "state": state[0], "substate": state[1],
                "process": process, "invocation_id": fields["InvocationID"]}

    def _check_action(self, action: str, reviewed: dict[str, Any]) -> dict[str, Any]:
        if action not in _ACTIONS:
            raise _refuse("Unsupported driver service action.")
        before = self.inspect()
        if before != reviewed:
            raise _refuse("Driver unit, source, state, or process changed after review; review again.")
        if action == "start" and before["state"] != "inactive":
            raise _refuse("Start requires a reviewed stopped driver.")
        if action in {"stop", "restart"} and before["state"] != "active":
            raise _refuse("Stop or restart requires a reviewed running driver.")
        return before

    @staticmethod
    def _issue(action: str, unit: str) -> int | None:
        try:
            result = subprocess.run(
                ["systemctl", "--user", action, "--", unit],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=30, check=False,
            )
            return result.returncode
        except (OSError, subprocess.TimeoutExpired):
            return None

    async def perform(self, action: str, reviewed: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        unit = self.unit
        try:
            before = await asyncio.to_thread(self._check_action, action, reviewed)
        except StudioError as exc:
            # Nothing was sent, so this outcome is known.
            return "failed", {"source": "owner_service", "unit": unit, "action": action, "reviewed_identity": reviewed,
                              "refusal": {"code": exc.code, "message": str(exc)},
                              "recovery": "The driver command was refused before it was sent; review again."}
        code = await asyncio.to_thread(self._issue, action, unit)
        return await self._verify(action, unit, reviewed, before, code)

    async def stop_for_update(self, reviewed: dict[str, Any], origin: str) -> tuple[str, dict[str, Any]]:
        """Keep the final queue observation and the stop in one worker submission."""
        import aiohttp

        from .comfy import ComfyClient
        from .update_queue import QueueRefusal, require_idle

        unit = self.unit
        issued = False

        async def stop() -> tuple[dict[str, Any], int | None]:
            nonlocal issued
            # The companion session belongs to its own event loop. Keep this
            # session open until dispatch so closing it cannot delay the stop.
            client = ComfyClient(origin)
            async with AsyncExitStack() as responses:
                before = self._check_action("stop", reviewed)
                if self.origin != origin or self.unit != unit:
                    raise _refuse("Driver binding changed before the queue check.")
                await require_idle(client, origin, before, responses, worker=True)
                if self.origin != origin or self.unit != unit:
                    raise _refuse("Driver binding changed during the queue check.")
                issued = True
                return before, self._issue("stop", unit)

        def dispatch() -> tuple[dict[str, Any], int | None]:
            # A cancelled queue read on this loop is distinct from cancellation
            # of the caller, which waits for this worker to settle.
            try:
                return asyncio.run(stop())
            except (OSError, ValueError, RuntimeError, aiohttp.ClientError, asyncio.CancelledError) as exc:
                if not issued:
                    if isinstance(exc, StudioError):
                        raise
                    raise QueueRefusal() from exc
                # Response teardown can fail after the command. Do not describe
                # that as a refusal or authorize cleanup from readback alone.
                return reviewed, None

        before, code = await asyncio.to_thread(dispatch)
        return await self._verify("stop", unit, reviewed, before, code)

    async def _verify(self, action: str, unit: str, reviewed: dict[str, Any], before: dict[str, Any],
                      code: int | None) -> tuple[str, dict[str, Any]]:
        receipt: dict[str, Any] = {"source": "owner_service", "unit": unit, "action": action,
                                   "reviewed_identity": reviewed, "exit_code": code}
        try:
            after = await asyncio.to_thread(self.inspect)
        except StudioError as exc:
            receipt.update(verification="unknown", verification_error=str(exc))
            return "unknown", receipt
        receipt["observed_identity"] = after
        expected = "inactive" if action == "stop" else "active"
        verified = code == 0 and after["config_digest"] == before["config_digest"] and after["state"] == expected
        if action == "restart":
            verified = verified and after["process"] != before["process"] and after["invocation_id"] != before["invocation_id"]
        receipt["verification"] = "verified" if verified else "unknown"
        return ("succeeded" if verified else "unknown"), receipt
