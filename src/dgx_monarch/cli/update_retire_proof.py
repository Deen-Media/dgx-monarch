"""Which processes that refuse inspection hold no old release slot, each proven from the system's own records.

``update_retire_remote`` holds every slot for a process that does not show its
open files. Four are left out, each only once the system itself says what it
is, never by a name, an argument or the account alone: the user manager, its
PAM helper, an ssh login process and the system's ssh-agent.

Shipped before that module's text in the same globals
(``update_installation.retire_script``). Stdlib only, Python 3.9.
"""
from __future__ import annotations

import os
import pwd
import re
import stat
import subprocess
from collections.abc import Callable
from pathlib import Path

UNIT_PROPERTIES = ("Id", "LoadState", "ActiveState", "MainPID", "ControlGroup",
                   "ExecMainStartTimestampMonotonic", "ActiveEnterTimestampMonotonic")


def stat_fields(process: Path) -> list[str]:
    """The fields of ``stat`` after the command name: state, parent, ..., start time at index 19."""
    return (process / "stat").read_text(errors="replace").rpartition(")")[2].split()


def parent_and_start(process: Path) -> tuple[int, int]:
    fields = stat_fields(process)
    if len(fields) < 20:
        raise ValueError("process record is incomplete")
    return int(fields[1]), int(fields[19])


def status_row(process: Path, key: str) -> list[str]:
    """The values of one line of ``status``, which the kernel shows for every process."""
    lines = (process / "status").read_text(errors="replace").splitlines()
    rows = [line.partition(":")[2].split() for line in lines if line.startswith(key + ":")]
    if len(rows) != 1:
        raise ValueError(f"process status has no single {key} line")
    return rows[0]


def system_unit(name: str) -> dict[str, str]:
    """What the system manager says of one active service with a process; any other answer is empty and proves nothing."""
    command = ["systemctl", "show", name, "--no-pager", *("--property=" + key for key in UNIT_PROPERTIES)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=10)
    except (OSError, subprocess.SubprocessError):
        return {}
    rows = [line.partition("=")[::2] for line in result.stdout.splitlines()]
    fields = dict(rows)
    if (result.returncode or len(rows) != len(UNIT_PROPERTIES) or set(fields) != set(UNIT_PROPERTIES)
            or (fields["LoadState"], fields["ActiveState"]) != ("loaded", "active")
            or any(not re.fullmatch("[1-9][0-9]*", fields[key]) for key in UNIT_PROPERTIES
                   if key == "MainPID" or key.endswith("Monotonic"))):
        return {}
    return fields


def agent_program() -> os.stat_result:
    """The system's ssh-agent program itself, never what a link at that path names."""
    return os.lstat("/usr/bin/ssh-agent")


def account_groups(account: pwd.struct_passwd) -> list[int]:
    """Every group the group database gives this account, its own included."""
    return os.getgrouplist(account.pw_name, account.pw_gid)


def is_ssh_agent(process: Path) -> bool:
    """Whether the process runs the system's ssh-agent, which needs no file of a slot, whoever started it.

    The program is root's and set-group-id to a group this account is not in.
    An account gets that group as its saved group only by running such a
    program, and loses it by running any other. For a set-group-id program the
    loader ignores the library paths in the environment, so it maps nothing
    from a slot, and a file it inherited open outlives the slot's removal. A
    system whose agent has no such group proves nothing here. The name only
    confirms what the groups say.
    """
    account = pwd.getpwuid(os.geteuid())
    program = agent_program()
    group = program.st_gid
    own, user = str(account.pw_gid), str(account.pw_uid)
    return (stat.S_ISREG(program.st_mode) and program.st_uid == 0 and not program.st_mode & 0o022
            and program.st_mode & (stat.S_ISGID | stat.S_IXGRP) == stat.S_ISGID | stat.S_IXGRP
            and group not in account_groups(account)
            and str(group) not in status_row(process, "Groups")
            and status_row(process, "Uid") == [user] * 4
            and status_row(process, "Gid") == [own, own, str(group), own]
            and status_row(process, "Name") == ["ssh-agent"])


def service_process(proc: Path, pid: int, unit: Callable[[str], dict[str, str]]) -> tuple[object, ...] | None:
    """Evidence that a process is one the system manager's own services account for, or None.

    - The user manager: the main process of this account's ``user@`` service.
    - Its PAM helper: a child of that process, in exactly the manager's own
      ``init.scope``, that started before the manager finished starting, so
      before it ran anything for this user.
    - An ssh login process: its parent runs as root and is a child of the main
      process of the system's ssh service. What it starts is no such child.
    """
    parent, start = parent_and_start(proc / str(pid))
    name = f"user@{os.geteuid()}.service"
    manager = unit(name)
    if manager and manager["Id"] == name:
        main = int(manager["MainPID"])
        main_start = parent_and_start(proc / str(main))[1]
        if pid == main:
            return ("user manager", pid, start)
        if parent == main:
            group = (proc / str(pid) / "cgroup").read_text()
            tick = 1_000_000 // os.sysconf("SC_CLK_TCK")
            starting = int(manager["ActiveEnterTimestampMonotonic"]) - int(manager["ExecMainStartTimestampMonotonic"])
            if group == f"0::{manager['ControlGroup']}/init.scope\n" and 0 <= (start - main_start) * tick <= starting + tick:
                return ("user manager helper", pid, start, main, main_start)
            return None
    for service in ("ssh.service", "sshd.service"):
        daemon = unit(service)
        if not daemon or daemon["Id"] not in ("ssh.service", "sshd.service"):
            continue
        main = int(daemon["MainPID"])
        login, login_start = parent_and_start(proc / str(parent))
        if login == main and all(status_row(proc / str(row), "Uid") == ["0"] * 4 for row in (parent, main)):
            return ("ssh login", pid, start, parent, login_start, main, parent_and_start(proc / str(main))[1])
    return None


def proofs(proc: Path) -> Callable[[int], tuple[object, ...] | None]:
    """One look: the evidence that lets a process out, or None. A look asks for each unit once, so for three at most.

    The evidence holds the start time of every process it rests on. The caller
    looks twice, and only the same evidence twice counts.
    """
    asked: dict[str, dict[str, str]] = {}

    def unit(name: str) -> dict[str, str]:
        if name not in asked:
            asked[name] = system_unit(name)
        return asked[name]

    def look(pid: int) -> tuple[object, ...] | None:
        try:
            start = parent_and_start(proc / str(pid))[1]
            if is_ssh_agent(proc / str(pid)):
                return ("ssh agent", pid, start) if parent_and_start(proc / str(pid))[1] == start else None
        except (OSError, ValueError, KeyError):
            pass  # no such account, program or record: it may still be one of the others
        try:
            return service_process(proc, pid, unit)
        except (OSError, ValueError):
            return None

    return look
