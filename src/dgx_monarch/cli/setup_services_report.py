"""What guided setup says when a host refuses the new Worker service or keeps part of it.

The lines go to stderr, so ``--json`` keeps its one document on stdout and
still shows them.
"""

from __future__ import annotations

import os
import pwd
import shlex
import subprocess
import sys
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from ..config import HostConfig
from .lifecycle_systemd import dropin_removal

# Set only inside dropins_named(), for the one run that prints a JSON answer.
_DROPINS: ContextVar[list[dict[str, object]] | None] = ContextVar("setup_dropins", default=None)

_UNIT = "~/.config/systemd/user/dgxm-worker.service"
_SOURCE = "~/.local/share/dgx-monarch/src"

# A host for which this machine cannot run a Worker command: the plan's blocker after ``host_N_``, and what to do.
PLACEMENT_ACTIONS = {
    "location_unknown": (
        "This machine cannot tell whether this host is itself or another one: the name in --host does not resolve "
        "here (an alias that only ~/.ssh/config knows does not), or `ip -o addr`, which lists this machine's own "
        "addresses, fails here. Pass the host's IP address or a name that resolves here, or add the name to "
        "/etc/hosts, and see that `ip -o addr` works, then rerun setup."
    ),
    "other_account": (
        "This host is this machine, but its --host entry names another SSH user. The Worker here runs as the account "
        "that runs setup, and dgx-monarch supports one account per Worker host. Leave the user out of that --host "
        "entry, or run setup as that user."
    ),
}

# The word the activation script prints, and what it means with the next step.
_REFUSALS = {
    "folder": (
        "{path} (mode {mode}) is a link, not a folder, not this account's, or writable for others. Make it a plain "
        "folder of this account, run chmod go-w {quoted} on that host, then rerun setup"
    ),
    "records": "setup's own records of this run changed on the host. Rerun setup; it starts with new ones",
    "step": "an earlier step of this setup run is still at work there. Wait until it ends, then rerun setup",
    "busy": (
        "another dgxm command holds the Worker lock there, for example an update. "
        "Wait until it ends, then rerun setup"
    ),
    "lock": (
        "the lock ~/.local/state/dgx-monarch/lifecycle.lock could not be used. Check that the file and its folder "
        "belong to this account and that nobody else can write them, then rerun setup"
    ),
    "manager": (
        "systemd did not answer for this account. Check systemctl --user status there, then rerun setup"
    ),
    "linger": (
        "lingering is not on for this account, so the Worker would stop with the last login. Turn it on there with "
        'sudo loginctl enable-linger "$USER", then rerun setup'
    ),
    "present": (
        f"a dgxm-worker.service, its enable link or {_SOURCE} is there now, or systemd gives no clear answer "
        "about it, and setup takes over nothing it did not make. Look at it with systemctl --user status "
        "dgxm-worker.service, then rerun setup once it is gone"
    ),
    "source": "the dgx-monarch code for this Worker changed after setup checked it. Rerun setup",
    "process": (
        "a Worker, one of its processes or a program that listens on the Worker's port appeared after the check. "
        "Stop it or let it end, then rerun setup"
    ),
    "inspection": (
        "setup could not read all processes or listening ports there, so it cannot tell that no Worker runs. "
        "Rerun setup; if it says so again, see Protected process inspection in docs/INSTALL.md"
    ),
    "moved": "a folder of this run was replaced while setup worked. Rerun setup",
    "marker": (
        "setup could not write ~/.local/state/dgx-monarch/worker-generation, or another start of the Worker holds "
        "its lock. Check that the folder belongs to this account, then rerun setup"
    ),
}
_LOG = "Its log is on that host: journalctl --user -u dgxm-worker.service -n 50"
# Exit codes of the activation script once it asked systemd for the start.
_AFTER_START = {
    **dict.fromkeys((36, 38, 39, 41), "the new Worker did not start, or did not listen in time. Setup takes it back"),
    40: "the new Worker listened, but setup could not write down which process it is, or the process ended at once",
}


def placement_blocker(host: HostConfig, local: bool | None) -> str | None:
    """Why this machine cannot run the host's Worker commands, as a key of ``PLACEMENT_ACTIONS``; None when it can."""
    if type(local) is not bool:
        return "location_unknown"
    if local and host.ssh_user:
        try:
            current = pwd.getpwuid(os.geteuid()).pw_name
        except KeyError:
            current = ""
        if host.ssh_user != current:
            return "other_account"
    return None


def say_stopped(cause: BaseException, what: str = "setup stopped") -> None:
    """Say why setup stopped, which its receipt and its status leave out. An interrupted run needs no reason."""
    if isinstance(cause, Exception):
        try:
            _say(f"  this machine: {what}: {str(cause) or type(cause).__name__}")
        except (OSError, ValueError):
            pass  # a lost line changes no outcome


def refusal_source() -> str:
    """The helper by which the activation script leaves with its reason, before it publishes unit or links."""
    return "def refuse(code,why,path=''): print('REFUSED',why,path); raise SystemExit(code)"


def say_refused(host_name: str, answer: subprocess.CompletedProcess[str] | None) -> bool:
    """Say why a script left before it changed anything on the host; True when it did."""
    for line in (answer.stdout if answer else "").splitlines():
        word, _, rest = line.partition(" ")
        why, _, detail = rest.partition(" ")
        if word == "REFUSED" and why in _REFUSALS:
            mode, _, path = "".join(char if char.isprintable() else "?" for char in detail)[:300].partition(" ")
            reason = _REFUSALS[why].format(mode=mode, path=path, quoted=shlex.quote(path))
            _say(f"  {host_name}: setup installed no Worker service: {reason}.")
            return True
    return False


def say_dropins(host_name: str, ordinal: int, found: str, paths: Sequence[str], not_owned: Collection[str]) -> None:
    """Name the drop-ins that stopped setup and who can remove each; setup's JSON answer lists them too."""
    _say(f"  {host_name}: {found}: {', '.join(paths)}; " + dropin_removal(paths, not_owned))
    rows = _DROPINS.get()
    if rows is not None:
        rows.extend(row for path in paths
                    if (row := {"ordinal": ordinal, "path": path, "owned": path not in not_owned}) not in rows)


@contextmanager
def dropins_named() -> Iterator[list[dict[str, object]]]:
    """Collect the drop-ins that ``say_dropins`` names within this block."""
    rows: list[dict[str, object]] = []
    token = _DROPINS.set(rows)
    try:
        yield rows
    finally:
        _DROPINS.reset(token)


def say_why_not_active(host_name: str, activated: subprocess.CompletedProcess[str] | None) -> bool:
    """Say why the host has no new Worker; True when the activation left before it published anything there."""
    if say_refused(host_name, activated):
        return True
    if activated is not None and activated.returncode in _AFTER_START:
        _say(f"  {host_name}: {_AFTER_START[activated.returncode]}. {_LOG}")
    return False


def say_left_on_host(host_name: str, token: str, ordinal: int, local_site: Path | None) -> None:
    """Give the commands that remove by hand what setup could not prove to be its own any more."""
    target = shlex.quote(str(local_site) if local_site is not None else f"releases/{token}-{ordinal}/site")
    _say(f"  {host_name}: setup could not prove that what is left there is still only its own, so it left it. "
         "dgxm-worker.service may run there, or be enabled and start again. When nothing renders, run these on that host, then "
         "rerun setup; each first checks that the thing is this run's:\n"
         f"    grep -q '^# dgxm-setup-token={token} ordinal={ordinal} ' {_UNIT} && "
         f"systemctl --user disable --now dgxm-worker.service && rm -- {_UNIT} && systemctl --user daemon-reload\n"
         f"    [ \"$(readlink {_SOURCE})\" = {target} ] && rm -- {_SOURCE}")


def _say(text: str) -> None:
    print(text, file=sys.stderr)
