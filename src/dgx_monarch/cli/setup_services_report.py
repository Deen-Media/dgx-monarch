"""What guided setup says when a host refuses the new Worker service or keeps part of it.

The lines go to stderr, so ``--json`` keeps its one document on stdout and
still shows them.
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

_UNIT = "~/.config/systemd/user/dgxm-worker.service"
_SOURCE = "~/.local/share/dgx-monarch/src"

# The word the activation script prints, and what it means with the next step.
_REFUSALS = {
    "folder": (
        "{path} is a link, not a folder, not this account's, or writable for others. Make it a plain folder of "
        "this account and take the write right from the others (chmod go-w), then rerun setup"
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


def refusal_source() -> str:
    """The helper by which the activation script leaves with its reason, before it publishes unit or links."""
    return "def refuse(code,why,path=''): print('REFUSED',why,path); raise SystemExit(code)"


def say_why_not_active(host_name: str, activated: subprocess.CompletedProcess[str] | None) -> bool:
    """Say why the host has no new Worker; True when the activation left before it published anything there."""
    for line in (activated.stdout if activated else "").splitlines():
        word, _, rest = line.partition(" ")
        why, _, path = rest.partition(" ")
        if word == "REFUSED" and why in _REFUSALS:
            shown = "".join(char if char.isprintable() else "?" for char in path)[:300]
            _say(f"  {host_name}: setup installed no Worker service: {_REFUSALS[why].replace('{path}', shown)}.")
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
