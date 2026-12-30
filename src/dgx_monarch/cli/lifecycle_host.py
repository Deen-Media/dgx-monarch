"""Host-locality checks, operation outcomes and listener ownership checks."""
from __future__ import annotations

import ipaddress
import os
import pwd
import re
import shlex
import socket
import subprocess
from collections.abc import Callable, Iterable
from itertools import pairwise
from pathlib import Path

from ..config import ClusterConfig, HostConfig
from ..config_schema import validate_ssh_host, validate_ssh_user
from .actor_reaper import SUMMARY_PREFIX
from .lifecycle_generation import validate_generation
from .loop_lookup import loop_lookup_shell
from .worker_health import _proc_listener_target

LifecycleResult = bool | None


def combine_result(
    current: LifecycleResult, value: LifecycleResult
) -> LifecycleResult:
    """Fold host outcomes while preserving any transport uncertainty."""
    if current is None or value is None:
        return None
    return current and value


def sync_outcome(
    error: BaseException, host: str, stage: str, log: object
) -> LifecycleResult:
    """Return False on definite sync failure and None on an unknown outcome.

    The 120-second timeout kills only local rsync. The remote ``rsync --server``
    may still be applying ``--delete --delete-excluded`` to the managed tree, so a
    timeout cannot establish failure. Omit exception details from operator logs.
    """
    if isinstance(error, subprocess.TimeoutExpired):
        log.warning("%s on %s was not observed to finish", stage, host)  # type: ignore[attr-defined]
        return None
    log.warning("%s on %s failed: %s", stage, host, error)  # type: ignore[attr-defined]
    return False


def sync_verdict(result: LifecycleResult, consequence: str) -> str:
    """The operator line for a package sync that did not plainly succeed."""
    if result is None:
        return f"UNKNOWN (package sync unobserved; {consequence})"
    return f"FAILED (package sync; {consequence}; see the warning above)"


def transport_acknowledged(config: ClusterConfig, operation: str) -> bool:
    """Refuse a networked start on an unacknowledged fabric, from the config alone."""
    if config.hosts and config.transport_security != "trusted_fabric":
        print(
            f"refusing to {operation}: peer authentication is unavailable at the "
            "torchmonarch attach API dgx-monarch calls. Source-restrict the dedicated "
            'fabric, then set cluster.transport_security = "trusted_fabric" '
            "(SECURITY.md)."
        )
        return False
    return True


def validated_ssh_identity(host: HostConfig) -> tuple[str, str]:
    """Revalidate programmatic host objects at each destination sink."""
    source = Path("programmatic-cluster-config")
    name = validate_ssh_host(host.name, "hosts.name", source)
    user = validate_ssh_user(host.ssh_user, "hosts.ssh_user", source) if host.ssh_user else ""
    return name, user


def validate_start_arguments(hosts: Iterable[HostConfig], generation: str | None) -> None:
    """Validate all Worker start arguments before any host operation.

    Check the generation, listener address, SSH name and SSH user for every host
    before resolving, syncing or restarting any host. Renderers and SSH sinks
    repeat these checks at use. Invalid SSH identities cannot be treated as local,
    even for programmatically built configs.
    """
    if generation is not None:
        validate_generation(generation)
    for host in hosts:
        _proc_listener_target(host.address)
        validated_ssh_identity(host)


def validate_stop_arguments(hosts: Iterable[HostConfig], generation: str | None) -> None:
    """Validate Worker stop arguments before any host operation.

    Check the generation token even with an empty host list, when no per-host
    stop script would validate it.
    """
    if generation is not None:
        validate_generation(generation)
    for host in hosts:
        validated_ssh_identity(host)


def start_preflight(config: ClusterConfig, generation: str | None = None) -> bool:
    """Run host-independent start checks; return False after printing a refusal.

    Transport acknowledgement runs first; argument checks then raise on failure.
    Run both before restart's stop phase and before any torchmonarch pin probe.
    """
    if not transport_acknowledged(config, "start the worker service"):
        return False
    validate_start_arguments(config.hosts, generation)
    return not refuse_local_other_account(config)


def refuse_local_other_account(config: ClusterConfig) -> bool:
    """Print a refusal and return True when a local host entry names another account.

    A host that is this machine runs its Worker commands as the calling
    account, whatever SSH user its entry names, so with another user every
    stop, start and status would act on or report the wrong account's
    Worker. dgx-monarch supports one account per Worker host, so the commands
    refuse that layout instead of reporting wrongly. Only hosts that name a
    user are looked up.
    """
    refusal = local_other_account(config)
    if refusal is not None:
        print(f"refused: {refusal}")
    return refusal is not None


def local_other_account(config: ClusterConfig) -> str | None:
    """The sentence ``refuse_local_other_account`` prints, or None for a supported layout."""
    current = pwd.getpwuid(os.geteuid()).pw_name
    for host in config.hosts:
        _name, user = validated_ssh_identity(host)
        if user and user != current and is_local(host) is True:
            return (
                f"{host.name} is this machine, but its host entry names SSH user {user}. "
                f"dgxm runs a local host's Worker commands as the calling account ({current}), and "
                "dgx-monarch supports one account per Worker host, so nothing was changed or read. "
                f"Remove ssh_user from that entry, or run dgxm as {user}."
            )
    return None


def remote_colocation_error(
    hosts: Iterable[HostConfig], probe: Callable[[HostConfig], LifecycleResult]
) -> str | None:
    """Return the fail-closed verified-update layout refusal, if any."""
    hosts = tuple(hosts)
    localities = tuple(probe(host) for host in hosts)
    if not localities:
        return "verified cluster update needs at least one worker host"
    if any(value is None for value in localities):
        return "verified release slots require definite worker/driver colocation evidence"
    if sum(value is True for value in localities) > 1:
        return "verified update refuses duplicate aliases for the local Worker"
    identities: set[str] = set()
    current_user = pwd.getpwuid(os.geteuid()).pw_name
    for host, local in zip(hosts, localities, strict=True):
        name, user = validated_ssh_identity(host)
        if local and user and user != current_user:
            return "verified update refuses a local Worker with a different SSH user"
        aliases = {name.lower(), host.address.rsplit(":", 1)[0]}
        try:
            aliases.update(str(item[4][0]) for item in socket.getaddrinfo(
                name, None, socket.AF_UNSPEC, socket.SOCK_STREAM))
        except (OSError, ValueError):
            pass  # The locality probe already established this host's location.
        if identities.intersection(aliases):
            return "verified update refuses duplicate Worker host aliases"
        identities.update(aliases)
    return None


def terminal_marker_result(
    stdout: str, successes: tuple[str, ...], failures: tuple[str, ...]
) -> LifecycleResult:
    """Classify only an explicit terminal lifecycle marker."""
    lines = {line.strip() for line in stdout.splitlines()}
    if any(marker in lines for marker in successes):
        return True
    if any(marker in lines for marker in failures):
        return False
    return None


# What a start or install script prints for its caller alone: a bare word, a drop-in of the
# distribution, or the sweep's summary. The last two are reported in words.
_VENDOR_DROPIN = "NOTE_VENDOR_DROPIN "
_MARKER_LINE = re.compile(rf"[A-Z]+(?:_[A-Z]+)+|(?:{_VENDOR_DROPIN}|{SUMMARY_PREFIX} ).*")
_RECORD = "the record of its Worker (~/.local/state/dgx-monarch/worker-generation)"
# A lock held for a moment is free at the next try. One with another owner or mode is refused every time.
RECORD_LOCK_HINT = ("if this comes back, check on that host what holds ~/.local/state/dgx-monarch/worker-generation.lock, "
                    "and its owner and mode (0600)")
_NOT_LISTENING = "the new loop was not seen listening in time, and none was left running"
# What a marker means where the script may say nothing else.
_MARKER_CAUSES = {
    "FAILED_SYSTEMD": _NOT_LISTENING,
    "FAILED_NOHUP": _NOT_LISTENING,
    "FAILED_GENERATION_INVALIDATION": f"{_RECORD} could not be removed, so no Worker was stopped or started",
    "FAILED_GENERATION_RECORD": "the new Worker was gone right after its start was recorded, or that record could not "
                                "be confirmed, and none was left running",
    "UNKNOWN_GENERATION_FENCE": f"the lock on {_RECORD} is held or could not be taken, so no Worker was stopped or started",
}


def failure_output(result: subprocess.CompletedProcess[str]) -> str:
    """What a failed start or install script printed, for a person: causes, state and log lines, and no marker.

    A drop-in of the distribution is named too, once: it can be why a unit does not start.
    """
    lines = [line.rstrip() for line in result.stdout.splitlines()]
    said = [_MARKER_CAUSES.get(line, line) for line in lines
            if line and (line in _MARKER_CAUSES or _MARKER_LINE.fullmatch(line) is None)]
    said += [f"stderr: {line.rstrip()}" for line in result.stderr.splitlines() if line.strip()]
    said = said or ["the script gave no reason"]
    said += dict.fromkeys(f"note: the distribution's drop-in {line.removeprefix(_VENDOR_DROPIN)} also shapes the unit"
                          for line in lines if line.startswith(_VENDOR_DROPIN))
    return "\n".join(f"    {line}" for line in said)


def is_local(host: HostConfig) -> bool | None:
    """Return local/remote, or ``None`` when colocation cannot be resolved."""
    names = {socket.gethostname(), socket.getfqdn(), "localhost", "127.0.0.1"}
    if host.name in names:
        return True
    try:
        literal = ipaddress.ip_address(host.name)
    except ValueError:
        literal = None
    if literal is not None:
        return True if literal.is_loopback else _ip_is_local(literal.compressed)
    try:
        addresses = {
            str(item[4][0])
            for item in socket.getaddrinfo(
                host.name, None, socket.AF_UNSPEC, socket.SOCK_STREAM
            )
        }
    except (OSError, ValueError):
        return None
    unknown = False
    for address in addresses:
        try:
            if ipaddress.ip_address(address).is_loopback:
                return True
        except ValueError:
            unknown = True
            continue
        local = _ip_is_local(address)
        if local is True:
            return True
        unknown |= local is None
    return None if unknown else False


def _ip_is_local(ip: str) -> bool | None:
    """Whether an interface of this machine has the address; ``None`` when that cannot be read.

    Only what follows ``inet`` or ``inet6`` is this machine's. A point to point
    link also names the other end, after ``peer``.
    """
    try:
        result = subprocess.run(
            ["ip", "-o", "addr"], capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    words = result.stdout.split()
    return any(word in {"inet", "inet6"} and address.partition("/")[0] == ip
               for word, address in pairwise(words))


def owned_listener_probe_shell(
    host: HostConfig, pattern: str, *, proc_root: str = "/proc"
) -> str:
    """Prove an exact loop PID of this account owns the configured LISTEN socket inode.

    ``dgxm_owned_listener_ready`` returns 0 when one does, 1 when none does
    (no listener, no loop, or a listener no loop owns) and 2 when that is
    unknown: the process lookup or the LISTEN table read failed, or a loop's
    descriptors could not be listed. A descriptor closed during the read is
    skipped, as a closed file says nothing about the listener.
    """
    proc_path, endpoint = _proc_listener_target(host.address)
    proc_path = f"{proc_root.rstrip('/')}{proc_path.removeprefix('/proc')}"
    return loop_lookup_shell() + f"""
DGXM_PROC_ROOT={shlex.quote(proc_root)}
dgxm_owned_listener_ready() {{
  DGXM_OWNED_LISTENER_PID=
  DGXM_OWNED_LISTENER_START=
  [ -r {shlex.quote(proc_path)} ] || return 2
  DGXM_LISTENER_INODES=$(awk -v endpoint={shlex.quote(endpoint)} \
    '$2 == endpoint && $4 == "0A" {{ print $10 }}' \
    {shlex.quote(proc_path)}) || return 2
  [ -n "$DGXM_LISTENER_INODES" ] || return 1
  DGXM_READY_STATUS=0
  DGXM_READY_PIDS=$(dgxm_loop_pids {shlex.quote(pattern)}) || DGXM_READY_STATUS=$?
  [ "$DGXM_READY_STATUS" -eq 0 ] || return "$DGXM_READY_STATUS"
  DGXM_READY_UNKNOWN=
  for DGXM_LOOP_PID in $DGXM_READY_PIDS; do
    [ -d "$DGXM_PROC_ROOT/$DGXM_LOOP_PID" ] || continue
    if [ ! -d "$DGXM_PROC_ROOT/$DGXM_LOOP_PID/fd" ] || [ ! -r "$DGXM_PROC_ROOT/$DGXM_LOOP_PID/fd" ]; then
      [ -d "$DGXM_PROC_ROOT/$DGXM_LOOP_PID" ] && DGXM_READY_UNKNOWN=1
      continue
    fi
    if ! DGXM_LOOP_STAT=$(cat "$DGXM_PROC_ROOT/$DGXM_LOOP_PID/stat" 2>/dev/null); then
      [ -d "$DGXM_PROC_ROOT/$DGXM_LOOP_PID" ] && DGXM_READY_UNKNOWN=1
      continue
    fi
    DGXM_LOOP_TAIL=${{DGXM_LOOP_STAT##*) }}
    set -- $DGXM_LOOP_TAIL
    if [ "$#" -lt 20 ]; then
      [ -d "$DGXM_PROC_ROOT/$DGXM_LOOP_PID" ] && DGXM_READY_UNKNOWN=1
      continue
    fi
    DGXM_LOOP_START=${{20}}
    # One readlink for every descriptor of the loop, not one per descriptor: a
    # loop holds many, and this runs inside the short budget before an attach.
    # A newline inside a file's name becomes "?", so each line is one whole
    # target: only a socket's own target reads "socket:[...]", as a path starts
    # with "/". A descriptor that failed in the one read is read again alone.
    DGXM_SOCKETS=$({{ readlink -z -- "$DGXM_PROC_ROOT/$DGXM_LOOP_PID/fd/"* 2>/dev/null || printf 'partial\\000'; }} | \
      tr '\\n\\000' '?\\n')
    DGXM_LOOP_HOLDS=
    for DGXM_LISTENER_INODE in $DGXM_LISTENER_INODES; do
      case "
$DGXM_SOCKETS
" in
        *"
socket:[$DGXM_LISTENER_INODE]
"*) DGXM_LOOP_HOLDS=1 ;;
      esac
    done
    if [ -z "$DGXM_LOOP_HOLDS" ]; then
      case "
$DGXM_SOCKETS
" in
        *"
partial
"*)
          for DGXM_FD_LINK in "$DGXM_PROC_ROOT/$DGXM_LOOP_PID/fd/"*; do
            [ -L "$DGXM_FD_LINK" ] || continue
            if DGXM_FD_TARGET=$(readlink -- "$DGXM_FD_LINK" 2>/dev/null); then
              for DGXM_LISTENER_INODE in $DGXM_LISTENER_INODES; do
                if [ "$DGXM_FD_TARGET" = "socket:[$DGXM_LISTENER_INODE]" ]; then DGXM_LOOP_HOLDS=1; fi
              done
            elif [ -L "$DGXM_FD_LINK" ]; then
              DGXM_READY_UNKNOWN=1
            fi
          done
          ;;
      esac
    fi
    [ -n "$DGXM_LOOP_HOLDS" ] || continue
    if ! DGXM_LOOP_STAT=$(cat "$DGXM_PROC_ROOT/$DGXM_LOOP_PID/stat" 2>/dev/null); then
      [ -d "$DGXM_PROC_ROOT/$DGXM_LOOP_PID" ] && DGXM_READY_UNKNOWN=1
      continue
    fi
    DGXM_LOOP_TAIL=${{DGXM_LOOP_STAT##*) }}
    set -- $DGXM_LOOP_TAIL
    if [ "$#" -lt 20 ]; then
      [ -d "$DGXM_PROC_ROOT/$DGXM_LOOP_PID" ] && DGXM_READY_UNKNOWN=1
      continue
    fi
    [ "${{20}}" = "$DGXM_LOOP_START" ] || continue
    DGXM_OWNED_LISTENER_PID=$DGXM_LOOP_PID
    DGXM_OWNED_LISTENER_START=$DGXM_LOOP_START
    return 0
  done
  [ -z "$DGXM_READY_UNKNOWN" ] || return 2
  return 1
}}
"""
