"""Protocol-safe worker-loop health checks.

Monarch owns the worker socket protocol: a connect followed by disconnect is
not a harmless TCP readiness probe.  Inspect the exact loop process and the
host's passive LISTEN table instead, using the lifecycle command runner that
the caller already trusts for local/SSH execution.
"""
from __future__ import annotations

import ipaddress
import re
import shlex
import subprocess
import time
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from ..config import ClusterConfig, HostConfig, tcp_endpoint
from . import probe_certainty

_UNIT_NAME = "dgxm-worker.service"
_RUNTIME_USER_ROOT = "/run/user"


class FleetHealth(NamedTuple):
    """Separate confirmed-down workers from workers whose state was not observed.

    Only confirmed-down workers authorize a restart.
    """

    dead: tuple[str, ...]
    unobserved: tuple[str, ...]


FOREIGN_LOOP_MODE = "another account runs a loop on this address, which is not supported"
# The start paths refuse this case; a health read says it in words and changes no verdict.
FOREIGN_LOOP_UNKNOWN_MODE = "whether another account runs a loop on this address could not be read"
FOREIGN_LISTENER_MODE = "the port is held by a process that is not this Worker loop"


def _health_verdict(
    running: bool | None, listening: bool | None, owner: bool | None,
) -> bool | None:
    """Combine tri-state process, LISTEN and ownership observations.

    Health needs a loop that owns the listener. A loop or listener seen down
    is a failure, and so is a listener no loop of this account owns while one
    runs: that loop cannot serve. Otherwise return None, which cannot
    authorize a restart.
    """
    if running is True and listening is True and owner is True:
        return True
    if running is False or listening is False:
        return False
    if running is True and listening is True and owner is False:
        return False
    return None


def loop_pattern(host: HostConfig) -> str:
    """Stable worker argv tail, independent of the expanded Python path."""
    return f"dgx_monarch.cli.worker_loop --address {host.address}"


def loop_regex(host: HostConfig) -> str:
    """Match only legacy or complete generated policy argv, including IPv6."""
    policy = r"( --runtime-policy [A-Za-z0-9_-]+={0,2}( --native-rdma)?)?"
    return re.escape(loop_pattern(host)) + policy + r"$"


def _proc_listener_target(address: str) -> tuple[str, str]:
    """Return the proc table and encoded local endpoint for a TCP URL.

    ``/proc/net/tcp{,6}`` prints 32-bit address words in host byte order; this
    assumes a little-endian host (one reversed word for IPv4, four for IPv6).
    """
    host, port = tcp_endpoint(address)
    ip = ipaddress.ip_address(host)
    if ip.version == 4:
        proc_path = "/proc/net/tcp"
        encoded = ip.packed[::-1]
    else:
        proc_path = "/proc/net/tcp6"
        encoded = b"".join(
            ip.packed[offset:offset + 4][::-1] for offset in range(0, 16, 4)
        )
    return proc_path, f"{encoded.hex().upper()}:{port:04X}"


def passive_worker_health(
    config: ClusterConfig,
    host: HostConfig,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]],
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Inspect one loop without opening its protocol socket.

    ``running``, ``listening``, ``owner`` and ``healthy`` are all tri-state:
    ``None`` means the host command or proc table could not provide an
    answer. Only a loop of this account that owns the exact LISTEN socket is
    healthy (``owner`` True); a host that reported the loop or the listener
    down, or a listener that no loop of this account owns, is definitely
    not. ``pgrep`` exits 1 for "no match" and 2 or 3 for a fault, so only the
    1 is read as a stopped loop: a broken or missing ``pgrep`` says nothing
    about the process. The listener verdict is the word awk prints from
    ``END`` after reading the whole table, taken only when awk exits 0: a
    missing, failing or killed awk read nothing, so the listener is unknown,
    not closed. Ownership is unknown unless every loop's descriptors were
    listed.
    """
    from .lifecycle_host import owned_listener_probe_shell

    proc_path, endpoint = _proc_listener_target(host.address)
    pattern = shlex.quote(loop_regex(host))
    runtime_root = shlex.quote(_RUNTIME_USER_ROOT)
    # A loop beside the unit is stray only when the manager says the unit does
    # not run. A shell with no session bus address asks again through the
    # account's runtime folder; with no answer at all the unit state is unknown.
    # A unit that cannot start, as beside a loop that holds its port, waits for
    # its next try as activating, sub-state auto-restart: it does not run either.
    script = owned_listener_probe_shell(host, loop_regex(host)) + f"""
dgxm_unit_ask() {{
  DGXM_UNIT_OUT=$(systemctl --user is-active "$1" 2>/dev/null)
  DGXM_UNIT_RC=$?
  case "$DGXM_UNIT_RC:$DGXM_UNIT_OUT" in
    0:active|0:reloading|0:refreshing|3:inactive|3:failed|3:deactivating|3:maintenance|4:inactive) ;;
    3:activating)
      case "$(systemctl --user show "$1" --property=SubState --value 2>/dev/null)" in
        auto-restart|auto-restart-queued) DGXM_UNIT_OUT=auto-restart ;;
      esac
      ;;
    *) return 1 ;;
  esac
  printf '%s\\n' "$DGXM_UNIT_OUT"
}}
dgxm_unit_state() {{
  dgxm_unit_ask "$1" && return 0
  if [ -z "${{XDG_RUNTIME_DIR:-}}" ]; then
    DGXM_FALLBACK_UID=$(id -u 2>/dev/null || true)
    case "$DGXM_FALLBACK_UID" in
      ''|*[!0-9]*) DGXM_FALLBACK_UID="" ;;
    esac
    if [ -n "$DGXM_FALLBACK_UID" ] && [ -d {runtime_root}/"$DGXM_FALLBACK_UID" ]; then
      (export XDG_RUNTIME_DIR={runtime_root}/"$DGXM_FALLBACK_UID"; dgxm_unit_ask "$1") && return 0
    fi
  fi
  printf 'unknown\\n'
  return 1
}}
UNIT="$HOME/.config/systemd/user/{_UNIT_NAME}"
if [ -f "$UNIT" ]; then
  echo MODE=systemd
  DGXM_UNIT_STATE=$(dgxm_unit_state {_UNIT_NAME} || true)
  echo "UNIT_STATE=$DGXM_UNIT_STATE"
  case "$DGXM_UNIT_STATE" in
    inactive|failed|auto-restart)
      if dgxm_loop_pids {pattern} >/dev/null; then
        echo STRAY_NOHUP=1
      fi
      ;;
  esac
else
  echo MODE=nohup
fi
if dgxm_loop_pids {pattern} >/dev/null; then
  echo PROCESS=running
elif [ $? -eq 1 ]; then
  echo PROCESS=stopped
else
  echo PROCESS=unknown
fi
if dgxm_foreign_loop {pattern} >/dev/null; then
  echo FOREIGN_LOOP=1
elif [ $? -eq 2 ]; then
  echo FOREIGN_LOOP=unknown
fi
LISTEN_STATE=unknown
if [ -r {shlex.quote(proc_path)} ]; then
  if SEEN=$(awk -v endpoint={shlex.quote(endpoint)} \
      '$2 == endpoint && $4 == "0A" {{ found=1 }}
       END {{ print (found ? "listening" : "not_listening") }}' \
      {shlex.quote(proc_path)}); then
    case "$SEEN" in listening|not_listening) LISTEN_STATE=$SEEN ;; esac
  fi
fi
echo "LISTENER=$LISTEN_STATE"
if dgxm_owned_listener_ready; then
  echo OWNER=loop
elif [ $? -eq 1 ]; then
  echo OWNER=other
else
  echo OWNER=unknown
fi
"""
    try:
        result = runner(config, host, script, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "running": None,
            "listening": None,
            "owner": None,
            "healthy": None,
            "mode": "unknown",
            "error": type(exc).__name__,
        }
    if result.returncode != 0:
        return {
            "running": None,
            "listening": None,
            "owner": None,
            "healthy": None,
            "mode": "unknown",
            "error": f"host command exited {result.returncode}",
        }

    fields: dict[str, str] = {}
    for line in result.stdout.splitlines():
        key, separator, value = line.strip().partition("=")
        if separator:
            fields[key] = value
    running = {"running": True, "stopped": False}.get(fields.get("PROCESS", ""))
    listening = {
        "listening": True,
        "not_listening": False,
        "unknown": None,
    }.get(fields.get("LISTENER", ""))
    owner = {"loop": True, "other": False}.get(fields.get("OWNER", ""))
    mode = fields.get("MODE", "unknown")
    if fields.get("STRAY_NOHUP") == "1":
        mode = "systemd, STRAY nohup loop; run dgxm down then up"
    elif mode == "systemd" and fields.get("UNIT_STATE") == "unknown":
        mode = "systemd, unit state unknown"
    if fields.get("FOREIGN_LOOP") == "1":
        mode += f"; {FOREIGN_LOOP_MODE}"
    elif running is True and listening is True and owner is False:
        mode += f"; {FOREIGN_LISTENER_MODE}"
    if fields.get("FOREIGN_LOOP") == "unknown":
        mode += f"; {FOREIGN_LOOP_UNKNOWN_MODE}"
    return {
        "running": running,
        "listening": listening,
        "owner": owner,
        "healthy": _health_verdict(running, listening, owner),
        "mode": mode,
        "error": None,
    }


def worker_service_row(
    host: str, address: str, health: Mapping[str, Any]
) -> tuple[str, str, str, str, bool]:
    """Return ``(status, name, detail, reason, critical)`` for a Worker service.

    Only an observed healthy loop is OK, and only an observed stopped loop or
    closed port is FAIL. No verdict, whether the command never ran or the host
    answered without observing one half, warns with reason ``unobserved``:
    reading it as a failure could authorize an unsafe update rollback.
    """
    process = {True: "running", False: "stopped"}.get(health["running"], "unknown")
    listener = {True: "listening", False: "not listening"}.get(
        health["listening"], "unknown")
    if health["listening"] is True and health.get("owner") is False:
        listener = "held by a process that is not this Worker loop"
    healthy = health["healthy"]
    status, reason = (
        (probe_certainty.OK, "") if healthy is True
        else (probe_certainty.FAIL, "") if healthy is False
        else probe_certainty.blind_row(probe_certainty.FAIL)
    )
    return (
        status,
        f"{host} worker service",
        f"{address} process={process} listener={listener}",
        reason,
        bool(reason),  # An unreachable host leaves the overall result unknown.
    )


def passive_unhealthy_workers(
    config: ClusterConfig,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]],
    deadline: float,
    per_host_timeout: float = 3.0,
    clock: Callable[[], float] = time.monotonic,
) -> FleetHealth:
    """Split the fleet into definite-dead and never-observed, on one deadline.

    A host whose probe reached no verdict and a host the deadline left
    unprobed are the same answer, so they share the second collection. Neither
    is evidence that a loop is down.
    """
    dead: list[str] = []
    unobserved: list[str] = []
    hosts = tuple(config.hosts)
    for index, host in enumerate(hosts):
        remaining = deadline - clock()
        if remaining <= 0:
            unobserved.extend(item.address for item in hosts[index:])
            break
        health = passive_worker_health(
            config,
            host,
            runner=runner,
            timeout=min(per_host_timeout, remaining),
        )
        healthy = health["healthy"]
        if healthy is False:
            dead.append(host.address)
        elif healthy is not True:
            unobserved.append(host.address)
    return FleetHealth(tuple(dead), tuple(unobserved))
