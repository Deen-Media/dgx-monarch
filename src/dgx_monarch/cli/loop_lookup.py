"""One shell reading of this account's Worker loop processes for every lifecycle script.

``pgrep`` and ``pkill`` match every account's processes unless told which
one, and they exit 1 for "no match" but 2 or 3 for a fault. The functions here
match only processes whose effective uid is the caller's, as the generation
helper's ``matching`` does, and keep a fault apart from "none": a lookup that
failed is never read as a stopped loop. They travel inside each generated
script, because a stop meets whatever package the host has. Call each one in
a condition (``if``, ``||``), never bare: some callers run under ``set -e``.

A second account running a Worker loop on the same address is not a
supported layout; ``dgxm_foreign_loop`` lets a script say so instead of
reporting another account's process as its own.
"""
from __future__ import annotations

import shlex

# Printed by a script whose process lookup failed; the caller reads UNKNOWN.
LOOKUP_UNKNOWN = "UNKNOWN_LOOP_LOOKUP"
LOOKUP_UNKNOWN_DETAIL = (
    "the Worker loop lookup failed there (pgrep or pkill exited with a fault), so nothing "
    "is reported stopped or started; check procps on that host, then rerun"
)
# Printed when a stop left the Worker unit ``failed`` (a stop that runs past
# its timeout ends that way) and the script cleared that state.
CLEARED_FAILED_UNIT = "CLEARED_FAILED_UNIT"
CLEARED_FAILED_DETAIL = (
    "the stop left dgxm-worker.service in the failed state, which was cleared "
    "(systemctl --user reset-failed); journalctl --user -u dgxm-worker.service says why"
)
# Printed with the pids of the loops that were told to stop and did not end in time.
LOOP_STILL_THERE = "LOOP_STILL_THERE"
LOOP_STOP_WAIT_S = 10
# Printed by a start that found another account's loop on its address.
FOREIGN_ACCOUNT_LOOP = "REFUSED_FOREIGN_ACCOUNT_LOOP"
FOREIGN_ACCOUNT_DETAIL = (
    "another account runs a Worker loop on this address. dgx-monarch supports one account "
    "per Worker host, so nothing was stopped or started there; stop that loop under its own "
    "account, or give this host's Worker another address"
)


def loop_notes(stdout: str) -> list[str]:
    """What a start or stop script's output adds to a host's result line."""
    lines = stdout.splitlines()
    notes = [CLEARED_FAILED_DETAIL] if CLEARED_FAILED_UNIT in lines else []
    for line in lines:
        word, *pids = line.split() or [""]
        if word == LOOP_STILL_THERE and pids and all(pid.isdigit() for pid in pids):
            named = " ".join(pids)
            notes.append(
                f"its Worker loop (pid {named}) was told to stop and is still there after {LOOP_STOP_WAIT_S} s. "
                "Nothing was killed: that would leave its actors with no loop to end them. On that host, "
                f"ps -o pid,stat,wchan:32,args -p {','.join(pids)} shows what it waits for. If its state there is T, "
                f"it is suspended and kill -CONT {named} lets it end. Once it is gone, run dgxm restart, "
                "or dgxm down if the Worker is to stay stopped")
    return notes


def loop_lookup_shell() -> str:
    """Define ``dgxm_loop_pids``, ``dgxm_loop_signal`` and ``dgxm_foreign_loop``.

    ``dgxm_loop_pids PATTERN`` prints this account's matching pids and returns
    0 (found), 1 (none) or 2 (the lookup failed). ``dgxm_loop_signal PATTERN``
    sends SIGTERM to them and returns 0, or 2 when ``pkill`` failed.
    ``dgxm_foreign_loop PATTERN`` returns 0 when a process of another account
    matches, and sets ``DGXM_FOREIGN_PID`` to "<pid> uid <uid>"; it returns 1
    when none does and 2 when that is unknown.
    """
    return r'''
dgxm_account_uid() {
  DGXM_ACCOUNT_UID=$(id -u 2>/dev/null) || return 2
  case "$DGXM_ACCOUNT_UID" in ''|*[!0-9]*) return 2;; esac
  return 0
}
dgxm_loop_pids() {
  dgxm_account_uid || return 2
  DGXM_LOOKUP_STATUS=0
  pgrep -u "$DGXM_ACCOUNT_UID" -f -- "$1" || DGXM_LOOKUP_STATUS=$?
  case "$DGXM_LOOKUP_STATUS" in 0|1) return "$DGXM_LOOKUP_STATUS";; *) return 2;; esac
}
dgxm_loop_signal() {
  dgxm_account_uid || return 2
  DGXM_LOOKUP_STATUS=0
  pkill -u "$DGXM_ACCOUNT_UID" -f -- "$1" 2>/dev/null || DGXM_LOOKUP_STATUS=$?
  case "$DGXM_LOOKUP_STATUS" in 0|1) return 0;; *) return 2;; esac
}
dgxm_foreign_loop() {
  dgxm_account_uid || return 2
  DGXM_LOOKUP_STATUS=0
  DGXM_ALL_PIDS=$(pgrep -f -- "$1") || DGXM_LOOKUP_STATUS=$?
  case "$DGXM_LOOKUP_STATUS" in 0) ;; 1) return 1;; *) return 2;; esac
  DGXM_OTHER_UNKNOWN=
  for DGXM_OTHER_PID in $DGXM_ALL_PIDS; do
    DGXM_OTHER_UID=$(awk '$1 == "Uid:" { print $3 }' "/proc/$DGXM_OTHER_PID/status" 2>/dev/null) || DGXM_OTHER_UID=""
    if [ -z "$DGXM_OTHER_UID" ]; then
      [ -d "/proc/$DGXM_OTHER_PID" ] && DGXM_OTHER_UNKNOWN=1
      continue
    fi
    if [ "$DGXM_OTHER_UID" != "$DGXM_ACCOUNT_UID" ]; then
      DGXM_FOREIGN_PID="$DGXM_OTHER_PID uid $DGXM_OTHER_UID"
      return 0
    fi
  done
  [ -z "$DGXM_OTHER_UNKNOWN" ] || return 2
  return 1
}
'''


def loop_gone_shell(pattern: str) -> str:
    """Define ``dgxm_loop_gone MARKER``, after ``loop_lookup_shell``: end the old loop, or end the script.

    It returns only once no loop is left, so nothing starts beside an old one or
    takes it for the new one. Only exit 1 from the lookup says that; a failed
    lookup says nothing about the process and reads UNKNOWN. A loop that
    outlasts the wait is named and never killed: its actors would stay with
    nothing to end them, and a stuck process is for a person to see.
    """
    quoted = shlex.quote(pattern)
    return f"""
dgxm_loop_gone() {{
  dgxm_loop_signal {quoted} || {{ echo {LOOKUP_UNKNOWN}; exit 75; }}
  DGXM_LOOP_UNTIL=$((SECONDS + {LOOP_STOP_WAIT_S}))
  while :; do
    DGXM_LOOP_LOOK=0
    DGXM_LOOP_LEFT=$(dgxm_loop_pids {quoted}) || DGXM_LOOP_LOOK=$?
    case "$DGXM_LOOP_LOOK" in
      0) ;;
      1) return 0;;
      *) echo {LOOKUP_UNKNOWN}; exit 75;;
    esac
    [ "$SECONDS" -le "$DGXM_LOOP_UNTIL" ] || break  # whole seconds: never cut the wait short
    sleep 0.1
  done
  echo {LOOP_STILL_THERE} $DGXM_LOOP_LEFT
  echo "$1"
  exit 1
}}
"""
