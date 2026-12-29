"""What stands in for the generation record of a Worker that ended when a verified update stops its own."""
from __future__ import annotations

import shlex

from .lifecycle_generation import match_generation_shell, validate_generation
from .lifecycle_systemd import manager_unit_check_shell
from .loop_lookup import LOOKUP_UNKNOWN

# How long one look waits for a Worker that is ending or starting: a killed one stays in the process list until
# its memory is free, and one that its manager starts again is for a moment a main process without the loop's
# command line. The two looks of a stop fit into the time that STOP_RUN_TIMEOUT_S keeps for the idle read,
# which an update's stop does not run.
UNIT_LOOK_S = 5


def own_update_guard_shell(generation: str, pattern: str, unit_name: str) -> str:
    """Refuse the update's stop unless the record, or for a Worker that ended the unit, shows its own Worker.

    A Worker that ended leaves a record of this update whose process is gone, until its manager starts it
    again: then ExecStartPre removes the record, as a plain ``dgxm restart`` does. In both states the unit
    counts when its first line carries this update's token, the manager runs that file and nothing over it,
    and the only loop of this account is its main process, or there is neither. Any other record that does not
    match refuses whatever the unit says, and so does one whose process cannot be read. Both locks must be
    held: under the generation lock no ExecStartPre passes, so the manager can start no other loop until the
    stop has ended. After it, a loop that is not the proven one is never signalled.
    """
    head = shlex.quote(f"# dgxm-update-token={validate_generation(generation)}")
    return f'''\
{match_generation_shell(generation, pattern)}
DGXM_PROVEN_MAIN=""
dgxm_worker_ended() {{
  [ -e "$DGXM_GENERATION_FILE" ] || [ -L "$DGXM_GENERATION_FILE" ] || return 0
  [[ "$DGXM_GENERATION_PID" =~ ^[1-9][0-9]*$ ]] || return 1
  while DGXM_LOOP_STAT=$(cat "/proc/$DGXM_GENERATION_PID/stat" 2>/dev/null); do
    set -- ${{DGXM_LOOP_STAT##*) }}
    [ "$#" -ge 20 ] || return 1
    [ "${{20}}" = "$DGXM_GENERATION_START" ] || return 0
    # A process that is ending has no command line any more, and one that lives has.
    DGXM_ENDING=$(tr -d '\\0' 2>/dev/null < "/proc/$DGXM_GENERATION_PID/cmdline") || DGXM_ENDING=""
    [ -z "$DGXM_ENDING" ] && [ "$SECONDS" -lt "$DGXM_LOOK_UNTIL" ] || return 1
    sleep 0.2
  done
  [ ! -e "/proc/$DGXM_GENERATION_PID" ]
}}
dgxm_unit_main() {{
  DGXM_UNIT_SAYS=$(systemctl --user show {unit_name} --property=MainPID --property=NeedDaemonReload --no-pager 2>/dev/null) || return 1
  [[ "$(printf '%s\\n' "$DGXM_UNIT_SAYS" | LC_ALL=C sort)" =~ ^MainPID=([0-9]+)$'\\n'NeedDaemonReload=no$ ]] || return 1
  echo "${{BASH_REMATCH[1]}}"
}}
dgxm_unit_proof() {{
  UNIT="$HOME/.config/systemd/user/{unit_name}"
  while :; do
    [ -f "$UNIT" ] && [ ! -L "$UNIT" ] && [ "$(head -n 1 -- "$UNIT")" = {head} ] || return 1
    ({manager_unit_check_shell(refuse_dropins=True)}) >/dev/null || return 1
    DGXM_UNIT_MAIN=$(dgxm_unit_main) || return 1
    DGXM_LOOP_LOOK=0
    DGXM_UNIT_LOOPS=$(dgxm_loop_pids {shlex.quote(pattern)}) || DGXM_LOOP_LOOK=$?
    [ "$DGXM_LOOP_LOOK" -le 1 ] || {{ echo {LOOKUP_UNKNOWN}; exit 75; }}
    if [ "${{DGXM_UNIT_LOOPS:-0}}" = "$DGXM_UNIT_MAIN" ]; then
      DGXM_PROVEN_MAIN=$DGXM_UNIT_MAIN
      return 0
    fi
    [ "$SECONDS" -lt "$DGXM_LOOK_UNTIL" ] || return 1
    sleep 0.2
  done
}}
if [ "$DGXM_GENERATION_MATCHED" != true ]; then
  DGXM_LOOK_UNTIL=$((SECONDS + {UNIT_LOOK_S}))
  dgxm_worker_ended && dgxm_unit_proof || {{ echo REFUSED_GENERATION; exit 75; }}
  dgxm_loop_signal() {{
    DGXM_LOOP_LOOK=0
    DGXM_UNIT_LOOPS=$(dgxm_loop_pids "$1") || DGXM_LOOP_LOOK=$?
    [ "$DGXM_LOOP_LOOK" -le 1 ] || return 2
    [ "${{DGXM_UNIT_LOOPS:-$DGXM_PROVEN_MAIN}}" = "$DGXM_PROVEN_MAIN" ] || {{ echo REFUSED_GENERATION; exit 75; }}
  }}
fi
'''


def own_update_look_again_shell() -> str:
    """Right before the unit is stopped, prove it once more where the unit stood in for the record."""
    return (f'DGXM_LOOK_UNTIL=$((SECONDS + {UNIT_LOOK_S}))\n'
            '  [ -z "$DGXM_PROVEN_MAIN" ] || dgxm_unit_proof || { echo REFUSED_GENERATION; exit 75; }')
