"""Guided setup's cluster smoke in a process of its own.

A process that attached to the Workers stays their client until it ends, and
an attach that failed is refused again until the process restarts. The
companion lives on after a setup, so it must not be that process: each smoke
gets a child, as each ``dgxm setup`` is a new process.
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .operation_receipts import cause, printed_lines

# As long as an update waits for the same smoke.
SMOKE_TIMEOUT_S = 600
# The call `dgxm setup` makes itself, with its result printed as one JSON line.
SMOKE = ("import json, sys; from pathlib import Path; "
         "from dgx_monarch.cli.setup_verification import run_setup_smoke; "
         "result = run_setup_smoke(Path(sys.argv[1]), sys.argv[2]); "
         "print(json.dumps(result if isinstance(result, dict) else result.as_dict(), sort_keys=True))")


class SetupSmoke:
    """The ``run_smoke`` of one setup of ``hosts``; ``evidence`` keeps what the smoke said, for the receipt."""

    def __init__(self, hosts: Iterable[str] = ()) -> None:
        self._hosts = tuple(hosts)
        self.evidence: dict[str, Any] = {}

    def __call__(self, config_path: Path, comfy_dir: str) -> dict[str, Any]:
        """The smoke's own result; a child that gives none raises, which setup records as unknown."""
        # Imported here: an update's child imports this module through management_update, and needs no web client.
        from .operations import CHILD_FLAGS

        try:
            child = subprocess.run([sys.executable, *CHILD_FLAGS, "-c", SMOKE, str(config_path), comfy_dir],
                                   stdin=subprocess.DEVNULL, capture_output=True, timeout=SMOKE_TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired:
            self._unknown(f"The cluster smoke did not end within {SMOKE_TIMEOUT_S} seconds.")
            raise
        except OSError as exc:
            self._unknown(f"The cluster smoke could not start: {cause(exc)}")
            raise
        result = _result(child.stdout) if child.returncode == 0 else None
        if result is None:
            self._unknown(f"The cluster smoke gave no result (exit {child.returncode}).", printed_lines(child.stderr, self._hosts))
            raise RuntimeError("the cluster smoke gave no result")
        self.evidence = result
        return result

    def _unknown(self, reason: str, output: dict[str, Any] | None = None) -> None:
        self.evidence = {"result": "UNKNOWN", "reason": reason, **({"output": output} if output else {})}


def _result(output: bytes) -> dict[str, Any] | None:
    """The last line that holds a smoke result; a library may print others around it."""
    for line in reversed(output.decode("utf-8", "replace").splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and "result" in value:
            return value
    return None
