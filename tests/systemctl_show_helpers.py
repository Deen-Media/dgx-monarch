"""What ``systemctl --user show --property=...`` prints, recorded and as a stand-in that prints the same way.

The files in fixtures/systemctl_show hold what systemctl 255 printed for five
user units: a stopped one, a running one, a failed one, a stopped one with an
ExecStopPost= command, and a name without a unit. Only the unit names, the
commands, the paths, the control group, the process ids, the times and the
invocation ids are replaced. No line was added or taken away.
"""
from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

RECORDED = {path.stem: path.read_text(encoding="utf-8")
            for path in sorted((Path(__file__).parent / "fixtures" / "systemctl_show").glob("*.txt"))}

# The properties of a service that hold a list of entries. systemctl prints one line for each entry, so an
# empty list has no line at all. It prints every other property once, as "Name=" when it is empty.
ENTRY_LISTS = ("ExecCondition", "ExecStartPre", "ExecStart", "ExecStartPost", "ExecReload", "ExecStop",
               "ExecStopPost", "EnvironmentFiles")
# systemd's own order, whatever order the caller asks in.
PRINT_ORDER = (
    "Restart", "MainPID", *ENTRY_LISTS[:-1], "ControlGroup", "EnvironmentFiles", "User", "KillMode", "Id", "Requires",
    "Requisite", "Wants", "BindsTo", "PartOf", "Upholds", "RequiredBy", "RequisiteOf", "BoundBy", "UpheldBy",
    "ConsistsOf", "Conflicts", "ConflictedBy", "OnSuccess", "OnSuccessOf", "OnFailure", "OnFailureOf", "TriggeredBy",
    "PropagatesStopTo", "LoadState", "ActiveState", "SubState", "FragmentPath", "DropInPaths", "UnitFileState",
    "NeedDaemonReload", "Transient", "InvocationID",
)


def show_text(fields: Mapping[str, str | list[str]], asked: list[str] | tuple[str, ...] = PRINT_ORDER) -> str:
    """The answer for a unit with these values; a list property may hold several entries.

    A property this stand-in does not know gets no line, as systemctl does with a name systemd does not know.
    """
    lines = []
    for name in PRINT_ORDER:
        if name not in asked:
            continue
        value = fields.get(name, "")
        if name in ENTRY_LISTS:
            lines += [f"{name}={entry}" for entry in ([value] if isinstance(value, str) else value) if entry]
        else:
            lines.append(f"{name}={value}")
    return "".join(line + "\n" for line in lines)


def answer_systemctl(monkeypatch, fields: Mapping[str, str | list[str]], other: Callable[..., Any]) -> None:
    """Answer ``systemctl --user show`` from ``fields`` as they are at each call; every other command goes to ``other``."""
    def run(argv, **kwargs):
        if argv[:3] != ["systemctl", "--user", "show"]:
            return other(argv, **kwargs)
        asked = next(word for word in argv if word.startswith("--property=")).removeprefix("--property=").split(",")
        return SimpleNamespace(returncode=0, stdout=show_text(fields, asked).encode())

    monkeypatch.setattr(subprocess, "run", run)
