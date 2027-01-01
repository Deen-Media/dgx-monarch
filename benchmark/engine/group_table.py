"""The table that A12 prints: which groups of experts win against the unpacking of a whole head, and by how much.

It is made from the records alone. Cases are compared within a ``set``: the same clip size,
weights and kind of numbers, with today's form run first and last. If those two times differ by
more than 2 percent, or one is missing, the set has no verdict. Only the runs of today's form around the
cases count, for every check and every figure: a rerun that stopped before its first case changes nothing.
The goal is judged once, over all sets that time the layer it was set for.
"""
from __future__ import annotations

from collections.abc import Sequence

from .probe_table import DRIFT_LIMIT, NOT_AROUND, Row, around, drift_doubt, gain, newest

START, END = "today-start", "today-end"
# The whole layer at 540p with 4-bit weights on one Spark, and the sets that time it, one from each session.
GOAL_SETS, GOAL_MS = ("540p", "540p best", "540p slots"), 270.0


def set_of(row: Row) -> str:
    """The set a case belongs to."""
    return str(row.extra["set"])


def is_today(row: Row) -> bool:
    """Whether the case is today's form."""
    return row.name.endswith((START, END))


def sets(rows: Sequence[Row]) -> dict[str, list[Row]]:
    """The rows of each set, in the order of the sets' first records."""
    found: dict[str, list[Row]] = {}
    for row in rows:
        found.setdefault(set_of(row), []).append(row)
    return found


def products(row: Row) -> float:
    """Milliseconds of everything that groups can change: the unpacking and both products."""
    return sum(row.stages.get(stage, 0.0) for stage in ("unpack", "gate_up", "down"))


def best_sizes(rows: Sequence[Row]) -> tuple[int, int, int] | None:
    """Experts for gate and up, experts for down, and buffers, from the newest cases with groups and right bytes.

    The two sizes do not touch each other, so each is taken from the run in which its own stage was
    the shortest. With groups the unpacking runs inside these two stages, so their times contain it.
    None without such cases, or when the set they belong to has no verdict.
    """
    cases = [row for row in newest(rows).values() if row.extra.get("groups") and row.extra.get("same_bytes")]
    if not cases or baseline(rows, cases)[1]:
        return None
    found = []
    for buffers in sorted({row.extra["groups"]["buffers"] for row in cases}):
        mine = [row for row in cases if row.extra["groups"]["buffers"] == buffers]
        gate, down = (min(mine, key=lambda row, stage=stage: row.stages[stage])  # type: ignore[misc]
                      for stage in ("gate_up", "down"))
        found.append((gate.stages["gate_up"] + down.stages["down"],
                      (gate.extra["groups"]["gate_up"], down.extra["groups"]["down"], buffers)))
    return min(found)[1]


def start_us(rows: Sequence[Row], row: Row) -> float | None:
    """Microseconds of CPU time that each start for a group adds, or None without a figure for today's form.

    Queueing a layer also takes the sort, the tile tables and the other kernels. Today's form in the same set
    has all of these, so its time is taken off first: the shorter of the runs just before and just after the case.
    """
    queue = row.extra.get("queueing") or {}
    today = [one for one in rows if is_today(one) and set_of(one) == set_of(row) and one.extra.get("queueing")]
    nearest = [*[one for one in today if one.started <= row.started][-1:],
               *[one for one in today if one.started >= row.started][:1]]
    usual = [one.extra["queueing"]["cpu_ms_a_layer"] for one in nearest]
    if not usual or not queue.get("group_launches"):
        return None
    return float(1000.0 * (queue["cpu_ms_a_layer"] - min(usual)) / queue["group_launches"])


def table(rows: Sequence[Row]) -> str:
    """Every case once, by its newest record."""
    lines = [["case", "unpack", "gate+up", "down", "layer ms", "CPU ms", "us a start", "ahead", "MHz", "bytes"]]
    last = newest(rows)
    for row in rows:
        if last[row.name] is not row:
            continue
        queue, each, same = row.extra.get("queueing") or {}, start_us(rows, row), row.extra.get("same_bytes")
        lines.append([row.name, *(f"{row.stages.get(stage, 0.0):.1f}" for stage in ("unpack", "gate_up", "down")),
                      f"{row.ms:.1f}", f"{queue['cpu_ms_a_layer']:.1f}" if queue else "-",
                      "-" if each is None else f"{each:.1f}",
                      "-" if "kept_ahead" not in queue else "yes" if queue["kept_ahead"] else "NO",
                      "-" if row.clock_mhz is None else f"{row.clock_mhz:.0f}",
                      "today's" if same is None else "equal" if same else "DIFFERENT"])
    widths = [max(len(line[place]) for line in lines) for place in range(len(lines[0]))]
    return "\n".join("  ".join(cell.ljust(width) if place in (0, len(widths) - 1) else cell.rjust(width)
                               for place, (cell, width) in enumerate(zip(line, widths, strict=True))).rstrip()
                     for line in lines)


def split(rows: Sequence[Row]) -> tuple[list[Row], list[Row]]:
    """The cases with the bytes of today's form from quick to slow, and the cases with other bytes."""
    cases = sorted((row for row in newest(rows).values() if not is_today(row)), key=lambda row: row.ms)
    wrong = [row for row in cases if row.extra.get("same_bytes") is False]
    return [row for row in cases if row not in wrong], wrong


def baseline(rows: Sequence[Row], used: Sequence[Row]) -> tuple[list[Row], str | None]:
    """The runs of today's form that the cases ``used`` of a set are held against, and why they do not count, or None."""
    today = around([row for row in rows if is_today(row)], used)
    if any(row.extra.get("same_bytes") is False for row in today):
        return today, "today's form did not give the same bytes each time"
    if {row.name.endswith(START) for row in today} != {True, False}:
        return today, NOT_AROUND
    return today, drift_doubt(today)


def verdict(name: str, rows: Sequence[Row]) -> list[str]:
    """What one set says: the winner and its lead over today's form and over the next best."""
    right, wrong = split(rows)
    said = [f"{name}: OTHER BYTES than the full unpacking in {', '.join(row.name for row in wrong)}. Such a case "
            "cannot win."] if wrong else []
    every = [row for row in rows if is_today(row)]
    if not right or not every:
        return [*said, f"{name}: NO VERDICT (nothing to compare)."]
    first = right[0]
    today, reason = baseline(rows, right)
    # Against the quicker of the two runs of today's form, so that a drift cannot make a gain.
    usual = min(today or every, key=lambda row: row.ms)
    saved = gain(usual, first)
    measured = (f"{first.name} takes {first.ms:.1f} ms and today's form {usual.ms:.1f}: it saves {saved.words()}, and "
                f"{products(usual) - products(first):+.1f} ms in unpacking and products.")
    if reason:
        return [*said, f"{name}: NO VERDICT ({reason}). As measured: {measured}"]
    if saved.share <= 0.0:
        said.append(f"{name}: TODAY'S FORM WINS. The best with groups: {measured}")
    elif saved.share <= DRIFT_LIMIT:
        said.append(f"{name}: NO CLEAR WINNER, the gain is within the {100 * DRIFT_LIMIT:.0f}% that today's form may "
                    f"drift. {measured}")
    else:
        said.append(f"{name}: {first.name} WINS. {measured}")
    if len(right) > 1:
        lead = gain(right[1], first)
        close = " That is too close to call between these two." if lead.share <= DRIFT_LIMIT else ""
        said.append(f"{name}: the next best is {right[1].name} with {right[1].ms:.1f} ms, {lead.saved_ms:.1f} ms "
                    f"({100 * lead.share:.1f}%) behind.{close}")
    behind = [row.name for row in (first, *today) if (row.extra.get("queueing") or {}).get("kept_ahead") is False]
    if behind:
        said.append(f"{name}: IN DOUBT, the CPU did not stay ahead of the GPU in {', '.join(behind)}. Such a time may "
                    "hold gaps in which the GPU had no work, so it says less about the kernels.")
    return said


def goal(rows: Sequence[Row]) -> list[str]:
    """Whether the quickest layer of any form meets the goal, from every set that times it and has a verdict.

    Today's form counts with the slower of its two runs, so that it cannot meet the goal by luck.
    """
    found, left_out = [], []
    for name, members in sets(rows).items():
        if name not in GOAL_SETS:
            continue
        right, wrong = split(members)
        today, reason = baseline(members, right or wrong or members)
        if reason:
            left_out.append(f"{name} does not count: {reason}.")
        else:
            found += [*right[:1], max(today, key=lambda row: row.ms)]
    if not found:
        return [f"GOAL of {GOAL_MS:.0f} ms: NO VERDICT. {' '.join(left_out)}"] if left_out else []

    def judged(ms: float) -> str:
        return "MET" if ms <= GOAL_MS else f"missed by {ms - GOAL_MS:.1f} ms"

    best = min(found, key=lambda row: row.ms)
    fair = best.extra.get("ms_with_the_plans_router")
    said = [f"GOAL of {GOAL_MS:.0f} ms for a 540p layer with 4-bit weights: {judged(best.ms)}, with {best.ms:.1f} ms by "
            f"{best.name}. The router in this time is a stand-in.",
            "GOAL with the plan's allowance for a real router: "
            + ("no figure." if fair is None else f"{judged(fair)}, with {fair:.1f} ms.")]
    if (best.extra.get("queueing") or {}).get("kept_ahead") is False:
        said.append("GOAL IN DOUBT: the CPU did not stay ahead of the GPU in this case.")
    clock = "an unknown clock" if best.clock_mhz is None else f"{best.clock_mhz:.0f} MHz"
    said.append(f"This holds for this Spark at {clock}. One whose clock is capped lower needs its own run.")
    return said + left_out


def report(rows: Sequence[Row], wanted: Sequence[str]) -> str:
    """The table, a verdict for each set, the goal, and how to go on when cases are missing."""
    if not rows:
        return "no records of A12 for this Spark, seed, commit and --seconds in this folder"
    lines = [table(rows), "", "With groups the unpacking is a part of gate+up and of down. CPU ms is the time to queue a "
             "whole layer, and us a start what each start for a group adds to that of today's form. Ahead says whether "
             "the GPU still had work when the CPU had queued everything. All three are measured on one head.", ""]
    for name, members in sets(rows).items():
        lines += verdict(name, members)
    lines += goal(rows)
    missing = [name for name in wanted if name not in newest(rows)]
    if missing:
        lines += ["", f"Not measured yet: {' '.join(missing)}. A set counts only if it was run as a whole."]
    return "\n".join(lines)
