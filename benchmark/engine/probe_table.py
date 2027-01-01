"""The one table that A11 prints, and the reading rules of its plan, applied in words.

Both are made from the records alone, so a session that was stopped and taken up
again is read as a whole. No sentence tells anybody what to do unless its cases
count: today's form must have been timed before and after them, and its times
may differ by at most 2 percent. Otherwise it gives the figures and "NO VERDICT".
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TODAY_START, TODAY_END = "today-start", "today-end"
STAGES = ("route", "sort", "turn_inputs", "gather", "unpack", "gate_up", "down", "add_up")
SHOWN = {"turn_inputs": "turn", "gate_up": "gate+up", "add_up": "add up"}
SMALL, LARGE = "540p", "720p-25fps"  # S1 and S4 of the plan
MIDDLE = "540p-25fps"
DRIFT_LIMIT = 0.02
NOT_AROUND = "today's form was not timed both before and after"
# Our own limits for session 2, where the plan names none: a clear gain, and the share of a block's waiting that makes
# something its cause.
CLEAR_STEP, MAIN_CAUSE = 0.05, 0.5
UNITS = 48
BLOCK_CYCLES = 16_384  # tensor work of a block of gate and up with 512 inputs


@dataclass(frozen=True)
class Row:
    """One timed case, as its record holds it."""

    name: str
    started: str
    ms: float
    stages: dict[str, float]
    clock_mhz: float | None
    wrong: str | None = None
    whole_layer: bool = True
    extra: dict[str, Any] = field(default_factory=dict)
    digest: str | None = None

    @property
    def cycles(self) -> float | None:
        """Millions of GPU clock cycles for the time in ``ms``."""
        return None if self.clock_mhz is None else self.ms * self.clock_mhz / 1000.0


def read_rows(out: Path, role: str, seed: int, commit: str | None, seconds: float,
              experiment: str = "a11") -> list[Row]:
    """The records of A11, or of A12, in a folder that belong together: same Spark, seed, commit and length. Oldest first."""
    rows = []
    for path in out.glob(f"*-{experiment}-*-{role}.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            summary = data["summary"]
            settings = data["settings"]
            if (summary.get("probe") is None or data["git"]["commit"] != commit
                    or (settings["seed"], settings["seconds"]) != (seed, seconds)):
                continue
            rows.append(Row(summary["probe"], data["started"], summary["ms"]["median"], summary["stages_ms"],
                            summary["clock_mhz"], summary["wrong_numbers_on_purpose"], summary["whole_layer"],
                            summary["extra"], summary.get("digest")))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(rows, key=lambda row: row.started)


def newest(rows: Sequence[Row]) -> dict[str, Row]:
    """The last record of each case."""
    return {row.name: row for row in rows}


def around(today: Sequence[Row], used: Sequence[Row]) -> list[Row]:
    """The runs of today's form from the last before ``used`` to the first after. None at all if a side is missing."""
    first, last = min(row.started for row in used), max(row.started for row in used)
    before = [row for row in today if row.started <= first]
    behind = [row for row in today if row.started >= last]
    if not before or not behind:
        return []
    return [row for row in today if before[-1].started <= row.started <= behind[0].started]


def drift_doubt(today: Sequence[Row]) -> str | None:
    """Why nothing can be compared with these runs of today's form, or None."""
    if not today:
        return NOT_AROUND
    drift = max(row.ms for row in today) / min(row.ms for row in today) - 1.0
    return f"today's form drifted by {100 * drift:.1f}%" if drift > DRIFT_LIMIT else None


def doubt(rows: Sequence[Row], used: Sequence[Row]) -> str | None:
    """Why a comparison of ``used`` does not count, or None: today's form must stand around them and not drift."""
    return drift_doubt(around([row for row in rows if row.name in (TODAY_START, TODAY_END)], used))


@dataclass(frozen=True)
class Gain:
    """What a case saves against another in some stages: in ms, and as a share in ms and in cycles."""

    saved_ms: float
    share: float
    share_in_cycles: float | None

    def words(self) -> str:
        """The gain with its sign, for a sentence."""
        cycles = "" if self.share_in_cycles is None else f", {100 * self.share_in_cycles:+.1f}% in cycles"
        return f"{self.saved_ms:+.1f} ms ({100 * self.share:+.1f}%{cycles})"

    def over(self, share: float) -> bool | None:
        """Whether the gain is above a share; None when ms and cycles do not agree."""
        answers = {self.share > share, (self.share if self.share_in_cycles is None else self.share_in_cycles) > share}
        return answers.pop() if len(answers) == 1 else None


def gain(before: Row, after: Row, *stages: str) -> Gain:
    """Saving of ``after`` against ``before`` in the sum of some stages, or in the whole time without any."""
    old, new = (sum(row.stages.get(stage, 0.0) for stage in stages) if stages else row.ms for row in (before, after))
    cycles = None
    if before.clock_mhz and after.clock_mhz:
        cycles = 1.0 - new * after.clock_mhz / (old * before.clock_mhz)
    return Gain(old - new, 1.0 - new / old, cycles)


def table(rows: Sequence[Row]) -> str:
    """Every case once, in the order of its newest record; today's form as often as it ran."""
    last = newest(rows)
    shown = [row for row in rows if row.name in (TODAY_START, TODAY_END) or last[row.name] is row]
    head = ["case", *(SHOWN.get(stage, stage) for stage in STAGES), "layer ms", "MHz", "Mcycles", "numbers"]
    lines = [head]
    for row in shown:
        lines.append([row.name, *(f"{row.stages[stage]:.1f}" if stage in row.stages else "-" for stage in STAGES),
                      f"{row.ms:.1f}" if row.whole_layer else "-",
                      "-" if row.clock_mhz is None else f"{row.clock_mhz:.0f}",
                      "-" if row.cycles is None else f"{row.cycles:.0f}",
                      "right" if row.wrong is None else "WRONG ON PURPOSE"])
    widths = [max(len(line[place]) for line in lines) for place in range(len(head))]
    return "\n".join("  ".join(cell.ljust(width) if place in (0, len(head) - 1) else cell.rjust(width)
                               for place, (cell, width) in enumerate(zip(line, widths, strict=True))).rstrip()
                     for line in lines)


class Reader:
    """Applies the rules to the rows at hand. Each rule gives sentences, or none when its cases are missing."""

    def __init__(self, rows: Sequence[Row]) -> None:
        self.rows = list(rows)
        self.last = newest(rows)
        self.today = self.last.get(TODAY_START)

    def _doubt(self, *comparisons: Sequence[Row]) -> str | None:
        """Why one of several comparisons does not count, or None. Each needs today's form around its own cases."""
        for used in comparisons:
            if any(row.extra.get("kept_ahead") is False for row in used):
                return "the GPU ran out of queued work, so the time holds waiting"
            reason = doubt(self.rows, used)
            if reason:
                return reason
        return None

    def _say(self, case: str, measured: str, verdict: str, *used: Row) -> str:
        """What was measured, and what follows from it only if the cases count."""
        reason = self._doubt(used)
        if reason:
            return f"{case}: NO VERDICT ({reason}). As measured: {measured}"
        return f"{case}: {measured} {verdict}".rstrip()

    def _close(self, case: str, verdict: str, *comparisons: Sequence[Row]) -> str:
        """What follows from several comparisons together; nothing if one of them does not count."""
        reason = self._doubt(*comparisons)
        return f"{case}: NO VERDICT ({reason})." if reason else f"{case}: {verdict}"

    def drift(self) -> str:
        """The rule about the two repeats."""
        today = [row for row in self.rows if row.name in (TODAY_START, TODAY_END)]
        if len(today) < 2 or today[-1].name != TODAY_END:
            return "Session: not finished. Without today's form at its end nothing below counts."
        start, end = today[-2:]
        apart = gain(start, end)
        larger = max(start.ms, end.ms) / min(start.ms, end.ms) - 1.0
        verdict = "the session counts" if larger <= DRIFT_LIMIT else "over 2%, so THE SESSION DOES NOT COUNT"
        return f"Session: the last two repeats of today's form differ by {apart.words()}: {verdict}."

    def same_result(self) -> list[str]:
        """The bytes of today's form, to hold against the record of A5."""
        found = sorted({row.digest[:12] for row in self.rows if row.name in (TODAY_START, TODAY_END) and row.digest})
        if not found:
            return []
        if len(found) > 1:
            return [f"Today's form gave DIFFERENT BYTES in its repeats: {', '.join(found)}. Find out why first."]
        return [f"Today's form: its digest starts with {found[0]}. A5's record for {SMALL}, fp4-pass, the even load and "
                "the same seed must start with the same."]

    def products(self) -> list[str]:
        """Case a: the products without any unpacking."""
        said = []
        for size in (SMALL, LARGE):
            row = self.last.get(f"a-{size}")
            if row:
                products = row.stages["gate_up"] + row.stages["down"]
                said.append(self._say(f"a, {size}", f"without any unpacking the layer takes {row.ms:.1f} ms, "
                                      f"{products:.1f} of it in the two products.", "", row))
        return said

    def shared(self) -> list[str]:
        """Case b: what weights that stay in the cache save."""
        said = []
        for size in (SMALL, LARGE):
            full, two = self.last.get(f"a-{size}"), self.last.get(f"b-{size}")
            if not full or not two:
                continue
            both, gate, down = (gain(full, two, *stages) for stages in (("gate_up", "down"), ("gate_up",), ("down",)))
            verdict = "" if size != SMALL else (
                "That is under 15 ms: the fixed part is not weight reading. Stop variant 1 and take 3 or 7."
                if both.saved_ms < 15.0 else
                "That is 15 ms or more: weight reading is a real part. Variant 1 stays open, and f decides.")
            said.append(self._say(f"b, {size}", f"weights that stay in the cache save {both.words()} in the products, "
                                  f"gate and up {gate.saved_ms:+.1f} ms and down {down.saved_ms:+.1f} ms.", verdict,
                                  full, two))
        return said

    def wrapped(self) -> list[str]:
        """Case c: what a middle result that stays in the cache saves in down."""
        said, met, used = [], [], []
        for size, least in ((SMALL, 8.0), (LARGE, 20.0)):
            two, kept = self.last.get(f"b-{size}"), self.last.get(f"c-{size}")
            if not two or not kept:
                continue
            down = gain(two, kept, "down")
            met.append(down.saved_ms >= least)
            used.append((two, kept))
            said.append(self._say(f"c, {size}", f"a middle result that stays in the cache saves {down.words()} in "
                                  f"down. The plan asks for {least:.0f} ms.", "", two, kept))
        if len(met) == 2:
            said.append(self._close("c", "both sizes are below what the plan asks for. Drop variant 5 before it is "
                                    "built." if not any(met) else "variant 5 stays open.", *used))
        return said

    def half_step(self) -> list[str]:
        """Case d: two blocks on a unit, against today's pass form of the same size from the same run."""
        said: list[str] = []
        used: list[tuple[Row]] = []
        found: list[tuple[bool | None, bool | None]] = []
        for size in (SMALL, LARGE):
            half = self.last.get(f"d-{size}")
            if not half:
                continue
            usual = half.extra["today"]
            old = Row("today", half.started, 0.0, usual["stages_ms"], usual["clock_mhz"])
            gate, down = gain(old, half, "gate_up"), gain(old, half, "down")
            found.append((gate.over(0.10), gate.over(0.05)))
            used.append((half,))
            same = (" The bytes are those of today's tiles." if half.extra["same_bytes_as_today"] else
                    " The bytes differ from today's tiles, so the twin check decides and a new card is due.")
            said.append(self._say(f"d, {size}", f"against today's form gate and up gains {gate.words()} and down "
                                  f"{down.words()}.{same}", "", half))
        if not found:
            return said
        if any(large for large, _ in found):
            verdict = "a gain over 10%. The single block on a unit was the cause. Take variant 2."
        elif len(found) == 2 and all(small is False for _, small in found):
            verdict = ("under 5% at both sizes, so it shows nothing. Run session 2. The plan drops variant 2 on "
                       "figures for 540p-25fps and 720p-25fps; the first was not timed here.")
        else:
            verdict = ("no clear answer. Either the gain lies between 5 and 10%, or ms and cycles disagree, or a "
                       "size is missing. Time it again before the tiles are chosen.")
        return [*said, self._close("d", verdict, *used)]

    def int8(self) -> list[str]:
        """Case e: turned INT8 widened inside, from GPU memory and from the memory of the drive slots."""
        said = []
        small = self.last.get(f"e-{SMALL}")
        if small:
            verdict = ("It is above 300 ms: drop variant 3." if small.ms > 300.0 else
                       "It is within 270 ms by itself." if small.ms <= 270.0 else
                       "It is above the goal of 270, but not above 300.")
            said.append(self._say(f"e, {SMALL}", f"{small.ms:.1f} ms. The plan expects 255 to 285.", verdict, small))
        middle = self.last.get(f"e-{MIDDLE}")
        if middle:
            said.append(self._say(f"e, {MIDDLE}", f"{middle.ms:.1f} ms. The plan expects 465 to 500.", "", middle))
        for size in (SMALL, MIDDLE):
            own, slot = self.last.get(f"e-{size}"), self.last.get(f"e-{size}-registered")
            if not own or not slot:
                continue
            more = -gain(own, slot).saved_ms
            verdict = "" if size != SMALL else "A copy into GPU memory first is estimated at 27 to 60 ms: " + (
                "read in place." if more < 27.0 else "copy first." if more > 60.0 else
                "about the same, so time the copy before choosing.")
            said.append(self._say(f"e, {size}, registered", "reading the weights in place from registered memory costs "
                                  f"{more:+.1f} ms.", verdict, own, slot))
        return said

    def unpacking(self) -> list[str]:
        """Case f: does written data stay in the cache until it is overwritten?

        Each case says where the writes went. Only both together say what variant 1 can count on, and the worse of
        them decides, because in a layer other data streams past.
        """
        said, went = [], {}
        for name, where in (("f-alone", "by itself"), ("f-reads", "with 10 MiB of other reads after each launch")):
            row = self.last.get(name)
            if not row:
                continue
            went[name] = "stay" if row.ms <= 35.0 else "go" if row.ms >= 70.0 else "part"
            meaning = {"stay": "Here overwritten weights stay in the cache.",
                       "go": "Here each group goes out to memory.",
                       "part": "That is between the plan's two answers (25 to 35 and 70 to 80), so here only a part "
                               "stays in the cache."}[went[name]]
            said.append(self._say(name, f"unpacking into the same 8 MiB {where} takes {row.ms:.1f} ms.", meaning, row))
        if not went:
            return said
        used = [(self.last[name],) for name in went]
        if len(went) < 2:
            return [*said, self._close("f", "one of its two cases is missing, so nothing follows for variant 1 yet.",
                                       *used)]
        alone, reads = went["f-alone"], went["f-reads"]
        if (alone, reads) == ("go", "stay"):
            verdict = "the writes stay with other reads and leave without them, which makes no sense. Time both again."
        elif "go" in (alone, reads):
            verdict = ("each group goes out to memory" + ("" if alone == "go" else " once other data streams past, as it "
                       "does in a layer") + ". Route A falls to about 300 ms.")
        elif "part" in (alone, reads):
            verdict = ("only a part of the writes stays in the cache. Variant 1 lies between its two figures, 250 and "
                       "300 ms for route A, so do not plan with the better one.")
        else:
            verdict = ("overwritten weights stay in the cache, also beside other reads. Variant 1 has its better figure, "
                       "about 250 ms for route A.")
        return [*said, self._close("f", verdict, *used)]

    def by_number(self) -> list[str]:
        """Variant 4, if it was timed."""
        row = self.last.get(f"n-{SMALL}")
        if not row or not self.today:
            return []
        layer = gain(self.today, row)
        return [self._say(f"n, {SMALL}", f"reading rows by number gains {layer.words()} on the layer. The plan asks for "
                          "8 ms.", "Drop variant 4." if layer.saved_ms < 8.0 else "Keep variant 4.", row, self.today)]

    def engine(self) -> list[str]:
        """Case h: the engine's tiles and rows by number together, against today's form of the same size."""
        said = []
        for size in (SMALL, MIDDLE, LARGE):
            row = self.last.get(f"h-{size}")
            if not row:
                continue
            usual = row.extra["today"]
            old = Row("today", row.started, 0.0, usual["stages_ms"], usual["clock_mhz"])
            saved = gain(old, row, "gather", "gate_up")
            bytes_kept = ("The bytes are those of today's form." if row.extra["same_bytes_as_today"] else
                          "THE BYTES DIFFER from today's form, so the engine may not run it like this.")
            said.append(self._say(f"h, {size}", f"as the engine runs it the layer takes {row.ms:.1f} ms; gathering, gate "
                                  f"and up gain {saved.words()}. {bytes_kept}", "", row))
        return said

    def second(self) -> list[str]:
        """Session 2: where a block of gate and up spends the time in which it does no tensor work."""
        said = []
        for size in (SMALL, LARGE):
            usual, wide, summed = (self.last.get(f"g-{kind}-{size}") for kind in ("512", "2048", "512-sum"))
            causes: list[bool | None] = []
            if usual and wide:
                measured, verdict, cause = self._ends(usual, wide)
                causes.append(cause)
                said.append(self._say(f"g, {size}", measured, verdict, usual, wide))
            if usual and summed:
                store = gain(usual, summed)
                causes.append(store.over(CLEAR_STEP))
                said.append(self._say(f"g, {size}", f"without the work after the loop gate and up gains "
                                      f"{store.words()}.", "Work on the store." if causes[-1] else "", usual, summed))
            if usual and wide and summed and not any(causes):
                said.append(self._close(f"g, {size}", "no clear answer, because ms and cycles disagree or the clock is "
                                        "not known. Time it again." if None in causes else
                                        "neither is the cause. Most of the waiting is in the loop itself: one Nsight "
                                        "Compute run on one head is next.", (usual, wide), (usual, summed)))
        return said

    @staticmethod
    def _ends(usual: Row, wide: Row) -> tuple[str, str, bool | None]:
        """Start and end of the blocks against the whole of their waiting: the figures, the verdict, and if it is so.

        The start and end are what is left of the time at no steps, on a line through 512 and 2,048 inputs. To be the
        cause they must be at least half of the cycles in which a block does no tensor work, in ms and in cycles.
        """
        def at_no_steps(few: float, many: float) -> float:
            steps = usual.extra["steps"]
            return few - steps * (many - few) / (wide.extra["steps"] - steps)

        ends = at_no_steps(usual.ms, wide.ms)
        measured = f"start and end of the blocks take about {ends:.0f} of {usual.ms:.0f} ms."
        if usual.cycles is None or wide.cycles is None:
            return measured, "The clock is not known, so neither is the waiting.", None
        block = usual.cycles * 1e6 * UNITS / usual.extra["blocks"]
        waiting = 1.0 - BLOCK_CYCLES / block
        measured += f" A block costs about {block:,.0f} cycles; its tensor work needs {BLOCK_CYCLES:,}."
        if waiting <= 0.0:
            return measured, "A block does not wait.", False
        shares = ends / (usual.ms * waiting), at_no_steps(usual.cycles, wide.cycles) / (usual.cycles * waiting)
        measured += (f" So it waits for about {usual.ms * waiting:.0f} ms, and start and end are {100 * shares[0]:.0f}% "
                     f"of that ({100 * shares[1]:.0f}% in cycles).")
        answers = {share >= MAIN_CAUSE for share in shares}
        if len(answers) == 2:
            return measured, "Ms and cycles disagree on whether that is half.", None
        if answers.pop():
            return measured, "The start and end are the cause.", True
        return measured, "That is less than half, so the start and end are not the cause.", False

    def read(self) -> list[str]:
        """All sentences, the verdict on the session first."""
        return [self.drift(), *self.same_result(), *self.products(), *self.shared(), *self.wrapped(),
                *self.half_step(), *self.int8(), *self.unpacking(), *self.by_number(), *self.engine(),
                *self.second()]


def report(rows: Sequence[Row], wanted: Sequence[str]) -> str:
    """The table, the sentences, and how to go on when cases are missing."""
    if not rows:
        return "no records of A11 for this Spark, seed, commit and --seconds in this folder"
    lines = [table(rows), "", "Stage times come from GPU events and the layer time from whole runs, so they do not add "
             "up exactly. Cases marked WRONG ON PURPOSE are probes and never a result.", ""]
    lines += Reader(rows).read()
    missing = [name for name in wanted if name not in newest(rows)]
    if missing:
        lines += ["", f"Not measured yet: {' '.join(missing)}. Go on with --cases {' '.join(missing)}"]
    return "\n".join(lines)
