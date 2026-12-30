"""Combine telemetry samples into the phases and timing of one run.

Phases include bring-up, loading, identity checks, cross-residency comparison
and the requested render (docs/TROUBLESHOOTING.md #61). Use driver timestamps
or, when absent, sample timestamps so live and replayed results agree. This
module has no clock, HTTP, Rich or mesh dependencies.

Only ``first_render`` phases and render-tracker state create phases; ignore
unrelated notices. ``gate_done`` separates validation renders from the
requested render. Retain a completed run until a new phase or render arrives.
An unfinished run ends after STALE_S of inactivity with no gate or render
active, on a second gate notice, or on a render outside the current identity
check.

The driver resends old notices and keeps its last finished render, so a
dashboard may first hear of a run after it is over. A finished render that no
poll saw running then completes the run it belongs to. Without a gate, only the
first render after the notices belongs to them. ``request_since`` says when the
driver first heard from the render's request; stages before that belong to an
earlier, cancelled one and are dropped. Each notice says when the last render
before it ended, so a load or gate notice that follows a render no poll saw
starts a run of its own. An unfinished run is ``idle``, never running, while no
render runs and its last stage has ended, as after a refused or cancelled gate,
or while nothing has moved for STALE_S.

A render that was cancelled, failed or refused leaves the driver's record of
its last finished render alone and moves only ``render_ended_at``. It ends the
run without completing it: its stage reads ``stopped render``, the run has no
total, and the next notice or render starts a run of its own.
"""
from __future__ import annotations

import math
import operator
import re
from dataclasses import dataclass, replace
from itertools import dropwhile

# Ignore additional phases after this limit to keep the display bounded.
MAX_LEGS = 24
# Idle-run expiry matches ``telemetry._CEREMONY_CLAIM_S`` (pinned by
# test_tui_run_story.py), so a later run cannot inherit an expired gate claim.
STALE_S = 300.0
# The driver rounds a render's wall seconds to one decimal.
_WALL_ROUNDING_S = 0.1
_PHASES = frozenset({"deferred", "gate", "gate_proof", "gate_cross", "gate_done"})
_DEFERRED_TAIL = " on first render"
_DIGITS = re.compile(r"\d+")
# The gate cannot know how many proof renders it will need until it ends, so
# the live label quotes the notice's range.
_PROOF_RANGE = " of 2-4"


@dataclass(frozen=True)
class Leg:
    """One run phase with its label, start time and elapsed seconds."""

    kind: str
    label: str
    start: float
    seconds: float | None = None
    # Seconds of this leg's time when no poll reached the driver; 0 when the
    # driver's own wall time measured the leg (``measured``).
    unobserved_s: float = 0.0
    measured: bool = False


@dataclass(frozen=True)
class Story:
    """Phases, duration and completion state for one run."""

    legs: tuple[Leg, ...]
    total_s: float | None
    complete: bool
    ceremony: bool
    truncated: bool
    gate_note: str | None
    # The newest tick did not reach the driver, so an open leg's state is unknown.
    unobserved: bool = False
    # How much of the total no poll observed (the legs' unobserved seconds).
    unobserved_s: float = 0.0
    # Unfinished, but no render runs and no stage shows signs of work.
    idle: bool = False


def _number(value: object) -> float | None:
    """Return a finite numeric value as float, or None for invalid input."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:  # an integer beyond the range of a float
        return None


def _proof_index(note: str, fallback: int) -> int:
    found = _DIGITS.search(note)
    return int(found.group()) if found else fallback


def leg_seconds(leg: Leg) -> str:
    """Format elapsed seconds, or a pending marker for an unfinished phase."""
    if leg.seconds is None:
        return "…"
    gap = f" ({leg.unobserved_s:.0f}s unobserved)" if leg.unobserved_s > 0 else ""
    return f"{leg.seconds:.1f}s{gap}"


def story_spans(story: Story | None) -> tuple[tuple[str, str], ...]:
    """The retained block as (text, style key) pairs; the TUI owns the colors.

    The layout lives here so it is testable without a terminal.
    """
    if story is None:
        return (("no run recorded yet", "dim"),)
    spans: list[tuple[str, str]] = [(" this run ", "head")]
    for leg in story.legs:
        spans.append((f"  {leg.label} ", "dim"))
        spans.append((leg_seconds(leg), "cost" if leg.kind == "render" else ""))
    if story.truncated:
        spans.append(("  …", "dim"))
    total = story.total_s if story.complete else None
    gap = f", {story.unobserved_s:.0f}s of it unobserved" if story.unobserved_s > 0 else ""
    spans.append((f"   total {total:.0f}s{gap}", "good") if total is not None
                 else ("   driver unobserved", "warn") if story.unobserved
                 else ("   no render running", "dim") if story.idle
                 else ("   running", "warn"))
    if story.gate_note:
        spans.append((f"\n {story.gate_note}", "dim"))
    return tuple(spans)


class RunStory:
    """Track the current run by consuming every telemetry sample in order."""

    def __init__(self, max_legs: int = MAX_LEGS) -> None:
        self._max_legs = max(1, int(max_legs))
        self._begin()
        # Tick-stream state, not story state: `_begin` never clears these.
        self._rendering = False
        self._started: float | None = None
        self._unobserved = False
        self._idle = False
        self._active_at: float | None = None  # stamp of the last tick that saw a render run
        self._gap_from: float | None = None  # stamp of the first tick of a run of missed polls

    def _begin(self) -> None:
        self._legs: list[Leg] = []
        self._complete = self._truncated = False
        self._stopped = False  # the run's own render ended without a result
        self._gate_open = self._saw_gate = False
        self._gate_note: str | None = None
        self._last_end: float | None = None

    def story(self) -> Story | None:
        """Return the current or most recent run, or None before any run."""
        if not self._legs:
            return None
        last, end = self._legs[-1], self._last_end
        if last.measured and last.seconds is not None:
            end = last.start + last.seconds  # its end stamp moves when the driver's clock is set
        # No run is shorter than its stages: a clock set back in between makes the stamps say so.
        total = None if end is None else max(end - self._legs[0].start, sum(leg.seconds or 0.0 for leg in self._legs))
        return Story(legs=tuple(self._legs), total_s=total, complete=self._complete,
                     ceremony=self._saw_gate, truncated=self._truncated,
                     gate_note=self._gate_note, unobserved=self._unobserved,
                     unobserved_s=sum(leg.unobserved_s for leg in self._legs),
                     idle=self._idle and not self._complete)

    def live_label(self, render: object) -> str:
        """Return the display label for the active render."""
        if not isinstance(render, dict) or not render.get("active"):
            return "render"
        leg = self._open_leg()
        if leg is not None and leg.kind == "proof":
            return leg.label + _PROOF_RANGE
        if leg is not None and leg.kind in ("cross", "render"):
            return leg.label
        # No open phase identifies this render. The ceremony flag also covers
        # the requested image after validation, so require an open gate before
        # labeling it as a gate render.
        return "gate render" if self._gate_open and render.get("ceremony") is not False else "render"

    def observe(self, tick: object) -> None:
        """Fold one tick in. Malformed shapes are dropped, never raised on."""
        if not isinstance(tick, dict):
            return
        events = tick.get("events")
        for event in events if isinstance(events, list) else ():
            self._notice(event, tick)
        # A tick whose poll did not reach the driver (or could not read its
        # telemetry) carries render {"active": False} as a placeholder, not a
        # reading: it neither ends a render nor starts one.
        self._unobserved = tick.get("driver_up") is False
        if self._unobserved:
            self._gap_from = self._stamp(None, tick) if self._gap_from is None else self._gap_from
            return
        render = tick.get("render")
        render = render if isinstance(render, dict) else {}
        self._render_edge(render, tick)
        self._missed_render(render)
        self._idle = self._is_idle(self._stamp(None, tick))
        if self._gap_from is not None:
            # Charged only now, after this tick's notices and render edge have set
            # every stage's span: a notice stamped inside the gap splits it.
            self._charge_gap(self._gap_from, self._stamp(None, tick))
            self._gap_from = None

    def _charge_gap(self, start: float, end: float) -> None:
        """Add to each stage the part of the missed span ``[start, end]`` inside its own span.

        A stage the driver's wall time measured keeps its exact time; an open
        stage counts up to ``end``. No stage is charged more than it lasted.
        """
        for index, leg in enumerate(self._legs):
            if leg.measured:
                continue
            leg_end = end if leg.seconds is None else leg.start + leg.seconds
            overlap = min(leg_end, end) - max(leg.start, start)
            if overlap > 0:
                self._legs[index] = replace(leg, unobserved_s=leg.unobserved_s + overlap)

    def _notice(self, event: object, tick: dict) -> None:
        if not isinstance(event, dict) or event.get("kind") != "notice":
            return
        phase = event.get("phase")
        if not isinstance(phase, str) or phase not in _PHASES:
            return
        at, note = self._stamp(event.get("t"), tick), str(event.get("note") or "")
        if (phase in ("deferred", "gate") and not self._gate_open and self._legs
                and (self._legs[-1].kind == "render" or self._ended_after_notices(event.get("render_ended_at")))):
            self._begin()  # a run ends with its render, so the stages so far were for an earlier one
        if phase == "deferred":
            self._begin_if_needed(at)
            label = (note[: -len(_DEFERRED_TAIL)] if note.endswith(_DEFERRED_TAIL)
                     else note) or "deferred cost"
            self._add("bringup" if label.upper().startswith("NCCL") else "load", label, at)
        elif phase == "gate":
            # A second gate starts a new run: each run opens validation once,
            # and identity checks cannot nest.
            if self._saw_gate:
                self._begin()
            else:
                self._begin_if_needed(at)
            self._saw_gate = True
            self._gate_open = True
            self._add("gate", "gate setup", at)
        elif phase == "gate_proof":
            self._begin_if_needed(at)
            leg = self._open_leg()
            if leg is not None and leg.kind == "cross":
                return  # the cross check's own render: one leg, not two
            proofs = sum(1 for entry in self._legs if entry.kind == "proof")
            self._add("proof", f"gate proof {_proof_index(note, proofs + 1)}", at)
        elif phase == "gate_cross":
            self._begin_if_needed(at)
            self._add("cross", "cross-residency check", at)
        else:  # gate_done: a boundary, never a leg of its own
            self._gate_open = False
            self._gate_note = note or None
            self._close(at)

    def _render_edge(self, render: dict, tick: dict) -> None:
        active = bool(render.get("active"))
        started = _number(render.get("started")) if active else None
        # Consecutive validation and requested renders can both appear active
        # across polls. A changed start timestamp detects the transition even
        # if no poll observed the inactive interval.
        handed_over = (self._rendering and started is not None
                       and self._started is not None and started != self._started)
        if active and (not self._rendering or handed_over):
            if handed_over:
                self._render_end(render, tick)  # `last` still holds the one that ended
            self._render_start(render, tick)
        elif self._rendering and not active:
            self._render_end(render, tick)
        self._rendering = active
        self._started = started

    def _render_start(self, render: dict, tick: dict) -> None:
        self._drop_earlier(render)
        at = self._stamp(render.get("started"), tick)
        # Use the tracker's explicit validation membership. False during an
        # open gate marks a new run after an unfinished check.
        member = render.get("ceremony")
        if self._gate_open and member is not False:
            self._begin_if_needed(at)
            if self._open_leg() is None:  # the proof notice never arrived
                self._add("proof", "gate render", at)
            return
        if self._saw_gate:
            # A render outside the previous gate's membership starts a new run.
            # Retries remain members within the tracker's STALE_S interval.
            later = self._gate_open or member is False
        else:  # the notices were for an earlier render that no poll saw
            later = self._ended_after_notices(self._newest_end(render))
        if later:
            self._begin()
        self._begin_if_needed(at)
        self._add("render", "render", at)

    def _render_end(self, render: dict, tick: dict) -> None:
        began, ended, wall = self._finished(render)
        leg = self._open_leg()
        if leg is None or leg.kind != "render":
            return  # Gate duration includes gaps until the next phase notice.
        if self._newest_stopped(render) and (began is None or began < leg.start):
            self._legs[-1] = replace(leg, label="stopped render")
            self._close(self._stamp(self._newest_end(render), tick))
            self._stopped = True
            return
        if began is not None and began > leg.start + _WALL_ROUNDING_S:
            # The driver's last render began after this one, which ended while
            # polls missed the driver. Its time is not this render's.
            self._begin()
            self._add("render", "render", began)
        self._close(self._stamp(ended, tick), seconds=wall)
        self._complete = True

    def _missed_render(self, render: dict) -> None:
        """Show the driver's last finished render when no poll saw it running.

        The driver's record of its last render says when it ended and how long
        it took. One that began after this run's last notice belongs to it as a
        member of its gate or, without a gate, as the first render since. Any
        other was a later request of its own, so the run is over and this render
        replaces it. An older driver does not say when the render before it
        ended, so there it may be a later one and replaces the run.
        """
        if self._rendering or self._gate_open or not self._legs:
            return
        last = self._last_render(render)
        began, ended, wall = self._finished(render)
        # A proof that fails at once is shorter than the rounding allowance, but
        # it ends before its gate does, and the run's own render ends after it.
        if (began is None or ended is None or not self._ended_after_notices(ended)
                or began < self._last_notice() - _WALL_ROUNDING_S):
            # A render that stopped unseen leaves its run's open stage without a time.
            if self._newest_stopped(render) and self._ended_after_notices(self._newest_end(render)):
                self._stopped = True
            return
        self._drop_earlier(last)
        if self._saw_gate:
            belongs = last.get("ceremony") is True
        else:
            belongs = ("previous_ended_at" in last
                       and not self._ended_after_notices(last["previous_ended_at"]))
        if not belongs:
            self._begin()
        self._begin_if_needed(began)
        self._add("render", "render", began)
        if self._open_leg() is not None:  # None when the stage list is full
            self._close(ended, seconds=wall)
            self._complete = True

    def _drop_earlier(self, record: dict) -> None:
        """Drop the leading stages that began before this render's request was first heard from."""
        asked = _number(record.get("request_since")) or 0.0  # an older driver, or no request, says none
        kept = list(dropwhile(lambda leg: leg.start < asked, self._legs))
        if len(kept) < len(self._legs) and not any(leg.kind == "gate" for leg in kept):
            self._saw_gate = self._gate_open = False  # the gate was the earlier request's too
            self._gate_note = None
        self._legs = kept

    def _is_idle(self, at: float) -> bool:
        """Whether no render runs at ``at`` and no stage shows signs of work."""
        if self._rendering:
            self._active_at = at
            return False
        if not self._legs or self._open_leg() is None or self._stopped:
            return True
        return at - max(self._last_notice(), self._active_at or 0.0) > STALE_S

    @staticmethod
    def _last_render(render: dict) -> dict:
        """The driver's record of its last finished render, or an empty one."""
        last = render.get("last")
        return last if isinstance(last, dict) else {}

    def _finished(self, render: dict) -> tuple[float | None, float | None, float | None]:
        """When the driver's last finished render began and ended, and its wall seconds.

        The begin is the driver's own stamp, or from an older driver the end less
        the wall time. It is None without a complete record.
        """
        last = self._last_render(render)
        ended, wall = _number(last.get("ended_at")), _number(last.get("wall_s"))
        if ended is None or wall is None:
            return None, ended, wall
        began = _number(last.get("started_at"))
        return ended - wall if began is None else began, ended, wall

    def _newest_end(self, render: dict) -> object:
        """When the driver's newest render ended, finished or not (an older driver sends finished ones only)."""
        return render.get("render_ended_at", self._last_render(render).get("ended_at"))

    def _newest_stopped(self, render: dict) -> bool:
        """Whether the driver's newest ended render did not finish."""
        newest = _number(render.get("render_ended_at"))
        return newest is not None and newest != _number(self._last_render(render).get("ended_at"))

    def _ended_after_notices(self, ended: object) -> bool:
        """Whether a render that ended at ``ended`` outlasted this run's last notice."""
        at = _number(ended)
        return at is not None and bool(self._legs) and at > self._last_notice()

    def _last_notice(self) -> float:
        """The start or end of the newest stage, whichever is later."""
        return max(self._legs[-1].start, self._last_end or 0.0)

    def _open_leg(self) -> Leg | None:
        return self._legs[-1] if self._legs and self._legs[-1].seconds is None else None

    def _add(self, kind: str, label: str, at: float) -> None:
        if len(self._legs) >= self._max_legs:
            self._truncated = True
            return
        self._close(at)
        self._legs.append(Leg(kind=kind, label=label, start=at))

    def _close(self, at: float, seconds: float | None = None) -> None:
        leg = self._open_leg()
        if leg is None:
            return
        self._legs[-1] = replace(
            leg, seconds=max(0.0, at - leg.start) if seconds is None else max(0.0, seconds),
            unobserved_s=leg.unobserved_s if seconds is None else 0.0, measured=seconds is not None)
        self._last_end = at

    def _begin_if_needed(self, at: float) -> None:
        if self._complete or self._stopped or not self._legs or self._stale(at):
            self._begin()

    def _stale(self, at: float) -> bool:
        """Return whether inactivity has exceeded the run-expiry interval."""
        if self._gate_open or self._rendering:
            return False  # Active validation or rendering prevents expiry.
        return at - self._last_notice() > STALE_S

    @staticmethod
    def _stamp(value: object, tick: dict) -> float:
        """Driver time when the driver sent it, tick time otherwise."""
        number = _number(value)
        return number if number is not None else (_number(tick.get("t")) or 0.0)


class StoryTrack:
    """Maintain live run phases and a separate view for paused playback.

    Consume one sample per poll. Cache the paused view through the cursor until
    the ticks it folds change, keeping run phases and render labels aligned with
    the other panels. A full ring keeps its length while new ticks push old ones
    out, so neither the cursor nor the length can say when that happens.
    """

    def __init__(self) -> None:
        self.live = RunStory()
        # The tick objects the cached view folded. Holding them keeps each one
        # alive, so a new tick can never pass for a folded one.
        self._window: list | None = None
        self._folded = RunStory()
        self.last_error: str | None = None
        # The paused view's own failure, apart from the live one's.
        self.view_error: str | None = None

    def observe(self, tick: object) -> bool:
        """Fold one live tick; on an exception, set `last_error` and return False."""
        try:
            self.live.observe(tick)
        except Exception as exc:
            # Keep the dashboard and recording running, and show that the story
            # stopped. Only the exception's type name reaches the screen.
            self.last_error = type(exc).__name__
            return False
        self.last_error = None
        return True

    def view(self, ticks: list, upto: int | None) -> RunStory:
        """Return run phases through ring index ``upto`` (-1 is newest), or live state for None.

        A fold that raises gives an empty view and sets ``view_error`` (its
        exception type), as ``observe`` sets ``last_error``; it never raises.
        """
        if upto is None or not ticks:
            # Live again: drop the folded ticks, which a full ring may since have evicted.
            self._window = None
            self.view_error = None
            return self.live
        window = ticks[: len(ticks) + upto + 1]
        cached = self._window
        if cached is None or len(cached) != len(window) or not all(map(operator.is_, window, cached)):
            folded = RunStory()
            try:
                for tick in window:
                    folded.observe(tick)
                self.view_error = None
            except Exception as exc:
                folded, self.view_error = RunStory(), type(exc).__name__
            self._window, self._folded = window, folded
        return self._folded
