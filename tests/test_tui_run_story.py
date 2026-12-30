"""Aggregate each run's progress in dgxm top (tui/run_story.py).

The aggregator groups polled ticks into load, gate and render stages and keeps
the completed run visible until the next starts. This makes the cost of a
first-use gate distinct from a warm render.

Tests feed recorded tick shapes without a terminal or driver. Notice fixtures
come from first_render so changes to its phase and note strings exercise the
same contract the aggregator reads.
"""
from __future__ import annotations

import sys
from collections import deque
from types import SimpleNamespace

import pytest

from dgx_monarch import first_render, telemetry, telemetry_request
from dgx_monarch.tui.run_story import (
    MAX_LEGS,
    STALE_S,
    RunStory,
    StoryTrack,
    story_spans,
)


@pytest.fixture(autouse=True)
def _reset_notices():
    first_render.reset()
    yield
    first_render.reset()


@pytest.fixture
def emitted():
    """Everything first_render has published since the last call."""
    mark = telemetry.event_sequence()

    def take() -> list[dict]:
        nonlocal mark
        rows = [event for event in telemetry.events_tail(256)
                if event["seq"] > mark and event["kind"] == "notice"]
        if rows:
            mark = rows[-1]["seq"]
        return rows

    return take


def _tick(t: float, events=(), render=None) -> dict:
    return {"t": t, "events": list(events), "render": render or {"active": False}}


class _Run:
    """Ticks in the order a poller would have recorded them, on a fake clock.

    Every tick is kept, so a test that needs a recording (replay, scrubbing)
    reads `ticks` instead of building the same stream a second way.
    """

    def __init__(self, story, t: float = 1000.0):
        self.story, self.t, self._seq = story, t, 0
        self._ended: float | None = None  # when the last render ended, as each notice says
        self.ticks: list[dict] = []

    def feed(self, tick: dict) -> None:
        self.ticks.append(tick)
        self.story.observe(tick)

    def idle(self, seconds: float = 1.0) -> _Run:
        self.t += seconds
        self.feed(_tick(self.t))
        return self

    def notice(self, phase: str, note: str, gap: float = 1.0) -> _Run:
        self._seq += 1
        return self.notices(
            [{"seq": self._seq, "kind": "notice", "phase": phase, "note": note}], gap)

    def notices(self, events, gap: float = 1.0) -> _Run:
        """Feed real notices, restamped onto this run's clock."""
        for event in events:
            self.t += gap
            self.feed(_tick(self.t, [dict(event, t=self.t, render_ended_at=self._ended)]))
        return self

    def begin(self, ceremony: bool = False, model: str = "krea2") -> dict:
        render = {"active": True, "step": 0, "steps": 8, "model": model,
                  "started": self.t, "ceremony": ceremony}
        self.feed(_tick(self.t, render=render))
        return render

    def end(self, seconds: float, ceremony: bool = False, model: str = "krea2") -> _Run:
        self.t += seconds
        self.feed(_tick(self.t, render={"active": False, "last": {
            "model": model, "steps": 8, "wall_s": seconds, "ended_at": self.t,
            "ceremony": ceremony}}))
        self._ended = self.t
        return self

    def render(self, seconds: float, ceremony: bool = False) -> _Run:
        self.begin(ceremony=ceremony)
        return self.end(seconds, ceremony=ceremony)


def _labels(story) -> list[str]:
    return [leg.label for leg in story.legs]


def test_a_first_use_press_is_one_story_with_every_leg(emitted):
    """The tester's press: bring-up, cold load, the gate, then his image."""
    story = RunStory()
    run = _Run(story)

    first_render.nccl_deferred()
    first_render.load_deferred("load_model")
    run.notices(emitted())
    first_render.gate_started("unknown")
    run.notices(emitted())
    for _ in range(2):
        first_render.note_proof_render()
        run.notices(emitted())
        run.render(20.0, ceremony=True)
    first_render.cross_residency_check()
    run.notices(emitted())
    first_render.note_proof_render()          # the cross leg renders too
    run.notices(emitted())
    run.render(25.0, ceremony=True)
    first_render.gate_finished({"verdict": "PASS", "wall_s": 100.0})
    run.notices(emitted())
    run.render(44.6, ceremony=True)

    told = story.story()
    assert _labels(told) == ["NCCL bring-up", "cold load_model", "gate setup",
                             "gate proof 1", "gate proof 2",
                             "cross-residency check", "render"]
    assert told.complete is True
    assert told.ceremony is True
    assert told.truncated is False
    assert told.gate_note == "gate PASS in 100.0s, render starting"
    # The operator's own image is the last leg, and the driver's own wall time
    # is what it cost, not the poll interval that noticed it end.
    assert told.legs[-1].kind == "render"
    assert told.legs[-1].seconds == pytest.approx(44.6)
    # Contiguous by construction: every leg ends where the next begins, so the
    # legs account for the whole press and the total is their sum.
    assert told.total_s == pytest.approx(sum(leg.seconds for leg in told.legs))
    assert told.total_s == pytest.approx(116.6)


def test_a_warm_press_is_just_the_render():
    """Second press of the same combination: no gate, no cold load, one leg."""
    story = RunStory()
    _Run(story).render(42.0)

    told = story.story()
    assert _labels(told) == ["render"]
    assert told.complete is True
    assert told.ceremony is False
    assert told.total_s == pytest.approx(42.0)


def test_the_cross_check_and_its_own_render_are_one_leg():
    """The cross check's own render also publishes a proof notice; the two make one leg."""
    story = RunStory()
    run = _Run(story)
    run.notice("gate", "identity gate running (2-4 proof renders)")
    run.notice("gate_cross", "cross-residency check")
    run.notice("gate_proof", "proof render 3")
    run.render(25.0, ceremony=True)

    assert _labels(story.story()) == ["gate setup", "cross-residency check"]


def test_a_press_interrupted_mid_ceremony_keeps_what_it_paid():
    story = RunStory()
    run = _Run(story)
    run.notice("gate", "identity gate running (2-4 proof renders)")
    run.notice("gate_proof", "proof render 1")
    run.render(20.0, ceremony=True)
    run.idle(30.0)

    told = story.story()
    assert _labels(told) == ["gate setup", "gate proof 1"]
    assert told.complete is False
    assert told.legs[-1].seconds is None      # still open: nothing ended it

    # The next press is not a member of that dead ceremony, and the tracker
    # says so. The story starts over rather than growing a stale leg.
    run.render(42.0, ceremony=False)
    told = story.story()
    assert _labels(told) == ["render"]
    assert told.complete is True
    assert told.ceremony is False


def test_a_second_press_replaces_the_story():
    story = RunStory()
    run = _Run(story)
    run.notice("gate", "identity gate running (2-4 proof renders)")
    run.notice("gate_proof", "proof render 1")
    run.render(20.0, ceremony=True)
    run.notice("gate_done", "gate PASS in 30.0s, render starting")
    run.render(60.0, ceremony=True)
    assert len(story.story().legs) == 3

    run.idle(120.0)                            # the story survives idle
    assert len(story.story().legs) == 3

    run.render(42.0)
    told = story.story()
    assert _labels(told) == ["render"]
    assert told.gate_note is None
    assert told.total_s == pytest.approx(42.0)


def test_the_gate_hands_straight_to_the_operators_render():
    """One tick spans the hand-off, so `active` never reads false between them.

    The gate finishes its last proof render, decides, and starts the render it
    cleared inside the same call. A one-second poll seldom lands in that gap,
    so the tracker's own start stamp marks the edge, not the poll.
    """
    story = RunStory()
    run = _Run(story)
    run.notice("gate", "identity gate running (2-4 proof renders)")
    run.notice("gate_proof", "proof render 1")
    run.begin(ceremony=True)
    run.t += 20.0
    run.feed(_tick(
        run.t,
        [{"kind": "notice", "phase": "gate_done", "t": run.t,
          "note": "gate PASS in 21.0s, render starting"}],
        render={"active": True, "step": 0, "steps": 8, "model": "krea2",
                "started": run.t, "ceremony": True,
                "last": {"model": "krea2", "wall_s": 20.0, "ended_at": run.t,
                         "ceremony": True}}))
    # The image the press was for is its own leg, not a proof: the tracker
    # flags it a ceremony member only because it spends the closed gate's claim.
    assert story.live_label({"active": True, "ceremony": True}) == "render"
    run.end(44.0, ceremony=True)

    told = story.story()
    assert _labels(told) == ["gate setup", "gate proof 1", "render"]
    assert told.complete is True
    assert told.legs[-1].seconds == pytest.approx(44.0)


def test_a_press_that_died_does_not_bill_the_next_one():
    """The cold load raised, so the render it was for never came.

    Nothing in the tick stream announces a failed prompt, so the story reads
    the only evidence there is: a press nothing has moved for STALE_S is over,
    and the next press does not inherit its open leg or its total.
    """
    story = RunStory()
    run = _Run(story)
    run.notice("deferred", "cold load_model on first render")
    run.idle(STALE_S + 60.0)
    run.render(42.0)

    told = story.story()
    assert _labels(told) == ["render"]
    assert told.total_s == pytest.approx(42.0)


def test_a_cold_load_that_takes_minutes_is_still_the_same_press():
    """The other side of the same rule: a slow leg is not a dead press."""
    story = RunStory()
    run = _Run(story)
    run.notice("deferred", "cold load_model on first render")
    run.idle(120.0)
    run.render(42.0)

    told = story.story()
    assert _labels(told) == ["cold load_model", "render"]
    assert told.total_s == pytest.approx(162.0)


def test_a_refused_gate_does_not_bill_the_next_press():
    """A FAIL can refuse the render outright, so the press ends at the gate.

    The next press arrives well inside STALE_S, so time says nothing. The
    tracker does: this render is no member of that ceremony.
    """
    story = RunStory()
    run = _Run(story)
    run.notice("gate", "identity gate running (2-4 proof renders)")
    run.notice("gate_proof", "proof render 1")
    run.render(20.0, ceremony=True)
    run.notice("gate_done", "gate FAIL in 21.0s, optimized residency off")
    run.idle(60.0)
    run.render(42.0)

    told = story.story()
    assert _labels(told) == ["render"]
    assert told.gate_note is None
    assert told.total_s == pytest.approx(42.0)


def test_the_stale_window_matches_the_trackers_ceremony_claim():
    """Two rules answer one question: is this render the one that press was for?

    The tracker expires a closed gate's claim after the same window the story
    calls a press dead. If the two drift apart, a render inside one window but
    outside the other reads as a member of a story that is over.
    """
    assert STALE_S == telemetry._CEREMONY_CLAIM_S


def test_a_scrubbed_cursor_reads_the_story_its_own_tick_knew():
    """Paused on an older tick, the story block and live label show that tick, like the rest of the screen."""
    track = StoryTrack()
    run = _Run(track)
    run.notice("gate", "identity gate running (2-4 proof renders)")
    run.notice("gate_proof", "proof render 1")
    proof = run.begin(ceremony=True)
    run.end(20.0, ceremony=True)
    run.notice("gate_done", "gate PASS in 22.0s, render starting")
    image = run.begin(ceremony=True)
    run.end(44.0, ceremony=True)
    recording = run.ticks

    assert _labels(track.live.story()) == ["gate setup", "gate proof 1", "render"]
    assert track.view(recording, None) is track.live

    at_proof = track.view(recording, -5)          # cursor on the proof render
    assert at_proof.live_label(proof) == "gate proof 1 of 2-4"
    assert "running" in "".join(text for text, _s in story_spans(at_proof.story()))
    assert _labels(at_proof.story()) == ["gate setup", "gate proof 1"]

    at_image = track.view(recording, -2)          # cursor on the operator's image
    assert at_image.live_label(image) == "render"
    assert _labels(at_image.story()) == ["gate setup", "gate proof 1", "render"]
    assert track.view(recording, -2) is at_image  # one fold per cursor position


def test_a_full_ring_folds_again_after_resume_and_pause():
    """A full ring keeps its length, so the paused view keys on the ticks it folds."""
    track = StoryTrack()
    run = _Run(track)
    run.render(10.0)
    ring = deque(run.ticks, maxlen=len(run.ticks))
    paused = track.view(list(ring), -1)
    assert [leg.seconds for leg in paused.story().legs] == [10.0]
    # Resume: a later render pushes every old tick out of the full ring.
    run.idle(5.0)
    run.render(30.0)
    ring.extend(run.ticks[-2:])
    assert len(ring) == 2
    again = track.view(list(ring), -1)
    assert [leg.seconds for leg in again.story().legs] == [30.0]
    assert track.view(list(ring), -1) is again  # still one fold while the ring holds still
    assert track.view(list(ring), None) is track.live
    assert track._window is None  # live again: the folded ticks are let go
    # An equal-length list of other ticks folds again too, whatever the cursor.
    replaced = [dict(tick) for tick in run.ticks[:2]]
    assert [leg.seconds for leg in track.view(replaced, -1).story().legs] == [10.0]


def test_the_leg_list_is_capped():
    story = RunStory(max_legs=3)
    run = _Run(story)
    for index in range(1, 9):
        run.notice("gate_proof", f"proof render {index}")

    told = story.story()
    assert _labels(told) == ["gate proof 1", "gate proof 2", "gate proof 3"]
    assert told.truncated is True

    default = RunStory()
    spam = _Run(default)
    for index in range(1, MAX_LEGS + 6):
        spam.notice("gate_proof", f"proof render {index}")
    assert len(default.story().legs) == MAX_LEGS
    assert default.story().truncated is True


def test_one_failed_poll_neither_ends_a_live_render_nor_drops_its_gate_legs():
    # A poll that did not reach the driver carries render {"active": False};
    # read as the render ending, it closed the leg and the next good poll
    # began a new story without the gate legs before it.
    story = RunStory()
    run = _Run(story)
    run.notice("gate", "identity gate running (2-4 proof renders)")
    run.notice("gate_proof", "proof render 1")
    run.render(20.0, ceremony=True)
    run.notice("gate_done", "gate PASS in 30.0s, render starting")
    live = run.begin(ceremony=True)
    run.t += 2.0
    run.feed({"t": run.t, "driver_up": False, "events": [], "render": {"active": False},
              "telemetry_error": "URLError"})
    gap = story.story()
    assert gap.complete is False
    assert gap.legs[-1].kind == "render" and gap.legs[-1].seconds is None
    line = "".join(text for text, _style in story_spans(gap))
    assert "render …   driver unobserved" in line and "running" not in line

    run.t += 2.0
    run.feed(_tick(run.t, render=live))
    told = story.story()
    assert _labels(told) == ["gate setup", "gate proof 1", "render"]
    assert told.complete is False
    assert told.unobserved is False
    run.end(40.0, ceremony=True)
    assert story.story().complete is True
    assert story.story().legs[-1].seconds == pytest.approx(40.0)


def _missed(run, seconds):
    run.t += seconds
    run.feed({"t": run.t, "driver_up": False, "events": [], "render": {"active": False},
              "telemetry_error": "URLError"})


def test_a_render_closed_after_a_gap_says_how_much_of_its_time_was_unobserved():
    # The driver died mid-render and came back with no record of it: the leg
    # closes at the first good poll, so its time holds the outage, and says so.
    story = RunStory()
    run = _Run(story)
    run.begin()
    _missed(run, 2.0)
    _missed(run, 28.0)
    run.t += 30.0
    run.feed(_tick(run.t))
    told = story.story()
    assert told.complete is True
    leg = told.legs[-1]
    assert leg.seconds == pytest.approx(60.0) and leg.unobserved_s == pytest.approx(58.0)
    assert told.unobserved_s == pytest.approx(58.0)
    line = "".join(text for text, _style in story_spans(told))
    assert "render 60.0s (58s unobserved)" in line
    assert "total 60s, 58s of it unobserved" in line


def test_a_gap_is_charged_to_each_stage_only_for_its_own_part_of_the_gap():
    # Missed polls from t=3 to 60, and the first good poll at t=61 carries a
    # notice stamped t=40 that opened the next stage inside the gap.
    story = RunStory()
    story.observe({"t": 1.0, "events": [{"kind": "notice", "phase": "gate", "note": "", "t": 1.0}]})
    story.observe({"t": 2.0, "events": [{"kind": "notice", "phase": "gate_proof",
                                         "note": "proof render 1", "t": 2.0}]})
    for t in range(3, 61):
        story.observe({"t": float(t), "driver_up": False, "events": [], "render": {"active": False}})
    story.observe({"t": 61.0, "events": [{"kind": "notice", "phase": "gate_cross",
                                          "note": "cross-residency check", "t": 40.0}]})
    story.observe({"t": 70.0, "events": [{"kind": "notice", "phase": "gate_done",
                                          "note": "gate PASS", "t": 70.0}]})
    legs = {leg.label: leg for leg in story.story().legs}
    proof, cross = legs["gate proof 1"], legs["cross-residency check"]
    assert proof.seconds == pytest.approx(38.0) and proof.unobserved_s == pytest.approx(37.0)
    assert cross.seconds == pytest.approx(30.0) and cross.unobserved_s == pytest.approx(21.0)
    assert all(leg.unobserved_s <= leg.seconds for leg in story.story().legs)
    assert story.story().unobserved_s == pytest.approx(58.0)


def _missed_from_3_to_60(story):
    for t in range(3, 61):
        story.observe({"t": float(t), "driver_up": False, "events": [], "render": {"active": False}})


def test_a_render_that_started_inside_the_gap_splits_the_charge_with_the_stage_before_it():
    # The first good poll shows a render that started at t=40, inside the gap:
    # the load before it owns the gap up to 40 and the render the rest.
    story = RunStory()
    story.observe({"t": 1.0, "events": [{"kind": "notice", "phase": "deferred",
                                         "note": "load_model on first render", "t": 1.0}]})
    _missed_from_3_to_60(story)
    story.observe({"t": 61.0, "events": [], "render": {"active": True, "started": 40.0}})
    load, render = story.story().legs
    assert (load.kind, render.kind) == ("load", "render")
    assert load.seconds == pytest.approx(39.0) and load.unobserved_s == pytest.approx(37.0)
    assert render.seconds is None and render.unobserved_s == pytest.approx(21.0)


def test_a_render_the_driver_timed_inside_the_gap_is_charged_nothing():
    # It began before the gap and ended inside it; the driver's own wall time
    # measured it, so no poll's absence touches its time.
    story = RunStory()
    story.observe({"t": 2.0, "events": [], "render": {"active": True, "started": 2.0}})
    _missed_from_3_to_60(story)
    story.observe({"t": 61.0, "events": [], "render": {
        "active": False, "last": {"ended_at": 30.0, "wall_s": 28.0}}})
    (render,) = story.story().legs
    assert render.seconds == pytest.approx(28.0) and render.measured is True
    assert render.unobserved_s == 0.0 and story.story().unobserved_s == 0.0


def test_a_render_the_driver_timed_keeps_its_exact_time_after_a_gap():
    story = RunStory()
    run = _Run(story)
    live = run.begin()
    _missed(run, 5.0)
    run.t += 5.0
    run.feed(_tick(run.t, render=live))
    run.end(30.0)
    told = story.story()
    assert told.legs[-1].seconds == pytest.approx(30.0)
    assert told.legs[-1].unobserved_s == 0.0 and told.unobserved_s == 0.0
    assert "unobserved" not in "".join(text for text, _style in story_spans(told))


def test_story_track_surfaces_a_narrator_failure_without_raising():
    track = StoryTrack()

    class BrokenStory:
        def observe(self, _tick):
            raise RuntimeError("private narration detail")

    track.live = BrokenStory()

    assert track.observe({"t": 1.0}) is False
    assert track.last_error == "RuntimeError"
    assert "private narration detail" not in track.last_error


def test_a_paused_fold_that_fails_is_named_never_raised(monkeypatch):
    track = StoryTrack()
    ticks = [_tick(1.0), _tick(2.0, render={"active": True, "started": 2.0})]
    real = RunStory.observe

    def fails_on_the_render(self, tick):
        if isinstance(tick, dict) and tick.get("render", {}).get("active"):
            raise RuntimeError("private fold detail")
        return real(self, tick)

    monkeypatch.setattr(RunStory, "observe", fails_on_the_render)
    view = track.view(ticks, -1)
    assert view.story() is None
    assert track.view_error == "RuntimeError"
    monkeypatch.setattr(RunStory, "observe", real)
    track.view(ticks[:1], -1)
    assert track.view_error is None
    assert track.view([], None) is track.live and track.view_error is None


def test_malformed_ticks_are_dropped_never_raised_on():
    """Same promise tui/data.py makes: a bad shape costs the block, not the app."""
    story = RunStory()
    for junk in (None, "tick", 7, {}, {"events": "not-a-list"},
                 {"events": [None, 7, {"kind": "notice"}, {"kind": "swap"}]},
                 {"events": [{"kind": "notice", "phase": []}, {"kind": "notice", "phase": {"gate": 1}, "t": 5.0}]},
                 {"render": "not-a-dict"}, {"t": float("nan")}, {"t": 10**400},
                 {"t": None, "events": [{"kind": "notice", "phase": "gate_proof",
                                         "note": None, "t": float("inf")}]}):
        story.observe(junk)

    told = story.story()
    assert _labels(told) == ["gate proof 1"]   # only the one real notice landed
    assert told.legs[0].start == 0.0           # no clock of its own to fall back on


def test_the_render_box_names_the_live_leg():
    story = RunStory()
    run = _Run(story)
    assert story.live_label({"active": True}) == "render"
    assert story.live_label({"active": False}) == "render"
    assert story.live_label("not-a-dict") == "render"

    run.notice("gate", "identity gate running (2-4 proof renders)")
    run.notice("gate_proof", "proof render 1")
    live = run.begin(ceremony=True)
    assert story.live_label(live) == "gate proof 1 of 2-4"
    run.end(20.0, ceremony=True)

    run.notice("gate_cross", "cross-residency check")
    live = run.begin(ceremony=True)
    assert story.live_label(live) == "cross-residency check"
    run.end(25.0, ceremony=True)

    run.notice("gate_done", "gate PASS in 60.0s, render starting")
    live = run.begin(ceremony=True)
    assert story.live_label(live) == "render"


def _state(story) -> str:
    """What the box prints after the last stage, without the gate note under it."""
    return story_spans(story.story())[-1 if story.story().gate_note is None else -2][0].strip()


def _gate_notices(at: float, verdict: str) -> list[dict]:
    """A gate the driver finished long ago, as its notices are still in the reply."""
    notes = (("deferred", "cold load_model on first render", 0.0),
             ("gate", "identity gate running (2-4 proof renders)", 60.0),
             ("gate_proof", "proof render 1", 61.0),
             ("gate_done", f"gate {verdict}", 90.0))
    return [{"seq": seq, "kind": "notice", "phase": phase, "note": note, "t": at + after}
            for seq, (phase, note, after) in enumerate(notes, 1)]


def _finished(ended: float, wall: float, ceremony: bool) -> dict:
    return {"active": False, "last": {"model": "krea2", "steps": 8, "wall_s": wall,
                                      "ended_at": ended, "ceremony": ceremony}}


def test_a_dashboard_opened_after_the_run_shows_it_finished():
    story = RunStory()
    render = _finished(1134.1, 44.0, ceremony=True)
    story.observe(_tick(5000.0, _gate_notices(1000.0, "PASS in 30.0s, render starting"), render))
    told = story.story()
    assert _labels(told) == ["cold load_model", "gate setup", "gate proof 1", "render"]
    assert told.complete is True and told.legs[-1].seconds == 44.0
    assert _state(story) == "total 134s"

    before = told
    story.observe(_tick(5001.0, (), render))  # the driver repeats its last render in every reply
    assert story.story() == before


def test_a_later_render_no_poll_saw_replaces_the_refused_gate():
    story = RunStory()
    story.observe(_tick(5000.0, _gate_notices(1000.0, "FAIL in 30.0s"), _finished(2042.0, 42.0, ceremony=False)))
    told = story.story()
    assert _labels(told) == ["render"] and told.complete is True and told.gate_note is None
    assert _state(story) == "total 42s"


def test_a_refused_gate_reads_no_render_running():
    story = RunStory()
    run = _Run(story)
    # The last finished render is the gate's own proof. It is a stage already, not the run's image.
    proof = _finished(1089.5, 28.0, ceremony=True)
    for after in (1.0, 60.0, STALE_S + 60.0):
        run.feed(_tick(1090.0 + after, _gate_notices(1000.0, "FAIL in 30.0s") if after == 1.0 else (), proof))
        told = story.story()
        assert _labels(told) == ["cold load_model", "gate setup", "gate proof 1"] and told.complete is False
        assert _state(story) == "no render running"
        assert told.gate_note == "gate FAIL in 30.0s"


def test_a_proof_that_fails_at_once_is_not_the_runs_image():
    # The proof is shorter than the 0.1 s its wall time is rounded to, so only its end tells it
    # from the render that follows the gate.
    story = RunStory()
    notices = [*_gate_notices(1000.0, "FAIL")[:3],
               {"seq": 4, "kind": "notice", "phase": "gate_done", "note": "gate did not finish", "t": 1061.06}]
    story.observe(_tick(1070.0, notices, _finished(1061.04, 0.0, ceremony=True)))
    told = story.story()
    assert _labels(told) == ["cold load_model", "gate setup", "gate proof 1"] and told.complete is False
    assert _state(story) == "no render running"


def test_a_render_that_follows_its_gate_at_once_is_the_runs_image():
    # It took 44.05 s, which the driver sends as 44.1, so its start reads earlier than the gate's end.
    story = RunStory()
    story.observe(_tick(1140.0, _gate_notices(1000.0, "PASS in 30.0s, render starting"),
                        _finished(1134.06, 44.1, ceremony=True)))
    assert _labels(story.story())[-1] == "render" and _state(story) == "total 134s"


class _Driver:
    """The driver's own notices and render record on a fake clock, for a first render without a gate.

    ``request`` is the ComfyUI prompt that runs, or None as in a headless driver.
    """

    def __init__(self, monkeypatch, emitted, request: str | None = None):
        self.now = 1000.0
        self.wall_step = 0.0  # how far the driver's wall clock was set
        self.request = request
        clock = SimpleNamespace(time=lambda: self.now + self.wall_step, monotonic=lambda: self.now - 990.0)
        monkeypatch.setattr(telemetry, "time", clock)
        monkeypatch.setattr(telemetry_request, "time", clock)
        monkeypatch.setattr(telemetry_request, "_SINCE", {})
        monkeypatch.setitem(sys.modules, "comfy_execution.utils", SimpleNamespace(
            get_executing_context=lambda: self.request and SimpleNamespace(prompt_id=self.request)))
        self.progress = telemetry.RenderProgress()
        monkeypatch.setattr(telemetry, "render_progress", self.progress)
        first_render.nccl_deferred()
        self.now = 1000.5
        first_render.load_deferred("load_model")
        self.notices = emitted()

    def start(self, at: float) -> dict:
        self.now = at
        self.token = self.progress.start(8, {"model": "krea2"}, token=object())
        return self.progress.snapshot()

    def finish(self, at: float) -> dict:
        self.now = at
        self.progress.finish(self.token)
        return self.progress.snapshot()

    def stop(self, at: float) -> dict:
        """End the render as a cancelled, failed or refused one does."""
        self.progress.stopped(self.token)
        return self.finish(at)


@pytest.mark.parametrize("opened", ["before", "after"])
def test_a_first_render_no_poll_saw_keeps_its_stages_without_a_gate(monkeypatch, emitted, opened):
    # The combination already has a PASS, or auto_gate is off, so no gate marks the render.
    driver = _Driver(monkeypatch, emitted)
    story = RunStory()
    if opened == "before":
        story.observe(_tick(1001.0, driver.notices))
        for t in range(1002, 1070):
            story.observe({"t": float(t), "driver_up": False, "events": [], "render": {"active": False}})
        assert _state(story) == "driver unobserved"
    driver.start(1002.0)
    story.observe(_tick(1070.0, () if opened == "before" else driver.notices, driver.finish(1062.0)))
    told = story.story()
    assert [(leg.label, leg.seconds) for leg in told.legs] == [
        ("NCCL bring-up", 0.5), ("cold load_model", 1.5), ("render", 60.0)]
    assert told.complete is True and told.total_s == 62.0


def test_a_watched_render_whose_wall_time_rounds_down_keeps_its_stages(monkeypatch, emitted):
    # The driver rounds 60.04 s to 60.0, so the render seems to begin after the one that was watched.
    driver = _Driver(monkeypatch, emitted)
    story = RunStory()
    story.observe(_tick(1002.0, driver.notices, driver.start(1002.0)))
    story.observe(_tick(1063.0, (), driver.finish(1062.04)))
    assert _labels(story.story()) == ["NCCL bring-up", "cold load_model", "render"]
    assert _state(story) == "total 62s"


@pytest.mark.parametrize("opened", ["during", "after"])
def test_a_later_render_is_never_billed_for_the_first_ones_stages(monkeypatch, emitted, opened):
    # The notices are the first render's. Added to the second, the load would last until it began.
    driver = _Driver(monkeypatch, emitted)
    driver.start(1002.0)
    driver.finish(1062.0)
    second = driver.start(1070.0)
    story = RunStory()
    if opened == "during":
        story.observe(_tick(1080.0, driver.notices, second))
        assert _labels(story.story()) == ["render"] and _state(story) == "running"
    story.observe(_tick(1140.0, () if opened == "during" else driver.notices, driver.finish(1130.0)))
    assert _labels(story.story()) == ["render"] and _state(story) == "total 60s"


def _second_request(driver, emitted, request) -> tuple[list[dict], list[tuple]]:
    """The notices of a later request that announces a cost of its own, and the stages it has."""
    driver.now = 1100.0
    if request == "loader":
        first_render.load_deferred("load_uncond_model")
        return emitted(), [("cold load_uncond_model", 2.0)]
    first_render.gate_started("unknown")
    driver.now = 1101.0
    first_render.note_proof_render()
    driver.start(1101.0)
    driver.finish(1121.0)
    driver.now = 1121.5
    first_render.gate_finished({"verdict": "PASS", "wall_s": 21.5})
    return emitted(), [("gate setup", 1.0), ("gate proof 1", 20.5)]


@pytest.mark.parametrize("opened", ["before", "during", "after"])
@pytest.mark.parametrize("request_kind", ["loader", "gate"])
def test_a_later_request_with_its_own_notices_starts_a_run_of_its_own(monkeypatch, emitted, request_kind, opened):
    # Less than five minutes after the first render's notices, which the reply still holds.
    driver = _Driver(monkeypatch, emitted)
    first = driver.start(1002.0)
    first_ended = driver.finish(1062.0)
    later, stages = _second_request(driver, emitted, request_kind)
    begins = later[-1]["t"] + (2.0 if request_kind == "loader" else 0.5)
    second = driver.start(begins)
    story = RunStory()
    if opened == "before":  # every render was watched, so this is what the others must equal
        for tick in (_tick(1001.0, driver.notices), _tick(1010.0, render=first), _tick(1070.0, render=first_ended)):
            story.observe(tick)
    if opened != "after":
        story.observe(_tick(begins + 5.0, later if opened == "before" else driver.notices + later, second))
        assert _state(story) == "running"
    story.observe(_tick(1200.0, () if opened != "after" else driver.notices + later, driver.finish(begins + 30.0)))
    told = story.story()
    assert [(leg.label, leg.seconds) for leg in told.legs] == [*stages, ("render", 30.0)]
    assert told.complete is True and told.total_s == begins + 30.0 - 1100.0


def test_a_load_notice_during_a_gate_keeps_the_gates_stages(monkeypatch, emitted):
    # The render that ended before it is the gate's own proof, not an earlier request.
    driver = _Driver(monkeypatch, emitted)
    first_render.gate_started("unknown")
    driver.now = 1001.0
    first_render.note_proof_render()
    driver.start(1001.0)
    driver.finish(1021.0)
    driver.now = 1022.0
    first_render.load_deferred("load_uncond_model")
    story = RunStory()
    story.observe(_tick(1023.0, driver.notices + emitted()))
    assert _labels(story.story()) == ["NCCL bring-up", "cold load_model", "gate setup", "gate proof 1",
                                      "cold load_uncond_model"]


@pytest.mark.parametrize("first_seen", ["to its end", "while it ran"])
def test_a_later_render_no_poll_saw_replaces_the_run_before_it(monkeypatch, emitted, first_seen):
    driver = _Driver(monkeypatch, emitted)
    story = RunStory()
    story.observe(_tick(1010.0, driver.notices, driver.start(1002.0)))
    ended = driver.finish(1062.0)
    if first_seen == "to its end":
        story.observe(_tick(1065.0, render=ended))
        assert _state(story) == "total 62s"
        for at in (1066.0, 1067.0):  # the reply repeats the render that completed the run
            story.observe(_tick(at, render=ended))
            assert _labels(story.story()) == ["NCCL bring-up", "cold load_model", "render"]
    story.observe({"t": 1070.0, "driver_up": False, "events": [], "render": {"active": False}})
    driver.start(1070.0)
    story.observe(_tick(1110.0, render=driver.finish(1100.0)))
    told = story.story()
    assert [(leg.label, leg.seconds) for leg in told.legs] == [("render", 30.0)]
    assert _state(story) == "total 30s"


def _older(render: dict) -> dict:
    """The same reply from a driver that sends neither the new stamps nor the end before."""
    old = {key: value for key, value in render.items() if key != "render_ended_at"}
    old["last"] = {key: value for key, value in render["last"].items()
                   if key not in ("previous_ended_at", "started_at")}
    return old


def test_an_older_drivers_render_is_shown_without_stages_it_may_not_own(monkeypatch, emitted):
    driver = _Driver(monkeypatch, emitted)
    driver.start(1002.0)
    render = _older(driver.finish(1062.0))
    story = RunStory()
    story.observe(_tick(1070.0, driver.notices, render))
    assert _labels(story.story()) == ["render"] and _state(story) == "total 60s"


@pytest.mark.parametrize("earlier", [False, True])
def test_a_stopped_render_ends_its_run_without_completing_it(monkeypatch, emitted, earlier):
    # The driver's last finished render is an older one, or there is none.
    driver = _Driver(monkeypatch, emitted)
    if earlier:
        driver.start(900.0)
        driver.finish(960.0)
    story = RunStory()
    story.observe(_tick(1010.0, driver.notices, driver.start(1002.0)))
    stopped = driver.stop(1012.0)
    for at in (1013.0, 1014.0):  # the reply repeats the same record
        story.observe(_tick(at, render=stopped))
        told = story.story()
        assert [(leg.label, leg.seconds) for leg in told.legs] == [
            ("NCCL bring-up", 0.5), ("cold load_model", 1.5), ("stopped render", 10.0)]
        assert told.complete is False and _state(story) == "no render running"

    story.observe(_tick(1025.0, render=driver.start(1020.0)))  # the next request
    assert _labels(story.story()) == ["render"] and _state(story) == "running"
    story.observe(_tick(1051.0, render=driver.finish(1050.0)))
    assert _state(story) == "total 30s"


def test_a_load_notice_after_a_stopped_render_starts_the_next_run(monkeypatch, emitted):
    # One poll brings both: the first render has ended, and the next request loads another model.
    driver = _Driver(monkeypatch, emitted)
    story = RunStory()
    story.observe(_tick(1010.0, driver.notices, driver.start(1002.0)))
    driver.stop(1012.0)
    driver.now = 1012.2
    first_render.load_deferred("load_uncond_model")
    story.observe(_tick(1012.5, emitted(), driver.progress.snapshot()))
    assert _labels(story.story()) == ["cold load_uncond_model"] and _state(story) == "running"


def test_a_stopped_render_no_poll_saw_leaves_its_stage_open_and_nothing_running(monkeypatch, emitted):
    driver = _Driver(monkeypatch, emitted)
    driver.start(1002.0)
    story = RunStory()
    story.observe(_tick(1020.0, driver.notices, driver.stop(1012.0)))
    told = story.story()
    assert [(leg.label, leg.seconds) for leg in told.legs] == [("NCCL bring-up", 0.5), ("cold load_model", None)]
    assert told.complete is False and _state(story) == "no render running"


@pytest.mark.parametrize("opened", ["before", "during", "after"])
def test_the_render_after_a_stopped_one_is_never_billed_for_its_stages(monkeypatch, emitted, opened):
    driver = _Driver(monkeypatch, emitted)
    story = RunStory()
    first = driver.start(1002.0)
    if opened == "before":
        story.observe(_tick(1010.0, driver.notices, first))
        story.observe({"t": 1011.0, "driver_up": False, "events": [], "render": {"active": False}})
    driver.stop(1012.0)
    second = driver.start(1020.0)
    if opened == "during":
        story.observe(_tick(1025.0, driver.notices, second))
        assert _labels(story.story()) == ["render"] and _state(story) == "running"
    story.observe(_tick(1051.0, driver.notices if opened == "after" else (), driver.finish(1050.0)))
    assert _labels(story.story()) == ["render"] and _state(story) == "total 30s"


def test_a_request_after_a_stopped_render_no_poll_saw_keeps_only_its_own_stages(monkeypatch, emitted):
    driver = _Driver(monkeypatch, emitted)
    driver.start(1002.0)
    driver.stop(1012.0)
    driver.now = 1015.0
    first_render.load_deferred("load_uncond_model")
    later = emitted()
    driver.start(1020.0)
    story = RunStory()
    story.observe(_tick(1051.0, driver.notices + later, driver.finish(1050.0)))
    assert _labels(story.story()) == ["cold load_uncond_model", "render"] and _state(story) == "total 35s"


def test_a_render_that_finished_before_another_one_stopped_keeps_its_time(monkeypatch, emitted):
    driver = _Driver(monkeypatch, emitted)
    story = RunStory()
    story.observe(_tick(1010.0, driver.notices, driver.start(1002.0)))
    driver.finish(1062.0)
    driver.start(1070.0)  # no poll sees this one
    story.observe(_tick(1080.0, render=driver.stop(1075.0)))
    assert [(leg.label, leg.seconds) for leg in story.story().legs][-1] == ("render", 60.0)
    assert _state(story) == "total 62s"


def _legs(story) -> list[tuple[str, float | None]]:
    return [(leg.label, leg.seconds) for leg in story.story().legs]


@pytest.mark.parametrize("opened", ["before", "during", "after"])
def test_a_request_is_not_billed_for_one_cancelled_before_its_render(monkeypatch, emitted, opened):
    driver = _Driver(monkeypatch, emitted, request="cancelled")
    story = RunStory()
    if opened == "before":
        story.observe(_tick(1010.0, driver.notices))
        assert _labels(story.story()) == ["NCCL bring-up", "cold load_model"]
    driver.request = "next"
    render = driver.start(1060.0)
    if opened != "after":
        story.observe(_tick(1061.0, driver.notices if opened == "during" else (), render))
        assert _labels(story.story()) == ["render"] and _state(story) == "running"
    story.observe(_tick(1101.0, driver.notices if opened == "after" else (), driver.finish(1100.0)))
    assert _legs(story) == [("render", 40.0)] and _state(story) == "total 40s"


@pytest.mark.parametrize("opened", ["before", "during", "after"])
def test_a_request_keeps_its_own_stages_and_not_those_of_a_cancelled_one(monkeypatch, emitted, opened):
    driver = _Driver(monkeypatch, emitted, request="cancelled")
    story = RunStory()
    if opened == "before":
        story.observe(_tick(1010.0, driver.notices))
    driver.request, driver.now = "next", 1055.0
    first_render.load_deferred("load_uncond_model")
    notices = driver.notices + emitted()
    render = driver.start(1060.0)
    if opened != "after":
        story.observe(_tick(1061.0, notices[2:] if opened == "before" else notices, render))
    story.observe(_tick(1101.0, notices if opened == "after" else (), driver.finish(1100.0)))
    assert _legs(story) == [("cold load_uncond_model", 5.0), ("render", 40.0)]
    assert _state(story) == "total 45s"


@pytest.mark.parametrize("opened", ["during", "after"])
@pytest.mark.parametrize("wall_step", [0.0, -600.0])
def test_a_request_keeps_every_stage_of_its_own(monkeypatch, emitted, opened, wall_step):
    driver = _Driver(monkeypatch, emitted, request="mine")
    driver.now, driver.wall_step = 1010.0, wall_step  # its first notice came before the clock was set
    first_render.load_deferred("load_uncond_model")
    notices = driver.notices + emitted()
    render = driver.start(1060.0)
    assert render["request_since"] == 1000.0
    story = RunStory()
    if opened == "during":
        story.observe(_tick(1061.0 + wall_step, notices, render))
    story.observe(_tick(1101.0 + wall_step, notices if opened == "after" else (), driver.finish(1100.0)))
    assert _labels(story.story()) == [
        "NCCL bring-up", "cold load_model", "cold load_uncond_model", "render"]
    assert _legs(story)[-1] == ("render", 40.0)
    # The clock went back before the last stage of the bring-up ended, so that stage alone has no time.
    assert _state(story) == ("total 100s" if wall_step == 0.0 else "total 90s")


@pytest.mark.parametrize("request_since", ["absent", None])
def test_without_the_requests_time_the_first_render_after_the_notices_takes_them(
        monkeypatch, emitted, request_since):
    # An older driver sends no such field, and a render outside a ComfyUI request has no time to send.
    driver = _Driver(monkeypatch, emitted, request="cancelled")
    driver.request = "next"
    render = driver.start(1060.0)
    if request_since is None:
        render["request_since"] = None
    else:
        del render["request_since"]
    story = RunStory()
    story.observe(_tick(1061.0, driver.notices, render))
    assert _labels(story.story()) == ["NCCL bring-up", "cold load_model", "render"]


def _gate_that_passes(driver, emitted) -> list[dict]:
    """The notices of one gate with a proof render of 10 s, from the driver's present time."""
    began = driver.now
    first_render.gate_started("unknown")
    first_render.note_proof_render()
    driver.start(began + 1.0)
    driver.finish(began + 11.0)
    first_render.gate_finished({"verdict": "PASS", "wall_s": 11.0})
    return emitted()


@pytest.mark.parametrize("opened", ["during", "after"])
def test_a_gate_that_passed_for_a_cancelled_request_is_not_the_next_ones(monkeypatch, emitted, opened):
    # The next render on that thread spends the gate's claim, so its record calls it a gate render.
    driver = _Driver(monkeypatch, emitted, request="cancelled")
    notices = driver.notices + _gate_that_passes(driver, emitted)
    driver.request = "next"
    render = driver.start(1060.0)
    assert render["ceremony"] is True
    story = RunStory()
    if opened == "during":
        story.observe(_tick(1061.0, notices, render))
    story.observe(_tick(1101.0, notices if opened == "after" else (), driver.finish(1100.0)))
    told = story.story()
    assert _legs(story) == [("render", 40.0)] and _state(story) == "total 40s"
    assert told.ceremony is False and told.gate_note is None


@pytest.mark.parametrize("opened", ["during", "after"])
def test_a_cancelled_requests_gate_leaves_with_its_stages(monkeypatch, emitted, opened):
    driver = _Driver(monkeypatch, emitted, request="cancelled")
    notices = driver.notices + _gate_that_passes(driver, emitted)
    driver.request, driver.now = "next", 1050.0
    first_render.load_deferred("load_uncond_model")
    notices += emitted()
    render = driver.start(1060.0)
    story = RunStory()
    if opened == "during":
        story.observe(_tick(1061.0, notices, render))
    story.observe(_tick(1101.0, notices if opened == "after" else (), driver.finish(1100.0)))
    told = story.story()
    assert _legs(story) == [("cold load_uncond_model", 10.0), ("render", 40.0)]
    assert told.ceremony is False and told.gate_note is None


def test_a_cancelled_requests_gate_whose_end_was_missed_does_not_claim_the_next_render(monkeypatch, emitted):
    driver = _Driver(monkeypatch, emitted, request="cancelled")
    story = RunStory()
    unfinished = [event for event in _gate_that_passes(driver, emitted) if event["phase"] != "gate_done"]
    story.observe(_tick(1005.0, driver.notices + unfinished))
    driver.request = "next"
    render = driver.start(1060.0)
    assert render["ceremony"] is True  # it spends the claim of that gate
    story.observe(_tick(1061.0, (), render))
    assert _labels(story.story()) == ["render"] and story.live_label(render) == "render"
    story.observe(_tick(1101.0, (), driver.finish(1100.0)))
    assert _legs(story) == [("render", 40.0)] and _state(story) == "total 40s"


def test_a_gate_whose_stage_found_no_room_still_counts(monkeypatch, emitted):
    driver = _Driver(monkeypatch, emitted, request="mine")
    notices = driver.notices + _gate_that_passes(driver, emitted)
    story = RunStory(max_legs=2)
    story.observe(_tick(1061.0, notices, driver.start(1060.0)))
    told = story.story()
    assert _labels(told) == ["NCCL bring-up", "cold load_model"] and told.truncated is True
    assert told.ceremony is True and told.gate_note == "gate PASS in 11.0s, render starting"


@pytest.mark.parametrize("opened", ["during", "after"])
def test_a_request_keeps_its_own_gate_after_a_cancelled_one(monkeypatch, emitted, opened):
    driver = _Driver(monkeypatch, emitted, request="cancelled")
    driver.request, driver.now = "next", 1050.0
    notices = driver.notices + _gate_that_passes(driver, emitted)
    render = driver.start(1062.0)
    story = RunStory()
    if opened == "during":
        story.observe(_tick(1063.0, notices, render))
    story.observe(_tick(1101.0, notices if opened == "after" else (), driver.finish(1100.0)))
    told = story.story()
    assert _labels(told) == ["gate setup", "gate proof 1", "render"] and _state(story) == "total 50s"
    assert told.ceremony is True and told.gate_note == "gate PASS in 11.0s, render starting"


@pytest.mark.parametrize("wall_step", [-600.0, 3600.0])
def test_a_clock_set_during_a_render_keeps_its_stages_time_and_total(monkeypatch, emitted, wall_step):
    driver = _Driver(monkeypatch, emitted)
    story = RunStory()
    story.observe(_tick(1010.0, driver.notices, driver.start(1002.0)))
    driver.wall_step = wall_step
    ended = driver.finish(1062.0)
    for at in (1063.0, 1064.0):
        story.observe(_tick(at + wall_step, render=ended))
        told = story.story()
        assert [(leg.label, leg.seconds) for leg in told.legs] == [
            ("NCCL bring-up", 0.5), ("cold load_model", 1.5), ("render", 60.0)]
        assert _state(story) == "total 62s"


def test_a_clock_set_on_during_a_render_no_poll_saw_keeps_its_stages(monkeypatch, emitted):
    driver = _Driver(monkeypatch, emitted)
    driver.start(1002.0)
    driver.wall_step = 3600.0
    story = RunStory()
    story.observe(_tick(4670.0, driver.notices, driver.finish(1062.0)))
    assert [(leg.label, leg.seconds) for leg in story.story().legs] == [
        ("NCCL bring-up", 0.5), ("cold load_model", 1.5), ("render", 60.0)]
    assert _state(story) == "total 62s"


def test_a_stage_nothing_moves_stops_reading_running():
    # A load that raised, and a driver restarted in the middle of a gate, send no closing notice.
    for phase, note in (("deferred", "cold load_model on first render"),
                        ("gate", "identity gate running (2-4 proof renders)")):
        story = RunStory()
        run = _Run(story)
        run.notice(phase, note)
        run.idle(STALE_S)
        assert _state(story) == "running", phase  # a load can take minutes
        run.idle(1.0)
        assert _state(story) == "no render running", phase

        run.begin(ceremony=phase == "gate")
        assert _state(story) == "running", phase


def test_a_long_proof_render_reads_running_until_long_after_it_ends():
    story = RunStory()
    run = _Run(story)
    run.notice("gate", "identity gate running (2-4 proof renders)")
    run.notice("gate_proof", "proof render 1")
    render = run.begin(ceremony=True)
    run.t += STALE_S + 100.0
    run.feed(_tick(run.t, render=render))
    assert _state(story) == "running"
    run.end(1.0, ceremony=True)
    run.idle(STALE_S - 10.0)
    assert _state(story) == "running"  # the gate decides after its last proof
    run.idle(20.0)
    assert _state(story) == "no render running"


def test_the_block_reads_as_one_line():
    assert story_spans(None) == (("no run recorded yet", "dim"),)

    story = RunStory()
    run = _Run(story)
    run.notice("deferred", "NCCL bring-up on first render")
    run.idle(3.0)
    run.render(42.0)
    line = "".join(text for text, _style in story_spans(story.story()))
    assert "this run" in line
    assert "NCCL bring-up" in line
    assert "render 42.0s" in line
    assert "total 45s" in line

    run.begin()
    assert "running" in "".join(text for text, _style in story_spans(story.story()))
