"""The event row under the rail graphs (`view_helpers._marker_lane`).

`braille_rows` puts the newest sample at the right edge, so a marker must sit
under its own tick's column from the first tick on, not only once the window
has filled.
"""
from __future__ import annotations

import pytest

pytest.importorskip("rich")

from dgx_monarch.tui.braille import EVENT_GLYPHS, braille_rows
from dgx_monarch.tui.data import RingStore
from dgx_monarch.tui.view_helpers import _marker_lane, _series

KIND = "swap"


def _ring(ticks):
    ring = RingStore()
    for tick in ticks:
        ring.push(tick)
    return ring


@pytest.mark.parametrize("count", [1, 2, 3, 7, 19, 20, 21, 45])
@pytest.mark.parametrize("marked", ["first", "last"])
def test_a_marker_sits_under_its_own_sample(count, marked):
    width = 10
    ticks = [{"t": float(i), "rate": 0.0, "events": []} for i in range(count)]
    index = 0 if marked == "first" else count - 1
    ticks[index] = {"t": float(index), "rate": 5.0, "events": [{"kind": KIND}]}
    ring = _ring(ticks)
    graph = braille_rows(_series(ring, -1, lambda t: t["rate"], width * 2), width, 1, vmax=10.0)[0]
    lane = _marker_lane(ring, -1, width).plain
    assert len(lane) == width
    if count - index > width * 2:  # scrolled out of the window: neither shows
        assert graph.strip() == "" and lane.strip() == ""
        return
    sample_col = next(i for i, char in enumerate(graph) if char != " ")
    assert lane.index(EVENT_GLYPHS[KIND]) == sample_col


@pytest.mark.parametrize("events", [None, "swap", 7, [None, "swap", 7, {"kind": None}]])
def test_events_of_another_shape_are_skipped(events):
    lane = _marker_lane(_ring([{"t": 1.0, "events": events}, "not a tick"]), -1, 10)
    assert lane.plain == " " * 10


@pytest.mark.parametrize("width", [0, -3])
def test_a_lane_with_no_room_is_empty(width):
    ring = _ring([{"t": 1.0, "events": [{"kind": KIND}]}])
    assert _marker_lane(ring, -1, width).plain == ""
