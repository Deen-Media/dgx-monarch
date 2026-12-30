"""Small rendering and recording helpers for the Textual dashboard."""
from __future__ import annotations

import inspect
import json
import time
from collections.abc import Callable
from typing import Any

from rich.text import Text

from ..config import tcp_endpoint
from .braille import EVENT_GLYPHS, EVENT_STYLES
from .data import RingStore, _private_record_stream, event_time

# A panel's round border and `padding: 0 1` take four columns, and the summary
# line starts with one space.
_SUMMARY_INSET = 5
# The `w` notice's share of the detail; `s` saves all of it.
_DETAIL_CHARS = 1500


def summary_row(text: str, width: int, *, cap: int = 320) -> str:
    """Fit a dim summary on one panel row; an ASCII "..." marks a cut, never a wrap."""
    from rich.cells import cell_len, set_cell_size  # a wide character takes two cells

    room = max(3, min(cap, width - _SUMMARY_INSET))
    return text if cell_len(text) <= room else set_cell_size(text, room - 3) + "..."


def panel_width(app: Any, panel: str) -> int:
    """The cells a row of ``panel`` is fitted to: the panel's own width once it is laid out,
    because a scroll bar on a short terminal makes it narrower than the screen."""
    try:
        return int(app.query_one(f"#{panel}").region.width) or int(app.size.width)
    except Exception:  # not mounted yet, or drawn without a running app
        return int(app.size.width)


def event_row(event: dict, width: int, accent: str) -> Text:
    """One event on one ticker row, so a long event cannot push a newer one off the panel."""
    kind = str(event.get("kind", "?"))
    stamp = time.strftime("%H:%M:%S", time.localtime(event_time(event)))
    # render_ended_at is a clock time for the run summary (run_story.py), not a row to read. A narrow
    # panel cuts the row, so the word that a decode stopped, and why, comes first.
    body = "  ".join(f"{key}={value}" for key, value in sorted(event.items(), key=lambda item: item[0] != "stopped")
                     if key not in ("t", "kind", "render_ended_at"))
    # A value may hold line breaks, which would also take a second row.
    row = Text(summary_row(f"{stamp} {kind:<10s} {' '.join(body.split())}", width))
    row.stylize("dim", 0, len(stamp) + 1)
    row.stylize(EVENT_STYLES.get(kind, accent), len(stamp) + 1, len(stamp) + 1 + max(10, len(kind)))
    return row


def worker_detail(workers: object) -> str:
    """The `w` notice: the Workers' memory reports, with a last line when they are cut short."""
    if not workers:
        return "no worker detail"
    detail = json.dumps(workers, indent=1, default=str)
    if len(detail) <= _DETAIL_CHARS:
        return detail
    return detail[:_DETAIL_CHARS] + "\n... cut here; press s to save the full detail"


def plain_notice(notify: Callable[..., Any], message: str, **options: Any) -> None:
    """Send one of the dashboard's own notices through Textual's ``notify``, shown as it is.

    Such a notice quotes file names and errors, and Textual reads a bracketed
    word in it as markup and drops it. An older Textual, whose ``notify`` has no
    ``markup`` option, gets the brackets escaped instead. Textual's own notices
    carry markup they mean, so ``notify`` itself stays as it is.
    """
    if any(option.name == "markup" or option.kind is option.VAR_KEYWORD
           for option in inspect.signature(notify).parameters.values()):
        notify(message, markup=False, **options)
        return
    from rich.markup import escape

    notify(escape(message), **options)


def _loop_label(address: str) -> str:
    try:
        host, _ = tcp_endpoint(address)
        return host
    except (TypeError, ValueError):
        return address


def _loop_indicator(
    state: object, palette: dict[str, str],
) -> tuple[str, str]:
    if state is True:
        return "●", palette["good"]
    if state is False:
        return "●", palette["bad"]
    return "?", "dim"


def _append_record(path: str, tick: dict) -> None:
    with _private_record_stream(path, append=True) as stream:
        stream.write(json.dumps(tick, default=str) + "\n")


def _series(ring: RingStore, upto: int, picker, n: int) -> list[float]:
    ticks = list(ring.ticks)[: len(ring.ticks) + upto + 1][-n:]
    out = []
    for tick in ticks:
        try:
            out.append(float(picker(tick) or 0.0))
        except Exception:
            out.append(0.0)
    return out


def _redraw_panels(app, panel_type, tick, panel_ids) -> None:
    """Update every panel even when an earlier query/draw/update fails."""
    for wid in panel_ids:
        panel = None
        try:
            panel = app.query_one(f"#{wid}", panel_type)
            panel.update(getattr(app, f"draw_{wid}")(tick))
        except Exception as exc:
            if panel is None:
                continue
            try:
                panel.update(Text(f"[{wid}] {exc!r}", style="red"))
            except Exception:
                continue


def newest_events(ring: RingStore, upto: int, count: int) -> list[dict]:
    """The last ``count`` events through ring index ``upto``, oldest first, however many ticks ago they came."""
    found: list[dict] = []
    for tick in reversed(list(ring.ticks)[: len(ring.ticks) + upto + 1]):
        events = tick.get("events") if isinstance(tick, dict) else None
        found[:0] = [event for event in (events if isinstance(events, list) else ()) if isinstance(event, dict)]
        if len(found) >= count:
            break
    return found[-count:]


def _marker_lane(ring: RingStore, upto: int, width: int) -> Text:
    """One char row aligned under a braille graph: events at their tick column.

    ``braille_rows`` puts the newest of its 2 x width samples at the right edge
    and pads on the left, so a window that is not yet full starts that many
    pixels in; the lane counts its columns the same way.
    """
    if width <= 0:
        return Text()
    ticks = list(ring.ticks)[: len(ring.ticks) + upto + 1][-width * 2:]
    offset = width * 2 - len(ticks)
    lane = [" "] * width
    styles: dict[int, str] = {}
    for i, tick in enumerate(ticks):
        events = tick.get("events") if isinstance(tick, dict) else None
        for event in events if isinstance(events, list) else ():
            kind = event.get("kind") if isinstance(event, dict) else None
            if isinstance(kind, str) and kind in EVENT_GLYPHS and kind != "verify":
                col = (offset + i) // 2
                lane[col] = EVENT_GLYPHS[kind]
                styles[col] = EVENT_STYLES[kind]
    text = Text()
    for i, char in enumerate(lane):
        text.append(char, style=styles.get(i, "dim"))
    return text


def gate_chip_style(palette: dict, verdict: str) -> str:
    """Choose a color for one gate count using the browser panel's status roles.

    PASS uses the good color, FAIL the bad color, and INCONCLUSIVE, RETESTING and
    ERROR the warning color. Color counts individually so a row with no FAIL
    cannot hide inconclusive results.
    """
    if verdict == "PASS":
        return palette["good"]
    return palette["bad"] if verdict == "FAIL" else palette["warn"]
