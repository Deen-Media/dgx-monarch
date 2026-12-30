"""TUI poll publication and redraw settlement without optional Textual deps."""
from __future__ import annotations

import asyncio
import importlib
import sys
import types

import pytest

# Every test here imports the TUI under stand-in rich and textual modules (conftest says why it forgets them).
pytestmark = pytest.mark.usefixtures("forget_modules_imported_here")


def _app_module(monkeypatch):
    rich = types.ModuleType("rich")
    rich_text = types.ModuleType("rich.text")
    # brand.py takes Console from rich.console; without it the file passed only where another collected test
    # file had loaded brand with the real rich first.
    rich_console = types.ModuleType("rich.console")
    rich_console.Console = type("Console", (), {})
    textual = types.ModuleType("textual")
    textual_app = types.ModuleType("textual.app")
    textual_binding = types.ModuleType("textual.binding")
    textual_widgets = types.ModuleType("textual.widgets")

    class Text:
        def __init__(self, text="", style=None):
            self.text = text
            self.style = style

        def append(self, text, style=None):
            self.text += str(text)
            return self

    class App:
        def __init__(self):
            pass

    class Binding:
        def __init__(self, *_args, **_kwargs):
            pass

    class Static:
        pass

    rich.text = rich_text
    rich_text.Text = Text
    textual_app.App = App
    textual_binding.Binding = Binding
    textual_widgets.Static = Static
    monkeypatch.setitem(sys.modules, "rich", rich)
    monkeypatch.setitem(sys.modules, "rich.text", rich_text)
    monkeypatch.setitem(sys.modules, "rich.console", rich_console)
    monkeypatch.setitem(sys.modules, "textual", textual)
    monkeypatch.setitem(sys.modules, "textual.app", textual_app)
    monkeypatch.setitem(sys.modules, "textual.binding", textual_binding)
    monkeypatch.setitem(sys.modules, "textual.widgets", textual_widgets)
    monkeypatch.delitem(sys.modules, "dgx_monarch.tui.app", raising=False)
    return importlib.import_module("dgx_monarch.tui.app")


@pytest.mark.parametrize("polled", [False, True])
@pytest.mark.parametrize("error", ["cluster.toml: no [[hosts]] entries", None])
def test_the_header_says_why_the_cluster_config_named_no_worker(monkeypatch, polled, error):
    tui_app = _app_module(monkeypatch)
    application = tui_app.DgxmTopApp()
    application.poller = types.SimpleNamespace(tick=_tick, config_error=error)
    application.console = types.SimpleNamespace(color_system=None)
    application.size = types.SimpleNamespace(width=80)
    monkeypatch.setattr(tui_app, "readiness_text", lambda *_args: tui_app.Text(""))
    monkeypatch.setattr(tui_app.Text, "append_text", lambda self, other: self.append(other.text), raising=False)

    header = application.draw_header(_tick() if polled else None).text
    assert ("The cluster config could not be read" in header) is (error is not None)
    assert (error or "") in header


def test_a_pause_before_the_first_sample_is_shown(monkeypatch):
    """No sample comes while it is paused, so the header must not promise one."""
    tui_app = _app_module(monkeypatch)
    application = tui_app.DgxmTopApp()
    application.poller = types.SimpleNamespace(tick=_tick, config_error=None)
    application.console = types.SimpleNamespace(color_system=None)
    application.size = types.SimpleNamespace(width=80)
    monkeypatch.setattr(tui_app, "readiness_text", lambda *_args: tui_app.Text(""))
    monkeypatch.setattr(tui_app.Text, "append_text", lambda self, other: self.append(other.text), raising=False)

    for paused in (False, True, False):
        header = application.draw_header(None).text
        assert ("PAUSED" in header, "waiting for first sample" in header) == (paused, not paused)
        application.action_pause()


def _tick():
    return {"t": 1.0, "events": [], "hosts": {}, "loops": [], "driver_up": False}


def test_inflight_poll_is_discarded_after_pause_or_scrub(monkeypatch):
    tui_app = _app_module(monkeypatch)
    application = tui_app.DgxmTopApp()
    application.poller = types.SimpleNamespace(tick=_tick)

    async def to_thread(function, *args):
        application.action_back()
        return function(*args)

    monkeypatch.setattr(tui_app.asyncio, "to_thread", to_thread)
    asyncio.run(application.refresh_data())

    assert application.paused is True
    assert list(application.ring.ticks) == []


def test_post_poll_failure_publishes_and_records_unknown_cycle(monkeypatch):
    tui_app = _app_module(monkeypatch)
    application = tui_app.DgxmTopApp(record="recording.jsonl")
    application.poller = types.SimpleNamespace(
        tick=_tick,
        unknown_tick=lambda marker: {**_tick(), "telemetry_error": marker},
    )
    application.notify = lambda *_args, **_kwargs: None
    application.ring.dedupe_events = lambda _events: (_ for _ in ()).throw(
        ValueError("malformed post-poll event"))
    recorded = []
    monkeypatch.setattr(
        tui_app, "_append_record",
        lambda path, tick: recorded.append((path, dict(tick))),
    )

    async def to_thread(function, *args):
        return function(*args)

    monkeypatch.setattr(tui_app.asyncio, "to_thread", to_thread)
    asyncio.run(application.refresh_data())

    assert len(application.ring.ticks) == 1
    assert application.ring.ticks[0]["telemetry_error"] == "ValueError"
    assert recorded == [("recording.jsonl", application.ring.ticks[0])]


def test_the_dashboard_keeps_a_repeated_rate_by_its_own_poll_interval(monkeypatch):
    tui_app = _app_module(monkeypatch)
    data = importlib.import_module("dgx_monarch.tui.data")
    now, reading = [100.0], {"at": 0.0, "bytes": 0.0}
    monkeypatch.setattr(data, "time", types.SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0]))
    application = tui_app.DgxmTopApp(interval=10.0)
    application.poller._driver_telemetry = lambda: {"driver_host": {
        "host": "box", "rails_m": reading["at"], "rails": {"r0": {"rx_bytes": reading["bytes"], "tx_bytes": 0}}}}

    async def to_thread(function, *args):
        return function(*args)

    monkeypatch.setattr(tui_app.asyncio, "to_thread", to_thread)
    asyncio.run(application.refresh_data())
    reading.update(at=10.0, bytes=20e9)
    for _ in range(2):  # the second poll gets the same reading again, ten seconds later
        now[0] += 10.0
        asyncio.run(application.refresh_data())

    rates = [tick["hosts"]["box"]["rails"]["r0"]["rx_gbs"] for tick in application.ring.ticks]
    assert rates == [None, 2.0, 2.0]


def _palette_app(monkeypatch, tui_app, **kwargs):
    application = tui_app.DgxmTopApp(**kwargs)
    monkeypatch.setattr(type(application), "pal", property(lambda _self: {
        key: key for key in ("good", "warn", "bad", "accent")}), raising=False)
    monkeypatch.setattr(type(application), "size", types.SimpleNamespace(width=120), raising=False)
    return application


def test_the_render_box_never_reads_idle_from_a_poll_that_missed_the_driver(monkeypatch):
    tui_app = _app_module(monkeypatch)
    application = _palette_app(monkeypatch, tui_app)
    missed = application.draw_render({**_tick(), "render": {"active": False}, "telemetry_error": "URLError"})
    assert "idle" not in missed.text
    assert "driver unobserved" in missed.text
    seen = application.draw_render({**_tick(), "driver_up": True, "render": {"active": False}})
    assert "idle" in seen.text


def test_a_paused_story_shows_its_own_view_not_the_live_error(monkeypatch):
    tui_app = _app_module(monkeypatch)
    application = _palette_app(monkeypatch, tui_app)
    application.ring.push({**_tick(), "driver_up": True,
                           "render": {"active": True, "started": 1.0}})
    application.story.last_error = "RuntimeError"  # the live fold failed
    assert "run story unavailable (RuntimeError)" in application.draw_story(None).text
    application.paused, application.cursor = True, -1
    paused = application.draw_story(None).text
    assert "unavailable" not in paused and "render" in paused


def test_the_live_story_never_copies_the_ring(monkeypatch):
    # The story redraws four times a second; only a paused view folds ticks.
    tui_app = _app_module(monkeypatch)
    application = _palette_app(monkeypatch, tui_app)

    class Unreadable:
        maxlen = 3600

        def __iter__(self):
            raise AssertionError("the live view copied the ring")

        def __len__(self):
            return 3600

    application.ring.ticks = Unreadable()
    assert application.view() is application.story.live


def test_redraw_continues_after_a_missing_or_broken_panel(monkeypatch):
    tui_app = _app_module(monkeypatch)
    updates = []

    class Panel:
        def __init__(self, name):
            self.name = name

        def update(self, value):
            updates.append((self.name, getattr(value, "text", value)))

    class FakeApp:
        def query_one(self, selector, _panel_type):
            name = selector.removeprefix("#")
            if name == "missing":
                raise LookupError("not mounted")
            return Panel(name)

        def draw_broken(self, _tick):
            raise RuntimeError("draw failed")

        def draw_later(self, _tick):
            return "later content"

    tui_app._redraw_panels(
        FakeApp(), Panel, {"t": 1.0}, ("missing", "broken", "later"))

    assert updates[-1] == ("later", "later content")
