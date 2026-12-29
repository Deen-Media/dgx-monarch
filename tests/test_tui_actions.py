"""`dgxm top`'s key actions never end the dashboard (real Textual, replay only).

Textual ends the app on any exception an action handler raises, so `s` in a
folder it cannot write and `l` on a malformed ledger row must report in a
notice instead. Replay mode starts no poller and opens no connection.
"""
from __future__ import annotations

import asyncio
import importlib
import types

import pytest

pytest.importorskip("textual")

from dgx_monarch.tui import data
from dgx_monarch.tui.data import RingStore


def _recording(tmp_path, **extra) -> str:
    store = RingStore()
    store.push({"t": 100, "events": [], "hosts": {}, "loops": [], "driver_up": True, **extra})
    path = str(tmp_path / "replay.jsonl")
    store.save(path)
    return path


def _press(monkeypatch, path, key, prepare=None) -> list[tuple[str, dict]]:
    monkeypatch.setenv("TERM", "xterm-256color")
    # Other tests replace the optional UI modules with minimal doubles.
    app_module = importlib.reload(importlib.import_module("dgx_monarch.tui.app"))
    if prepare is not None:
        prepare(app_module)
    notices: list[tuple[str, dict]] = []

    async def run():
        app = app_module.DgxmTopApp(replay=path)
        app.notify = lambda message, **kwargs: notices.append((str(message), kwargs))
        async with app.run_test(size=(100, 42)) as pilot:
            await pilot.pause()
            await pilot.press(key)
            for _ in range(100):  # a snapshot writes on a worker thread
                await pilot.pause(0.05)
                if notices:
                    break
            assert app.is_running

    asyncio.run(run())
    return notices


def test_a_snapshot_that_cannot_be_written_is_a_notice_not_an_exit(tmp_path, monkeypatch):
    path = _recording(tmp_path)

    def refuse(app_module):
        def unwritable(_stem, _ticks):
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(app_module, "save_new_recording", unwritable)

    notices = _press(monkeypatch, path, "s", refuse)
    assert len(notices) == 1
    message, kwargs = notices[0]
    assert message.startswith("recording not saved: ")
    assert kwargs.get("severity") == "error"


def test_a_snapshot_writes_a_copy_of_the_ring_off_the_event_loop(tmp_path, monkeypatch):
    path = _recording(tmp_path)
    monkeypatch.chdir(tmp_path)
    calls = []

    def watch(app_module):
        real = data.save_new_recording

        def save(stem, ticks):
            calls.append(type(ticks))
            return real(stem, ticks)

        monkeypatch.setattr(app_module, "save_new_recording", save)

    notices = _press(monkeypatch, path, "s", watch)
    assert calls == [list]
    assert notices and notices[0][0].startswith("saved 1 ticks to dgxm-top-")
    saved = [name for name in tmp_path.iterdir() if name.name.startswith("dgxm-top-")]
    assert len(saved) == 1 and next(iter(RingStore.load(str(saved[0])).ticks))["t"] == 100


def test_the_dashboard_keeps_drawing_and_taking_keys_while_a_save_runs(tmp_path, monkeypatch):
    import threading

    path = _recording(tmp_path)
    monkeypatch.setenv("TERM", "xterm-256color")
    app_module = importlib.reload(importlib.import_module("dgx_monarch.tui.app"))
    release = threading.Event()
    started = threading.Event()
    state = {}

    def slow_save(stem, ticks):
        started.set()
        # True only when the test released it while this save still ran, that
        # is, after the dashboard drew and took a key during the save.
        state["during"] = release.wait(5)
        return f"{stem}.jsonl", len(ticks)

    monkeypatch.setattr(app_module, "save_new_recording", slow_save)

    async def run():
        app = app_module.DgxmTopApp(replay=path)
        app.notify = lambda *_a, **_kw: None
        async with app.run_test(size=(100, 42)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            for _ in range(50):
                await pilot.pause(0.02)
                if started.is_set():
                    break
            assert started.is_set()
            frame, theme = app.frame, app.theme_name
            await pilot.pause(0.6)  # the redraw timer runs every 0.25 s
            await pilot.press("t")
            await pilot.pause()
            assert app.frame > frame and app.theme_name != theme
            release.set()
            for _ in range(50):
                await pilot.pause(0.02)
                if "during" in state:
                    break

    try:
        asyncio.run(run())
    finally:
        release.set()
    assert state.get("during") is True


def test_two_presses_during_a_held_save_never_share_one_file(tmp_path, monkeypatch):
    # Every "saved" notice must name its own file, and every saved file must
    # replay: two saves writing one path at once left a file replay refused.
    import re
    import threading

    path = _recording(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERM", "xterm-256color")
    app_module = importlib.reload(importlib.import_module("dgx_monarch.tui.app"))
    release, started = threading.Event(), threading.Event()
    real_open = data._private_record_stream
    opens = []

    def held_open(target, **kwargs):
        opens.append(target)
        if len(opens) == 1:  # hold the first save between its press and its write
            started.set()
            release.wait(5)
        return real_open(target, **kwargs)

    monkeypatch.setattr(data, "_private_record_stream", held_open)
    notices: list[str] = []

    async def run():
        app = app_module.DgxmTopApp(replay=path)
        app.notify = lambda message, **_kw: notices.append(str(message))
        async with app.run_test(size=(100, 42)) as pilot:
            await pilot.pause()
            await pilot.press("s")
            for _ in range(100):
                await pilot.pause(0.02)
                if started.is_set():
                    break
            await pilot.press("s")
            await pilot.pause(0.2)
            release.set()
            for _ in range(100):
                await pilot.pause(0.05)
                if len(notices) >= 2:
                    break

    try:
        asyncio.run(run())
    finally:
        release.set()
    saved = [match.group(1) for note in notices if (match := re.match(r"saved \d+ ticks to (\S+)$", note))]
    assert notices[0] == "a save is still running; this press saved nothing"
    assert len(notices) == 2 and len(saved) == 1
    assert len(saved) == len(set(saved))
    files = sorted(name.name for name in tmp_path.iterdir() if name.name.startswith("dgxm-top-"))
    assert files == sorted(saved)
    assert all(len(RingStore.load(str(tmp_path / name)).ticks) == 1 for name in files)


@pytest.mark.parametrize("first", ["finished", "failed"])
def test_a_press_after_a_save_has_ended_saves_again(tmp_path, monkeypatch, first):
    # The one-save guard must clear when a save ends, however it ends.
    path = _recording(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERM", "xterm-256color")
    app_module = importlib.reload(importlib.import_module("dgx_monarch.tui.app"))
    calls = []

    def save(stem, ticks):
        calls.append(stem)
        if first == "failed" and len(calls) == 1:
            raise PermissionError(13, "Permission denied")
        return data.save_new_recording(stem, ticks)

    monkeypatch.setattr(app_module, "save_new_recording", save)
    notices: list[str] = []

    async def run():
        app = app_module.DgxmTopApp(replay=path)
        app.notify = lambda message, **_kw: notices.append(str(message))
        async with app.run_test(size=(100, 42)) as pilot:
            await pilot.pause()
            for presses in (1, 2):
                await pilot.press("s")
                for _ in range(100):
                    await pilot.pause(0.05)
                    if len(notices) >= presses:
                        break

    asyncio.run(run())
    assert len(calls) == 2 and len(notices) == 2
    assert notices[0].startswith("recording not saved: " if first == "failed" else "saved 1 ticks to ")
    assert notices[1].startswith("saved 1 ticks to ")
    assert "still running" not in " ".join(notices)


def test_a_new_recording_never_takes_an_existing_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    foreign = tmp_path / "dgxm-top-x.jsonl"
    foreign.write_text("not ours\n")
    foreign.chmod(0o600)
    ticks = [{"t": 1.0}]
    first = data.save_new_recording("dgxm-top-x", ticks)
    second = data.save_new_recording("dgxm-top-x", ticks)
    assert first == ("dgxm-top-x-2.jsonl", 1) and second == ("dgxm-top-x-3.jsonl", 1)
    assert foreign.read_text() == "not ours\n"
    assert all(len(RingStore.load(str(tmp_path / name)).ticks) == 1 for name, _n in (first, second))


def test_the_ledger_key_reads_a_malformed_row_as_unknown(tmp_path, monkeypatch):
    path = _recording(tmp_path, ledger={"latest": [
        {"verdict": None, "model": None, "loras": None},
        "not a row", 7,
        {"verdict": "PASS", "model": "krea2", "loras": 0, "comfy": "0.20", "time": "t"},
    ]})
    notices = _press(monkeypatch, path, "l")
    assert len(notices) == 1
    body = notices[0][0].splitlines()
    assert body[0].startswith("?") and "loras=?" in body[0]
    assert body[1].startswith("PASS") and "krea2" in body[1]
    assert len(body) == 2


def test_replayed_rows_of_another_shape_keep_the_header_and_ticker_drawn(tmp_path, monkeypatch):
    from textual.geometry import Region

    path = tmp_path / "odd.jsonl"
    path.write_text('{"t": 100, "loops": ["x", {"addr": 5}, null], "events": [null, 7, "swap"]}\n')
    monkeypatch.setenv("TERM", "xterm-256color")
    app_module = importlib.reload(importlib.import_module("dgx_monarch.tui.app"))

    async def run():
        app = app_module.DgxmTopApp(replay=str(path))
        async with app.run_test(size=(100, 42)) as pilot:
            await pilot.pause()
            app.redraw()
            await pilot.pause()
            for name in ("header", "ticker"):
                panel = app.query_one(f"#{name}")
                visible = "\n".join(strip.text for strip in panel.render_lines(
                    Region(0, 0, panel.region.width, panel.region.height)))
                assert f"[{name}]" not in visible, visible

    asyncio.run(run())


@pytest.mark.parametrize("row", ['{"t": "noon"}', '{"t": null}', '{"t": true}', '{"t": NaN}'])
def test_a_recording_row_without_a_numeric_time_is_refused_by_line(tmp_path, row):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"t": 1}\n' + row + "\n")
    with pytest.raises(ValueError, match=r"bad\.jsonl:2: recording row must be an object with a numeric `t`"):
        RingStore.load(str(path))


def test_the_ledger_key_names_each_rows_context_in_the_words_of_gate_list(tmp_path, monkeypatch, capsys):
    from dgx_monarch.cli import main as cli_main
    from dgx_monarch.gate_contexts import ledger_summary
    from dgx_monarch.gate_ledger import GateLedger

    ledger = GateLedger(str(tmp_path / "ledger"))
    for preset, verdict in (("uly2", "FAIL"), ("cfg2", "PASS")):
        ledger.record("combo", "art", "comfy1", verdict, {"model": "krea2.safetensors"},
                      {"topology_preset": preset, "worker_args": {"slab_weights": True}})
    assert cli_main.main(["gate", "--list", "--report-dir", str(tmp_path / "ledger")]) == 0
    listed = [line[line.rindex(" ["):] for line in capsys.readouterr().out.splitlines()]
    notices = _press(monkeypatch, _recording(tmp_path, ledger=ledger_summary(ledger.entries())), "l")
    # Read as markup, "[topology ...]" would vanish: the notice goes out as plain text.
    assert notices[0][1]["markup"] is False
    shown = notices[0][0].splitlines()
    assert [line[line.rindex(" ["):] for line in shown] == listed == [
        " [topology uly2, slab on, low-RSS auto]", " [topology cfg2, slab on, low-RSS auto]"]


def _run_replay(monkeypatch, path, size, look):
    """Open a replay in the real dashboard and hand the laid-out app to ``look``."""
    monkeypatch.setenv("TERM", "xterm-256color")
    app_module = importlib.reload(importlib.import_module("dgx_monarch.tui.app"))

    async def run():
        app = app_module.DgxmTopApp(replay=path)
        async with app.run_test(size=size, notifications=True) as pilot:
            await pilot.pause()
            for _ in range(2):  # the second drawing knows whether a scroll bar took columns
                app.redraw()
                await pilot.pause()
            return await look(app, pilot)

    return asyncio.run(run())


@pytest.mark.parametrize("size", [(100, 42), (80, 24), (60, 30)])
def test_the_newest_event_is_on_the_ticker_however_long_the_others_are(tmp_path, monkeypatch, size):
    from textual.geometry import Region

    gate = {"kind": "gate", "verdict": "PASS", "origin": "auto_first_use", "run_id": "r" * 32,
            "model": "sample model.safetensors", "loras": "none", "max_diff": 0.0}
    events = [{"t": 100 + index, **gate} for index in range(3)]
    events.append({"t": 104, "kind": "audit_fail", "key": "one\ntwo", "actual": "a" * 64, "expected": "e" * 64})
    path = _recording(tmp_path)
    store = RingStore()
    store.push({"t": 105, "events": events, "hosts": {}, "loops": [], "driver_up": True})
    store.save(path)

    async def look(app, _pilot):
        ticker = app.query_one("#ticker")
        return [strip.text for strip in ticker.render_lines(Region(0, 0, ticker.region.width, ticker.region.height))]

    rows = _run_replay(monkeypatch, path, size, look)[1:-1]
    assert [row.split()[2] for row in rows] == ["gate", "gate", "gate", "audit_fail"]
    assert "key=one two" in rows[-1]
    assert all("..." in row for row in rows)  # each cut says so


async def _panels(app, _pilot) -> dict[str, str]:
    from textual.geometry import Region

    found = {}
    for name in ("header", "ticker"):
        panel = app.query_one(f"#{name}")
        found[name] = " ".join(" ".join(strip.text for strip in panel.render_lines(
            Region(0, 0, panel.region.width, panel.region.height))).split())
    return found


def test_a_replay_shows_an_hour_saved_at_the_shortest_interval_whole(tmp_path, monkeypatch):
    live = RingStore(interval=data.MIN_POLL_INTERVAL_S)
    kept = live.ticks.maxlen
    assert kept == 36_000
    for index in range(kept):
        live.push({"t": float(index), "events": [], "hosts": {}, "loops": [], "driver_up": True})
    path = tmp_path / "hour.jsonl"
    live.save(str(path))
    whole = RingStore.load(str(path))
    assert (len(whole.ticks), whole.ticks[0]["t"], whole.left_out) == (kept, 0.0, 0)
    assert "left out" not in _run_replay(monkeypatch, str(path), (120, 42), _panels)["header"]

    # A longer recording, as --record can write, says what the replay leaves out.
    with path.open("a", encoding="utf-8") as recording:
        recording.write('{"t": 36000.0}\n' * 1200)
    longer = RingStore.load(str(path))
    assert (len(longer.ticks), longer.ticks[0]["t"], longer.left_out) == (kept, 1200.0, 1200)
    header = _run_replay(monkeypatch, str(path), (120, 42), _panels)["header"]
    assert "[36000/36000] 1,200 earlier samples left out" in header


def test_the_ticker_keeps_the_newest_events_however_long_ago_they_came(tmp_path, monkeypatch):
    path = _recording(tmp_path)
    quiet = {"events": [], "hosts": {}, "loops": [], "driver_up": True}

    def shown(events, silent: int) -> str:
        store = RingStore.for_replay()
        for index, event in enumerate(events):
            store.push({**quiet, "t": 100.0 + index, "events": [{"t": 100.0 + index, "kind": "swap", "model": event}]})
        for index in range(silent):
            store.push({**quiet, "t": 200.0 + index})
        store.save(path)
        return _run_replay(monkeypatch, path, (120, 42), _panels)["ticker"]

    rows = shown(("one", "two", "three", "four", "five"), 300)
    assert [name for name in ("one", "two", "three", "four", "five") if f"model={name}" in rows] == [
        "two", "three", "four", "five"]
    assert rows.index("two") < rows.index("five")
    assert "no events yet" in shown((), 3)
    # A full history may have dropped older events, so it cannot say that none came.
    full = shown((), 36_000)
    assert "no events in the samples kept" in full and "no events yet" not in full


def test_a_stopped_decode_says_so_where_a_narrow_panel_cuts_the_row():
    from dgx_monarch.tui.view_helpers import event_row

    event = {"kind": "vae_decode", "t": 1100.0, "seq": 3, "family": "wan21", "entry": "decode", "split": True,
             "ranks": 2, "units": 12, "local": 4, "fallback": 0, "seconds": 3.1, "reason": "", "budget_waits": 0}
    stopped = event_row({**event, "stopped": "InterruptProcessingException"}, 76, "cyan").plain
    assert "vae_decode stopped=InterruptProcessingException " in stopped
    assert "stopped" not in event_row(event, 76, "cyan").plain, "a recording without the field reads as before"


def test_an_event_row_leaves_out_the_time_only_the_run_summary_reads():
    from dgx_monarch.tui.view_helpers import event_row

    row = event_row({"kind": "notice", "t": 1100.0, "seq": 3, "phase": "gate", "note": "sample note",
                     "render_ended_at": 1062.5}, 200, "cyan")
    assert row.plain.split()[1:] == ["notice", "seq=3", "phase=gate", "note=sample", "note"]


def test_a_row_is_cut_by_the_cells_its_characters_take():
    from rich.cells import cell_len

    from dgx_monarch.tui.view_helpers import summary_row

    row = summary_row("\u5bfa" * 40, 60)  # 40 characters, 80 cells
    assert row.endswith("...") and 53 <= cell_len(row) <= 55
    assert summary_row("\u5bfa" * 27, 60) == "\u5bfa" * 27


def _toast(key):
    async def look(app, pilot):
        from textual.widgets._toast import Toast

        await pilot.press(key)
        for _ in range(100):
            await pilot.pause(0.02)
            if toasts := list(app.query(Toast)):
                return str(toasts[-1].render())
        raise AssertionError("no notice was shown")

    return look


def test_a_notice_keeps_the_brackets_in_a_file_name(tmp_path, monkeypatch):
    path = _recording(tmp_path, ledger={"latest": [
        {"verdict": "PASS", "model": "[v2] sample [fp8].safetensors", "loras": 0}]})
    shown = _run_replay(monkeypatch, path, (120, 42), _toast("l"))
    assert "[v2] sample [fp8].safetensors" in shown


def test_textuals_own_notice_keeps_its_markup(tmp_path, monkeypatch):
    # Textual answers Ctrl+C with a notice that sets the key in bold.
    shown = _run_replay(monkeypatch, _recording(tmp_path), (120, 42), _toast("ctrl+c"))
    assert shown.splitlines()[-1] == "Press ctrl+q to quit the app"


def test_every_notice_the_dashboard_sends_is_plain_text(tmp_path, monkeypatch):
    path = _recording(tmp_path)
    monkeypatch.chdir(tmp_path)

    def refuse(app_module):
        monkeypatch.setattr(app_module, "save_new_recording",
                            lambda *_a: (_ for _ in ()).throw(PermissionError(13, "denied", "[v2].jsonl")))

    sent = [_press(monkeypatch, path, key) for key in "slw"] + [_press(monkeypatch, path, "s", refuse)]

    app_module = importlib.reload(importlib.import_module("dgx_monarch.tui.app"))
    app = app_module.DgxmTopApp(record=str(tmp_path / "missing" / "[v2].jsonl"))
    notices: list[tuple[str, dict]] = []
    app.notify = lambda message, **kwargs: notices.append((message, kwargs))
    app.poller = types.SimpleNamespace(tick=lambda: 1 / 0, unknown_tick=lambda _error: {"t": 1.0, "events": []})
    asyncio.run(app.refresh_data())
    app._saving = True
    app.action_snapshot()
    sent.append(notices)

    starts = ["saved 1 ticks", "no gate verdicts", "no worker detail", "recording not saved", "poll failed",
              "recording stopped", "a save is still running"]
    flat = [notice for batch in sent for notice in batch]
    assert [message.startswith(start) for (message, _options), start in zip(flat, starts, strict=True)] == [True] * 7
    assert [options["markup"] for _message, options in flat] == [False] * 7


def test_worker_detail_says_when_it_is_cut(tmp_path, monkeypatch):
    path = _recording(tmp_path, workers={"node-0001": {"models": {f"entry-{index}": "v" * 20 for index in range(90)}}})
    shown = _run_replay(monkeypatch, path, (120, 42), _toast("w"))
    assert shown.rstrip().splitlines()[-1] == "... cut here; press s to save the full detail"
    from dgx_monarch.tui.view_helpers import worker_detail

    assert worker_detail({"node-0001": {}}) == '{\n "node-0001": {}\n}'
    assert worker_detail({}) == worker_detail(None) == "no worker detail"


def test_an_older_textual_gets_the_brackets_escaped():
    from rich.text import Text

    from dgx_monarch.tui.view_helpers import plain_notice

    sent = []

    def older(message, *, title="", severity="information", timeout=None):
        """notify before it had a markup option."""
        sent.append((message, title))

    def newer(message, *, title="", severity="information", timeout=None, markup=True):
        """notify as it is now."""
        sent.append((message, title, markup))

    name = "[v2] sample.safetensors"
    plain_notice(older, name, title="save")
    plain_notice(newer, name, title="save")
    assert Text.from_markup(sent[0][0]).plain == name and sent[0][1] == "save"
    assert sent[1] == (name, "save", False)
