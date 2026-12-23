"""`dgxm top`'s key actions never end the dashboard (real Textual, replay only).

Textual ends the app on any exception an action handler raises, so `s` in a
folder it cannot write and `l` on a malformed ledger row must report in a
notice instead. Replay mode starts no poller and opens no connection.
"""
from __future__ import annotations

import asyncio
import importlib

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
    from rich.text import Text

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
    # Rich markup is how older Textual reads a notice: an unescaped "[topology ...]" vanishes in it.
    shown = Text.from_markup(notices[0][0]).plain.splitlines()
    assert [line[line.rindex(" ["):] for line in shown] == listed == [
        " [topology uly2, slab on, low-RSS auto]", " [topology cfg2, slab on, low-RSS auto]"]
