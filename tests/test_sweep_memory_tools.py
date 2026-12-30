"""Test the memory sampler and capacity-test allocator with bounded fixtures.

Production sampling uses SSH and capacity tests hold tens of GiB. These unit
tests use text parsing and injected memory readings; allocation fixtures use
MiB-sized blocks.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import benchmark.sweep  # noqa: E402
from benchmark.sweep import memhog, memsample  # noqa: E402

COMMANDS = sorted(set(re.findall(r"python -m\s+benchmark\.sweep\.(\w+)", str(benchmark.sweep.__doc__)
                                 + (REPO / "docs" / "SWEEP.md").read_text(encoding="utf-8"))))

# Three rows of a sampler file, the shape the runner writes: one timestamp, one
# leg label, and one dict of GiB floats per box.
ROWS = [
    {"t": 1.0, "leg": "m1-leg3",
     "head": {"MemAvailable": 70.5, "Shmem": 1.0, "AnonPages": 20.0,
              "Active(file)": 3.0, "Inactive(file)": 9.0},
     "second-box": {"MemAvailable": 110.0, "Shmem": 0.3, "AnonPages": 2.0,
                    "Active(file)": 1.0, "Inactive(file)": 4.0}},
    {"t": 2.0, "leg": "m1-leg3",
     "head": {"MemAvailable": 11.25, "Shmem": 63.5, "AnonPages": 21.0,
              "Active(file)": 2.0, "Inactive(file)": 1.5},
     "second-box": {"MemAvailable": 109.5, "Shmem": 0.3, "AnonPages": 2.0,
                    "Active(file)": 1.0, "Inactive(file)": 4.5}},
    {"t": 3.0, "leg": "m1-leg3",
     "head": {"MemAvailable": 12.0, "Shmem": 63.5, "AnonPages": 20.5,
              "Active(file)": 2.5, "Inactive(file)": 2.0},
     "second-box": {"MemAvailable": 110.25, "Shmem": 0.3, "AnonPages": 2.0,
                    "Active(file)": 1.25, "Inactive(file)": 4.0}},
]


@pytest.fixture(scope="module")
def plain_checkout(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("checkout")
    shutil.copytree(REPO / "benchmark" / "sweep", root / "benchmark" / "sweep", ignore=shutil.ignore_patterns("__pycache__"))
    (root / "src").symlink_to(REPO / "src")
    (root / "elsewhere" / "dgx_monarch").mkdir(parents=True)
    (root / "elsewhere" / "dgx_monarch" / "__init__.py").write_text("")
    return root


@pytest.mark.parametrize("command", COMMANDS)
def test_each_sweep_command_starts_from_a_plain_checkout_with_that_checkouts_package(plain_checkout, command):
    """The only dgx_monarch on the path is another, empty one; the command must find the checkout's own."""
    script = ("import runpy, sys\n"
              "sys.argv = ['command', '--help']\n"
              "try:\n"
              f"    runpy.run_module('benchmark.sweep.{command}', run_name='__main__', alter_sys=True)\n"
              "except SystemExit as ended:\n"
              "    print('ended', ended.code, sys.modules['dgx_monarch'].__file__)\n")
    env = os.environ | {"PYTHONPATH": str(plain_checkout / "elsewhere"), "PYTHONDONTWRITEBYTECODE": "1"}
    ran = subprocess.run([sys.executable, "-c", script], cwd=plain_checkout, env=env, capture_output=True, text=True, timeout=120)
    assert ran.returncode == 0, ran.stderr
    assert f"usage: python -m benchmark.sweep.{command}" in ran.stdout
    assert ran.stdout.splitlines()[-1] == f"ended 0 {plain_checkout / 'src/dgx_monarch/__init__.py'}"


def _lines(rows: list[dict]) -> list[str]:
    return [json.dumps(row) + "\n" for row in rows]


def test_the_summary_reads_the_four_leg_figures_on_every_box():
    stats = memsample.summarize(_lines(ROWS))
    assert stats["samples"] == 3 and stats["legs"] == ["m1-leg3"]
    head = stats["boxes"]["head"]
    # The low water inside the fill and the settled figure are the pair the
    # threshold legs are read on, so both survive into the summary.
    assert head["MemAvailable"] == {"min": 11.25, "max": 70.5, "last": 12.0}
    assert head["Shmem"] == {"min": 1.0, "max": 63.5, "last": 63.5}
    assert head["AnonPages"] == {"min": 20.0, "max": 21.0, "last": 20.5}
    # File pages are the sum of the two file LRU lists; no meminfo line carries
    # it, and the page cache question is stated in it.
    assert head["file"] == {"min": 3.5, "max": 12.0, "last": 4.5}
    assert stats["boxes"]["second-box"]["file"] == {"min": 5.0, "max": 5.5, "last": 5.25}


def test_the_summary_still_reads_a_file_written_before_the_fields_landed():
    old = [{"t": 1.0, "head": {"MemAvailable": 86.5, "AnonPages": 22.2}},
           {"t": 2.0, "head": {"MemAvailable": 80.0, "AnonPages": 30.1}}]
    stats = memsample.summarize(_lines(old))
    head = stats["boxes"]["head"]
    assert stats["legs"] == [] and head["MemAvailable"]["min"] == 80.0
    assert "Shmem" not in head and "file" not in head
    text = memsample.render_summary("old.jsonl", stats)
    assert "n/a, no such field in this file" in text
    assert "min     80.00" in text and "max     86.50" in text and "last     80.00" in text


def test_a_box_that_answered_nothing_is_no_row_in_the_summary():
    rows = [{"t": 1.0, "leg": "m4", "head": {"MemAvailable": 70.0}, "second-box": {}}]
    stats = memsample.summarize(_lines(rows))
    assert list(stats["boxes"]) == ["head"]


def test_the_host_list_takes_the_second_box_and_anything_named_by_hand():
    # The empty string is the local box, which is what the runner's host list
    # means by it, and a name given twice is still one box.
    assert memsample.hosts_for("second-box", []) == ["", "second-box"]
    assert memsample.hosts_for("", ["third-box"]) == ["", "third-box"]
    assert memsample.hosts_for("second-box", ["second-box"]) == ["", "second-box"]
    assert memsample.hosts_for("", []) == [""]


def test_the_summary_mode_reads_a_file_off_disk(tmp_path):
    path = tmp_path / "m1-leg3.jsonl"
    path.write_text("".join(_lines(ROWS)))
    text = memsample.summary_for(path)
    assert "samples 3, legs m1-leg3" in text and "min     11.25" in text


def _tiny_hog(baseline_gib: float, target_gib: float) -> memhog.Hog:
    """A hog against a fake box whose MemAvailable falls by whatever it holds.

    Every size is a few thousandths of a GiB: a 1 MiB block, an 8 MiB hold, a
    2 MiB band, where the real hog moves 64 MiB blocks inside a 0.5 GiB band.
    The arithmetic and the page touching are the same.
    """
    holder: dict = {}
    hog = memhog.Hog(target_gib, lambda: baseline_gib - holder["hog"].held_gib,
                     tolerance_gib=0.002, floor_gib=0.001,
                     block_gib=0.001, step_cap_gib=0.004)
    holder["hog"] = hog
    return hog


def _settle(hog: memhog.Hog, limit: int = 50) -> str:
    for _ in range(limit):
        verb, _available = hog.step()
        if verb in ("held", "starved"):
            return verb
    return "never settled"


def test_the_hog_holds_the_target_and_gives_it_all_back():
    hog = _tiny_hog(0.02, 0.012)
    assert _settle(hog) == "held"
    # 8 MiB to take a 20 MiB box down to 12, within the 2 MiB band.
    assert 0.006 <= hog.held_gib <= 0.01
    assert abs(hog.read_available() - 0.012) <= hog.tolerance
    assert hog.blocks and len(hog.blocks[0]) == int(0.001 * memhog.GIB)
    hog.release()
    assert hog.held_gib == 0.0 and hog.read_available() == 0.02


def test_the_hog_gives_memory_back_when_the_box_needs_it():
    hog = _tiny_hog(0.02, 0.012)
    assert _settle(hog) == "held"
    grabbed = hog.held_gib

    def squeezed() -> float:  # something else on the box took 6 MiB
        return 0.014 - hog.held_gib

    hog.read_available = squeezed  # the hog is the one that gives way
    assert _settle(hog) == "held"
    assert hog.held_gib < grabbed


class _Stop:
    """A stop event that ends the loop after five passes and counts the waits between them."""

    def __init__(self) -> None:
        self.passes, self.waits = 0, []

    def is_set(self) -> bool:
        self.passes += 1
        return self.passes > 5

    def wait(self, timeout: float) -> bool:
        self.waits.append(timeout)
        return False


def test_a_box_already_under_the_target_is_said_once_and_not_spun_on():
    hog = memhog.Hog(0.012, lambda: 0.004, tolerance_gib=0.002, floor_gib=0.001,
                     block_gib=0.001, step_cap_gib=0.004)
    assert hog.step() == ("starved", 0.004)
    assert hog.held_gib == 0.0
    stop, said = _Stop(), []
    memhog.hold(hog, stop, report_s=float("inf"), poll_s=0.25, log=said.append)
    assert len(said) == 1 and "(starved)" in said[0]
    assert stop.waits == [0.25] * 5, "every pass over a starved box waits"


def test_the_hold_loop_says_what_it_holds_and_stops_when_told():
    hog = _tiny_hog(0.02, 0.012)
    stop, said = threading.Event(), []

    def log(line: str) -> None:
        said.append(line)
        if len(said) >= 2:
            stop.set()

    memhog.hold(hog, stop, report_s=0.0, poll_s=0.0, log=log)
    assert len(said) == 2 and said[-1].startswith("holding ")
    assert "against a 0.01 GiB target" in said[-1]


def test_a_target_under_the_floor_is_refused_before_a_page_is_taken():
    with pytest.raises(ValueError, match=r"under the 8\.00 GiB floor"):
        memhog.Hog(4.0)
    with pytest.raises(SystemExit) as refused:
        memhog.main(["--target-gib", "4"])
    assert refused.value.code == 2


def test_the_hog_reads_the_same_meminfo_field_the_sampler_does(monkeypatch, tmp_path):
    fake = tmp_path / "meminfo"
    fake.write_text("MemAvailable:   2097152 kB\nSwapCached:     1048576 kB\n")
    monkeypatch.setattr(memhog, "MEMINFO_PATH", fake)
    assert memhog.mem_available_gib() == 2.0


CUT = '{"t": 2.5, "leg": "m1-leg3", "head": {"MemAvail'


@pytest.mark.parametrize("place", [1, 3])
@pytest.mark.parametrize("damaged", [CUT + "\n", "7\n", "\x00\x00\n"],
                         ids=["cut", "no object", "zeroed"])
def test_a_damaged_row_is_counted_and_the_rows_around_it_are_read(place, damaged):
    # A power cut leaves its last row half written, and a leg run again after
    # it appends to the same file, so the damage can stand in the middle too.
    lines = _lines(ROWS)
    lines.insert(place, damaged)
    stats = memsample.summarize(lines)
    assert (stats["samples"], stats["unreadable"]) == (3, 1)
    assert stats["boxes"] == memsample.summarize(_lines(ROWS))["boxes"]
    assert "samples 3, legs m1-leg3, unreadable rows 1" in memsample.render_summary("x", stats)


def test_the_summary_mode_reads_a_file_whose_last_row_was_cut_inside_a_character(tmp_path):
    path = tmp_path / "leg.jsonl"
    path.write_bytes("".join(_lines(ROWS)).encode() + b'{"leg": "\xc3')
    assert "samples 3, legs m1-leg3, unreadable rows 1" in memsample.summary_for(path)


def test_a_sampler_starts_its_first_row_on_a_line_of_its_own(tmp_path, monkeypatch):
    from benchmark.sweep import run

    path = tmp_path / "leg.jsonl"
    path.write_text("".join(_lines(ROWS)) + CUT)
    monkeypatch.setattr(run, "_mem_gib", lambda host: ({"MemAvailable": 5.0}, ""))
    sampler = run.Sampler([""], path, label="m1-leg3")
    # One row, then the stop, on this thread.
    monkeypatch.setattr(sampler.stop, "wait", lambda seconds: sampler.stop.set())
    sampler.run()
    assert sampler.error == ""
    assert json.loads(path.read_text().splitlines()[-1])["head"] == {"MemAvailable": 5.0}
    stats = memsample.summarize(path.read_text().splitlines(keepends=True))
    assert (stats["samples"], stats["unreadable"]) == (4, 1)
    assert stats["boxes"]["head"]["MemAvailable"]["last"] == 5.0


def test_a_sampler_that_cannot_write_its_file_ends_the_wait_and_exits_non_zero(
        tmp_path, monkeypatch, capsys):
    # --out names a folder. Its thread ends at once, and the command used to
    # wait out the whole duration, print the error and exit 0.
    polls = []

    class Stop:
        def set(self) -> None:
            pass

        def wait(self, seconds: float) -> bool:
            polls.append(seconds)
            samplers[0].join(timeout=30)
            return len(polls) > 3

    samplers = []

    class Sampler(memsample.Sampler):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            samplers.append(self)

    monkeypatch.setattr(memsample, "Sampler", Sampler)
    monkeypatch.setattr(memsample.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(memsample, "hosts_for", lambda *_args: [""])
    monkeypatch.setattr(memsample.threading, "Event",
                        _first_then(Stop(), memsample.threading.Event))
    assert memsample.main(["--out", str(tmp_path), "--duration-s", "3600"]) == 1
    assert len(polls) == 1
    assert "IsADirectoryError" in capsys.readouterr().err


def test_a_disk_that_fills_during_a_leg_names_the_rows_it_left(tmp_path, monkeypatch, capsys):
    path = tmp_path / "leg.jsonl"
    written = []

    class Sampler(memsample.Sampler):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.stop.wait = lambda timeout=None: self.stop.is_set()  # no second between rows

        def sample_once(self, handle) -> dict:
            if len(written) == 2:
                raise OSError(28, "No space left on device")
            written.append(super().sample_once(handle))
            return written[-1]

    monkeypatch.setattr(memsample, "Sampler", Sampler)
    monkeypatch.setattr(memsample.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(memsample, "hosts_for", lambda *_args: [""])
    assert memsample.main(["--out", str(path), "--leg", "m1-leg3", "--duration-s", "60"]) == 1
    said = capsys.readouterr().err
    assert "No space left on device" in said
    assert f"rows written before that are still in {path}" in said and "no memory record" not in said
    assert "samples 2, legs m1-leg3" in memsample.summary_for(path)


def _first_then(first, rest):
    """A factory that hands out ``first`` once and calls ``rest`` after that."""
    given = []

    def make():
        if not given:
            given.append(first)
            return first
        return rest()

    return make
