"""benchmark/run_matrix.py: the rows outlive the renders, whatever the report then meets.

Every case renders before the report is written, so hours of rows live in
memory until then. These run main with stand-in renders and machine queries.
"""
from __future__ import annotations

import importlib.util
import json
import re
import stat
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BOX = "examplebox" + "-ab12"  # in two parts, as the leak check asks of a made-up host name
_CELL = ('unet = "u.safetensors"\nte = { name = "t.safetensors", type = "krea2" }\ntopology = "uly2"\n'
         'width = 64\nheight = 64\nrepeats = 1\n')
_DEFAULTS = (f'# rendered on {BOX}, the head\n[defaults]\nprompt = "a cat under a monarch"\nnegative = ""\n'
             'steps = 1\ncfg = 1.0\nseed = 1\nsampler = "euler"\nscheduler = "simple"\n')


@pytest.fixture
def runner(tmp_path, monkeypatch):
    """main() over cases a and b: a namespace to steer the renders and read what was kept."""
    argv, path = list(sys.argv), list(sys.path)
    spec = importlib.util.spec_from_file_location("dgxm_run_matrix_report_kept", REPO / "benchmark/run_matrix.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert sys.argv == argv and sys.path == path

    class Runner:
        matrix, out, home = tmp_path / "matrix.toml", tmp_path / "out" / "results.json", tmp_path / "home"
        rendered: list = []

        def render(self, case):
            return {"name": case["name"], "status": "ok", "attention": "comfy_kitchen_spark"}

        def run(self, *more):
            monkeypatch.setattr(module, "CLI_ARGS", ["--matrix", str(self.matrix), "--out", str(self.out), *more])
            return module.main()

        def kept(self):
            (found,) = tmp_path.rglob("*.unredacted.json")
            return found

    this = Runner()
    this.rendered = []
    this.out.parent.mkdir()
    this.home.mkdir()
    this.matrix.write_text(f'{_DEFAULTS}\n[[case]]\nname = "a"\n{_CELL}\n[[case]]\nname = "b"\n{_CELL}')
    monkeypatch.setenv("HOME", str(this.home))
    monkeypatch.setattr(sys, "argv", ["run_matrix.py"])
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(module, "run_case",
                        lambda case, *a, **k: this.rendered.append(case["name"]) or this.render(case))
    monkeypatch.setattr(module, "_git_provenance", lambda path: {"commit": "0" * 40})
    monkeypatch.setattr(module, "_gpu_hardware", lambda: ["NVIDIA GB10, GPU-made-up, 122572"])
    monkeypatch.setattr(module, "_is_gitignored", lambda path: False)
    monkeypatch.setattr(module, "_case_artifact_provenance", lambda cases, defaults: {})
    monkeypatch.setattr(module.socket, "gethostname", lambda: this.host)
    this.host, this.module = BOX, module
    return this


@pytest.mark.parametrize("host", ["dgx", "monarch", "dgx-monarch", "cat", "spark", "gb10", "GB10.local", "nvidia",
                                  BOX, BOX.title() + ".example"])
def test_a_host_name_that_is_also_a_word_never_costs_the_report(runner, host):
    """The host goes from every value as a whole name; a word that holds it, and a key, stay."""
    runner.host = host
    assert runner.run() == 0
    report = json.loads(runner.out.read_text())
    assert [row["name"] for row in report["results"]] == ["a", "b"]
    assert report["results"][0]["attention"] == "comfy_kitchen_spark"
    assert "dgx-monarch" in report["provenance"]["versions"]
    assert report["provenance"]["host"] == "[hostname redacted]"
    assert report["provenance"]["gpu_hardware"] == ["NVIDIA GB10, [UUID redacted], 122572"]
    whole = re.compile(rf"(?<![\w-]){re.escape(host.split('.')[0])}(?![\w-])", re.IGNORECASE)
    assert not whole.search(report["provenance"]["matrix"]["content"])
    assert (BOX in report["provenance"]["matrix"]["content"]) is (not host.lower().startswith(BOX))


@pytest.mark.parametrize("fault", ["a private value", "a number", "a destination"])
@pytest.mark.parametrize("beside", [True, False])
def test_a_report_its_destination_must_not_hold_is_kept_privately(runner, monkeypatch, capsys, fault, beside):
    if fault == "a private value":  # one that the redactor misses
        monkeypatch.setattr(runner.module, "sanitize_report", lambda payload: dict(payload))
    elif fault == "a number":
        runner.render = lambda case: {"name": case["name"], "status": "ok", "median_s": float("nan")}
    else:  # it could be written before the renders and cannot now
        runner.render = lambda case: (runner.out.mkdir(exist_ok=True)
                                      or {"name": case["name"], "status": "ok"})
    monkeypatch.setattr(runner.module, "_is_gitignored",
                        lambda path: beside and path.name.endswith(".unredacted.json"))
    assert runner.run() == 3
    kept = runner.kept()
    assert kept.is_relative_to(runner.out.parent if beside else runner.home)
    assert stat.S_IMODE(kept.stat().st_mode) == 0o600
    assert str(kept) in capsys.readouterr().err
    report = json.loads(kept.read_text())
    assert [row["name"] for row in report["results"]] == ["a", "b"] and report["provenance"]["host"] == BOX
    assert not runner.out.is_file()


def test_the_host_in_the_matrix_files_own_name_never_costs_the_report(runner):
    named = runner.matrix.with_name(f"matrix.{runner.host}.toml")
    runner.matrix = runner.matrix.rename(named)
    assert runner.run() == 0
    text = runner.out.read_text()
    assert [row["name"] for row in json.loads(text)["results"]] == ["a", "b"] and runner.host not in text


def test_git_ignores_the_name_a_kept_report_gets():
    assert "*.unredacted.json" in (REPO / ".gitignore").read_text().splitlines()


@pytest.mark.parametrize("then", ["edited", "deleted"])
def test_the_report_holds_the_matrix_that_ran(runner, then):
    ran = runner.matrix.read_bytes()

    def render(case):
        if then == "edited":
            runner.matrix.write_text("[[case]]\nname = 'the next run'\n")
        else:
            runner.matrix.unlink(missing_ok=True)
        return {"name": case["name"], "status": "ok"}

    runner.render = render
    assert runner.run("--no-redact") == 0
    matrix = json.loads(runner.out.read_text())["provenance"]["matrix"]
    assert matrix["content"].encode() == ran and matrix["size_bytes"] == len(ran)
    assert matrix["sha256"] == runner.module.hashlib.sha256(ran).hexdigest()


def test_an_interrupt_keeps_the_finished_rows_and_marks_the_run(runner):
    def render(case):
        if case["name"] == "b":
            raise KeyboardInterrupt
        return {"name": case["name"], "status": "ok"}

    runner.render = render
    with pytest.raises(KeyboardInterrupt):
        runner.run()
    report = json.loads(runner.out.read_text())
    assert [row["name"] for row in report["results"]] == ["a"]
    assert report["provenance"]["interrupted"] == {
        "error_type": "KeyboardInterrupt", "cases_finished": 1, "cases_planned": 2}


def test_an_interrupt_before_the_first_row_leaves_an_earlier_report_alone(runner):
    runner.out.write_text("earlier")

    def render(case):
        raise KeyboardInterrupt

    runner.render = render
    with pytest.raises(KeyboardInterrupt):
        runner.run()
    assert runner.out.read_text() == "earlier"


@pytest.mark.parametrize("line, says", [
    ("latent_downscale = 0", "latent_downscale must be a positive integer"),
    ("latent_channels = 0", "latent_channels must be a positive integer"),
    ("latent_t = -1", "latent_t must be a non-negative integer"),
    ("repeats = 0", "repeats must be a positive integer"),
    ('topology = "ulysses2"', "topology must be one of: auto, "),
    ("width = ", "needs width"), ("unet = ", "needs unet"),
])
def test_a_later_case_that_cannot_render_stops_the_matrix_before_the_first_render(runner, capsys, line, says):
    key, _, value = line.partition(" = ")
    first, second = runner.matrix.read_text().split('name = "b"\n')
    lines = [old for old in second.splitlines() if not old.startswith(f"{key} =")]
    runner.matrix.write_text(first + 'name = "b"\n' + "\n".join(lines + ([line] if value else [])) + "\n")
    assert runner.run() == 2 and runner.rendered == []
    err = capsys.readouterr().err
    assert "case 'b'" in err and says in err and "case 'a'" not in err
