"""A yunchang that cannot load on the torch beside it: refused at Worker setup, failed by doctor.

torch 2.16 has no torch.jit.script, and yunchang 0.6.4 decorates functions with it as it
loads. On such a torch the rule asks a child of the same Python to import yunchang, so a
yunchang that stops asking, or one its owner has patched, passes. The reading runs here as
doctor runs it on a Worker host: a Python that gets the probe's source on its input and sees
a small torch and a small yunchang.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import yunchang_load
from dgx_monarch.actor import worker_env, xfuser_setup
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.cli import doctor, yunchang_row
from dgx_monarch.cli.probe_certainty import FAIL, OK, WARN
from dgx_monarch.cli.update_command import SystemUpdateOps
from dgx_monarch.cli.update_types import Certainty
from dgx_monarch.refusal import RefusalClass, parse_leading_refusal_tag

PYTHON = "/opt/comfy/bin/python"
DECORATED = "import torch\n\n" "@torch.jit.script\ndef merge(a, b):\n    return a\n"
PLAIN = "import torch\n\ndef merge(a, b):\n    return a\n"
SHIM = "import torch\nif not hasattr(torch.jit, 'script'):\n    torch.jit.script = lambda found: found\n"
RING = "from .ring import utils\n"

LOADS = "yunchang_load=ok torch=2.15.0+cu132 yunchang=0.6.4"
DOES_NOT = "yunchang_load=fails torch=2.16.0 yunchang=0.6.4"
NO_READING = "yunchang_load=unknown torch=2.16.0 yunchang=0.6.4"


@pytest.fixture(autouse=True)
def _nothing_kept(monkeypatch):
    """Each test starts as a process that has not asked yet."""
    monkeypatch.setattr(yunchang_load, "_KEPT", "")


def _site(folder, init=RING, utils=PLAIN, jit="", more=()):
    """A folder with a torch 2.99.0 whose torch.jit holds `jit`, and with a yunchang 0.9 unless `init` is None."""
    files = {"torch/__init__.py": "__version__ = '2.99.0'\nfrom . import jit\n", "torch/jit.py": jit}
    if init is not None:
        files |= {"yunchang/__init__.py": init, "yunchang/ring/__init__.py": "", "yunchang/ring/utils.py": utils,
                  "yunchang-0.9.dist-info/METADATA": "Metadata-Version: 2.1\nName: yunchang\nVersion: 0.9\n"}
    for name, text in (files | dict(more)).items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    return folder


def _env_with(site):
    return dict(os.environ, PYTHONPATH=str(site), PYTHONDONTWRITEBYTECODE="1")


def _probe(site, source=yunchang_row.PROBE_SOURCE):
    result = subprocess.run([sys.executable, "-S", "-"], input=source, capture_output=True,
                            env=_env_with(site), text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()


@pytest.mark.parametrize(("site", "state"), [
    ({"utils": DECORATED}, "fails"),
    ({"utils": "from torch.jit import script\n"}, "fails"),
    ({"utils": DECORATED, "more": {"torch/__init__.py": "__version__ = '2.99.0'\n"}}, "fails"),
    ({"utils": SHIM + DECORATED}, "ok"),
    ({"init": SHIM + RING, "utils": DECORATED}, "ok"),
    ({"utils": "import torch\nscript = torch.jit.script if hasattr(torch.jit, 'script') else (lambda found: found)\n\n"
               "@script\ndef merge(a, b):\n    return a\n"}, "ok"),
    ({"utils": "import torch\n\n" "@(torch.jit.script if hasattr(torch.jit, 'script') else (lambda found: found))\n"
               "def merge(a, b):\n    return a\n"}, "ok"),
    ({"utils": "import contextlib\nimport torch\nscript = lambda found: found\n"
               "with contextlib.suppress(AttributeError):\n    script = torch.jit.script\n\n"
               "@script\ndef merge(a, b):\n    return a\n"}, "ok"),
    ({"utils": "import torch\nlater = lambda found: torch.jit.script(found)\n"}, "ok"),
    ({"more": {"yunchang/ring/utils_old.py": DECORATED}}, "ok"),
    ({"utils": "import torch\ntry:\n    script = torch.jit.script\nexcept AttributeError:\n"
               "    script = lambda found: found\n\n" "@script\ndef merge(a, b):\n    return a\n"}, "ok"),
    ({}, "ok"),
    ({"utils": "def broken(:\n"}, "unknown"),
    ({"utils": "raise RuntimeError('no such device')\n"}, "unknown"),
    ({"utils": "raise SystemExit(0)\n"}, "unknown"),
    ({"utils": "import os\nos._exit(3)\n"}, "unknown"),
    # With the function there is nothing to ask, so nothing is imported.
    ({"init": "raise SystemExit('imported')\n", "jit": "def script(found):\n    return found\n"}, "ok"),
], ids=["stock 0.6.4", "imported by name", "no torch.jit at all", "shim in ring/utils.py", "shim in __init__.py",
        "conditional expression", "conditional decorator", "suppress", "lambda", "file nobody imports", "try and name",
        "asks no more", "syntax error", "another error", "exits 0", "dies", "torch has the function"])
def test_the_probe_says_what_an_import_of_yunchang_does(tmp_path, site, state):
    source = yunchang_row.PROBE_SOURCE + "\nimport sys\nprint('yunchang' in sys.modules)"
    printed = _probe(_site(tmp_path, **site), source)
    assert printed == [f"yunchang_load={state} torch=2.99.0 yunchang=0.9", "False"]
    status, name, _detail = yunchang_row.host_row("sibling", ["torchmonarch=0.8.0 torch=2", *printed], PYTHON)
    assert (status, name) == ({"fails": FAIL, "ok": OK, "unknown": WARN}[state], "sibling yunchang")
    assert "\nEOF" not in yunchang_row.PROBE_SOURCE


def test_a_torch_that_does_not_import_and_a_missing_yunchang_are_no_ok(tmp_path):
    broken = _probe(_site(tmp_path / "a", more={"torch/__init__.py": "raise OSError('no libcudart')\n"}))
    assert broken == ["yunchang_load=unknown torch=unknown yunchang=0.9"]
    missing = _probe(_site(tmp_path / "b", init=None))
    assert missing == ["yunchang_load=unknown torch=2.99.0 yunchang=missing"]
    assert yunchang_row.host_row("sibling", broken, PYTHON)[0] == WARN
    status, _name, detail = yunchang_row.host_row("sibling", missing, PYTHON)
    assert status == WARN and detail == f"{PYTHON} has no yunchang installed, and xFuser's attention needs it"


def test_the_child_sees_the_same_packages_and_no_gpu_and_reads_nothing(tmp_path):
    """It gets this process's own sys.path, not only the environment's, and leaves this environment alone."""
    seen = tmp_path / "seen.txt"
    look = ("import os, sys\ntry:\n    import flashinfer\nexcept ImportError:\n    pass\n"
            f"open({str(seen)!r}, 'w').write(repr((os.environ['CUDA_VISIBLE_DEVICES'], sys.stdin.read())))\n"
            "print('yunchang_load=ok noise')\n")
    # yunchang asks the GPU for its type where flashinfer is installed, and has none to ask here.
    _site(tmp_path / "late", init=look, more={"flashinfer.py": "raise RuntimeError('No CUDA GPUs are available')\n"})
    source = (f"import os, sys\nsys.path.insert(0, {str(tmp_path / 'late')!r})\nos.environ['CUDA_VISIBLE_DEVICES'] = '3'\n"
              + yunchang_row.PROBE_SOURCE + "\nprint(os.environ['CUDA_VISIBLE_DEVICES'])")
    (tmp_path / "empty").mkdir()
    assert _probe(tmp_path / "empty", source) == ["yunchang_load=ok torch=2.99.0 yunchang=0.9", "3"]
    assert seen.read_text() == "('', '')"


def test_a_torch_changed_on_disk_gives_no_reading(tmp_path):
    """The child would import another torch than the one this process runs on."""
    source = f"import torch\ntorch.__version__ = '2.98.0'\n{yunchang_row.PROBE_SOURCE}"
    assert _probe(_site(tmp_path), source) == ["yunchang_load=unknown torch=2.98.0 yunchang=0.9"]


def _gone(pid, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            with open(f"/proc/{pid}/stat") as handle:
                if handle.read().rsplit(")", 1)[1].split()[0] == "Z":
                    return True
        except OSError:
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize("parent_dies", [False, True])
def test_a_child_that_hangs_ends_at_its_limit_whatever_becomes_of_its_parent(tmp_path, parent_dies):
    note = tmp_path / "pid"
    site = _site(tmp_path, init=f"import os, time\nopen({str(note)!r}, 'w').write(str(os.getpid()) + ' ')\ntime.sleep(300)\n")
    source = yunchang_row.PROBE_SOURCE.replace("yunchang_reading())", "yunchang_reading(limit=3))")
    began = time.monotonic()
    parent = subprocess.Popen([sys.executable, "-S", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              env=_env_with(site), text=True)
    try:
        parent.stdin.write(source)
        parent.stdin.close()
        while not (note.exists() and note.read_text().endswith(" ")):
            assert time.monotonic() - began < 60
            time.sleep(0.05)
        if parent_dies:
            parent.send_signal(signal.SIGKILL)
        else:
            assert parent.stdout.read().strip() == "yunchang_load=unknown torch=2.99.0 yunchang=0.9"
        assert _gone(int(note.read_text()), 20)
    finally:
        parent.kill()
        parent.stdout.close()
        parent.wait()


@pytest.mark.parametrize(("code", "error", "children"), [
    (0, "", 1),
    (1, "yunchang_error=module 'torch.jit' has no attribute 'script'\n", 1),
    (1, "yunchang_error=no such device\n", 3),
])
def test_setup_asks_one_child_and_keeps_its_answer_unless_there_was_none(monkeypatch, code, error, children):
    monkeypatch.delattr(torch.jit, "script", raising=False)
    calls = []

    def child(argv, **_kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, code, None, error)

    monkeypatch.setattr(subprocess, "run", child)
    refused = 0
    for _setup in range(3):
        try:
            xfuser_setup.refuse_yunchang_that_does_not_load()
        except UnsupportedModelError:
            refused += 1
    assert len(calls) == children and refused == (3 if "torch.jit" in error else 0)


def test_the_reading_of_the_installed_pair_is_what_an_import_shows():
    """On any torch: the installed yunchang loads where the reading says ok, and does not where it says fails."""
    found = yunchang_load.fields(yunchang_load.yunchang_reading())
    if found["yunchang"] == yunchang_load.MISSING:
        pytest.skip("no yunchang is installed here")
    loaded = subprocess.run([sys.executable, "-c", "import yunchang"], capture_output=True, text=True, timeout=300)
    assert found["yunchang_load"] == ("ok" if loaded.returncode == 0 else "fails"), loaded.stderr
    if loaded.returncode:
        assert "torch.jit" in loaded.stderr and "script" in loaded.stderr


def test_the_rows_say_what_is_wrong_and_the_way_out():
    status, name, detail = yunchang_row.host_row("sibling", [DOES_NOT], PYTHON)
    assert (status, name) == (FAIL, "sibling yunchang")
    assert detail == (
        f"{PYTHON} has torch 2.16.0, which has no torch.jit.script, and yunchang 0.6.4, which xFuser's "
        "attention needs, does not load on it, so no Worker on that Python can set up. Use torch 2.15.0, "
        "with the torchvision that belongs to it, on every box: while no render runs, install both into each "
        "box's Python, then restart that box's Worker, then ComfyUI (docs/INSTALL.md, docs/TROUBLESHOOTING.md #163)")
    assert yunchang_row.host_row("sibling", [LOADS], PYTHON) == (
        OK, "sibling yunchang", "yunchang 0.6.4 with torch 2.15.0+cu132")
    for lines in ([NO_READING], ["torchmonarch=0.8.0 torch=2.16.0"], []):
        status, _name, detail = yunchang_row.host_row("sibling", lines, PYTHON)
        assert status == WARN and detail.startswith("unobserved:")


def _env():
    return {"setup_generation": 1, "world": 2, "rank": 1, "gpus_per_host": 1,
            "local_gpu_index": 0, "fabric_env": {}, "comfy_dir": "/comfy",
            "topology": {"ulysses": 2}, "worker_args": {}}


def test_worker_setup_refuses_the_pair_before_it_changes_anything(monkeypatch):
    monkeypatch.setattr(xfuser_setup, "refuse_unsupported_xfuser", lambda: None)
    monkeypatch.setattr(yunchang_load, "yunchang_reading", lambda: DOES_NOT)
    # Setup's first state change: reaching it means the refusal did not happen first.
    monkeypatch.setattr(worker_env, "_setup_key", lambda *_a: pytest.fail("setup went past the yunchang check"))
    worker = SimpleNamespace(_setup_key=None, _setup_cleanup_failed=False)
    with pytest.raises(UnsupportedModelError) as raised:
        worker_env.setup_impl(worker, _env())
    text = str(raised.value)
    tag = parse_leading_refusal_tag(text)
    assert tag is not None and tag.refusal_class == RefusalClass.PHYSICS and not tag.waivable
    assert f"this Worker's Python ({sys.executable}) has torch 2.16.0, which has no torch.jit.script" in text
    assert "yunchang 0.6.4, which xFuser's attention needs, does not load on it" in text
    assert text.endswith(f"{yunchang_load.FIX}.") and "pip" not in text
    assert worker._setup_key is None and worker._setup_cleanup_failed is False


@pytest.mark.parametrize("reading", [LOADS, NO_READING, "yunchang_load=ok torch=2.16.0 yunchang=0.7.0"])
def test_worker_setup_goes_on_unless_the_fault_was_read(monkeypatch, reading):
    monkeypatch.setattr(xfuser_setup, "refuse_unsupported_xfuser", lambda: None)
    monkeypatch.setattr(yunchang_load, "yunchang_reading", lambda: reading)

    class Past(Exception):
        pass

    def past(*_a):
        raise Past

    monkeypatch.setattr(worker_env, "_setup_key", past)
    with pytest.raises(Past):
        worker_env.setup_impl(SimpleNamespace(_setup_key=None, _setup_cleanup_failed=False), _env())


def _update_doctor(monkeypatch, capsys, tmp_path, driver, remote):
    """The verified update's own doctor step, over the exit code and the JSON of a whole doctor run."""
    from dgx_monarch import xfuser_build
    from test_doctor_hostname_row import _REMOTE_OK, _stub_driver
    from test_doctor_nccl_row import _cluster

    _stub_driver(monkeypatch, "192.0.2.1")
    monkeypatch.setattr(xfuser_build, "installed_version", lambda: "0.8.0")
    monkeypatch.setattr(yunchang_load, "yunchang_reading", lambda: driver)
    monkeypatch.setattr(doctor.shutil, "which", lambda _name: "/usr/bin/rsync")
    monkeypatch.setattr(doctor, "passive_worker_health",
                        lambda *_a, **_kw: {"running": True, "listening": True, "healthy": True})
    scripts: list[str] = []

    def host(_config, found, script, **_kw):
        scripts.append(script)
        return subprocess.CompletedProcess([], 0, f"{_REMOTE_OK}xfuser_build=0.8.0\n{remote[found.name]}\n", "")

    monkeypatch.setattr(doctor, "run_on_host", host)
    config = _cluster()
    code = doctor.doctor_exit(config, as_json=True)
    payload = capsys.readouterr().out
    ops = object.__new__(SystemUpdateOps)
    ops.config, ops.repo, ops._config_path = config, tmp_path, tmp_path / "cluster.toml"
    monkeypatch.setattr(ops, "_config_current", lambda: True)
    monkeypatch.setattr(ops, "_target_site", lambda: tmp_path)
    ops._run = lambda argv, **_kw: subprocess.CompletedProcess(argv, code, payload, "")
    states = {row["check"]: row["state"] for row in json.loads(payload)["checks"]
              if row["check"].endswith("yunchang")}
    return ops.doctor().certainty, states, capsys.readouterr().err, scripts


@pytest.mark.parametrize(("driver", "worker", "states"), [
    (LOADS, LOADS, ("ok", "ok")),
    ("yunchang_load=ok torch=2.16.0 yunchang=0.7.0", "yunchang_load=ok torch=2.16.0 yunchang=0.7.0", ("ok", "ok")),
    (LOADS, NO_READING, ("ok", "warn")),
    (LOADS, "", ("ok", "warn")),
    ("yunchang_load=unknown torch=2.15.0 yunchang=missing", LOADS, ("warn", "ok")),
])
def test_a_verified_update_of_an_installation_that_works_stays_green(
        monkeypatch, capsys, tmp_path, driver, worker, states):
    certainty, rows, _err, scripts = _update_doctor(
        monkeypatch, capsys, tmp_path, driver, {"head": LOADS, "worker": worker})
    assert certainty is Certainty.SUCCEEDED
    assert rows == {"yunchang": states[0], "head yunchang": "ok", "worker yunchang": states[1]}
    probes = [script for script in scripts if "<<'EOF'" in script]
    assert len(probes) == 2 and all(yunchang_row.PROBE_SOURCE in script for script in probes)


def test_a_verified_update_names_the_pair_that_cannot_load(monkeypatch, capsys, tmp_path):
    certainty, rows, err, _scripts = _update_doctor(
        monkeypatch, capsys, tmp_path, DOES_NOT, {"head": DOES_NOT, "worker": LOADS})
    assert certainty is Certainty.FAILED
    assert rows == {"yunchang": "fail", "head yunchang": "fail", "worker yunchang": "ok"}
    assert "doctor diagnostics: yunchang_load fail (1)" in err
    assert "doctor diagnostics: worker_yunchang_load fail (1)" in err
