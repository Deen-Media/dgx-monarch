"""A VAE decode splits only between Pythons whose compiled code this release can check (no ComfyUI needed).

Each minor version of Python compiles a decoder to other instructions, and a version counts only while it is
in ``vae_decode_pythons.PROVEN``. Driver and Worker are one process here, and each says which Python it runs.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from dgx_monarch import vae_decode_pythons, vae_decode_remote, vae_decode_route
from dgx_monarch.actor import vae_decode as actor
from dgx_monarch.vae_decode_census import digest
from dgx_monarch.vae_decode_families import DECODE_TILED, MULTIDIM
from dgx_monarch.vae_decode_protocol import with_input
from test_vae_decode_census import _family, _lines
from test_vae_decode_census import driver_side as driver_side
from test_vae_decode_protocol import pair as pair
from test_vae_decode_route import _handle
from vae_decode_wire_helpers import destination

ROOT = Path(__file__).resolve().parents[1]
CHECK = ", and this release checks a VAE decoder's code, which a split needs, on Python 3.11 and 3.12 only"


@pytest.fixture
def runs(monkeypatch):
    """Let this process say that it runs another Python, with 3.11 and 3.12 as the proven ones."""
    monkeypatch.setattr(vae_decode_pythons, "PROVEN", ((3, 11), (3, 12)))
    return lambda *version: monkeypatch.setattr(vae_decode_pythons, "sys", SimpleNamespace(version_info=version))


@pytest.mark.parametrize("version", [(3, 10, 14), (3, 13, 1), (3, 15, 0, "alpha", 2), (4, 11, 0)])
def test_a_driver_on_another_python_decodes_alone_and_says_why(driver_side, runs, monkeypatch, caplog, version):
    runs(*version)
    driver_side(MULTIDIM)  # a unit that leaves this driver fails the test
    monkeypatch.setattr("dgx_monarch.vae_decode_census.for_driver", lambda *_args: pytest.fail("read the decoder's code"))
    monkeypatch.setattr(vae_decode_remote, "vae_source", lambda *_args, **_kwargs: pytest.fail("read the VAE file"))
    vae = _family().vae
    samples = torch.randn(1, 6, 64)
    expected = vae.first_stage_model.decode(samples)
    decode = vae_decode_route._entry_wrapper(lambda self, latent: self.first_stage_model.decode(latent), DECODE_TILED)
    for _ in range(2):
        assert torch.equal(decode(vae, samples), expected)
    reason = f"this driver runs Python {'.'.join(map(str, version[:3]))}{CHECK}"
    lines = _lines(caplog, logging.INFO)
    assert len(lines) == 2 and all(line == f"VAE decode not split (test, VAE Decode (Tiled)): {reason}" for line in lines)


def test_turning_the_split_on_with_another_python_warns_and_promises_nothing(runs, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    monkeypatch.setattr(vae_decode_route, "install", lambda: None)
    monkeypatch.setattr(vae_decode_route, "_ARMED", None)
    runs(3, 14, 2)
    handle = _handle()
    for _ in range(2):  # the Init node runs again and says it once
        vae_decode_route.arm(handle)
    assert _lines(caplog, logging.WARNING) == [
        'Worker-assisted VAE decode is on ([worker_args] worker_vae_decode = "auto"), but every decode stays on the '
        f"driver: this driver runs Python 3.14.2{CHECK}"]
    assert "split over the Workers" not in caplog.text


def _ask(pair, driver, before=lambda _request: None):
    """One unit from a driver on the Python ``driver``: the reply, what the driver makes of it, and what it keeps."""
    request = with_input({**pair.base, **destination(), "unit": 0,
                          "census": {**pair.base["census"], "python": driver}}, torch.ones(1))
    before(request)
    told: list[str] = []
    accept = vae_decode_remote.acceptor(torch.float32, lambda _: (1,), census=digest(request["census"]),
                                        differs=told.append, **destination())
    reply = actor.run(pair.worker, request)
    return reply, accept(reply, 0), told


@pytest.mark.parametrize("here,driver,why", [
    ((3, 13, 1), "3.12.3", f"this host runs Python 3.13.1{CHECK}"),
    ((3, 13, 1), "3.13.1", f"this host runs Python 3.13.1{CHECK}"),
    ((3, 11, 9), "3.12.3", "this host runs Python 3.11.9 and the driver Python 3.12.3, which compile a decoder to "
                           "different instructions, so its code cannot be compared"),
])
def test_a_worker_on_another_python_takes_no_unit_and_loads_nothing(pair, runs, here, driver, why):
    runs(*here)
    reply, problem, told = _ask(pair, driver)
    assert reply["ok"] is False and "output" not in reply and pair.loads == []
    assert reply["reason"] == why
    # The driver keeps the answer for this VAE, so its next decode asks no Worker.
    assert told == [problem] == [f"rank 1 on test cannot decode with this driver's VAE code: {why}"]


def test_a_worker_on_another_patch_release_of_the_drivers_python_decodes(pair, runs, monkeypatch):
    from vae_decode_witness import worker_example

    runs(3, 12, 16)
    reply, problem, told = _ask(pair, "3.12.3", lambda request: worker_example(monkeypatch, pair.worker, pair.vae, request))
    assert problem is None and told == [] and reply["output"].item() == 2


@pytest.mark.parametrize("proven,named", [
    (((3, 12),), "3.12"), (((3, 11), (3, 12)), "3.11 and 3.12"), (((3, 11), (3, 12), (3, 13)), "3.11, 3.12 and 3.13")])
def test_the_versions_are_named_as_a_sentence_names_them(monkeypatch, proven, named):
    monkeypatch.setattr(vae_decode_pythons, "PROVEN", proven)
    assert vae_decode_pythons.listed() == named


@pytest.mark.parametrize("document", ["docs/MODELS.md", "docs/INSTALL.md", "docs/DESIGN.md", "CHANGELOG.md"])
def test_each_document_names_the_versions_of_the_list(document):
    text = " ".join((ROOT / document).read_text(encoding="utf-8").split())
    named = re.findall(r"splits on Python (3\.\d+(?:(?:, | and )3\.\d+)*)", text)
    assert named and all(versions == vae_decode_pythons.listed() for versions in named)


def test_ci_decodes_against_a_comfyui_release_on_every_version_of_the_list():
    listed = [f"{major}.{minor}" for major, minor in vae_decode_pythons.PROVEN]
    canary = yaml.safe_load((ROOT / ".github/workflows/comfy-canary.yml").read_text(encoding="utf-8"))
    job = canary["jobs"]["vae-decode-split-against-comfy"]
    matrix = job["strategy"]["matrix"]
    assert "release" in matrix["comfy"]
    assert sorted([*matrix["python"], *(more["python"] for more in matrix["include"] if more["comfy"] == "release")]) == listed
    (setup,) = [step for step in job["steps"] if "setup-python" in step.get("uses", "")]
    assert setup["with"]["python-version"] == "${{ matrix.python }}"
    # What needs no ComfyUI runs in ci.yml, or here where ci.yml has no such Python.
    ordinary = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]["lint-and-unit"]
    (rest,) = [step for step in job["steps"] if "tests/test_vae_decode_*.py" in step.get("run", "")]
    there = json.dumps(ordinary["strategy"]["matrix"]["python"])
    assert rest["if"] == ("${{ !cancelled() && steps.install.outcome == 'success' && "
                          "!contains(fromJSON('" + there + "'), matrix.python) }}")
