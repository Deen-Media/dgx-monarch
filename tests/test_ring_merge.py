"""A ring's blocks merge through a plain function, whichever kernel is bound.

yunchang merges them in a function under ``torch.jit.script``, which torch may run as one
fused GPU kernel from its second call on, with other rounding than the first call's
(adapters/ring_merge.py). CI installs the newest yunchang, so the first test here also
tells when a release merges in another way. torch 2.16 has no ``torch.jit.script`` and
yunchang 0.6.4 does not load on it: there the tests on a small yunchang of their own run.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from dgx_monarch.adapters import base, ring_merge

_SCRIPT = getattr(torch.jit, "script", None)
needs_script = pytest.mark.skipif(
    _SCRIPT is None, reason="this torch has no torch.jit.script, so yunchang 0.6.4 does not load on it")
if _SCRIPT is not None:
    from yunchang.ring import utils

    # What the package ships, scripted from the pack's own lines; the first test compares the two.
    _SHIPPED = _SCRIPT(ring_merge._update_out_and_lse)


def _blocks():
    generator = torch.Generator().manual_seed(4)
    out = torch.randn(2, 5, 3, 8, generator=generator)
    lse = torch.randn(2, 5, 3, 1, generator=generator)
    return out, lse, torch.randn(2, 5, 3, 8, generator=generator).to(torch.bfloat16), torch.randn(
        2, 3, 5, generator=generator)


@needs_script
def test_yunchangs_merge_is_the_one_this_release_replaces(monkeypatch):
    # A copy of the module as its file has it, whatever this process has bound since.
    spec = importlib.util.spec_from_file_location("yunchang_ring_utils_as_shipped", utils.__file__)
    shipped = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shipped)
    assert shipped._update_out_and_lse.code == _SHIPPED.code
    monkeypatch.setattr(utils, "_update_out_and_lse", _SHIPPED)
    assert ring_merge.bind_plain_merge() is True
    assert utils._update_out_and_lse is ring_merge._update_out_and_lse


@needs_script
def test_the_ring_reads_the_plain_merge_and_gets_the_same_bits(monkeypatch):
    out, lse, block_out, block_lse = _blocks()
    monkeypatch.setattr(utils, "_update_out_and_lse", _SHIPPED)
    first_call = utils.update_out_and_lse(out, lse, block_out, block_lse)
    calls = []

    def seen(*args, _plain=ring_merge._update_out_and_lse):
        calls.append(len(args))
        return _plain(*args)

    ring_merge.bind_plain_merge()
    assert not isinstance(utils._update_out_and_lse, torch.jit.ScriptFunction)
    monkeypatch.setattr(utils, "_update_out_and_lse", seen)
    # The name xFuser's ring imports looks the merge up in its own module on each call.
    merged = utils.update_out_and_lse(out, lse, block_out, block_lse)
    assert calls == [4]
    assert all(torch.equal(a, b) for a, b in zip(merged, first_call, strict=True))


def _another_formula(out: torch.Tensor, lse: torch.Tensor, block_out: torch.Tensor,
                     block_lse: torch.Tensor):
    weight = F.sigmoid(block_lse.transpose(-2, -1).unsqueeze(dim=-1) - lse)
    return out + weight * (block_out - out), lse


def _another_argument(out: torch.Tensor, lse: torch.Tensor, block_out: torch.Tensor,
                      block_lse: torch.Tensor, scale: float):
    return out * scale, lse


def _stays_and_the_log_says_so(caplog, found):
    with caplog.at_level(logging.WARNING):
        assert ring_merge.bind_plain_merge() is False
    assert getattr(utils, "_update_out_and_lse", None) is found
    (line,) = [record.getMessage() for record in caplog.records]
    assert "does not know" in line and "a later ring render may differ" in line


@needs_script
@pytest.mark.parametrize("merge", [_another_formula, _another_argument, None])
def test_an_unknown_merge_stays_and_the_log_says_so(monkeypatch, caplog, merge):
    found = merge and _SCRIPT(merge)
    if found is None:
        monkeypatch.delattr(utils, "_update_out_and_lse")
    else:
        monkeypatch.setattr(utils, "_update_out_and_lse", found)
    _stays_and_the_log_says_so(caplog, found)


@needs_script
def test_a_scripted_merge_stays_where_torch_has_no_script_to_compare_it_with(monkeypatch, caplog):
    monkeypatch.setattr(utils, "_update_out_and_lse", _SHIPPED)
    monkeypatch.delattr(torch.jit, "script")
    _stays_and_the_log_says_so(caplog, _SHIPPED)


@needs_script
def test_a_yunchang_that_merges_plainly_is_left_alone(monkeypatch, caplog):
    def plain(out, lse, block_out, block_lse):
        return out, lse

    monkeypatch.setattr(utils, "_update_out_and_lse", plain)
    with caplog.at_level(logging.WARNING):
        assert ring_merge.bind_plain_merge() is True
    assert utils._update_out_and_lse is plain and not caplog.records


@needs_script
def test_every_binding_of_a_kernel_gets_it(monkeypatch):
    """base, the cuDNN ring, the Wan ring and Sol all build their callable here."""
    monkeypatch.setattr(utils, "_update_out_and_lse", _SHIPPED)
    base._make_usp_attention_callable(types.SimpleNamespace())
    assert utils._update_out_and_lse is ring_merge._update_out_and_lse


@pytest.fixture
def small_yunchang(monkeypatch, tmp_path):
    """Puts a yunchang with the given ring/utils.py in the place of the installed one, for one test."""
    def loaded():
        return [name for name in sys.modules if name.partition(".")[0] == "yunchang"]

    def put(ring_utils):
        for name in loaded():
            monkeypatch.delitem(sys.modules, name)
        ring = tmp_path / "yunchang" / "ring"
        ring.mkdir(parents=True)
        (ring.parent / "__init__.py").write_text("from .ring import utils\n", encoding="utf-8")
        (ring / "__init__.py").write_text("from . import utils\n", encoding="utf-8")
        (ring / "utils.py").write_text(ring_utils, encoding="utf-8")
        monkeypatch.syspath_prepend(tmp_path)

    yield put
    for name in loaded():
        del sys.modules[name]


_PLAIN = "def _update_out_and_lse(out, lse, block_out, block_lse):\n    return out, lse\n"


@pytest.mark.parametrize("ring_utils", [
    pytest.param("import torch\n\n\n" "@torch.jit.script\n" + _PLAIN, id="torch without script"),
    pytest.param("raise ImportError('no such library')\n", id="ImportError"),
    pytest.param("raise OSError('undefined symbol')\n", id="OSError"),
    pytest.param("raise RuntimeError('operator already registered')\n", id="RuntimeError"),
])
def test_a_yunchang_that_does_not_load_keeps_no_kernel_from_binding(
        monkeypatch, caplog, small_yunchang, ring_utils):
    monkeypatch.delattr(torch.jit, "script", raising=False)
    small_yunchang(ring_utils)
    with caplog.at_level(logging.WARNING):
        assert ring_merge.bind_plain_merge() is False
        assert callable(base._make_usp_attention_callable(types.SimpleNamespace()))
    assert not caplog.records


@pytest.mark.parametrize("gone", [("script",), ("script", "ScriptFunction")], ids=" and ".join)
def test_a_plain_merge_is_known_as_one_on_a_torch_without_script(monkeypatch, caplog, small_yunchang, gone):
    for name in gone:
        monkeypatch.delattr(torch.jit, name, raising=False)
    small_yunchang(_PLAIN)
    with caplog.at_level(logging.WARNING):
        assert ring_merge.bind_plain_merge() is True
    assert sys.modules["yunchang.ring.utils"]._update_out_and_lse.__module__ == "yunchang.ring.utils"
    assert not caplog.records
