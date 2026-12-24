"""Ideogram 4's sharded forward follows the construction the installed ComfyUI has.

ComfyUI 7f20a415 (0.48.0) rebuilt Ideogram 4's packed stream. The adapter
reads the form from the module constant only that construction defines
(comfy_forward_contracts.STOCK_FORMS): ``LLM_TOKEN_INDICATOR`` before it,
``ASSISTANT_PROMPT_TOKENS`` from it. A tree with neither or both is one this
build does not know, and the forward refuses class P at its first line, before
any projection or collective. tests/test_ideogram4_stock_equivalence.py proves
each form against the tree's own forward; the canary's manifest step requires
the selected form whole (tests/test_comfy_surface.py).
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from dgx_monarch.adapters import base
from dgx_monarch.adapters.base import InjectionContext
from dgx_monarch.adapters.pixeldit import Ideogram4Adapter, ideogram4_form
from dgx_monarch.refusal import RefusalClass, parse_refusal_tag

UNKNOWN = [SimpleNamespace(), SimpleNamespace(LLM_TOKEN_INDICATOR=3, ASSISTANT_PROMPT_TOKENS=3)]


def test_the_marker_names_the_form():
    assert ideogram4_form(SimpleNamespace(LLM_TOKEN_INDICATOR=3, OUTPUT_IMAGE_INDICATOR=2)) == "indicator"
    assert ideogram4_form(SimpleNamespace(ASSISTANT_PROMPT_TOKENS=3, IMAGE_POSITION_OFFSET=65536)) == "parts"


@pytest.mark.parametrize("module", UNKNOWN, ids=["neither", "both"])
def test_an_unknown_form_refuses_class_p(module):
    with pytest.raises(base.UnsupportedModelError) as caught:
        ideogram4_form(module)
    tag = parse_refusal_tag(str(caught.value))
    assert tag is not None and tag.refusal_class is RefusalClass.PHYSICS
    assert "form this build does not know" in str(caught.value)
    assert "then restart ComfyUI (its next load or render starts new Workers)" in str(caught.value)


class _Untouched:
    """A model whose every read fails the test: the refusal comes first."""

    def __getattr__(self, name):
        raise AssertionError(f"the forward read {name} before it refused")


@pytest.mark.parametrize("module", UNKNOWN, ids=["neither", "both"])
def test_the_bound_forward_refuses_before_it_reads_the_model(monkeypatch, module):
    stub = types.ModuleType("comfy.ldm.ideogram4.model")
    stub.__dict__.update(vars(module))
    comfy, ldm, package = (types.ModuleType(name) for name in
                           ("comfy", "comfy.ldm", "comfy.ldm.ideogram4"))
    comfy.ldm, ldm.ideogram4, package.model = ldm, package, stub
    for name, value in (("comfy", comfy), ("comfy.ldm", ldm),
                        ("comfy.ldm.ideogram4", package), ("comfy.ldm.ideogram4.model", stub)):
        monkeypatch.setitem(sys.modules, name, value)
    model = type("Model", (), {"layers": ()})()
    Ideogram4Adapter().inject_usp(model, InjectionContext(
        topology_sp=2, usp_attention=lambda *args, **kwargs: None, pure_ulysses=True))
    forward = model._forward
    model.__class__ = _Untouched
    with pytest.raises(base.UnsupportedModelError) as caught:
        forward(object(), object(), None)
    assert parse_refusal_tag(str(caught.value)).refusal_class is RefusalClass.PHYSICS
