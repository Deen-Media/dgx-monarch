"""Every sharded forward refuses a foreign attention override and the hooks its stock runs.

Under sequence parallelism the pack owns ComfyUI's ``optimized_attention_override``
key, so an override the pack did not install would be dropped unread: by
``usp_options``, which replaces it, or by a forward that calls its kernel
directly. And where a family's stock forward runs an attention hook on the
token rows a rank holds (Wan and its variants ``attn1_patch`` and ``attn2_patch``,
Qwen-Image and Mage-Flow ``attn1_patch``, Anima ``attn1_patch``, ``attn2_patch`` and ``mlp_patch``
through Cosmos's block, and Qwen-Image, Lens and Mage-Flow ``double_block`` after each
block), a hook not marked ``sequence_shard_local`` would read local rows as the whole
sequence. A patch that stock runs on the whole stream and the sharded forward leaves out
(Wan's and its variants' ``double_block``, Anima's ``post_input``) would have no effect.
Each forward refuses all three, class P, as its first act, on every rank alike since
every rank holds the same options.
"""
from __future__ import annotations

import sys
import types

import pytest

from dgx_monarch.adapters import attention_patches, pixeldit_comfy
from dgx_monarch.adapters.anima import AnimaAdapter
from dgx_monarch.adapters.base import (
    USP_ATTENTION_OVERRIDE_ATTR,
    InjectionContext,
    UnsupportedModelError,
    usp_options,
)
from dgx_monarch.adapters.ernie import ErnieAdapter
from dgx_monarch.adapters.kandinsky5 import Kandinsky5Adapter
from dgx_monarch.adapters.lens import LensAdapter
from dgx_monarch.adapters.mage_flow import MageFlowAdapter
from dgx_monarch.adapters.pixeldit_comfy import PixelDiTAdapter
from dgx_monarch.adapters.qwen_image import QwenImageAdapter
from dgx_monarch.adapters.wan_family import WanAdapter
from dgx_monarch.adapters.wan_variants import SCAILAdapter, WanDancerAdapter
from dgx_monarch.refusal import RefusalClass, parse_leading_refusal_tag


def _foreign(*_args, **_kwargs):
    return None


def _marked(capability=None):
    def hook(args):
        return args
    if capability:
        setattr(hook, attention_patches.ATTENTION_PATCH_CAPABILITIES_ATTR, frozenset({capability}))
    return hook


def _ours(*_args, **_kwargs):
    return None


setattr(_ours, USP_ATTENTION_OVERRIDE_ATTR, True)


def test_usp_options_refuses_an_override_it_would_replace_unread():
    with pytest.raises(UnsupportedModelError, match="optimized_attention_override") as caught:
        usp_options({"optimized_attention_override": _foreign}, object())
    assert parse_leading_refusal_tag(str(caught.value)).refusal_class is RefusalClass.PHYSICS
    for kept in ({}, {"optimized_attention_override": None},
                 {"optimized_attention_override": _ours}):
        options = usp_options(kept, object())
        assert getattr(options["optimized_attention_override"], USP_ATTENTION_OVERRIDE_ATTR)


def test_pixeldits_own_gather_override_carries_the_mark():
    options = pixeldit_comfy._stock_gather_options({}, ((0, 4),))
    assert getattr(options["optimized_attention_override"], USP_ATTENTION_OVERRIDE_ATTR) is True


# adapter, the method its injection binds, the fake model's fields (a count is an empty
# block list), how the forward is called with given options, and the hooks its stock
# forward runs on local rows.
FORWARDS = {
    # Stock's Wan block runs attn1_patch after self-attention and attn2_patch after
    # cross-attention (stock MultiTalk installs one), both on a rank's own rows.
    "wan": (WanAdapter, "forward_orig", {"blocks": 0},
            lambda f, o: f(None, None, None, transformer_options=o),
            ("attn1_patch", "attn2_patch")),
    "wan_scail": (SCAILAdapter, "forward_orig", {"blocks": 0},
                  lambda f, o: f(None, None, None, transformer_options=o),
                  ("attn1_patch", "attn2_patch")),
    "wan_dancer": (WanDancerAdapter, "forward_orig",
                   {"blocks": 0, "music_encoder": 0,
                    "music_injector": types.SimpleNamespace(injector=[])},
                   lambda f, o: f(None, None, None, transformer_options=o),
                   ("attn1_patch", "attn2_patch")),
    "qwen_image": (QwenImageAdapter, "_forward", {"transformer_blocks": 0},
                   lambda f, o: f(None, None, None, transformer_options=o),
                   ("attn1_patch", "double_block")),
    "lens": (LensAdapter, "_forward", {"transformer_blocks": 0},
             lambda f, o: f(None, None, None, transformer_options=o), ("double_block",)),
    "mage_flow": (MageFlowAdapter, "_forward", {"transformer_blocks": 0},
                  lambda f, o: f(None, None, None, transformer_options=o),
                  ("attn1_patch", "double_block")),
    "anima": (AnimaAdapter, "_forward", {"blocks": 0},
              lambda f, o: f(None, None, None, transformer_options=o),
              ("attn1_patch", "attn2_patch", "mlp_patch")),
    "kandinsky5": (Kandinsky5Adapter, "forward_orig", {"visual_transformer_blocks": 0},
                   lambda f, o: f(None, None, None, None, None, None, transformer_options=o), ()),
    "ernie": (ErnieAdapter, "forward", {"layers": 0},
              lambda f, o: f(None, None, None, transformer_options=o), ()),
    "pixeldit_comfy": (PixelDiTAdapter, "_forward", {"pixel_blocks": 0, "patch_blocks": 0},
                       lambda f, o: f(None, None, transformer_options=o), ()),
}


def _past_the_checks(monkeypatch, run, options, checked: tuple[str, ...]) -> None:
    """The forward's scope check reads ``options`` and returns, having asked about the
    hooks ``checked`` and no others, and the forward goes on.

    The claim is the check's own answer, taken where it is given. The forward then
    runs into the stand-in, which holds no model: what stops it there (a missing
    field, a None input, a failed import where no ComfyUI is installed) says nothing
    about the check, but a refusal of any kind fails the test. The real forwards
    run a marked hook to stock's output in tests/test_shard_local_hook_forwards.py.
    """
    answered: list[tuple[str, ...]] = []
    check = attention_patches.assert_usp_scope

    def spy(transformer_options, family, hook_names=()):
        assert transformer_options is options
        check(transformer_options, family, hook_names)
        answered.append(tuple(hook_names))   # it returned: nothing refused

    with monkeypatch.context() as patch:
        for module in {sys.modules[spec[0].__module__] for spec in FORWARDS.values()}:
            assert module.assert_usp_scope is check
            patch.setattr(module, "assert_usp_scope", spy)
        try:
            run(options)
        except UnsupportedModelError as refused:
            pytest.fail(f"refused after the scope check: {refused}")
        except Exception as stopped:  # the stand-in's own end; see the docstring
            assert answered, f"the forward stopped before its scope check: {stopped!r}"
    assert answered == [checked]


def _bound(name):
    adapter, method, lists, call, hooks = FORWARDS[name]
    dm = types.SimpleNamespace(**{key: [] if isinstance(value, int) else value
                                  for key, value in lists.items()})
    try:
        adapter().inject_usp(dm, InjectionContext(topology_sp=2, usp_attention=object()))
    except Exception as exc:  # pragma: no cover - names a fake that needs another field
        pytest.fail(f"{name} injection needs more of the model: {exc!r}")
    forward = getattr(dm, method)
    return (lambda options: call(forward, options)), hooks


@pytest.mark.parametrize("name", sorted(FORWARDS))
def test_a_foreign_override_refuses_before_the_forward_reads_anything(name):
    run, _hooks = _bound(name)
    with pytest.raises(UnsupportedModelError, match="optimized_attention_override") as caught:
        run({"optimized_attention_override": _foreign})
    assert parse_leading_refusal_tag(str(caught.value)).refusal_class is RefusalClass.PHYSICS


@pytest.mark.parametrize("name", sorted(name for name, spec in FORWARDS.items() if spec[4]))
def test_an_unmarked_hook_stock_runs_on_local_rows_refuses_first(monkeypatch, name):
    run, hooks = _bound(name)
    for hook in hooks:
        with pytest.raises(UnsupportedModelError, match="sequence_shard_local"):
            run({"patches": {hook: [_marked()]}})
        # A hook marked shard-local is not refused.
        _past_the_checks(monkeypatch, run, {"patches": {hook: [
            _marked(attention_patches.SEQUENCE_SHARD_LOCAL_CAPABILITY)]}}, hooks)


@pytest.mark.parametrize(("name", "hook"), [
    ("wan", "double_block"), ("wan_scail", "double_block"), ("wan_dancer", "double_block"),
    ("anima", "post_input")])
def test_a_patch_the_sharded_forward_leaves_out_refuses_whatever_it_declares(name, hook):
    run, _hooks = _bound(name)
    for capability in (None, attention_patches.SEQUENCE_SHARD_LOCAL_CAPABILITY):
        with pytest.raises(UnsupportedModelError, match=f"a '{hook}' patch works on the whole") as caught:
            run({"patches": {hook: [_marked(capability)]}})
        assert parse_leading_refusal_tag(str(caught.value)).refusal_class is RefusalClass.PHYSICS


@pytest.mark.parametrize("name", sorted(name for name, spec in FORWARDS.items() if not spec[4]))
def test_a_hook_stock_never_runs_is_not_refused(monkeypatch, name):
    """Kandinsky5's, Ernie's and PixelDiT's stock forwards run no attention hook, so one
    left in the options changes nothing and is not refused."""
    run, _hooks = _bound(name)
    _past_the_checks(monkeypatch, run, {"patches": {"attn1_patch": [_marked()]}}, ())
