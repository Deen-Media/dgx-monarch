"""A flag that builds another block Linear has its rows counted right, not only named.

tests/test_scale_rows_every_family.py holds every family's role table to every
layout ComfyUI's detection builds, by name: each block Linear has a role. A
name is no proof of the role. So each flag that builds a block Linear the
default layout lacks (Flux's gated MLP, FLUX.3's fused q/k/v, LTX's gated
attention, Qwen-Image 2.1's split MLP) runs here through its family's own
shared-scale test
(tests/test_scale_rows_families.py: every Linear wrapped as NVFP4, NaN pad
rows, two rank threads, every reduced amax against one GPU's) with the model
class building that layout. The model must hold the Linear the flag builds,
and the run must have quantized it on one GPU and on every rank.

MiniMax H3's compress gate is the other kind: stock builds the Linear and its
dense forward never calls it (a sparse attention patch would). Its cases run
the same way and hold the opposite: the Linear is there, and neither the
one-GPU forward nor a rank quantized it, so there is no count to get wrong. A
forward that starts calling it turns the case red.

The every-family walk refuses a flag that adds a block Linear and has no case
here named in ``NUMERIC``, so a flag new on ComfyUI master cannot join by
name alone.

The file skips where no ComfyUI is importable; the comfy-canary job runs it
against comfy master and the newest release.
"""
from __future__ import annotations

import contextlib
import importlib

import pytest

import test_scale_rows_families as families
from test_scale_rows_every_family import NUMERIC

# case: (model class, the flags forced on it, a Linear only that layout builds,
#        whether a forward calls that Linear, the run)
CASES = {
    "flux-gated-mlp": ("Flux", {"yak_mlp": True}, "double_blocks.0.img_mlp.gate_proj", True,
                       lambda monkeypatch: families.test_flux(monkeypatch, "flux", 6)),
    "flux3-fused-qkv": ("Flux3", {"fused_qkv": True}, "single_blocks.0.qkv", True,
                        # the odd grid pads the joint stream the fused projection reads
                        lambda monkeypatch: families.test_flux3(monkeypatch, "odd-grid")),
    "ltx-gated-attention": (
        "LTXAVModel", {"apply_gated_attention": True},
        "transformer_blocks.0.attn1.to_gate_logits", True,
        lambda monkeypatch: families.test_ltx(monkeypatch, (13, 6, 1, False))),
    "minimax-h3-compress-gate": (
        "MiniMaxH3Model", {"gate_compress": True}, "blocks.0.attn.to_gate_compress", False,
        lambda monkeypatch: families.test_minimax_h3(monkeypatch, (5, 7), 0)),
    "minimax-h3-image-compress-gate": (
        "MiniMaxH3ImageModel", {"gate_compress": True}, "blocks.0.attn.to_gate_compress", False,
        lambda monkeypatch: families.test_minimax_h3_image(monkeypatch, "odd-one-pad")),
    "qwen-image21-split-mlp": (
        "QwenImage21Transformer2DModel", {"fused_mlp": False},
        "transformer_blocks.0.img_mlp.gate_layer", True,
        lambda monkeypatch: families.test_qwen_image21(monkeypatch, (3, 5), 0)),
}


def _building(monkeypatch, class_name, flags, built_models):
    """Make the family test's ComfyUI build ``class_name`` with ``flags`` set."""
    real_comfy = families.real_comfy

    @contextlib.contextmanager
    def flagged(*args):
        with real_comfy(*args) as modules:
            owners = [module for module in modules if hasattr(module, class_name)]
            if not owners:
                pytest.skip(f"this ComfyUI has no {class_name}")
            stock = getattr(owners[0], class_name)

            def __init__(self, *positional, **keywords):
                stock.__init__(self, *positional, **{**keywords, **flags})
                built_models.append(self)

            layout = type(class_name, (stock,), {"__init__": __init__,
                                                  "__module__": stock.__module__})
            setattr(owners[0], class_name, layout)
            try:
                yield modules
            finally:
                setattr(owners[0], class_name, stock)

    monkeypatch.setattr(families, "real_comfy", flagged)


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_flag_built_block_linear_counts_what_one_gpu_counts(monkeypatch, case):
    class_name, flags, built, called, run = CASES[case]
    compare = families.assert_scales_match
    compared: list[int] = []
    models: list = []

    def match(stock, ranks, world, *rest, **named):
        seen = [{path for path, _amax in stock}]
        seen += [{path for path, _amax in ranks.get(rank, [])} for rank in range(world)]
        for index, paths in enumerate(seen):   # 0 is the one-GPU run, then each rank
            assert (built in paths) is called, (
                f"run {index}: {built}, the Linear {flags} builds, "
                f"{'was never quantized' if called else 'was quantized'}; {sorted(paths)}")
        compared.append(world)
        return compare(stock, ranks, world, *rest, **named)

    monkeypatch.setattr(families, "assert_scales_match", match)
    _building(monkeypatch, class_name, flags, models)
    run(monkeypatch)
    assert compared, "the family test compared nothing"
    assert models, f"the family test built no {class_name}"
    for model in models:   # the recorder has swapped each Linear for its NVFP4 stand-in
        assert hasattr(dict(model.named_modules()).get(built), "weight"), built


def test_every_flag_the_walk_wants_counted_has_a_case_that_runs_it():
    """``NUMERIC`` names, for each flag that builds a block Linear, the case of this file
    that counts its rows or shows no forward calls it, and every case is named there."""
    named = set()
    for (class_name, flag), where in sorted(NUMERIC.items()):
        file, _, test = where.partition("::")
        name, _, case = test.partition("[")
        module = importlib.import_module(file.removeprefix("tests/").removesuffix(".py"))
        assert module.__name__ == __name__ and callable(getattr(module, name, None)), where
        case_class, case_flags, *_rest = CASES[case.rstrip("]")]
        assert (case_class, list(case_flags)) == (class_name, [flag]), where
        named.add(case.rstrip("]"))
    assert named == set(CASES)
