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
import gc
import importlib

import pytest

import test_scale_rows_every_family as every_family
import test_scale_rows_families as families
from comfy_version_helpers import fail_if_supported
from scale_rows_combo_helpers import (
    COMBO_SPECS,
    distinct_spatial,
    distinct_tokens,
    make_two_flag_flux_mutant,
    verify_combination,
)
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
                fail_if_supported(modules[-1], class_name)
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


def _scoped_model_classes(model_base) -> dict[str, type]:
    """Every unique scoped diffusion model class discovered from ``comfy.model_base``."""
    found: dict[str, type] = {}
    for adapter, _name, base_class in every_family._accepted_bases(model_base):
        if every_family._role_of(adapter) is None:
            continue
        klass = every_family._model_class(base_class)
        if klass is not None:
            found.setdefault(klass.__name__, klass)
    return found


def test_every_scoped_class_has_a_combination_operand_runner():
    """Every scoped model class discovered from ComfyUI has a combination operand spec."""
    with families.real_comfy("scale-rows-combo-coverage", "comfy.model_base") as (_ops, model_base):
        discovered = _scoped_model_classes(model_base)
        assert set(discovered) == set(COMBO_SPECS), sorted(set(discovered) ^ set(COMBO_SPECS))


@pytest.mark.parametrize("class_name", sorted(COMBO_SPECS))
def test_every_buildable_flag_combination_traces_actual_operands(monkeypatch, class_name):
    """Every buildable flag combination exercises real entry, off-block, block, and final
    projections against a separate stock reference, or confirms its recorded unsupported reason."""
    with families.real_comfy(f"scale-rows-combos-{class_name}", "comfy.model_detection",
                             "comfy.model_base") as (ops, model_detection, model_base):
        discovered = _scoped_model_classes(model_base)
        if class_name not in discovered:
            fail_if_supported(model_base, f"a model built on {class_name}")
        klass = discovered[class_name]
        flags = every_family._detection_flags(model_detection)
        accepted = every_family._accepted(klass)
        supported, unsupported = 0, 0
        for idx, (outcome, label, config) in enumerate(every_family._layouts(klass, accepted, flags), start=1):
            status, _paths = verify_combination(monkeypatch, klass, outcome, label, config, ops)
            if status == "supported":
                supported += 1
            else:
                unsupported += 1
            if idx % 32 == 0:
                gc.collect()
        gc.collect()
        assert supported > 0, f"{class_name}: traced zero supported flag combinations"
        assert supported + unsupported > 0


@pytest.mark.parametrize("mode", ["truncate", "poison"])
def test_two_flag_coexistence_operand_mutant_fails(monkeypatch, mode):
    """A wrong operand introduced only when two flags coexist, under an unchanged Linear
    path name, escapes single-flag and name-only checks yet fails combination tracing."""
    import torch

    from dgx_monarch.adapters.flux_family import FLUX_SCALE_ROLES

    with families.real_comfy(f"scale-rows-mutant-{mode}", "comfy.model_detection",
                             "comfy.ldm.flux.model") as (ops, _model_detection, flux_model):
        mutant = make_two_flag_flux_mutant(flux_model.Flux, mode)
        base_cfg = dict(every_family.BASE["Flux"])
        # 8 image tokens (2 x 4 patches: 4 real rows per rank, peak on rank 1 index 3)
        # and 7 text tokens (4 local rows per rank: 3 real + 1 NaN pad on rank 1).
        # Identical local row counts bypass shape guards; only real-row maxima catch the fault.
        x = distinct_spatial((1, 16, 4, 8), seed=301, scale=0.3, last_peak=29.0)
        txt = distinct_tokens((1, 7, 64), seed=302, scale=0.3, last_row_peak=11.0)
        t, guid = torch.tensor([0.6]), torch.tensor([3.5])
        calls = [lambda m: m(x, t, txt, guidance=guid, transformer_options={})]

        # Defaults and each single flag alone remain healthy under the mutant.
        for label, extra in (
            ("defaults", {}),
            ("global_modulation=True", {"global_modulation": True}),
            ("txt_norm=True", {"txt_norm": True}),
        ):
            status, _paths = verify_combination(
                monkeypatch, mutant, "as built", label, {**base_cfg, **extra}, ops,
                calls_override=calls)
            assert status == "supported"

        both_cfg = {**base_cfg, "global_modulation": True, "txt_norm": True}
        # Name-only inspection still passes because the mutated Linear keeps its stock path name.
        with torch.device("meta"):
            meta_model = mutant(**both_cfg, device="meta", dtype=torch.float32,
                                operations=ops.disable_weight_init)
        assert not every_family._unlisted(meta_model, FLUX_SCALE_ROLES)

        # Combination operand tracing must fail when both flags coexist.
        with pytest.raises(AssertionError) as caught:
            verify_combination(
                monkeypatch, mutant, "as built", "global_modulation=True txt_norm=True",
                both_cfg, ops, calls_override=calls)
        if mode == "poison":
            assert "double_blocks.0.img_mlp.0 reduced a pad row into its scale" in str(caught.value)
        else:
            payload = caught.value.args[0]
            assert isinstance(payload, tuple) and len(payload) == 4, caught.value
            _rank, path, got_amax, want_amax = payload
            assert path == "double_blocks.0.txt_mlp.0" and got_amax < want_amax, payload
