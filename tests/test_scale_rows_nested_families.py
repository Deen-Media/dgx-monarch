"""Every family's forward, run once more inside one of its own block calls.

A patch or a wrapper that runs inside a block may run the whole model again.
The inner forward's entry layers (an input projection, a time or text
embedding, a final layer) read the whole, unsharded input, so under the shared
NVFP4 activation scale each counts every row, as in a forward nobody nests;
its block loop names its own rows; and the outer block finds its own rows
again afterwards (adapters/scale_rows.clear_at_model_entry).

Each case is a family's own shared-scale test (every Linear wrapped as NVFP4,
NaN pad rows, two or more rank threads), run with ``Reentered`` armed
(tests/pad_rows_comfy_helpers.py): on every rank the first block call under a
row scope first runs the model again, through ``model(...)`` and through the
method the family's test enters at. Every Linear call of both forwards must
reduce to the amax one GPU took, and the inner forward must have run a Linear
outside its block loops, so no case passes by never reaching an entry layer.
Every adapter module that opens a scope has a case.
tests/test_scale_rows_nested_forward.py holds the same case on a toy model
with no ComfyUI.
"""
from __future__ import annotations

import pytest

import test_anima_pad_exclusion as anima
import test_cogvideo_pad_exclusion as cogvideo
import test_kandinsky5_pad_exclusion as kandinsky5
import test_scale_rows_families as families
import test_wan_pad_exclusion as wan
from pad_rows_comfy_helpers import Reentered
from test_anima_pad_exclusion import comfy_cosmos  # noqa: F401  (a fixture the case asks for)
from test_cogvideo_pad_exclusion import comfy_cogvideo  # noqa: F401
from test_kandinsky5_pad_exclusion import comfy_kandinsky5  # noqa: F401
from test_scale_rows_coverage import SCALE_TESTS
from test_wan_pad_exclusion import comfy_wan  # noqa: F401


def _kandinsky5(monkeypatch, get):
    # Stock's forward builds its wrapper executor from a module its own file
    # does not import; a ComfyUI process has it loaded long before any forward.
    import importlib

    comfy = get("comfy_kandinsky5")
    importlib.import_module("comfy.patcher_extension")
    kandinsky5.test_the_shared_nvfp4_scale_counts_only_real_rows(monkeypatch, comfy, (3, 6, 10))


def _ltx(monkeypatch, _get):
    """LTXV's whole forward on nine video tokens, so the stream pads. The family's own
    scale test enters at the block loop, below the input, time and caption projections
    a nested forward must reach, so this case runs the model from its call."""
    import torch

    import test_ltx_comfy_exactness as lx
    from dgx_monarch.adapters import base
    from dgx_monarch.adapters.ltx import LTXAdapter
    from pad_rows_comfy_helpers import nan_pads, real_comfy, replicas, run_ranks

    with real_comfy("scale-ltx-nested", "comfy.ldm.lightricks.model",
                    "comfy.ldm.lightricks.av_model", "comfy.quant_ops") as modules:
        ops = modules[0]
        generator = torch.Generator().manual_seed(5)
        x = torch.randn(1, 8, 1, 3, 3, generator=generator)
        context = torch.randn(1, 5, 16, generator=generator)
        timestep = torch.tensor([0.5])

        def call(model):
            return model(x, timestep, context, None, transformer_options={
                "optimized_attention_override": lx._Attention(ops)})

        recorder, expected = families._whole(monkeypatch, lx._toy_ltxv(modules, True), call)
        nan_pads(monkeypatch)
        recorder.on_inject(monkeypatch, LTXAdapter)
        harness = lx._KernelHarness(families.WORLD, ops)
        lx._install_stubs(monkeypatch, harness)
        kernel = base.make_usp_attention("TORCH_FLASH")
        models = replicas(lx._toy_ltxv(modules, True))
        for model in models:
            LTXAdapter().inject_usp(model, base.InjectionContext(
                topology_sp=families.WORLD, usp_attention=kernel, pure_ulysses=True))
        run_ranks(harness, models, call)
        families.assert_scales_match(expected, recorder.take(), families.WORLD)


def _wan(kind, latent, per_frame, world):
    return lambda mp, get: wan._scale_run(mp, get("comfy_wan"), kind, latent, per_frame, world)


def _cogvideo(variant):
    return lambda mp, get: cogvideo.test_the_shared_nvfp4_scale_counts_only_real_rows(
        mp, get("comfy_cogvideo"), variant, 5, (1, 6, 10))


# case: (the adapter module whose scope it runs, the test module whose scale
# assertion it reaches, the run). Each picks a shape that pads, so a scope lost
# on the way out of the inner forward would let a NaN row into the outer one.
CASES = {
    "krea2": ("krea2.py", families, lambda mp, _get: families.test_krea2(mp, 5, (5, 6))),
    "ernie": ("ernie.py", families, lambda mp, _get: families.test_ernie(mp, (3, 3), 5)),
    "flux3": ("flux3.py", families, lambda mp, _get: families.test_flux3(mp, "one-ref")),
    "lens": ("lens.py", families, lambda mp, _get: families.test_lens(mp, (3, 3), 5)),
    "hunyuan-image": ("hunyuan.py", families, lambda mp, _get: families.test_hunyuan(
        mp, "image-odd-text-odd-image")),
    "hunyuan-video": ("hunyuan.py", families, lambda mp, _get: families.test_hunyuan(
        mp, "video-vision-odd-text")),
    "boogu": ("boogu.py", families, lambda mp, _get: families.test_boogu(mp, 5, (3, 3), (1, 2))),
    "qwen-image-2.1": ("qwen_image21.py", families, lambda mp, _get: families.test_qwen_image21(
        mp, (3, 3), 1)),
    "minimax-h3": ("minimax_h3.py", families, lambda mp, _get: families.test_minimax_h3(
        mp, (5, 7), 0)),
    "minimax-h3-image": ("minimax_h3_image.py", families,
                         lambda mp, _get: families.test_minimax_h3_image(mp, "odd-one-pad")),
    "flux": ("flux_family.py", families, lambda mp, _get: families.test_flux(mp, "flux", 6)),
    "flux2": ("flux_family.py", families, lambda mp, _get: families.test_flux(mp, "flux2", 6)),
    "chroma": ("flux_family.py", families, lambda mp, _get: families.test_chroma(mp, (6, 6), 7)),
    "qwen-image": ("qwen_image.py", families, lambda mp, _get: families.test_qwen_image(
        mp, (6, 6), 7)),
    "ltx": ("ltx.py", families, _ltx),
    "ideogram4": ("pixeldit.py", families, lambda mp, _get: families.test_ideogram4(
        mp, 5, (3, 3))),
    "anima": ("anima.py", anima,
              lambda mp, get: anima.test_the_shared_nvfp4_scale_counts_only_real_rows(
                  mp, get("comfy_cosmos"), (1, 6, 10))),
    "cogvideox-1.5": ("cogvideo.py", cogvideo, _cogvideo("1.5")),
    "cogvideox-1.0": ("cogvideo.py", cogvideo, _cogvideo("1.0")),
    "kandinsky5": ("kandinsky5.py", kandinsky5, _kandinsky5),
    "wan": ("wan_family.py", wan, _wan("wan", (3, 6, 10), False, 2)),
    "wan-per-frame-rows": ("wan_family.py", wan, _wan("wan", (3, 6, 10), True, 2)),
    # SCAIL, SCAIL 2 and WanDancer scope through wan_family.named_pads.
    "scail": ("wan_family.py", wan, _wan("scail", (3, 8, 12), False, 4)),
    "scail2": ("wan_family.py", wan, _wan("scail2", (1, 12, 12), False, 2)),
    "wan-dancer": ("wan_family.py", wan, _wan("wan_dancer", (1, 8, 8), False, 3)),
}


def test_every_adapter_module_that_opens_a_scope_has_a_nested_case():
    assert {module for module, _tests, _run in CASES.values()} == set(SCALE_TESTS)


@pytest.mark.parametrize("how", ["call", "entry"])
@pytest.mark.parametrize("family", sorted(CASES))
def test_a_forward_reentered_inside_a_block_counts_what_one_gpu_counts(
    monkeypatch, request, family, how
):
    _module, tests, run = CASES[family]
    nested = Reentered(monkeypatch, how)
    request.addfinalizer(nested.close)
    compared = []
    original = tests.assert_scales_match

    def both_forwards(stock, ranks, world, stock_only=frozenset()):
        original(nested.expected(stock, world), ranks, world, stock_only)
        compared.append(world)

    monkeypatch.setattr(tests, "assert_scales_match", both_forwards)
    run(monkeypatch, request.getfixturevalue)
    assert compared, "the family's test compared no scales"
    if how == "call":
        assert nested.through <= {"forward", "_forward"}, nested.through
