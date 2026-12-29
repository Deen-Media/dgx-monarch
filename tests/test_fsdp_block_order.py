"""The FSDP wrap order is the order each forward runs its block lists.

At ``fsdp_prefetch_depth`` 2 or more each wrapped block prefetches the next
blocks in wrap order, so a list wrapped after one the forward runs later would
have the last block of the late stage gather blocks that already ran, and hold
them whole until their next forward (adapters/fsdp_blocks.py). The first tests
hold the prefetch chain on stand-ins. The rest build each stock model class
that holds two or more of the lists, at toy size on the CPU, run its own
forward with a hook on every block, and hold the order the lists ran in to
the wrap order; they skip where no ComfyUI is importable (the comfy-canary job
runs them against comfy master and the newest release).
"""
from __future__ import annotations

import pytest
import torch

from dgx_monarch.adapters.fsdp_blocks import BLOCK_LIST_ATTRS, CONDITIONAL_LISTS, forward_prefetch
from dgx_monarch.adapters.fsdp_islands import resolve_module_path


def _named(**lists: int) -> list[tuple[str, object]]:
    """``(list name, block)`` stand-ins in wrap order."""
    return [(name, f"{name}[{index}]") for name in BLOCK_LIST_ATTRS if name in lists
            for index in range(lists[name])]


def test_depth_one_names_nothing_and_depth_two_names_the_next_two():
    named = _named(context_refiner=1, noise_refiner=1, layers=3)
    assert all(ahead == [] for ahead in forward_prefetch(named, 1).values())
    ahead = forward_prefetch(named, 2)
    blocks = [block for _name, block in named]
    assert [ahead[id(block)] for block in blocks] == [
        ["noise_refiner[0]", "layers[0]"], ["layers[0]", "layers[1]"],
        ["layers[1]", "layers[2]"], ["layers[2]"], []]


def test_a_list_only_some_renders_run_neither_prefetches_nor_is_prefetched():
    """Omnigen2's and Boogu's reference refiner runs only with reference images: a
    render without them never gathers it, and one with them gathers it on its own."""
    named = _named(context_refiner=1, noise_refiner=1, ref_image_refiner=2, layers=2)
    ahead = forward_prefetch(named, 2)
    by_block = {block: ahead[id(block)] for _name, block in named}
    assert by_block["noise_refiner[0]"] == ["layers[0]", "layers[1]"]
    assert by_block["ref_image_refiner[0]"] == by_block["ref_image_refiner[1]"] == []
    assert not any(block.startswith("ref_image_refiner") for listed in ahead.values()
                   for block in listed)
    assert CONDITIONAL_LISTS == {"ref_image_refiner"}


# --- Each stock class with two or more lists, against its own forward ------------------


def _ran(model, run) -> list[str]:
    """The block lists in the order the forward entered them, one entry per stretch."""
    seen: list[str] = []
    handles = []
    for name in BLOCK_LIST_ATTRS:
        blocks = resolve_module_path(model, name)
        for block in blocks if blocks is not None else ():
            def hook(_module, _args, name=name):
                if not seen or seen[-1] != name:
                    seen.append(name)
            handles.append(block.register_forward_pre_hook(hook))
    try:
        with torch.no_grad():
            run()
    finally:
        for handle in handles:
            handle.remove()
    return seen


def _assert_wrap_order(model, ran: list[str], *, skipped: tuple[str, ...] = ()) -> None:
    held = [name for name in BLOCK_LIST_ATTRS if resolve_module_path(model, name) is not None]
    assert len(held) >= 2, held
    assert len(ran) == len(set(ran)), f"a list ran in two stretches: {ran}"
    assert ran == [name for name in held if name in ran], f"wrap order {held}, forward ran {ran}"
    assert set(held) - set(ran) == set(skipped), (held, ran)


def _fill(model, seed=0):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            centre = 1.0 if "norm" in name else 0.0
            parameter.copy_(0.1 * torch.randn(parameter.shape, generator=generator) + centre)
    return model.requires_grad_(False)


@pytest.fixture(scope="module")
def comfy():
    from real_comfy_helpers import real_comfy

    with real_comfy("fsdp-block-order", "comfy.ldm.lumina.model", "comfy.ldm.kandinsky5.model",
                    "comfy.ldm.omnigen.omnigen2", "comfy.ldm.boogu.model",
                    "comfy.ldm.flux3.model", "comfy.ldm.pixeldit.model", "comfy.ldm.flux.model",
                    "comfy.ldm.chroma.model", "comfy.ldm.chroma_radiance.model",
                    "comfy.ldm.hunyuan_video.model") as modules:
        ops, lumina, k5, omnigen2, boogu, flux3, pixeldit, flux, chroma, radiance, hunyuan = modules
        yield {"ops": ops.disable_weight_init, "lumina": lumina, "k5": k5, "omnigen2": omnigen2,
               "boogu": boogu, "flux3": flux3, "pixeldit": pixeldit, "flux": flux,
               "chroma": chroma, "radiance": radiance, "hunyuan": hunyuan}


def test_zimage_runs_its_refiners_then_its_layers(comfy):
    model = _fill(comfy["lumina"].NextDiT(
        patch_size=2, in_channels=4, dim=32, n_layers=1, n_refiner_layers=1, n_heads=2,
        n_kv_heads=2, multiple_of=16, ffn_dim_multiplier=1.0, qk_norm=True, cap_feat_dim=12,
        axes_dims=(4, 6, 6), axes_lens=(64, 32, 32), dtype=torch.float32, device="cpu",
        operations=comfy["ops"]))
    x, context = torch.randn(1, 4, 4, 6), torch.randn(1, 5, 12)
    ran = _ran(model, lambda: type(model)._forward(model, x, torch.tensor([0.5]), context, 5,
                                                   transformer_options={}))
    _assert_wrap_order(model, ran)


def test_kandinsky5_runs_its_text_blocks_then_its_visual_blocks(comfy):
    model = _fill(comfy["k5"].Kandinsky5(
        in_visual_dim=4, out_visual_dim=4, in_text_dim=12, in_text_dim2=10, time_dim=16,
        model_dim=32, ff_dim=64, visual_embed_dim=16, patch_size=(1, 2, 2), num_text_blocks=1,
        num_visual_blocks=2, axes_dims=(4, 6, 6), dtype=torch.float32, device="cpu",
        operations=comfy["ops"]))
    x, context, pooled = torch.randn(1, 4, 2, 4, 6), torch.randn(1, 5, 12), torch.randn(1, 10)
    ran = _ran(model, lambda: type(model)._forward(model, x, torch.tensor([0.5]), context, pooled,
                                                   transformer_options={}))
    _assert_wrap_order(model, ran)


def _omnigen_inputs(channels, features):
    generator = torch.Generator().manual_seed(3)
    return (torch.randn(1, channels, 4, 4, generator=generator), torch.rand(1, generator=generator),
            torch.randn(1, 5, features, generator=generator),
            [torch.randn(1, channels, 2, 4, generator=generator)])


@pytest.mark.parametrize("refs", [True, False], ids=["with-references", "without"])
def test_omnigen2_runs_its_refiners_then_its_layers(comfy, refs):
    model = _fill(comfy["omnigen2"].OmniGen2Transformer2DModel(
        patch_size=2, in_channels=4, hidden_size=32, num_layers=1, num_refiner_layers=1,
        num_attention_heads=2, num_kv_heads=2, multiple_of=16, axes_dim_rope=(4, 6, 6),
        axes_lens=(64, 64, 64), text_feat_dim=12, dtype=torch.float32, device="cpu",
        operations=comfy["ops"]))
    x, t, context, ref_latents = _omnigen_inputs(4, 12)
    ran = _ran(model, lambda: model.forward(x, t, context, 5, ref_latents=ref_latents if refs else None,
                                            transformer_options={}))
    _assert_wrap_order(model, ran, skipped=() if refs else ("ref_image_refiner",))


@pytest.mark.parametrize("refs", [True, False], ids=["with-references", "without"])
def test_boogu_runs_its_refiners_then_its_double_and_single_stream_layers(comfy, refs):
    model = _fill(comfy["boogu"].BooguTransformer2DModel(
        patch_size=2, in_channels=4, hidden_size=32, num_layers=2, num_double_stream_layers=2,
        num_refiner_layers=1, num_attention_heads=4, num_kv_heads=2, multiple_of=16,
        axes_dim_rope=(2, 2, 4), axes_lens=(64, 64, 64), instruction_feat_dim=16,
        timestep_scale=1000.0, dtype=torch.float32, device="cpu", operations=comfy["ops"]))
    x, t, context, ref_latents = _omnigen_inputs(4, 16)
    ran = _ran(model, lambda: model.forward(x, t, context, 5, ref_latents=ref_latents if refs else None,
                                            transformer_options={}))
    _assert_wrap_order(model, ran, skipped=() if refs else ("ref_image_refiner",))


def test_flux3_runs_its_image_blocks_then_its_single_blocks(comfy):
    model = _fill(comfy["flux3"].Flux3(
        hidden_size=256, num_heads=2, depth=1, depth_single_blocks=2, dtype=torch.float32,
        device="cpu", operations=comfy["ops"]))
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(1, 128, 2, 2, generator=generator)
    context = torch.randn(1, 4, 20480, generator=generator) * 0.1
    ran = _ran(model, lambda: model(x, torch.tensor([0.5]), context, None, transformer_options={}))
    _assert_wrap_order(model, ran)


def test_pixeldit_runs_its_patch_stage_then_its_pixel_stage(comfy):
    """PixelDiT's forward runs both stages in one function: its patch blocks come first."""
    model = _fill(comfy["pixeldit"].PixDiT_T2I(
        in_channels=3, num_groups=2, hidden_size=32, pixel_hidden_size=8,
        pixel_attn_hidden_size=32, pixel_num_groups=2, patch_depth=2, pixel_depth=2,
        patch_size=4, txt_embed_dim=12, txt_max_length=8, dtype=torch.float32, device="cpu",
        operations=comfy["ops"]))
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(1, 3, 8, 8, generator=generator)
    context = torch.randn(1, 5, 12, generator=generator)
    ran = _ran(model, lambda: type(model)._forward(model, x, torch.tensor([500.0]), context,
                                                   transformer_options={}))
    assert ran == ["patch_blocks", "pixel_blocks"]
    _assert_wrap_order(model, ran)


_FLUX_SHAPE = {"context_in_dim": 12, "hidden_size": 16, "mlp_ratio": 2.0, "num_heads": 2, "depth": 2,
               "depth_single_blocks": 2, "axes_dim": [2, 2, 4], "theta": 10000, "qkv_bias": True}


def test_flux_runs_its_double_blocks_then_its_single_blocks(comfy):
    model = _fill(comfy["flux"].Flux(
        **_FLUX_SHAPE, in_channels=4, out_channels=4, vec_in_dim=10, patch_size=2,
        guidance_embed=False, txt_ids_dims=[], dtype=torch.float32, device="cpu",
        operations=comfy["ops"]))
    x, context, pooled = torch.randn(1, 4, 4, 6), torch.randn(1, 5, 12), torch.randn(1, 10)
    ran = _ran(model, lambda: type(model)._forward(model, x, torch.tensor([0.5]), context, pooled,
                                                   transformer_options={}))
    assert ran == ["double_blocks", "single_blocks"]
    _assert_wrap_order(model, ran)


@pytest.mark.parametrize("pixel_space", [False, True], ids=["chroma", "radiance"])
def test_chroma_runs_its_double_blocks_then_its_single_blocks(comfy, pixel_space):
    shape = dict(_FLUX_SHAPE, patch_size=2, vec_in_dim=None, txt_ids_dims=[], in_dim=64,
                 out_dim=16, hidden_dim=32, n_layers=1, dtype=torch.float32, device="cpu",
                 operations=comfy["ops"])
    if pixel_space:
        model = comfy["radiance"].ChromaRadiance(
            **shape, in_channels=3, out_channels=3, nerf_hidden_size=8, nerf_mlp_ratio=2,
            nerf_depth=1, nerf_max_freqs=2, nerf_tile_size=0, nerf_final_head_type="conv",
            nerf_embedder_dtype=None, use_x0=False, use_sequential_txt_ids=False)
    else:
        model = comfy["chroma"].Chroma(**shape, in_channels=16, out_channels=16)
    _fill(model)
    x, context = torch.randn(1, 3 if pixel_space else 4, 4, 6), torch.randn(1, 5, 12)
    ran = _ran(model, lambda: type(model)._forward(model, x, torch.tensor([0.5]), context,
                                                   torch.tensor([0.0]), transformer_options={}))
    assert ran == ["double_blocks", "single_blocks"]
    _assert_wrap_order(model, ran)


def test_hunyuan_runs_its_double_blocks_then_its_single_blocks(comfy):
    model = _fill(comfy["hunyuan"].HunyuanVideo(
        **_FLUX_SHAPE, in_channels=4, out_channels=4, vec_in_dim=None, patch_size=[1, 2, 2],
        guidance_embed=False, byt5=False, meanflow=False, use_cond_type_embedding=False,
        vision_in_dim=None, meanflow_sum=False, dtype=torch.float32, device="cpu",
        operations=comfy["ops"]))
    x, context = torch.randn(1, 4, 2, 4, 6), torch.randn(1, 5, 12)
    ran = _ran(model, lambda: type(model)._forward(model, x, torch.tensor([0.5]), context,
                                                   transformer_options={}))
    assert ran == ["double_blocks", "single_blocks"]
    _assert_wrap_order(model, ran)
