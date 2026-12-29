"""Each family's stream rows reader against its real forward, at four ranks.

Auto at four Sparks folds a uly2 row's spare ranks into ring, which refuses a
padded stream (class K, ring_pad waiver), or, where a sharded stream pads and
the file's heads tile four, into pure Ulysses, which leaves the pad rows out
exactly (topology_fold.padded_ulysses_fold). The driver counts the streams
with ``adapters/stream_rows.READERS``. Each case here builds the family's real
ComfyUI model at toy size, hands it a conditioning entry through the model's
own ``extra_conds`` where the case has a model base, and runs the family's
sharded forward on four rank threads (pad_rows_comfy_helpers: the real
dispatch, with the all-to-all, the gather and the kernel stubbed, the pad
rows NaN). It holds three things on every case:

- the rows the reader counts are the rows the real forward hands
  ``shard_seq`` (every stream, ids and rope included, has one of them);
- pure Ulysses at four ranks returns stock's output, at every residue of each
  stream modulo four and with a stream shorter than four rows;
- the ring fold (uly2+ring2) refuses class K exactly where the reader says a
  stream pads, and runs where none does: the refusal auto's fold avoids
  comes from the forward, not from the reader.

The comfy-canary job runs this file against comfy master and the newest
release (``COMFYUI_DIR``).
"""
from __future__ import annotations

import importlib
import pkgutil
import threading
from types import SimpleNamespace

import pytest
import torch

import test_minimax_h3_image_comfy as hi
from comfy_version_helpers import H3_IMAGE_RELEASE, fail_if_supported, skip_or_fail
from dgx_monarch.adapters import base, stream_rows
from dgx_monarch.adapters.base import InjectionContext
from pad_rows_comfy_helpers import (
    assert_ring_pad_refusal,
    install,
    nan_pads,
    real_comfy,
    replicas,
    run_ranks,
    same,
)

WORLD = 4


@pytest.fixture(autouse=True)
def _restore_torch_threads():
    threads_before = torch.get_num_threads()
    try:
        yield
    finally:
        torch.set_num_threads(threads_before)


@pytest.fixture
def recorded(monkeypatch):
    """The length of every stream rank 0's forward hands ``shard_seq``."""
    import dgx_monarch.adapters as package
    from test_flux_pad_exclusion import _rank

    lengths: list[int] = []
    lock = threading.Lock()
    original = base.shard_seq

    def recording(t, dim=1, **kwargs):
        if t is not None and _rank() == 0:
            with lock:
                lengths.append(int(t.size(dim)))
        return original(t, dim, **kwargs)

    for info in pkgutil.iter_modules(package.__path__):
        module = importlib.import_module(f"dgx_monarch.adapters.{info.name}")
        if getattr(module, "shard_seq", None) is original:
            monkeypatch.setattr(module, "shard_seq", recording)
    return lengths


def _flux_patches(world, _ring_world):
    from dgx_monarch.adapters import chroma_text, flux_family
    from test_flux_pad_exclusion import _rank

    return ((flux_family, "sp_rank", _rank), (chroma_text, "sp_rank", _rank),
            (chroma_text, "sp_world", lambda: world))


def _no_patches(_world, _ring_world):
    return ()


def _ranks(monkeypatch, spec, *, ring_world=1):
    """``spec``'s sharded forward on four rank threads; ring_world 2 is the ring fold."""
    harness = install(monkeypatch, spec.kernel, ring_world=ring_world, world=WORLD)
    for module, name, value in spec.patches(WORLD, ring_world):
        if name is None:
            monkeypatch.setattr(module, value)  # a dotted path
        else:
            monkeypatch.setattr(module, name, value)
    attention = getattr(spec, "adapter_attention", None) or base.make_usp_attention("TORCH_FLASH")
    models = replicas(spec.build(), WORLD)
    for model in models:
        spec.adapter.inject_usp(model, InjectionContext(
            topology_sp=WORLD, usp_attention=attention, pure_ulysses=ring_world == 1))
    return run_ranks(harness, models, spec.call)


def _walked_heads(model):
    """The head counts the driver's header reader walks on this model (auto_streams)."""
    from dgx_monarch.adapters.ring_refusals import HEAD_ATTRIBUTES

    return {value for module in model.modules() for name in HEAD_ATTRIBUTES
            if isinstance(value := getattr(module, name, None), int)
            and not isinstance(value, bool) and value > 0}


# The ComfyUI classes each family's files load as (comfy.supported_models). A class's
# latent format turns the sampler's latent into the grid the driver hands the reader.
COMFY_CLASS = {"flux": ("Flux",), "flux2": ("Flux2",), "longcat": ("LongCatImage",),
               "chroma": ("Chroma", "ChromaRadiance"), "qwen_image": ("QwenImage",),
               "lens": ("Lens",), "mage_flow": ("MageFlow",), "krea2": ("Krea2",),
               "ernie": ("ErnieImage",), "flux3": ("Flux3",), "moss_image": ("MOSSImage",),
               "minimax_h3_image": ("MiniMaxH3Image",), "cogvideo": ("CogVideoX_T2V",),
               "wan": ("WAN21_T2V", "WAN22_T2V"), "kandinsky5": ("Kandinsky5", "Kandinsky5Image"),
               "anima": ("Anima",)}


def test_every_reader_has_its_comfy_class():
    assert set(COMFY_CLASS) == set(stream_rows.READERS)


def _driver_shapes(spec):
    """The grids the driver hands the reader for this latent, one per class the family's
    files load as: stock's fix on the class's real latent format
    (latent_scale.rendered_latent_shape), never the shape as built. A 2D format's
    sampler holds a one-frame latent without its frame axis; it runs no longer one."""
    import comfy.supported_models as supported

    from dgx_monarch.sampling_contract import fixed_latent_shape

    shapes = []
    for name in COMFY_CLASS[spec.family]:
        model_class = getattr(supported, name, None)
        if model_class is None:
            fail_if_supported(supported, f"comfy.supported_models.{name}")
        latent_format = model_class.latent_format()
        sampled = tuple(spec.shape)
        if latent_format.latent_dimensions == 2 and len(sampled) == 5:
            if sampled[2] != 1:
                continue
            sampled = sampled[:2] + sampled[3:]
        shapes.append(fixed_latent_shape(torch.ones(sampled), latent_format))
    assert shapes, f"no class of {COMFY_CLASS[spec.family]} samples the shape {tuple(spec.shape)}"
    return shapes


def _check(monkeypatch, recorded, spec):
    with torch.no_grad():
        stock = spec.call(spec.build())
    nan_pads(monkeypatch)
    kernel, seen_heads = spec.kernel, set()

    def counting(q, k, v, heads, *args, **kwargs):
        seen_heads.add(int(heads))
        return kernel(q, k, v, heads, *args, **kwargs)

    spec.kernel = counting
    outputs = _ranks(monkeypatch, spec)
    spec.kernel = kernel
    # Every head count a sharded attention ran with is one the header reader walks;
    # a family whose attention never reaches the stub kernel names its own count.
    seen_heads = seen_heads or {spec.heads}
    assert seen_heads <= _walked_heads(spec.build()), (seen_heads,)
    for output in outputs:
        assert same(output, stock)
    extras = stream_rows.normalized_extras(spec.family, spec.extras)
    counts = [stream_rows.READERS[spec.family](spec.config, shape, spec.text, extras)
              for shape in _driver_shapes(spec)]
    counted = counts[0]
    assert all(count == counted for count in counts), counts
    seen = set(recorded)
    if getattr(spec, "padded_index", False):
        # MiniMax-H3-Image shards a row index it pads to the multiple first.
        seen -= {-(-rows // WORLD) * WORLD for rows in counted if rows % WORLD}
    assert counted is not None and seen == set(counted), (recorded, counted)
    if any(rows % WORLD for rows in counted):
        with pytest.raises(base.UnsupportedModelError) as caught:
            _ranks(monkeypatch, spec, ring_world=2)
        getattr(spec, "ring_refusal", assert_ring_pad_refusal)(caught.value)
        for words in getattr(spec, "remedy_words", ()):
            assert words in str(caught.value), str(caught.value)
    else:
        _ranks(monkeypatch, spec, ring_world=2)
    return counted


# ---- Flux 1, Flux 2 and LongCat: a real model base from ComfyUI's own load, the
# text through its extra_conds; image tokens (references appended) and text apart
# in the double blocks, the joint stream in the single blocks.

def _flux_spec(comfy, family, hw, text_rows, refs=(), mask=False):
    import test_flux_views_comfy_exactness as fv
    from dgx_monarch.adapters.flux_family import Flux2Adapter, FluxAdapter, LongCatAdapter

    if family == "flux2":
        base_model, text_dim, channels, patch = fv._base(comfy), fv.TEXT_DIM, fv.CHANNELS, 1
        adapter, more = Flux2Adapter(), {}
    else:
        base_model, text_dim = fv._base_flux1(comfy, family)
        channels, patch = 16, 2
        adapter = LongCatAdapter() if family == "longcat" else FluxAdapter()
        more = {} if family == "longcat" else {"pooled_output": torch.randn(1, 32),
                                               "guidance": 3.5}
    generator = torch.Generator().manual_seed(3)
    cross_attn = torch.randn(1, text_rows, text_dim, generator=generator)
    references = [torch.randn(1, channels, *ref, generator=generator) for ref in refs]
    extras = {"reference_latents": references} if references else {}
    if mask:  # the keep-mask of ones an encoder ships for one prompt
        more = {**more, "attention_mask": torch.ones(1, text_rows, dtype=torch.long)}
    noise = torch.randn(1, channels, *hw, generator=generator)
    conds = base_model.extra_conds(noise=noise, device=torch.device("cpu"), cross_attn=cross_attn,
                                   **more, **extras)
    processed = {key: cond.process_cond(batch_size=1, device=torch.device("cpu")).cond
                 for key, cond in conds.items()}
    context = processed.pop("c_crossattn")
    assert "attention_mask" not in processed  # Flux's extra_conds drops a mask of ones
    # Flux 2's extra_conds pads a shorter text to 512 rows on the left; the others keep it.
    expected = max(text_rows, stream_rows.FLUX2_TEXT_ROWS) if family == "flux2" else text_rows
    assert tuple(context.shape[:2]) == (1, expected)
    timestep = torch.tensor([0.6])
    diffusion = base_model.diffusion_model
    tagged = {key: ((tuple(value.shape),) if torch.is_tensor(value) else None)
              for key, value in more.items()}
    if references:
        tagged["reference_latents"] = tuple(tuple(r.shape) for r in references)
    if mask:
        tagged[stream_rows.MASK_ALL_ONES] = ()
    return SimpleNamespace(
        family=family, config={"patch_size": patch}, shape=tuple(noise.shape), text=text_rows,
        extras=tagged, adapter=adapter, kernel=comfy.kernel, patches=_flux_patches,
        build=lambda: __import__("copy").deepcopy(diffusion),
        call=lambda m: m(noise, timestep, context, transformer_options={}, **processed))


# (latent grid, text rows, references): the image stream at residues 0..3 of four,
# the text at 1..3 and under four rows, a joint stream that divides while both
# halves pad, and references that change the image stream's residue.
FLUX_CASES = {
    "flux": [((6, 6), 5, ()), ((6, 8), 6, ()), ((4, 6), 7, ()), ((6, 6), 3, ()),
             ((8, 8), 8, ()), ((6, 6), 7, ((2, 2),)), ((4, 4), 2, ((2, 4), (2, 2))),
             ((6, 6), 6, ()),  # the joint stream three past a multiple of four
             ((5, 7), 6, ())],  # odd latent sides: stock pads them to the patch
    # Flux 2's text is 512 rows up to 512 (extra_conds), so its text residues sit above.
    "flux2": [((3, 3), 7, ()), ((3, 4), 513, ()), ((2, 3), 514, ()), ((3, 5), 515, ()),
              ((1, 3), 7, ()), ((4, 4), 516, ()), ((3, 3), 515, ((1, 2),))],
    "longcat": [((6, 6), 5, ()), ((6, 8), 6, ()), ((4, 6), 3, ()), ((8, 8), 4, ()),
                ((6, 6), 6, ()), ((6, 10), 7, ()), ((5, 7), 5, ())],
}
# The same families with the keep-mask of ones an encoder ships for one prompt.
FLUX_MASK_CASES = [("flux", ((6, 6), 7, ())), ("flux2", ((3, 3), 515, ())),
                   ("longcat", ((6, 6), 5, ()))]


@pytest.mark.parametrize("family,case,mask", [
    *((family, case, False) for family, cases in FLUX_CASES.items() for case in cases),
    *((family, case, True) for family, case in FLUX_MASK_CASES)])
def test_the_flux_family(monkeypatch, recorded, family, case, mask):
    import test_flux_views_comfy_exactness as fv

    hw, text_rows, refs = case
    with real_comfy("stream-rows-flux", "comfy.ldm.flux.model", "comfy.ldm.flux.math",
                    "comfy.sd", "comfy.quant_ops") as (ops, model, flux_math, sd, quant_ops):
        comfy = SimpleNamespace(ops=ops, model=model, sd=sd, kernel=flux_math.optimized_attention,
                                kitchen=quant_ops.ck)
        torch.set_num_threads(1)
        _check(monkeypatch, recorded, _flux_spec(comfy, family, hw, text_rows, refs, mask))
    assert fv.HEADS  # the toy's heads are not split by the stub fabric (pad_rows_comfy_helpers)


def _spec(family, adapter, model, kernel, call, shape, text, extras=None, config=None,
          patches=_no_patches):
    import copy

    return SimpleNamespace(family=family, config=config or {}, shape=tuple(shape), text=text,
                           extras=extras or {}, adapter=adapter, kernel=kernel, patches=patches,
                           build=lambda: copy.deepcopy(model), call=call, heads=None)


# ---- Chroma: Flux's blocks with an approximator; its model base inherits Flux's
# extra_conds (the text keeps its rows, held by the Flux cases above).
@pytest.mark.parametrize("hw,text_rows", [((6, 6), 5), ((6, 8), 6), ((4, 6), 7), ((6, 6), 3),
                                          ((8, 8), 8), ((2, 2), 6), ((6, 10), 4), ((5, 7), 6)])
def test_chroma(monkeypatch, recorded, hw, text_rows):
    import test_chroma_cfg_pad_forward as cc
    from dgx_monarch.adapters.flux_family import ChromaAdapter

    with real_comfy("stream-rows-chroma", "comfy.ldm.chroma.model", "comfy.ldm.flux.math",
                    "comfy.model_base") as (ops, chroma_model, flux_math, model_base):
        assert issubclass(model_base.Chroma, model_base.Flux)
        generator = torch.Generator().manual_seed(6)
        x = torch.randn(1, cc.RAW_CHANNELS, *hw, generator=generator)
        context = torch.randn(1, text_rows, cc.CONTEXT_DIM, generator=generator)
        t, guidance = torch.tensor([0.5]), torch.tensor([0.3])
        torch.set_num_threads(1)
        _check(monkeypatch, recorded, _spec(
            "chroma", ChromaAdapter(), cc._tiny_chroma((ops, chroma_model)),
            flux_math.optimized_attention, lambda m: m._forward(x, t, context, guidance, None, {}),
            x.shape, text_rows, config={"patch_size": cc.PATCH}, patches=_flux_patches))


# ---- Qwen-Image: image (references appended) and text apart in its dual-stream blocks.
@pytest.mark.parametrize("hw,text_rows,refs", [((6, 6), 5, ()), ((6, 8), 6, ()), ((4, 6), 7, ()),
                                               ((6, 6), 3, ()), ((8, 8), 8, ()),
                                               ((4, 4), 5, ((2, 2),)), ((2, 6), 4, ((2, 4), (2, 2))),
                                               ((6, 10), 4, ()), ((5, 7), 5, ())])
def test_qwen_image(monkeypatch, recorded, hw, text_rows, refs):
    from dgx_monarch.adapters import chroma_text, qwen_image
    from dgx_monarch.adapters.qwen_image import QwenImageAdapter
    from test_flux_pad_exclusion import _rank
    from test_scale_rows_families import _sdpa_kernel

    with real_comfy("stream-rows-qwen", "comfy.ldm.qwen_image.model") as (ops, qwen_model):
        torch.manual_seed(12)
        model = qwen_model.QwenImageTransformer2DModel(
            patch_size=2, in_channels=64, out_channels=16, num_layers=2,
            attention_head_dim=16, num_attention_heads=2, joint_attention_dim=12,
            pooled_projection_dim=8, axes_dims_rope=(4, 6, 6), dtype=torch.float32,
            device="cpu", operations=ops.disable_weight_init)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                parameter.copy_(torch.randn_like(parameter) * 0.1 + (1.0 if "norm" in name else 0.0))
        generator = torch.Generator().manual_seed(8)
        x = torch.randn(1, 16, 1, *hw, generator=generator)
        context = torch.randn(1, text_rows, 12, generator=generator)
        references = [torch.randn(1, 16, 1, *ref, generator=generator) for ref in refs]
        t = torch.tensor([0.5])
        more = {"ref_latents": references} if references else {}
        extras = {"reference_latents": tuple(tuple(r.shape) for r in references)} if refs else {}

        def patches(world, _ring_world):
            return ((qwen_image, "sp_rank", _rank), (chroma_text, "sp_rank", _rank),
                    (chroma_text, "sp_world", lambda: world))

        torch.set_num_threads(1)
        spec = _spec("qwen_image", QwenImageAdapter(), model, _sdpa_kernel,
                     lambda m: m._forward(x, t, context, transformer_options={}, **more),
                     x.shape, text_rows, extras, patches=patches)
        # The toy's two heads do not split four ways: the refusal names what runs.
        spec.remedy_words = ("This model's 2 attention heads do not split 4 ways",
                             "render on 2 machines with uly2", "topology 'single'")
        _check(monkeypatch, recorded, spec)


# ---- CogVideoX 1.5 (frames patched by two) and 1.0: the text and the video apart.
@pytest.mark.parametrize("variant,text_rows,latent", [
    ("1.5", 5, (3, 6, 6)), ("1.5", 6, (1, 6, 10)), ("1.5", 7, (3, 6, 10)), ("1.5", 3, (2, 4, 4)),
    ("1.5", 8, (4, 8, 8)), ("1.0", 5, (2, 6, 10)), ("1.0", 6, (1, 6, 10)), ("1.0", 4, (3, 6, 6)),
    ("1.5", 6, (1, 6, 6)), ("1.5", 5, (3, 5, 7))])
def test_cogvideo(monkeypatch, recorded, variant, text_rows, latent):
    import test_cogvideo_pad_exclusion as cv
    from dgx_monarch.adapters.cogvideo import CogVideoXAdapter

    with real_comfy("stream-rows-cogvideo", "comfy.ldm.cogvideo.model", "comfy.model_base") as (
            ops, cog, model_base):
        x, t, context = cv._inputs(text_rows, latent, 1)
        # CogVideoX keeps BaseModel's text cond, a CONDCrossAttn: its rows reach the
        # forward as given, and a pair of different rows may be repeated to a common
        # length when comfy batches it, so the driver counts only calls whose rows agree.
        base_model = model_base.CogVideoX.__new__(model_base.CogVideoX)
        for name, value in (("concat_cond", lambda **_k: None), ("encode_adm", lambda **_k: None),
                            ("diffusion_model", SimpleNamespace(ofs_proj_dim=None))):
            object.__setattr__(base_model, name, value)
        conds = base_model.extra_conds(cross_attn=context, noise=x)
        assert type(conds["c_crossattn"]).__name__ == "CONDCrossAttn"
        assert torch.equal(conds["c_crossattn"].cond, context)
        assert "cogvideo" in stream_rows.CROSS_ATTENTION_TEXT
        torch.set_num_threads(1)
        config = {"patch_size": 2, "patch_size_t": 2 if variant == "1.5" else None}
        _check(monkeypatch, recorded, _spec(
            "cogvideo", CogVideoXAdapter(), cv._toy((ops, cog), variant), cog.optimized_attention,
            lambda m: m._forward(x, t, context, transformer_options={}), x.shape, text_rows,
            config=config))


# ---- Wan 2.1 and 2.2 text to video: the patched video; the text is cross-attention.
@pytest.mark.parametrize("latent", [(3, 6, 10), (1, 6, 10), (3, 6, 6), (2, 6, 6), (1, 2, 2),
                                    (4, 8, 8), (1, 6, 14), (3, 5, 7)])
def test_wan(monkeypatch, recorded, latent):
    import test_wan_pad_exclusion as wp
    from dgx_monarch.adapters.wan_family import WanAdapter

    with real_comfy("stream-rows-wan", "comfy.ldm.wan.model",
                    "comfy.ldm.wan.model_wandancer") as modules:
        (x, t, context), _kwargs = wp._inputs("wan", latent, 1)

        def patches(_world, ring_world):
            return (("dgx_monarch.adapters.wan_variants._requested_ring_degree",
                     None, lambda: ring_world),)

        torch.set_num_threads(1)
        _check(monkeypatch, recorded, _spec(
            "wan", WanAdapter(), wp._model(modules, "wan"), modules[1].optimized_attention,
            lambda m: m._forward(x, t, context, transformer_options={}), x.shape, wp.TEXT_ROWS,
            config={"patch_size": (1, 2, 2)}, patches=patches))


# ---- Wan image to video: its start image and mask join the latent on the channel
# axis (the model base's concat), so the tagged keys add no row.
@pytest.mark.parametrize("latent", [(3, 6, 10), (2, 6, 6), (1, 2, 2)])
def test_wan_image_to_video(monkeypatch, recorded, latent):
    import test_wan_pad_exclusion as wp
    from dgx_monarch.adapters.wan_family import WanAdapter
    from pad_rows_comfy_helpers import fill_parameters

    with real_comfy("stream-rows-wan-i2v", "comfy.ldm.wan.model") as (ops, wan):
        model = wan.WanModel(model_type="i2v", **dict(
            wp.COMMON, in_dim=2 * wp.CHANNELS + 4, operations=ops.disable_weight_init))
        fill_parameters(model, seed=13)
        (noise, t, context), _kwargs = wp._inputs("wan", latent, 1)
        generator = torch.Generator().manual_seed(17)
        image = torch.randn(1, wp.CHANNELS, *latent, generator=generator)
        mask = torch.ones(1, 4, *latent)
        x = torch.cat((noise, image, mask), dim=1)  # what the model base hands the forward
        extras = {"concat_latent_image": ((1, wp.CHANNELS, *latent),),
                  "concat_mask": ((1, 4, *latent),)}

        def patches(_world, ring_world):
            return (("dgx_monarch.adapters.wan_variants._requested_ring_degree",
                     None, lambda: ring_world),)

        torch.set_num_threads(1)
        _check(monkeypatch, recorded, _spec(
            "wan", WanAdapter(), model, wan.optimized_attention,
            lambda m: m._forward(x, t, context, transformer_options={}), noise.shape,
            wp.TEXT_ROWS, extras, config={"patch_size": (1, 2, 2)}, patches=patches))


# ---- Kandinsky 5: the visual tokens; its text blocks run whole on every rank.
@pytest.mark.parametrize("latent", [(1, 6, 10), (1, 6, 6), (3, 6, 6), (1, 2, 6), (2, 8, 8),
                                    (1, 2, 2), (1, 6, 4)])
def test_kandinsky5(monkeypatch, recorded, latent):
    import test_kandinsky5_pad_exclusion as k5p
    from dgx_monarch.adapters.kandinsky5 import Kandinsky5Adapter

    with real_comfy("stream-rows-k5", "comfy.ldm.kandinsky5.model") as modules:
        inputs = k5p._inputs(latent, 1)
        # Its encoder ships a keep-mask, which its base hands the forward as a
        # keyword the forward never reads: a mask with gaps changes nothing.
        mask = torch.ones(1, k5p.TEXT_ROWS, dtype=torch.long)
        mask[0, -1] = 0
        torch.set_num_threads(1)
        _check(monkeypatch, recorded, _spec(
            "kandinsky5", Kandinsky5Adapter(), k5p._toy(modules), modules[1].optimized_attention,
            lambda m: m._forward(*inputs, transformer_options={}, attention_mask=mask),
            inputs[0].shape, k5p.TEXT_ROWS, {"attention_mask": (tuple(mask.shape),)}))


# ---- Anima: the patched height, the one axis its forward shards.
@pytest.mark.parametrize("latent", [(1, 8, 10), (1, 6, 10), (1, 10, 6), (2, 6, 10), (1, 2, 6),
                                    (1, 14, 6), (1, 4, 6), (1, 12, 6), (1, 5, 7)])
def test_anima(monkeypatch, recorded, latent):
    import test_anima_pad_exclusion as ap
    from dgx_monarch.adapters.anima import AnimaAdapter

    with real_comfy("stream-rows-anima", "comfy.ldm.cosmos.predict2") as modules:
        inputs = ap._inputs(latent, 1)
        torch.set_num_threads(1)
        _check(monkeypatch, recorded, _spec(
            "anima", AnimaAdapter(), ap._toy(modules), ap._kernel(modules[1]),
            lambda m: m._forward(*inputs, transformer_options={}), inputs[0].shape,
            ap.TEXT_ROWS, config={"patch_spatial": 2}))


def _text_patches(module):
    def patches(world, _ring_world):
        from dgx_monarch.adapters import chroma_text
        from test_flux_pad_exclusion import _rank

        return ((module, "sp_rank", _rank), (chroma_text, "sp_rank", _rank),
                (chroma_text, "sp_world", lambda: world))
    return patches


# ---- Lens: the image tokens (its latent packs the patch into channels) and the
# text apart; with no text mask every topology keeps every text row.
@pytest.mark.parametrize("grid,text_rows", [((2, 4), 5), ((3, 3), 6), ((3, 4), 7), ((1, 3), 3),
                                            ((4, 4), 8), ((2, 3), 4), ((3, 5), 4)])
@pytest.mark.parametrize("masked", ["none", "ones"])
def test_lens(monkeypatch, recorded, grid, text_rows, masked):
    """Lens's GPT-OSS encoder ships a keep-mask and its layer count with every
    prompt; a mask of ones trims no row on any topology."""
    import test_lens_comfy_exactness as ln
    from dgx_monarch.adapters import lens
    from dgx_monarch.adapters.lens import LensAdapter
    from test_scale_rows_families import _sdpa_kernel

    with real_comfy("stream-rows-lens", "comfy.ldm.lens.model") as (ops, lens_model):
        x, t, context, mask = ln._inputs(grid, text_rows, 1, masked)
        extras = {} if mask is None else {
            "attention_mask": (tuple(mask.shape),), stream_rows.MASK_ALL_ONES: (),
            "num_layers_stacked": None}
        torch.set_num_threads(1)
        spec = _spec("lens", LensAdapter(), ln._build(ops, lens_model), _sdpa_kernel,
                     lambda m: m._forward(x, t, context, attention_mask=mask), x.shape, text_rows,
                     extras, patches=_text_patches(lens))
        spec.heads = ln.HEADS  # its joint attention runs comfy's own SDPA, past the stub kernel
        _check(monkeypatch, recorded, spec)


# ---- Mage Flow: the image tokens (references appended) and the text apart.
@pytest.mark.parametrize("text_rows,grid,refs", [(5, (2, 4), ()), (6, (3, 3), ()), (7, (3, 4), ()),
                                                 (3, (2, 2), ()), (8, (4, 4), ()),
                                                 (4, (2, 4), ((2, 3),)),
                                                 (6, (3, 3), ((2, 3), (3, 3))), (4, (3, 5), ())])
def test_mage_flow(monkeypatch, recorded, text_rows, grid, refs):
    import test_mage_flow_stock_exact as mf
    from dgx_monarch.adapters import mage_flow
    from dgx_monarch.adapters.mage_flow import MageFlowAdapter
    from test_scale_rows_families import _sdpa_kernel

    with real_comfy("stream-rows-mage", "comfy.ldm.mage_flow.model") as (ops, mage):
        model = mf._build(mage, ops.disable_weight_init)
        fill = torch.Generator().manual_seed(20261006)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.copy_(0.1 * torch.randn(parameter.shape, generator=fill))
        generator = torch.Generator().manual_seed(text_rows * 10 + grid[0])
        x = torch.randn(1, 4, *grid, generator=generator)
        context = torch.randn(1, text_rows, 16, generator=generator)
        references = [torch.randn(1, 4, *ref, generator=generator) for ref in refs] or None
        t = torch.tensor([0.25])
        extras = {"reference_latents": tuple(tuple(r.shape) for r in references)} if refs else {}
        torch.set_num_threads(1)
        _check(monkeypatch, recorded, _spec(
            "mage_flow", MageFlowAdapter(), model, _sdpa_kernel,
            lambda m: m._forward(x, t, context, ref_latents=references), x.shape, text_rows,
            extras, patches=_text_patches(mage_flow)))


# ---- Krea2: its single-stream blocks attend [text, image], each sharded apart.
@pytest.mark.parametrize("text_rows,latent_hw", [(5, (4, 8)), (6, (6, 6)), (7, (6, 10)),
                                                 (3, (2, 2)), (8, (8, 8)), (4, (2, 6)), (4, (4, 6)),
                                                 (6, (5, 7))])
def test_krea2(monkeypatch, recorded, text_rows, latent_hw):
    import test_krea2_comfy_exactness as k2
    from dgx_monarch.adapters.krea2 import Krea2Adapter
    from test_scale_rows_families import _sdpa_kernel

    with real_comfy("stream-rows-krea2", "comfy.ldm.krea2.model") as modules:
        import comfy.supported_models as supported

        from dgx_monarch.sampling_contract import fixed_latent_shape

        x, t, context = k2._inputs(text_rows, latent_hw, 1)
        # Krea2's latent format is 3D: stock lifts the latent to one frame, and the
        # forward and the driver both see that grid.
        x = x.reshape(fixed_latent_shape(x, supported.Krea2.latent_format()))
        assert x.dim() == 5
        torch.set_num_threads(1)
        _check(monkeypatch, recorded, _spec(
            "krea2", Krea2Adapter(), k2._toy(modules), _sdpa_kernel,
            lambda m: m._forward(x, t, context, transformer_options={}), x.shape, text_rows))


# ---- Ernie-Image: one joint [image, text] stream; its model base keeps the text rows.
@pytest.mark.parametrize("grid,text_rows", [((3, 4), 5), ((3, 3), 5), ((3, 3), 6), ((2, 3), 5),
                                            ((1, 1), 2), ((4, 4), 4)])
def test_ernie(monkeypatch, recorded, grid, text_rows):
    import test_ernie_stock_equivalence as er
    from dgx_monarch.adapters.ernie import ErnieAdapter

    with real_comfy("stream-rows-ernie", "comfy.ldm.ernie.model") as modules:
        inputs = er._inputs(grid, text_rows, 1)
        torch.set_num_threads(1)
        _check(monkeypatch, recorded, _spec(
            "ernie", ErnieAdapter(), er._tiny_ernie(modules), modules[1].optimized_attention,
            lambda m: m(*inputs, transformer_options={}), inputs[0].shape, text_rows,
            config={"patch_size": 1}))


# ---- FLUX.3: the image alone, then [image, references, text].
@pytest.mark.parametrize("grid,refs,text_rows", [((4, 4), (), 81), ((5, 5), (), 80),
                                                 ((3, 3), (), 82), ((1, 1), (), 83),
                                                 ((4, 4), ((5, 6),), 8), ((3, 4), ((3, 3), (2, 4)), 6),
                                                 ((2, 2), (), 3), ((2, 3), (), 81), ((3, 5), (), 80),
                                                 ((4, 4), (), 8)])  # no stream pads
def test_flux3(monkeypatch, recorded, grid, refs, text_rows):
    import test_flux3_comfy_exactness as f3
    from dgx_monarch.adapters.flux3 import Flux3Adapter

    with real_comfy("stream-rows-flux3", "comfy.ldm.flux3.model") as (ops, flux3_model):
        inputs = f3._inputs(grid, refs, text_rows, 1)
        extras = {"reference_latents": tuple(tuple(r.shape) for r in inputs[3])} if refs else {}
        torch.set_num_threads(1)
        _check(monkeypatch, recorded, _spec(
            "flux3", Flux3Adapter(), f3._tiny(SimpleNamespace(ops=ops, model=flux3_model)),
            flux3_model.optimized_attention, lambda m: m(*inputs, transformer_options={}),
            inputs[0].shape, text_rows, extras))


# ---- MOSS-Image: one joint [image, text] stream.
@pytest.mark.parametrize("grid,text_rows", [((3, 4), 5), ((3, 3), 5), ((3, 3), 6), ((2, 3), 5),
                                            ((1, 1), 2), ((4, 4), 4)])
def test_moss_image(monkeypatch, recorded, grid, text_rows):
    import test_moss_image_comfy_exactness as mo
    from dgx_monarch.adapters.moss_image import MOSSImageAdapter

    with real_comfy("stream-rows-moss", "comfy.ldm.moss_image.model") as (ops, moss_model):
        inputs = mo._inputs(grid, text_rows)
        torch.set_num_threads(1)
        _check(monkeypatch, recorded, _spec(
            "moss_image", MOSSImageAdapter(), mo._tiny(SimpleNamespace(ops=ops, model=moss_model)),
            moss_model.optimized_attention, lambda m: m(*inputs, transformer_options={}),
            inputs[0].shape, text_rows))


def _physics_refusal(error):
    from dgx_monarch.refusal import RefusalClass, parse_refusal_tag

    tag = parse_refusal_tag(str(error))
    assert tag is not None and tag.refusal_class is RefusalClass.PHYSICS


# ---- MiniMax-H3-Image: one packed [text, frame] stream; its ring refuses class P.
@pytest.mark.parametrize("lat,text_rows", [((6, 6), 7), ((6, 6), 8), ((5, 7), 9), ((6, 4), 10),
                                           ((2, 2), 3), ((4, 4), 4), ((6, 6), 9), ((6, 6), 10),
                                           ((2, 2), 2)])
def test_minimax_h3_image(monkeypatch, recorded, lat, text_rows):
    from dgx_monarch.adapters import minimax_h3_image
    from dgx_monarch.adapters.minimax_h3_image import MiniMaxH3ImageAdapter

    with real_comfy("stream-rows-h3i", "comfy.ldm.minimax.model", "comfy.ldm.minimax.vae",
                    "comfy.model_base") as (ops, h3, vae, model_base):
        if not hasattr(h3, "MiniMaxH3ImageModel"):
            skip_or_fail(h3, "comfy.ldm.minimax.model.MiniMaxH3ImageModel", H3_IMAGE_RELEASE)
        comfy = SimpleNamespace(h3=h3, model_base=model_base, ops=ops, vae=vae)
        x, context = hi._inputs(lat, text=text_rows)
        run = {"sigma": 0.5, "table": hi.TABLES[sorted(hi.TABLES)[0]], "refs": [], "lat": lat}

        def patches(world, _ring_world):
            return ((minimax_h3_image, "sp_world", lambda: world),)

        spec = _spec("minimax_h3_image", MiniMaxH3ImageAdapter(), hi._tiny(comfy),
                     h3.optimized_attention, lambda m: hi._run(comfy, m, x, context, **run)[0],
                     x.shape, text_rows, patches=patches)
        spec.ring_refusal, spec.padded_index = _physics_refusal, True
        torch.set_num_threads(1)
        _check(monkeypatch, recorded, spec)


# ---- Qwen-Image 2.1 gathers the whole target K/V for its own attention, trimmed to
# the real rows, on any layout: its ring fold runs a padded target as stock does, so
# it needs no reader and keeps the route it has today.
@pytest.mark.parametrize("lat", [(3, 5), (3, 3), (1, 2)])
def test_qwen_image21_keeps_its_ring_fold(monkeypatch, recorded, lat):
    from dgx_monarch.adapters.qwen_image21 import QwenImage21Adapter

    assert "qwen_image21" not in stream_rows.READERS
    with real_comfy("stream-rows-q21", "comfy.ldm.qwen_image21.model") as (ops, q21):
        def build():
            torch.manual_seed(31)
            model = q21.QwenImage21Transformer2DModel(
                in_channels=64, out_channels=64, num_layers=2, attention_head_dim=6,
                num_attention_heads=2, context_in_dim=4, mlp_ratio=1, axes_dims_rope=(2, 2, 2),
                operations=ops.disable_weight_init)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.normal_(mean=0.0, std=0.05)
            model.reset_prefix_cache(False)
            return model

        generator = torch.Generator().manual_seed(9)
        x = torch.randn(1, 64, *lat, generator=generator)
        context = torch.randn(1, 5, 4, generator=generator)
        t = torch.tensor([0.4])

        def call(m):
            return m._forward(x, t, context, ref_latents=[], image_slots=[],
                              transformer_options={})

        spec = _spec("qwen_image21", QwenImage21Adapter(), build(), q21.optimized_attention, call,
                     x.shape, 5)
        spec.adapter_attention = SimpleNamespace(effective_kernel="TORCH_FLASH")
        with torch.no_grad():
            stock = call(build())
        nan_pads(monkeypatch)
        assert (lat[0] * lat[1]) % WORLD  # the target pads at four ranks
        for output in _ranks(monkeypatch, spec, ring_world=2):
            assert same(output, stock)
