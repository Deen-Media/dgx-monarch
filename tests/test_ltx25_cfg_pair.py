"""The loader's LTX price counts two clips where one model call holds the prompt and the negative.

ComfyUI joins the two in one call at any CFG but 1.0, and every rank then holds both clips.
tests/test_ltx_comfy_exactness.py runs ComfyUI's own nodes, sampler and LTX 2.3 model over the
graphs priced here. A graph that does not show the pair stays at one clip, and a refusal says
so: a render that fits must not be refused for a guess.

CPU only, no ComfyUI.
"""
from __future__ import annotations

import pytest

import test_ltx25_activation_preflight as rig
import test_ltx25_noise_mask as masks
from dgx_monarch import ltx25_activation
from dgx_monarch.ltx25_calibration import LTX_SHARED_RENDER_BYTES
from dgx_monarch.nodes import loader_graph, loader_preflight

_clean_module_state, artifacts, loader_rig, files = (
    rig._clean_module_state, rig.artifacts, rig.loader_rig, masks.files)

CLIP, ROWS = masks.CLIP, masks.ROWS
AV = {**masks.LTXV, **masks.AUDIO}          # the header of LTX 2.3 and 2.5
UNREAD = "sampler(s) are priced at one clip"
TWICE = "every rank holds the clip twice"


@pytest.fixture(autouse=True)
def checkpoints(files):
    masks._file(files / "diffusion_models", "ltx23.safetensors", AV)
    masks._file(files / "diffusion_models", "ltxv.safetensors", masks.LTXV)


def _graph(*nodes, cfg=3.0, canvas=CLIP, latent="10", dit="ltx23.safetensors", sampler_name="euler",
           text="a heron lands on a pier", negative="blurry", batch=1, **changed) -> dict:
    """A video-only render as the shipped text-to-video template wires it, in API format.

    ``changed`` replaces inputs by ``node__input``; a None there drops the input."""
    width, height, length = canvas
    graph = {
        "2": ("DGXMonarchUNETLoader", {"unet_name": dit, "weight_dtype": "default"}),
        "3": ("DGXMonarchLoraLoader", {"model": ["2", 0], "lora_name": "style.safetensors"}),
        "4": ("DualCLIPLoader", {"clip_name1": "te", "clip_name2": "proj", "type": "ltxv"}),
        "5": ("CLIPTextEncode", {"text": text, "clip": ["4", 0]}),
        "6": ("CLIPTextEncode", {"text": negative, "clip": ["4", 0]}),
        "7": ("LTXVConditioning", {"positive": ["5", 0], "negative": ["6", 0], "frame_rate": 24.0}),
        "10": ("EmptyLTXVLatentVideo", {"width": width, "height": height, "length": length, "batch_size": batch}),
        "14": ("KSamplerSelect", {"sampler_name": sampler_name}),
        "15": ("DGXMonarchCFGGuider", {"model": ["3", 0], "positive": ["7", 0], "negative": ["7", 1], "cfg": cfg}),
        "20": ("DGXMonarchSamplerCustom", {"guider": ["15", 0], "sampler": ["14", 0], "latent_image": [latent, 0]}),
    }
    graph.update({key: (kind, inputs) for key, kind, inputs in nodes})
    prompt = {key: {"class_type": kind, "inputs": dict(inputs)} for key, (kind, inputs) in graph.items()}
    for name, value in changed.items():
        key, _, field = name.lstrip("n").partition("__")
        prompt[key]["inputs"][field] = value
        if value is None:
            del prompt[key]["inputs"][field]
    return prompt


def _terms(graph: dict, preset: str = "uly2", world: int = 2):
    degree = loader_graph.activation_sp_degree(rig._Mesh(preset=preset, world=world), "ltx")
    return rig._terms(graph, sp=degree)


def _clips(video: int, degree: int = 2, *, masked: int = 0, even: bool = False, audio: int = 0) -> int:
    """The price of ``video`` rows in all, ``masked`` of them a clip under a painted mask, or all
    of them under an ``even`` one."""
    return ltx25_activation.activation_bytes(ltx25_activation.LTXRows(
        video=video, audio=audio, masked=masked, even_mask=even, resolved=True), degree)


def _guide(key: str, latent: str, positive=("7", 0), negative=("7", 1)) -> tuple:
    return key, "LTXVAddGuide", {"positive": list(positive), "negative": list(negative), "vae": ["8", 0],
                                 "latent": [latent, 0], "image": ["9", 0], "frame_idx": 0, "strength": 1.0}


# 1. Two clips where the graph shows the pair.

@pytest.mark.parametrize("cfg", [3.0, 3, 0.0, 1.01])
def test_a_negative_beside_the_prompt_is_priced_as_a_second_clip(cfg):
    terms = _terms(_graph(cfg=cfg))
    assert terms.activation_bytes == _clips(2 * ROWS)
    assert TWICE in terms.activation_note and UNREAD not in terms.activation_note


@pytest.mark.parametrize("canvas,one,two,masked_one,masked_two", [
    (CLIP, 8.95, 11.15, 10.96, 15.17), (rig.CONFIG_4K, 27.17, 47.59, 45.80, 84.84)])
def test_the_figures_for_two_sparks(canvas, one, two, masked_one, masked_two):
    """The rows and the worker floor, in GiB. Two Sparks that share the render pay their fixed
    part beside that once, however many clips the call holds."""
    painted = (masks.PAINTED, masks._set_mask("50", "10", "60"))
    gib = [_terms(graph).activation_bytes / 2 ** 30 for graph in (
        _graph(cfg=1.0, canvas=canvas), _graph(canvas=canvas),
        _graph(*painted, cfg=1.0, canvas=canvas, latent="50"), _graph(*painted, canvas=canvas, latent="50"))]
    fixed = LTX_SHARED_RENDER_BYTES / 2 ** 30
    assert gib == pytest.approx([part + fixed for part in (one, two, masked_one, masked_two)], abs=0.01)


@pytest.mark.parametrize("kind", ["DGXMonarchKSampler", "DGXMonarchKSamplerAdvanced", "DGXMonarchKSamplerPipeline"])
@pytest.mark.parametrize("cfg,name,clips", [
    (4.0, "euler", 2), (1.0, "euler", 1), (1.0, "euler_cfg_pp", 2), (1.0, "res_multistep_cfg_pp", 2)])
def test_the_ksampler_nodes_state_their_own_cfg(kind, cfg, name, clips):
    graph = _graph(("20", kind, {"model": ["3", 0], "positive": ["7", 0], "negative": ["7", 1], "cfg": cfg,
                                 "sampler_name": name, "latent_image": ["10", 0]}))
    assert _terms(graph).activation_bytes == _clips(clips * ROWS)


@pytest.mark.parametrize("name,clips", [("euler", 1), ("euler_ancestral_cfg_pp", 2)])
def test_a_cfg_pp_sampler_keeps_the_negative_at_cfg_one(name, clips):
    terms = _terms(_graph(cfg=1.0, sampler_name=name))
    assert terms.activation_bytes == _clips(clips * ROWS)
    assert UNREAD not in terms.activation_note


@pytest.mark.parametrize("nodes,changed", [
    ((("6", "ConditioningZeroOut", {"conditioning": ["5", 0]}),), {}),
    ((), {"n15__positive": ["5", 0], "n15__negative": ["6", 0]}),
    ((("4", "CLIPLoader", {"clip_name": "te", "type": "ltxv"}),), {}),
    ((), {"text": "x" * 1000}),
], ids=["zeroed negative", "no frame rate node", "one text encoder file", "a long prompt"])
def test_conditionings_that_agree_in_shape_are_a_pair(nodes, changed):
    options = {"text": changed.pop("text")} if "text" in changed else {}
    assert _terms(_graph(*nodes, **options, **changed)).activation_bytes == _clips(2 * ROWS)


def test_guides_and_a_mask_are_held_twice_too():
    """A guide's rows and the mask's timestep rows belong to each clip of the call."""
    nodes = (_guide("40", "10"), masks.PAINTED, masks._set_mask("50", "40", "60"))
    graph = _graph(*nodes, latent="50", n15__positive=["40", 0], n15__negative=["40", 1])
    terms = _terms(graph)
    assert terms.activation_bytes == _clips(2 * (ROWS + 880), masked=ROWS + 880)
    assert "1 guide(s) add 1760 of those video rows over 1 latent frame(s)" in terms.activation_note


def test_cropped_guides_are_not_held_by_the_next_sampler():
    """The first stage renders a guide at CFG 1.0, the second the cropped latent with a negative.
    Crop Guides leaves an even mask, which both clips of the second pay for."""
    graph = _graph(
        _guide("40", "10"),
        ("16", "DGXMonarchCFGGuider", {"model": ["3", 0], "positive": ["40", 0], "negative": ["40", 1], "cfg": 1.0}),
        ("21", "DGXMonarchSamplerCustom", {"guider": ["16", 0], "sampler": ["14", 0], "latent_image": ["40", 2]}),
        ("41", "LTXVCropGuides", {"positive": ["40", 0], "negative": ["40", 1], "latent": ["21", 0]}),
        latent="41", n15__positive=["41", 0], n15__negative=["41", 1])
    assert _terms(graph).activation_bytes == _clips(2 * ROWS, even=True)


def test_dp_gives_a_rank_two_clips_for_each_of_its_own():
    assert _terms(_graph(batch=2), "dp2").activation_bytes == _clips(2 * ROWS, 1)
    assert _terms(_graph(batch=2)).activation_bytes == _clips(4 * ROWS)


def test_the_pair_is_not_a_batch_that_ranks_divide():
    """On four Sparks auto halves a batch of two over data-parallel ranks, but a prompt and its
    negative are one clip of the batch: every rank holds both."""
    assert _terms(_graph(batch=2, cfg=1.0), "auto", 4).activation_bytes == _clips(ROWS, 2)
    assert _terms(_graph(batch=2), "auto", 4).activation_bytes == _clips(2 * ROWS, 2)
    assert _terms(_graph(), "auto", 4).activation_bytes == _clips(2 * ROWS, 4)


@pytest.mark.parametrize("sampled,clips", [("ltx23.safetensors", 2), ("ltxv.safetensors", 1)])
def test_the_model_the_guider_takes_decides_where_a_graph_loads_two(sampled, clips):
    other = ({"ltx23.safetensors", "ltxv.safetensors"} - {sampled}).pop()
    graph = _graph(("70", "DGXMonarchModelLoader", {"unet_name": other}), dit=sampled)
    terms = _terms(graph)
    assert terms.activation_bytes == _clips(clips * ROWS)
    assert UNREAD not in terms.activation_note


def test_a_video_only_stage_does_not_carry_the_other_stages_audio():
    """The packed clip holds one clip and its audio, the video-only one two clips: the dearer is the price."""
    audio = {"frames_number": CLIP[2], "frame_rate": rig.FPS, "batch_size": 1}
    graph = _graph(("11", "LTXVEmptyLatentAudio", audio))
    assert _terms(graph).activation_bytes == _clips(2 * ROWS)


# 2. One clip where a rank holds one.

@pytest.mark.parametrize("preset,world", [("cfg2", 2), ("uly2+cfg2", 4)])
def test_a_cfg_layout_gives_each_rank_one_clip(preset, world):
    terms = _terms(_graph(), preset, world)
    assert terms.activation_bytes == _terms(_graph(cfg=1.0), preset, world).activation_bytes
    assert UNREAD not in terms.activation_note and TWICE not in terms.activation_note


@pytest.mark.parametrize("nodes,options", [
    ((), {"cfg": 1.0}),
    ((), {"cfg": 1.0 + 1e-12}),
    ((("15", "DGXMonarchBasicGuider", {"model": ["3", 0], "conditioning": ["7", 0]}),), {}),
    ((("15", "DGXMonarchDualModelGuider", {"model": ["3", 0], "positive": ["7", 0], "cfg": 3.0}),), {}),
    ((), {"dit": "ltxv.safetensors"}),
    ((("20", "SamplerCustomAdvanced", {"guider": ["15", 0], "latent_image": ["10", 0]}),), {}),
], ids=["CFG 1.0", "CFG 1.0 as ComfyUI rounds it", "no negative", "two models", "video-only LTXV",
        "a sampler outside the mesh"])
def test_a_call_of_one_clip_keeps_its_price(nodes, options):
    """ComfyUI splits an LTXV pair where memory is short, and calls two models one by one."""
    terms = _terms(_graph(*nodes, **options))
    assert terms.activation_bytes == _clips(ROWS)
    assert UNREAD not in terms.activation_note and TWICE not in terms.activation_note


def test_a_sampler_that_may_run_on_another_init_does_not_raise_this_loaders_price():
    """Loader 2 renders at CFG 1.0 on uly2. Loader 70 renders the same canvas at CFG 3 on a second
    Init with cfg2, where each rank holds one clip. Each loader keeps one clip and says why."""
    second = (("80", "DGXMonarchInit", {"topology": "uly2"}), ("90", "DGXMonarchInit", {"topology": "cfg2"}),
              ("70", "DGXMonarchUNETLoader", {"unet_name": "ltx23.safetensors", "mesh": ["90", 0]}),
              ("16", "DGXMonarchCFGGuider", {"model": ["70", 0], "positive": ["7", 0], "negative": ["7", 1], "cfg": 3.0}),
              ("21", "DGXMonarchSamplerCustom", {"guider": ["16", 0], "sampler": ["14", 0], "latent_image": ["10", 0]}))
    graph = _graph(*second, cfg=1.0, n2__mesh=["80", 0])
    terms = _terms(graph)
    assert terms.activation_bytes == _clips(ROWS)
    assert f"1 {UNREAD}" in terms.activation_note and TWICE not in terms.activation_note
    assert _terms(graph, "cfg2").activation_bytes == _terms(_graph(cfg=1.0), "cfg2").activation_bytes
    # On one Init both samplers run on this loader's layout, so the second one's pair counts.
    graph["70"]["inputs"]["mesh"] = ["80", 0]
    del graph["90"]
    assert _terms(graph).activation_bytes == _clips(2 * ROWS)


def test_a_layout_that_cannot_be_read_keeps_one_clip():
    terms = rig._terms(_graph(), sp=2)     # a bare degree: nothing says how the ranks share the pair
    assert terms.activation_bytes == _clips(ROWS)
    assert f"1 {UNREAD}" in terms.activation_note


def test_video_packed_with_audio_keeps_one_clip():
    """ComfyUI asks 8.2 GiB for that pair at this size and makes two calls where it is not free."""
    audio = {"frames_number": CLIP[2], "frame_rate": rig.FPS, "batch_size": 1}
    graph = _graph(("11", "LTXVEmptyLatentAudio", audio), masks._join("10"), latent="12")
    terms = _terms(graph)
    assert terms.activation_bytes == _clips(ROWS, audio=rig.ROWS_AUDIO_121)
    assert UNREAD not in terms.activation_note


# 3. One clip, named, where the graph does not show it.

@pytest.mark.parametrize("nodes,options", [
    ((("80", "PrimitiveFloat", {"value": 3.0}),), {"cfg": ["80", 0]}),
    ((), {"cfg": 10 ** 400}),
    ((), {"cfg": float("nan")}),
    ((), {"cfg": 1.0, "n20__sampler": ["81", 0]}),
    ((("15", "SomeOtherGuider", {"model": ["3", 0], "cfg": 3.0}),), {}),
    ((), {"n20__guider": None}),
    ((), {"text": "x" * 1001}),
    ((), {"text": "a heron, embedding:style"}),
    ((), {"n5__text": ["80", 0]}),
    ((("6", "CLIPTextEncode", {"text": "blurry", "clip": ["82", 0]}), ("82", "CLIPLoader", {})), {}),
    ((("4", "SetClipHooks", {"clip": ["82", 0]}),), {}),
    ((("6", "ConditioningCombine", {"conditioning_1": ["5", 0], "conditioning_2": ["5", 0]}),), {}),
    ((("8", "ConditioningSetTimestepRange", {"conditioning": ["7", 1], "start": 0.0, "end": 0.5}),),
     {"n15__negative": ["8", 0]}),
    ((_guide("40", "10"),), {"latent": "40", "n15__positive": ["40", 0]}),
    ((), {"n15__positive": ["7", 1], "n15__negative": ["7", 0]}),
    ((), {"dit": "not there.safetensors"}),
    ((), {"n2__unet_name": ["80", 0]}),
    ((("50", "LTXVSeparateGeneratedKeyframes", {"latent": ["10", 0]}),), {"latent": "50"}),
], ids=["linked CFG", "a CFG past any float", "a CFG that is no number", "unknown sampler at CFG 1.0", "unknown guider", "no guider", "a prompt past 1,000 bytes",
        "an embedding", "linked text", "two text encoders", "hooks on the encoder", "combined prompts",
        "a timestep range", "a guide on the prompt alone", "crossed wires", "an unread checkpoint",
        "a linked checkpoint", "a node with two latents"])
def test_a_pair_the_graph_does_not_show_is_named_and_not_charged(nodes, options):
    graph = _graph(*nodes, **options)
    terms = _terms(graph)
    plain = _graph(*nodes, **{**options, "n20__guider": ["90", 0]},)
    plain["90"] = {"class_type": "DGXMonarchBasicGuider", "inputs": {}}
    assert terms.activation_bytes == _terms(plain).activation_bytes
    assert f"1 {UNREAD}" in terms.activation_note and TWICE not in terms.activation_note
    assert UNREAD not in _terms(plain).activation_note


@pytest.mark.parametrize("kind", ["LTXVAddGeneratedKeyframes", "LTXVAddLatentGuide", "LTXVGeneratedKeyframesToGuides"])
def test_nodes_that_append_frames_are_named(kind):
    named = "1 node(s) append keyframes or a guide latent whose frames are not charged"
    terms = _terms(_graph(("50", kind, {"latent": ["10", 0]}), latent="50", cfg=1.0))
    assert terms.activation_bytes == _clips(ROWS, even=True) and named in terms.activation_note
    assert "append keyframes" not in _terms(_graph()).activation_note


# 4. At the loader node.

def test_the_pair_that_does_not_fit_is_refused_and_one_clip_loads(monkeypatch, loader_rig):
    rig._set_mem(monkeypatch, 45.0)
    fits = _graph(cfg=1.0, canvas=rig.CONFIG_4K)
    assert loader_preflight.preflight_loader_footprint(rig._Mesh(), "ltx23.safetensors", {}, fits) is None
    message = rig._refuse(rig._Mesh(), "ltx23.safetensors", _graph(canvas=rig.CONFIG_4K))
    assert TWICE in message
    _names_only_ways_out_with_a_lower_price(message)


def _names_only_ways_out_with_a_lower_price(message: str) -> None:
    """A uly2 rank holds both clips, so the refusal must not offer uly2 again on two Sparks nor
    rule out cfg2, whose rank holds one."""
    assert "over more Sparks than this render uses" in message and "every Spark you have" not in message
    assert "a cfg2 preset gives each Spark one of the two clips" in message
    assert "cfg and dp shard none" not in message
    graph = _graph(canvas=rig.CONFIG_4K)
    refused = _terms(graph).activation_bytes
    assert _terms(graph, "uly4", 4).activation_bytes < refused
    assert _terms(graph, "cfg2", 2).activation_bytes < refused
