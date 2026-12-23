"""The loader's LTX price counts a latent noise mask where the model holds a row a token for it.

ComfyUI keeps LTX 2.3 and 2.5's timestep modulation one row a latent frame, and one row a
video token as soon as any frame of the noise mask holds two values; the video-only LTXV
holds one row a token under any mask. Every rank holds those rows for the whole clip.
The widths here are written out, not read from the constants, and
tests/test_ltx_comfy_exactness.py reads them off ComfyUI's own model. On LTX 2.3 and 2.5 a
mask that is even in every frame, one a later node replaces, and one on the audio latent
must add nothing: a render that fits would be refused for memory it never takes.

CPU only, no ComfyUI.
"""
from __future__ import annotations

import json
import struct

import pytest

import test_ltx25_activation_preflight as rig
from dgx_monarch import ltx25_activation
from dgx_monarch.nodes import loader_graph, loader_preflight

_clean_module_state, artifacts, loader_rig = rig._clean_module_state, rig.artifacts, rig.loader_rig

CLIP = (1280, 704, 121)
ROWS = 16 * 22 * 40
HIDDEN = 4096 * 2          # one bf16 hidden row of the video stream
ONE_SPARK, SHARDED = 15 * HIDDEN, 17 * HIDDEN


def _graph(*nodes, canvas=CLIP, latent="12", sampler="DGXMonarchSamplerCustom", **options) -> dict:
    """The template's graph with ``nodes`` added as ``(id, class, inputs)`` and a sampler on ``latent``."""
    graph = rig._graph(canvas, **options)
    graph["20"] = {"class_type": sampler, "inputs": {"latent_image": [latent, 0]}}
    for key, kind, inputs in nodes:
        graph[key] = {"class_type": kind, "inputs": inputs}
    return graph


def _set_mask(key: str, samples: str, mask: str) -> tuple:
    return key, "SetLatentNoiseMask", {"samples": [samples, 0], "mask": [mask, 0]}


def _join(video: str, audio: str = "11") -> tuple:
    return "12", "LTXVConcatAVLatent", {"video_latent": [video, 0], "audio_latent": [audio, 0]}


PAINTED = ("60", "LoadImageMask", {"image": "painted.png", "channel": "red"})
SOLID = ("61", "SolidMask", {"value": 0.0, "width": 512, "height": 512})


def _price(graph: dict, sp: int = 2) -> int:
    return rig._terms(graph, sp=sp).activation_bytes


def _added(graph: dict, sp: int = 2, **plain) -> int:
    return _price(graph, sp) - _price(_graph(**plain), sp)


# 1. A mask that differs inside a frame.

@pytest.mark.parametrize("sp,row", [(1, ONE_SPARK), (2, SHARDED), (4, SHARDED)])
def test_a_painted_mask_adds_a_timestep_row_for_every_video_token(artifacts, sp, row):
    """The rows are not divided by the degree: each rank holds the whole clip's."""
    graph = _graph(PAINTED, _set_mask("50", "10", "60"), _join("50"))
    assert _added(graph, sp) == ROWS * row


def test_4k_at_121_frames_with_a_painted_mask_costs_what_the_arithmetic_says(artifacts):
    graph = _graph(PAINTED, _set_mask("50", "10", "60"), _join("50"), canvas=rig.CONFIG_4K)
    assert _added(graph, canvas=rig.CONFIG_4K) == rig.ROWS_4K_VIDEO * SHARDED == 18_182_307_840


@pytest.mark.parametrize("latent,nodes", [
    ("50", (_join("10"), _set_mask("50", "12", "60"))),
    ("12", (_set_mask("50", "10", "60"),
            ("51", "LTXVImgToVideoInplace", {"latent": ["50", 0], "strength": 1.0, "bypass": False}), _join("51"))),
    ("12", (("51", "LTXVImgToVideoInplace", {"latent": ["10", 0], "strength": 1.0}),
            _set_mask("50", "51", "60"), _join("50"))),
    ("12", (_set_mask("50", "10", "60"), _join("50"),
            ("21", "SamplerCustomAdvanced", {"latent_image": ["12", 0]}),
            ("22", "LTXVSeparateAVLatent", {"av_latent": ["21", 0]}),
            ("23", "LTXVCropGuides", {"latent": ["22", 0]}))),
    ("12", (_set_mask("49", "10", "61"), _set_mask("50", "49", "60"), _join("50"))),
    ("23", (("21", "SamplerCustomAdvanced", {"latent_image": ["12", 0]}), _join("10"),
            ("22", "DGXMonarchClearVRAM", {"mesh": ["1", 0], "samples": ["21", 0]}),
            _set_mask("23", "22", "60"))),
    ("51", (_set_mask("50", "10", "60"),
            ("51", "DGXMonarchClearVRAM", {"mesh": ["1", 0], "samples": ["50", 0]}))),
], ids=["on the joined latent", "under a start image", "over a start image", "then sampled twice",
        "over a solid one", "after Clear VRAM", "before Clear VRAM"])
def test_the_mask_is_found_wherever_the_latent_carries_it(artifacts, latent, nodes):
    assert _added(_graph(PAINTED, SOLID, *nodes, latent=latent)) == ROWS * SHARDED


@pytest.mark.parametrize("kind", ["ComfySwitchNode", "ComfySoftSwitchNode"])
@pytest.mark.parametrize("choice,row", [(True, SHARDED), (False, 0), (["80", 0], 0)])
def test_a_switch_shows_the_branch_it_states(artifacts, kind, choice, row):
    """A switch whose choice another node makes shows neither branch, and ends the walk."""
    graph = _graph(PAINTED, _set_mask("50", "10", "60"), _join("51"),
                   ("51", kind, {"switch": choice, "on_true": ["50", 0], "on_false": ["10", 0]}))
    assert _added(graph) == ROWS * row


def test_a_guide_after_the_mask_is_charged_its_rows_and_theirs(artifacts):
    guided = _graph(guides=1)
    guided["12"]["inputs"]["video_latent"] = ["40", 0]
    masked = _graph(PAINTED, _set_mask("50", "10", "60"), guides=1, guide_latent="50")
    masked["12"]["inputs"]["video_latent"] = ["40", 0]
    assert _price(masked) - _price(guided) == (ROWS + 880) * SHARDED


def test_a_padded_clip_adds_the_ranks_own_copy(artifacts):
    """15 frames of 17 x 15 is 3,825 rows. At degree 2 a rank holds 1,913 of them apart from the clip's."""
    canvas = (480, 544, 113)
    graph = _graph(PAINTED, _set_mask("50", "10", "60"), _join("50"), canvas=canvas)
    assert _added(graph, canvas=canvas) == 3_825 * SHARDED + 1_913 * 14 * HIDDEN


def test_a_guides_rows_count_for_the_padding(artifacts):
    """3,825 rows and a guide's 255 are 4,080, which two ranks divide: nothing is padded."""
    canvas = (480, 544, 113)
    guided = _graph(guides=1, canvas=canvas)
    masked = _graph(PAINTED, _set_mask("50", "10", "60"), guides=1, guide_latent="50", canvas=canvas)
    for graph in (guided, masked):
        graph["12"]["inputs"]["video_latent"] = ["40", 0]
    assert _price(masked) - _price(guided) == 4_080 * SHARDED


def test_padding_goes_by_one_clip_not_by_the_batch(artifacts):
    canvas, batch = (480, 544, 113), 2
    graph = _graph(PAINTED, _set_mask("50", "10", "60"), _join("50"), canvas=canvas, batch=batch)
    assert _added(graph, canvas=canvas, batch=batch) == 7_650 * SHARDED + 3_825 * 14 * HIDDEN


def test_a_batch_dp_splits_is_charged_one_ranks_clips(artifacts):
    degree = loader_graph.activation_sp_degree(rig._Mesh(preset="dp2", world=2), "ltx")
    nodes = (PAINTED, _set_mask("50", "10", "60"))
    masked = _graph(*nodes, latent="50", batch=2, audio_canvas=False)
    plain = _graph(latent="10", batch=2, audio_canvas=False)
    assert _price(masked, degree) - _price(plain, degree) == ROWS * ONE_SPARK


def test_integer_node_ids_read_the_same(artifacts):
    graph = _graph(PAINTED, _set_mask("50", "10", "60"), _join("50"))
    want = _price(graph)
    assert want > _price(_graph())
    assert ltx25_activation.graph_activation_bytes(
        {int(key): node for key, node in graph.items()}, 2, family="ltx")[0] == want


# 2. What must add nothing.

BLACK = ("62", "EmptyImage", {"width": 512, "height": 512, "batch_size": 1, "color": 0})
WHITE = ("63", "EmptyImage", {"width": 512, "height": 512, "batch_size": 1, "color": 16777215})


@pytest.mark.parametrize("mask,nodes", [
    ("61", ()),
    ("64", (("64", "InvertMask", {"mask": ["61", 0]}),)),
    ("64", (("64", "ThresholdMask", {"mask": ["61", 0], "value": 0.5}),)),
    ("65", (("64", "RepeatImageBatch", {"image": ["62", 0], "amount": 60}),
            ("66", "ImageBatch", {"image1": ["64", 0], "image2": ["63", 0]}),
            ("65", "ImageToMask", {"image": ["66", 0], "channel": "red"}))),
    ("65", (("66", "BatchImagesNode", {"images.image0": ["62", 0], "images.image1": ["63", 0]}),
            ("65", "ImageToMask", {"image": ["66", 0], "channel": "red"}))),
    ("65", (("64", "SolidMask", {"value": 1.0, "width": 512, "height": 512}),
            ("65", "BatchMasksNode", {"masks": {"mask0": ["61", 0], "mask1": ["64", 0]}}))),
], ids=["solid", "inverted", "threshold", "frames from images", "batched images", "batched masks"])
def test_a_mask_even_in_every_frame_adds_nothing(artifacts, mask, nodes):
    graph = _graph(SOLID, BLACK, WHITE, *nodes, _set_mask("50", "10", mask), _join("50"))
    assert _added(graph) == 0


def test_one_painted_frame_in_a_batch_of_even_ones_is_charged(artifacts):
    graph = _graph(SOLID, PAINTED, _set_mask("50", "10", "65"), _join("50"),
                   ("65", "BatchMasksNode", {"masks.mask0": ["61", 0], "masks.mask1": ["60", 0]}))
    assert _added(graph) == ROWS * SHARDED


@pytest.mark.parametrize("latent,nodes", [
    ("12", (("50", "LTXVImgToVideoInplace", {"latent": ["10", 0], "strength": 1.0}), _join("50"))),
    ("12", (("50", "LTXVFreezeLatent", {"latent": ["10", 0]}), _join("50"))),
    ("12", (_set_mask("49", "10", "60"), _set_mask("50", "49", "61"), _join("50"))),
    ("12", (_set_mask("49", "10", "60"), ("50", "LTXVFreezeLatent", {"latent": ["49", 0]}), _join("50"))),
    ("12", (_set_mask("49", "10", "60"),
            ("50", "LTXVLatentUpsampler", {"samples": ["49", 0]}), _join("50"))),
    ("12", (_set_mask("50", "11", "60"), _join("10", "50"))),
    ("12", (_set_mask("50", "10", "60"),
            ("51", "PreviewAny", {"source": ["50", 0]}))),
], ids=["start image", "frozen", "replaced by a solid one", "replaced by a freeze", "dropped by the upsampler",
        "on the audio latent", "on a latent no sampler takes"])
def test_a_mask_the_render_does_not_carry_adds_nothing(artifacts, latent, nodes):
    assert _added(_graph(PAINTED, SOLID, *nodes, latent=latent)) == 0


def test_image_to_video_and_a_guide_keep_their_price(artifacts):
    """Their masks are even in each frame. The staged checkpoint's header cannot be read
    here, and an unread file is not taken for a video-only model."""
    video = _graph()
    video["10"]["class_type"] = "LTXVImgToVideo"
    assert _price(video) == _price(_graph())
    guided = _graph(guides=1)
    guided["12"]["inputs"]["video_latent"] = ["40", 0]
    guided["40"]["inputs"]["attention_mask"] = ["60", 0]   # it weighs attention; it is no noise mask
    guided["60"] = {"class_type": PAINTED[1], "inputs": PAINTED[2]}
    want = ltx25_activation.activation_bytes(ltx25_activation.LTXRows(
        video=ROWS + 880, audio=rig.ROWS_AUDIO_121, resolved=True), 2)
    assert _price(guided) == want


def test_a_mask_is_charged_to_its_own_canvas(artifacts):
    """The masked small clip and the plain large one are two renders: the dearer one is the price."""
    large = _price(_graph(canvas=rig.CONFIG_B))
    small = _graph(PAINTED, _set_mask("50", "10", "60"), _join("50"), canvas=rig.CONFIG_A, second=rig.CONFIG_B)
    small["21"] = {"class_type": "DGXMonarchSamplerCustom", "inputs": {"latent_image": ["30", 0]}}
    assert _price(small) == large
    near = _graph(PAINTED, _set_mask("50", "10", "60"), _join("50"), second=(1280, 704, 129))
    assert _price(near) == _price(_graph()) + ROWS * SHARDED


# 3. What the graph does not show.

UNPLACED = "1 noise mask(s) sit on a latent whose size this graph does not state and are not charged"
ENCODED = {"pixels": ["47", 0], "vae": ["8", 0]}


def _encoded(mask: str, *, inpaint: bool = False, **options) -> dict:
    """A clip from a file with ``mask`` on it, and no video canvas anywhere in the graph."""
    clip = (("50", "VAEEncodeForInpaint", {**ENCODED, "mask": [mask, 0], "grow_mask_by": 6}),) if inpaint else (
        ("48", "VAEEncode", ENCODED), _set_mask("50", "48", mask))
    return _graph(PAINTED, SOLID, *clip, video_canvas=False, **options)


@pytest.mark.parametrize("inpaint", [False, True], ids=["VAEEncode", "VAEEncodeForInpaint"])
def test_a_mask_on_an_encoded_clip_is_named_and_not_charged(artifacts, inpaint):
    """The clip's size is in a file, so its rows are not in the price either. With no empty
    audio latent beside it nothing at all is charged, and the note still names the mask."""
    alone = rig._terms(_encoded("60", inpaint=inpaint, latent="50", audio_canvas=False), sp=2)
    assert (alone.activation_bytes, alone.activation_note) == (
        0, f"no LTX canvas node with readable geometry in this graph; {UNPLACED}")
    joined = _encoded("60", inpaint=inpaint)
    joined["12"]["inputs"]["video_latent"] = ["50", 0]
    terms = rig._terms(joined, sp=2)
    assert terms.activation_bytes == ltx25_activation.activation_bytes(
        ltx25_activation.LTXRows(audio=rig.ROWS_AUDIO_121, resolved=True), 2)
    assert UNPLACED in terms.activation_note
    even = rig._terms(_encoded("61", inpaint=inpaint, latent="50", audio_canvas=False), sp=2)
    assert even.activation_note == "no LTX canvas node with readable geometry in this graph"
    assert "noise mask" not in rig._terms(_graph(), sp=2).activation_note


@pytest.mark.parametrize("nodes,named", [
    ((("49", "RepeatLatentBatch", {"samples": ["10", 0], "amount": 1}), _set_mask("50", "49", "60")), True),
    ((_set_mask("49", "10", "60"), ("50", "RepeatLatentBatch", {"samples": ["49", 0], "amount": 1})), False),
], ids=["mask after it", "mask before it"])
def test_a_node_the_walk_does_not_know_ends_it(artifacts, nodes, named):
    terms = rig._terms(_graph(PAINTED, *nodes, latent="50"), sp=2)
    assert terms.activation_bytes == _price(_graph())
    assert (UNPLACED in terms.activation_note) is named


def test_a_loop_in_the_graph_ends_the_walk(artifacts):
    graph = _graph(PAINTED, _set_mask("50", "51", "60"), _set_mask("51", "50", "60"), latent="50")
    assert _added(graph) == 0


# 4. A guide smaller than the canvas: its rows are spread out and the gaps are masked.

def _file(folder, name: str, tensors: dict[str, list[int]], metadata: dict[str, str] | None = None) -> None:
    header: dict = {"__metadata__": metadata} if metadata else {}
    end = 0
    for key, shape in tensors.items():
        size = 4
        for length in shape:
            size *= length
        header[key] = {"dtype": "F32", "shape": shape, "data_offsets": [end, end + size]}
        end += size
    raw = json.dumps(header).encode()
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(end))


@pytest.fixture
def files(artifacts, monkeypatch):
    """Real headers behind ``folder_paths``, beside the staged files' names."""
    import folder_paths

    staged = folder_paths.get_full_path

    def full(folder, name):
        path = artifacts / "real" / folder / name
        return str(path) if path.is_file() else staged(folder, name)

    monkeypatch.setattr(folder_paths, "get_full_path", full)
    return artifacts / "real"


@pytest.mark.parametrize("factor,row", [("2", SHARDED), ("1", 0), ("odd", 0), (None, 0)])
def test_an_ic_lora_guide_is_charged_where_the_lora_asks_for_a_smaller_one(files, factor, row):
    if factor is not None:
        _file(files / "loras", "control.safetensors", {"lora": [1]}, {"reference_downscale_factor": factor})
    graph = _graph(("70", "GetICLoRAParameters", {"iclora_model": ["71", 0]}),
                   ("71", "LoraLoaderModelOnly", {"lora_name": "control.safetensors", "strength_model": 1.0}),
                   guides=1)
    graph["12"]["inputs"]["video_latent"] = ["40", 0]
    before = _price(graph)
    graph["40"]["inputs"]["iclora_parameters"] = ["70", 0]
    assert _price(graph) - before == (ROWS + 880) * row


@pytest.mark.parametrize("small,row", [((640, 352, 121), SHARDED), (CLIP, 0)])
def test_a_latent_guide_is_charged_where_its_canvas_is_smaller(artifacts, small, row):
    graph = _graph(("50", "LTXVAddLatentGuide", {"latent": ["10", 0], "guiding_latent": ["21", 0],
                                                "latent_idx": 0, "strength": 1.0}),
                   ("21", "DGXMonarchSamplerCustom", {"latent_image": ["30", 0]}),
                   _join("50"), second=small)
    assert _added(graph) == ROWS * row


def test_an_upsampled_guide_shows_no_size(artifacts):
    graph = _graph(("50", "LTXVAddLatentGuide", {"latent": ["10", 0], "guiding_latent": ["31", 0],
                                                "latent_idx": 0, "strength": 1.0}),
                   ("31", "LTXVLatentUpsampler", {"samples": ["30", 0]}),
                   _join("50"), second=(640, 352, 121))
    assert _added(graph) == 0


# 5. The video-only LTXV holds a row a token under any mask, and only its file says it is one.

LTXV = {"adaln_single.emb.timestep_embedder.linear_1.bias": [1], "patchify_proj.weight": [1, 1],
        "transformer_blocks.0.attn1.to_q.weight": [1, 1]}
AUDIO = {"audio_adaln_single.linear.weight": [1, 1]}


@pytest.mark.parametrize("tensors,row", [(LTXV, SHARDED), ({**LTXV, **AUDIO}, 0)], ids=["LTXV", "LTX 2.3"])
@pytest.mark.parametrize("mask", ["start image canvas", "start image", "frozen", "solid", "guide"])
def test_any_mask_is_charged_on_a_video_only_model(files, tensors, row, mask):
    _file(files / "diffusion_models", "video.safetensors", tensors)
    options = {"dit": "video.safetensors", "audio_canvas": False}
    plain = _graph(latent="10", **options)
    if mask == "guide":
        masked, rows = _graph(latent="40", guides=1, **options), ROWS + 880
        plain = _graph(latent="10", guides=1, **options)
    else:
        rows, latent = ROWS, "10" if mask == "start image canvas" else "50"
        masked = _graph(SOLID, latent=latent, **options)
        if mask == "start image canvas":
            masked["10"]["class_type"] = "LTXVImgToVideo"
        else:
            masked["50"] = {"class_type": {"start image": "LTXVImgToVideoInplace", "frozen": "LTXVFreezeLatent",
                                           "solid": "SetLatentNoiseMask"}[mask],
                            "inputs": {"latent": ["10", 0], "samples": ["10", 0], "mask": ["61", 0]}}
    assert _price(masked) - _price(plain) == rows * row


@pytest.mark.parametrize("inpaint", [False, True], ids=["VAEEncode", "VAEEncodeForInpaint"])
@pytest.mark.parametrize("tensors,named", [(LTXV, True), ({**LTXV, **AUDIO}, False)], ids=["LTXV", "LTX 2.3"])
def test_an_even_mask_on_an_encoded_clip_is_named_for_a_video_only_model(files, tensors, named, inpaint):
    _file(files / "diffusion_models", "video.safetensors", tensors)
    graph = _encoded("61", inpaint=inpaint, latent="50", audio_canvas=False, dit="video.safetensors")
    assert (UNPLACED in rig._terms(graph, sp=2).activation_note) is named


def test_a_graph_with_both_models_does_not_say_which_one_an_even_mask_meets(files):
    _file(files / "diffusion_models", "video.safetensors", LTXV)
    _file(files / "diffusion_models", "av.safetensors", {**LTXV, **AUDIO})
    graph = _graph(("50", "LTXVFreezeLatent", {"latent": ["10", 0]}), latent="50", dit="video.safetensors")
    before = _price(graph)
    graph["5"] = {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": "av.safetensors"}}
    assert before - _price(graph) == ROWS * SHARDED


def test_text_to_video_on_a_video_only_model_keeps_its_price(files):
    """Crop Guides leaves a mask of ones, but here no sampler runs after it; a bypassed start image leaves none."""
    _file(files / "diffusion_models", "video.safetensors", LTXV)
    options = {"dit": "video.safetensors", "audio_canvas": False}
    want = ltx25_activation.activation_bytes(ltx25_activation.LTXRows(video=ROWS, resolved=True), 2)
    assert _price(_graph(("21", "LTXVCropGuides", {"latent": ["20", 0]}), latent="10", **options)) == want
    assert _price(_graph(("50", "LTXVImgToVideoInplace", {"latent": ["10", 0], "bypass": True}),
                         latent="50", **options)) == want


# 6. At the loader node.

def test_a_render_the_mask_takes_past_the_box_is_refused_before_the_load(monkeypatch, loader_rig):
    rig._set_mem(monkeypatch, 112.0)
    graph = _graph(PAINTED, _set_mask("50", "10", "60"), _join("50"), canvas=rig.CONFIG_4K)
    message = rig._refuse(rig._Mesh(), rig.DIT_BF16_NAME, graph)
    assert "the noise mask adds 16.9 GiB" in message


@pytest.mark.parametrize("mask", [None, SOLID])
def test_the_same_render_with_no_mask_or_an_even_one_still_loads(monkeypatch, loader_rig, mask):
    rig._set_mem(monkeypatch, 112.0)
    graph = _graph(canvas=rig.CONFIG_4K) if mask is None else _graph(
        mask, _set_mask("50", "10", mask[0]), _join("50"), canvas=rig.CONFIG_4K)
    assert loader_preflight.preflight_loader_footprint(rig._Mesh(), rig.DIT_BF16_NAME, {}, graph) is None


def test_a_refusal_names_a_mask_on_an_encoded_clip(monkeypatch, loader_rig):
    """The load is refused for its weights; the text says the mask is not in the price."""
    rig._set_mem(monkeypatch, 20.0)
    graph = _encoded("60", latent="50", audio_canvas=False)
    assert UNPLACED in rig._refuse(rig._Mesh(), rig.DIT_BF16_NAME, graph)
