"""The loader's LTX price counts what a latent noise mask makes every rank hold.

ComfyUI keeps LTX 2.3 and 2.5's timestep modulation one row a latent frame, and one row a
video token as soon as any frame of the noise mask holds two values; the video-only LTXV
holds one row a token under any mask. A mask that is even in every frame still makes a part
of those rows for every token before ComfyUI keeps one a frame. Every rank does so for the
whole clip. The widths here are written out, not read from the constants, and
tests/test_ltx_comfy_exactness.py reads them off ComfyUI's own model. ``READINGS`` is what
two DGX Sparks took, and a padded clip's rows are charged 2 widths more for it. A render
without a mask, and one whose mask a later node drops, must add nothing: a render that fits
would be refused for memory it never takes.

CPU only, no ComfyUI.
"""
from __future__ import annotations

import json
import struct

import pytest

import test_ltx25_activation_preflight as rig
from dgx_monarch import ltx25_activation, ltx25_noise_mask
from dgx_monarch.nodes import loader_graph, loader_preflight

_clean_module_state, artifacts, loader_rig = rig._clean_module_state, rig.artifacts, rig.loader_rig

CLIP = (1280, 704, 121)
ROWS = 16 * 22 * 40
HIDDEN = 4096 * 2          # one bf16 hidden row of the video stream
ONE_SPARK, SHARDED = 15 * HIDDEN, 17 * HIDDEN      # a mask that varies inside a frame
EVEN = 5 * HIDDEN                                  # one that is even in every frame, at any degree


def _pooled(alive: int) -> int:
    """The price of these bytes on LTX 2.3 and 2.5: torch's pool keeps up to a tenth more."""
    return alive * 11 // 10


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
    assert _added(graph, sp) == _pooled(ROWS * row)


# Read on 2026-12-27 and 2026-12-28 on two DGX Sparks: LTX 2.5 INT8 with sound on uly2, three steps,
# ComfyUI 0.50.0. Canvas, video rows, mask, and the GiB by which a Spark had less memory free at its
# lowest than in the same render without a mask: the highest of the four readings, two Sparks on two days.
# The same renders on 2026-12-30 (docs/VALIDATION.md#ltx-masks-2026-12-30) are not in the list. The Spark
# without the driver read no more than the list has. The one with it, where ComfyUI and other programs run,
# read 27.6 hidden rows a token against 27.5 charged (padded, painted) and 7.5 against 5.5 (57,600 rows,
# solid). Its readings move from run to run, so the price stayed as it is.
READINGS = [
    ((1920, 1088, 121), 32_640, "painted", 4.49), ((2560, 1440, 121), 57_600, "painted", 7.74),
    ((1952, 1120, 113), 32_025, "painted", 6.60),       # an odd count, so the clip is padded
    ((1920, 1088, 121), 32_640, "solid", 1.17), ((2560, 1440, 121), 57_600, "solid", 1.89),
]


@pytest.mark.parametrize("canvas,rows,mask,read", READINGS)
def test_the_price_of_a_mask_is_at_or_above_what_two_sparks_took(artifacts, canvas, rows, mask, read):
    assert ltx25_activation.video_rows(*canvas) == rows
    graph = _graph(PAINTED, SOLID, _set_mask("50", "10", {"painted": "60", "solid": "61"}[mask]),
                   _join("50"), canvas=canvas)
    priced = _added(graph, canvas=canvas) / 2 ** 30
    # The room over it is small, too: a price far above a reading refuses renders that fit.
    assert read <= priced <= read + 0.6, f"{mask} at {rows} rows: {read} GiB read, {priced:.2f} priced"


def test_4k_at_121_frames_with_a_painted_mask_costs_what_the_arithmetic_says(artifacts):
    graph = _graph(PAINTED, _set_mask("50", "10", "60"), _join("50"), canvas=rig.CONFIG_4K)
    assert _added(graph, canvas=rig.CONFIG_4K) == _pooled(rig.ROWS_4K_VIDEO * SHARDED) == 20_000_538_624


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
    assert _added(_graph(PAINTED, SOLID, *nodes, latent=latent)) == _pooled(ROWS * SHARDED)


@pytest.mark.parametrize("kind", ["ComfySwitchNode", "ComfySoftSwitchNode"])
@pytest.mark.parametrize("choice,row", [(True, SHARDED), (False, 0), (["80", 0], 0)])
def test_a_switch_shows_the_branch_it_states(artifacts, kind, choice, row):
    """A switch whose choice another node makes shows neither branch, and ends the walk."""
    graph = _graph(PAINTED, _set_mask("50", "10", "60"), _join("51"),
                   ("51", kind, {"switch": choice, "on_true": ["50", 0], "on_false": ["10", 0]}))
    assert _added(graph) == _pooled(ROWS * row)


def test_a_guide_after_the_mask_is_charged_its_rows_and_theirs(artifacts):
    """The guide alone sets an even mask, so the painted one under it adds the difference."""
    guided = _graph(guides=1)
    guided["12"]["inputs"]["video_latent"] = ["40", 0]
    masked = _graph(PAINTED, _set_mask("50", "10", "60"), guides=1, guide_latent="50")
    masked["12"]["inputs"]["video_latent"] = ["40", 0]
    assert _price(masked) - _price(guided) == _pooled((ROWS + 880) * SHARDED) - _pooled((ROWS + 880) * EVEN)


def test_a_padded_clip_adds_the_ranks_own_copy(artifacts):
    """15 frames of 17 x 15 is 3,825 rows. At degree 2 a rank holds 1,913 of them apart from the clip's."""
    canvas = (480, 544, 113)
    graph = _graph(PAINTED, _set_mask("50", "10", "60"), _join("50"), canvas=canvas)
    assert _added(graph, canvas=canvas) == _pooled(3_825 * SHARDED + 1_913 * 16 * HIDDEN)


def test_a_guides_rows_count_for_the_padding(artifacts):
    """3,825 rows and a guide's 255 are 4,080, which two ranks divide: nothing is padded."""
    canvas = (480, 544, 113)
    guided = _graph(guides=1, canvas=canvas)
    masked = _graph(PAINTED, _set_mask("50", "10", "60"), guides=1, guide_latent="50", canvas=canvas)
    for graph in (guided, masked):
        graph["12"]["inputs"]["video_latent"] = ["40", 0]
    assert _price(masked) - _price(guided) == _pooled(4_080 * SHARDED) - _pooled(4_080 * EVEN)


def test_padding_goes_by_one_clip_not_by_the_batch(artifacts):
    canvas, batch = (480, 544, 113), 2
    graph = _graph(PAINTED, _set_mask("50", "10", "60"), _join("50"), canvas=canvas, batch=batch)
    assert _added(graph, canvas=canvas, batch=batch) == _pooled(7_650 * SHARDED + 3_825 * 16 * HIDDEN)


def test_a_batch_dp_splits_is_charged_one_ranks_clips(artifacts):
    degree = loader_graph.activation_sp_degree(rig._Mesh(preset="dp2", world=2), "ltx")
    nodes = (PAINTED, _set_mask("50", "10", "60"))
    masked = _graph(*nodes, latent="50", batch=2, audio_canvas=False)
    plain = _graph(latent="10", batch=2, audio_canvas=False)
    assert _price(masked, degree) - _price(plain, degree) == _pooled(ROWS * ONE_SPARK)


def test_integer_node_ids_read_the_same(artifacts):
    graph = _graph(PAINTED, _set_mask("50", "10", "60"), _join("50"))
    want = _price(graph)
    assert want > _price(_graph())
    assert ltx25_activation.graph_activation_bytes(
        {int(key): node for key, node in graph.items()}, 2, family="ltx")[0] == want


# 2. A mask that is even in every frame, and what must add nothing.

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
def test_a_mask_even_in_every_frame_adds_the_rows_made_on_the_way(artifacts, mask, nodes):
    graph = _graph(SOLID, BLACK, WHITE, *nodes, _set_mask("50", "10", mask), _join("50"))
    assert _added(graph) == _pooled(ROWS * EVEN)


@pytest.mark.parametrize("sp", [1, 2, 4])
def test_an_even_mask_costs_every_rank_the_same_at_any_degree(artifacts, sp):
    """Each rank makes them for the whole clip, and none for a pad row."""
    canvas = (480, 544, 113)                               # 3,825 rows, which 2 and 4 do not divide
    graph = _graph(SOLID, _set_mask("50", "10", "61"), _join("50"), canvas=canvas)
    assert _added(graph, sp, canvas=canvas) == _pooled(3_825 * EVEN)
    note = rig._terms(graph, sp=sp).activation_note
    assert "the noise mask, which a start image or a guide also sets, adds 0.2 GiB" in note
    assert "one timestep row for each video token" not in note


def test_one_painted_frame_in_a_batch_of_even_ones_is_charged(artifacts):
    graph = _graph(SOLID, PAINTED, _set_mask("50", "10", "65"), _join("50"),
                   ("65", "BatchMasksNode", {"masks.mask0": ["61", 0], "masks.mask1": ["60", 0]}))
    assert _added(graph) == _pooled(ROWS * SHARDED)


SAMPLED = (("21", "SamplerCustomAdvanced", {"latent_image": ["12", 0]}),
           ("22", "LTXVSeparateAVLatent", {"av_latent": ["21", 0]}),
           ("23", "LTXVLatentUpsampler", {"samples": ["22", 0]}))
SECOND = ("24", "LTXVConcatAVLatent", {"video_latent": ["23", 0], "audio_latent": ["22", 1]})


@pytest.mark.parametrize("latent,nodes", [
    ("12", (("50", "LTXVImgToVideoInplace", {"latent": ["10", 0], "strength": 1.0}), _join("50"))),
    ("12", (("50", "LTXVFreezeLatent", {"latent": ["10", 0]}), _join("50"))),
    ("12", (_set_mask("49", "10", "60"), _set_mask("50", "49", "61"), _join("50"))),
    ("12", (_set_mask("49", "10", "60"), ("50", "LTXVFreezeLatent", {"latent": ["49", 0]}), _join("50"))),
    ("12", (_set_mask("50", "11", "60"), _join("10", "50"))),
    ("12", (("50", "LTXVFreezeLatent", {"latent": ["11", 0]}), _join("10", "50"))),
    ("12", (_set_mask("49", "10", "60"), ("50", "LTXVLatentUpsampler", {"samples": ["49", 0]}),
            ("51", "LTXVImgToVideoInplace", {"latent": ["50", 0], "strength": 1.0}), _join("51"))),
    ("51", (("51", "LTXVCropGuides", {"latent": ["10", 0]}),)),
    ("51", (("51", "LTXVAddGeneratedKeyframes", {"latent": ["10", 0]}),)),
], ids=["start image", "frozen", "replaced by a solid one", "replaced by a freeze", "painted on the audio latent",
        "frozen audio", "a start image after the upsampler", "cropped guides", "generated keyframes"])
def test_a_node_that_leaves_an_even_mask_adds_the_same(artifacts, latent, nodes):
    """ComfyUI gives the video a mask of ones where only the audio has one, whatever that one holds."""
    assert _added(_graph(PAINTED, SOLID, *nodes, latent=latent)) == _pooled(ROWS * EVEN)


@pytest.mark.parametrize("start,want", [("LTXVImgToVideo", "EVEN"), ("EmptyLTXVLatentVideo", "NONE")])
def test_the_second_stage_has_a_mask_through_the_audio_of_a_masked_first(start, want):
    """The upsampler drops the video's mask. The audio split off the first stage keeps its own,
    and Concat AV Latent then gives the video one of ones."""
    graph = _graph(*SAMPLED, SECOND, latent="24")
    graph["10"]["class_type"] = start
    path = list(ltx25_noise_mask._upstream(graph, graph["20"], "latent_image"))
    assert path[-1][0] == "10"
    assert ltx25_noise_mask.mask_on(graph, path, {}, video_only=False) is ltx25_noise_mask.Mask[want]


@pytest.mark.parametrize("latent,nodes", [
    ("12", (_set_mask("49", "10", "60"),
            ("50", "LTXVLatentUpsampler", {"samples": ["49", 0]}), _join("50"))),
    ("12", (_set_mask("50", "10", "60"),
            ("51", "PreviewAny", {"source": ["50", 0]}))),
    ("12", (("50", "LTXVImgToVideoInplace", {"latent": ["10", 0], "strength": 1.0, "bypass": True}), _join("50"))),
    ("24", (*SAMPLED, SECOND)),
], ids=["dropped by the upsampler", "on a latent no sampler takes", "a bypassed start image",
        "two stages without a mask"])
def test_a_mask_the_render_does_not_carry_adds_nothing(artifacts, latent, nodes):
    assert _added(_graph(PAINTED, SOLID, *nodes, latent=latent)) == 0


def test_a_loop_through_the_audio_ends_the_walk(artifacts):
    graph = _graph(*SAMPLED, _join("10", "22"))
    assert _added(graph) == 0


def test_image_to_video_and_a_guide_pay_for_the_even_mask_they_set(artifacts):
    """The staged checkpoint's header cannot be read here, and an unread file is not taken for
    a video-only model."""
    video = _graph()
    video["10"]["class_type"] = "LTXVImgToVideo"
    assert _price(video) - _price(_graph()) == _pooled(ROWS * EVEN)
    guided = _graph(guides=1)
    guided["12"]["inputs"]["video_latent"] = ["40", 0]
    guided["40"]["inputs"]["attention_mask"] = ["60", 0]   # it weighs attention; it is no noise mask
    guided["60"] = {"class_type": PAINTED[1], "inputs": PAINTED[2]}
    want = ltx25_activation.activation_bytes(ltx25_activation.LTXRows(
        video=ROWS + 880, audio=rig.ROWS_AUDIO_121, resolved=True), 2)
    assert _price(guided) == want + _pooled((ROWS + 880) * EVEN)


def test_a_mask_is_charged_to_its_own_canvas(artifacts):
    """The masked small clip and the plain large one are two renders: the dearer one is the price."""
    large = _price(_graph(canvas=rig.CONFIG_B))
    small = _graph(PAINTED, _set_mask("50", "10", "60"), _join("50"), canvas=rig.CONFIG_A, second=rig.CONFIG_B)
    small["21"] = {"class_type": "DGXMonarchSamplerCustom", "inputs": {"latent_image": ["30", 0]}}
    assert _price(small) == large
    near = _graph(PAINTED, _set_mask("50", "10", "60"), _join("50"), second=(1280, 704, 129))
    assert _price(near) == _price(_graph()) + _pooled(ROWS * SHARDED)


def test_the_dearer_of_two_masks_on_one_canvas_is_the_price(artifacts):
    """One sampler takes the canvas under a solid mask, another under a painted one."""
    for first, second in (("60", "61"), ("61", "60")):
        graph = _graph(PAINTED, SOLID, _set_mask("50", "10", first), _join("50"), _set_mask("51", "10", second),
                       ("21", "DGXMonarchSamplerCustom", {"latent_image": ["51", 0]}))
        assert _added(graph) == _pooled(ROWS * SHARDED)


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
    assert (even.activation_bytes, even.activation_note) == (0, alone.activation_note)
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


@pytest.mark.parametrize("factor,row", [("2", SHARDED), ("1", EVEN), ("odd", EVEN), (None, EVEN)])
def test_an_ic_lora_guide_is_charged_where_the_lora_asks_for_a_smaller_one(files, factor, row):
    if factor is not None:
        _file(files / "loras", "control.safetensors", {"lora": [1]}, {"reference_downscale_factor": factor})
    graph = _graph(("70", "GetICLoRAParameters", {"iclora_model": ["71", 0]}),
                   ("71", "LoraLoaderModelOnly", {"lora_name": "control.safetensors", "strength_model": 1.0}),
                   guides=1)
    graph["12"]["inputs"]["video_latent"] = ["40", 0]
    before = _price(graph)
    graph["40"]["inputs"]["iclora_parameters"] = ["70", 0]
    assert _price(graph) - before == _pooled((ROWS + 880) * row) - _pooled((ROWS + 880) * EVEN)


@pytest.mark.parametrize("factor,frames,rows,latent", [
    ("2", 121, 16 * 220, 16), ("1", 121, 16 * 880, 16), ("2", 17, 3 * 220, 3), ("2", None, 880, 1)])
def test_a_smaller_ic_lora_guide_costs_the_rows_that_reach_the_blocks(files, factor, frames, rows, latent):
    """ComfyUI drops the filler cells of a guide encoded at half the size; a clip of unknown length costs one frame."""
    _file(files / "loras", "control.safetensors", {"lora": [1]}, {"reference_downscale_factor": factor})
    graph = _graph(("70", "GetICLoRAParameters", {"iclora_model": ["71", 0]}),
                   ("71", "LoraLoaderModelOnly", {"lora_name": "control.safetensors", "strength_model": 1.0}),
                   ("72", "RepeatImageBatch", {"image": ["73", 0], "amount": frames or 1}), guides=1)
    graph["40"]["inputs"].update({"iclora_parameters": ["70", 0], "image": ["72" if frames else "73", 0]})
    priced = ltx25_activation.rows_from_prompt_graph(graph)
    assert (priced.guides, priced.guide_video, priced.video) == (1, rows, ROWS + rows)
    assert f" {rows} of those video rows over {latent} latent frame(s)" in ltx25_activation._extras_clause(priced)


@pytest.mark.parametrize("small,row", [((640, 352, 121), SHARDED), (CLIP, EVEN)])
def test_a_latent_guide_is_charged_where_its_canvas_is_smaller(artifacts, small, row):
    graph = _graph(("50", "LTXVAddLatentGuide", {"latent": ["10", 0], "guiding_latent": ["21", 0],
                                                "latent_idx": 0, "strength": 1.0}),
                   ("21", "DGXMonarchSamplerCustom", {"latent_image": ["30", 0]}),
                   _join("50"), second=small)
    assert _added(graph) == _pooled(ROWS * row)


def test_an_upsampled_guide_shows_no_size(artifacts):
    graph = _graph(("50", "LTXVAddLatentGuide", {"latent": ["10", 0], "guiding_latent": ["31", 0],
                                                "latent_idx": 0, "strength": 1.0}),
                   ("31", "LTXVLatentUpsampler", {"samples": ["30", 0]}),
                   _join("50"), second=(640, 352, 121))
    assert _added(graph) == _pooled(ROWS * EVEN)


# 5. The video-only LTXV holds a row a token under any mask, and only its file says it is one.
# Its rows are narrower than the 15 charged, so it pays nothing for the pool.

LTXV = {"adaln_single.emb.timestep_embedder.linear_1.bias": [1], "patchify_proj.weight": [1, 1],
        "transformer_blocks.0.attn1.to_q.weight": [1, 1]}
AUDIO = {"audio_adaln_single.linear.weight": [1, 1]}


@pytest.mark.parametrize("tensors,row,tenths", [(LTXV, SHARDED, 10), ({**LTXV, **AUDIO}, EVEN, 11)],
                         ids=["LTXV", "LTX 2.3"])
@pytest.mark.parametrize("mask", ["start image canvas", "start image", "frozen", "solid", "guide"])
def test_any_mask_is_charged_a_row_a_token_on_a_video_only_model(files, tensors, row, tenths, mask):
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
    assert _price(masked) - _price(plain) == rows * row * tenths // 10


@pytest.mark.parametrize("inpaint", [False, True], ids=["VAEEncode", "VAEEncodeForInpaint"])
@pytest.mark.parametrize("tensors", [LTXV, {**LTXV, **AUDIO}], ids=["LTXV", "LTX 2.3"])
def test_an_even_mask_on_an_encoded_clip_is_named_for_either_model(files, tensors, inpaint):
    _file(files / "diffusion_models", "video.safetensors", tensors)
    graph = _encoded("61", inpaint=inpaint, latent="50", audio_canvas=False, dit="video.safetensors")
    assert UNPLACED in rig._terms(graph, sp=2).activation_note


def test_a_graph_with_both_models_does_not_say_which_one_an_even_mask_meets(files):
    _file(files / "diffusion_models", "video.safetensors", LTXV)
    _file(files / "diffusion_models", "av.safetensors", {**LTXV, **AUDIO})
    graph = _graph(("50", "LTXVFreezeLatent", {"latent": ["10", 0]}), latent="50", dit="video.safetensors")
    before = _price(graph)
    graph["5"] = {"class_type": "DGXMonarchUNETLoader", "inputs": {"unet_name": "av.safetensors"}}
    assert before - _price(graph) == ROWS * SHARDED - _pooled(ROWS * EVEN)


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
    assert "the noise mask adds 18.6 GiB" in message


@pytest.mark.parametrize("te,mask,need", [
    (rig.TE_BF16_NAME, None, 107.9), (rig.TE_BF16_NAME, SOLID, 113.4), (rig.TE_INT8_NAME, SOLID, 101.7)])
def test_an_even_mask_moves_the_wall_by_what_it_adds(monkeypatch, loader_rig, te, mask, need):
    """4K at 121 frames on the BF16 model. With the BF16 text encoder an even mask, as image to
    video sets one, takes it past 112 GiB; with the INT8 one it still loads there."""
    graph = _graph(canvas=rig.CONFIG_4K, te=te) if mask is None else _graph(
        mask, _set_mask("50", "10", mask[0]), _join("50"), canvas=rig.CONFIG_4K, te=te)
    rig._set_mem(monkeypatch, need - 0.1)
    message = rig._refuse(rig._Mesh(), rig.DIT_BF16_NAME, graph)
    assert ("the noise mask, which a start image or a guide also sets, adds 5.5 GiB" in message) is (mask is not None)
    rig._set_mem(monkeypatch, need + 0.1)
    assert loader_preflight.preflight_loader_footprint(rig._Mesh(), rig.DIT_BF16_NAME, {}, graph) is None


def test_a_refusal_names_a_mask_on_an_encoded_clip(monkeypatch, loader_rig):
    """The load is refused for its weights; the text says the mask is not in the price."""
    rig._set_mem(monkeypatch, 20.0)
    graph = _encoded("60", latent="50", audio_canvas=False)
    assert UNPLACED in rig._refuse(rig._Mesh(), rig.DIT_BF16_NAME, graph)
