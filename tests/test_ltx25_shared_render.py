"""What the loader adds to an LTX price where ranks share one render, held to the records.

The worker floor was read right after a load. A Worker that shares a render with another holds
more once the first forward has run: the buffers of the exchange and what the load left in the
process. ``TEXT_TO_VIDEO`` and ``IMAGE_TO_VIDEO`` are what a fresh Worker held beside its weights
in a render, on two DGX Sparks in November 2026: its private, shared and GPU memory at their
highest together, less the checkpoint. No render had a LoRA. Each row is the most that any Worker of that kind read.

CPU only, no ComfyUI.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import test_ltx25_activation_preflight as rig
from dgx_monarch import box_names, driver_footprint, ltx25_activation, ltx25_degree
from dgx_monarch.ltx25_calibration import LTX_RANK_FLOOR_BYTES, LTX_SHARED_RENDER_BYTES
from dgx_monarch.nodes import graph_load_price, graph_twins, loader_graph, loader_preflight

_clean_module_state, artifacts, loader_rig = rig._clean_module_state, rig.artifacts, rig.loader_rig

GIB = 2 ** 30
CLIP = (1280, 704, 121)

# checkpoint, canvas, preset, Workers read, the most one held in GiB
TEXT_TO_VIDEO = [
    ("LTX 2.3 FP8", (512, 512, 57), "uly2", 8, 10.51),
    ("LTX 2.3 FP8", CLIP, "auto", 36, 15.45),
    ("LTX 2.5 INT8", CLIP, "auto", 6, 15.03),
    ("LTX 2.3 FP8", CLIP, "dp2", 6, 8.31),
]
# Image to video, and guides for LTX 2.5: over their price, and under it with half the reserve.
IMAGE_TO_VIDEO = [
    ("LTX 2.3 FP8", CLIP, "auto", 4, 16.77),
    ("LTX 2.5 INT8", CLIP, "auto", 12, 16.88),
]


def _price(canvas, preset: str, world: int = 2, **graph):
    """The charge and its note, as the loader makes them for this mesh."""
    degree = loader_graph.activation_sp_degree(rig._Mesh(preset, world), "ltx")
    terms = rig._terms(rig._graph(canvas, audio_canvas=False, **graph), sp=degree)
    return terms.activation_bytes, terms.activation_note, degree


def _rows_alone(canvas, degree: int) -> int:
    rows = ltx25_activation.video_rows(*canvas)
    return (-(-rows // degree) * ltx25_activation.LTX_SHARDED_VIDEO_ROW_BYTES
            + rows * ltx25_activation.LTX_REPLICATED_VIDEO_ROW_BYTES)


@pytest.mark.parametrize("model,canvas,preset,workers,held", TEXT_TO_VIDEO)
def test_the_price_is_at_or_above_what_a_worker_held(artifacts, model, canvas, preset, workers, held):
    """Text to video. A price under a record would let a render through that does not fit."""
    priced = _price(canvas, preset)[0] / GIB
    assert held <= priced, f"{model} on {preset}: {held} GiB held by one of {workers} Workers, {priced:.2f} priced"


@pytest.mark.parametrize("model,canvas,preset,workers,held", IMAGE_TO_VIDEO)
def test_the_loaders_reserve_covers_what_image_to_video_holds_more(artifacts, model, canvas, preset, workers, held):
    """The price holds the noise mask that a start image sets. The reserve has to hold the rest with room over."""
    graph = rig._graph(canvas, audio_canvas=False)
    graph["10"]["class_type"] = "LTXVImgToVideo"
    graph["20"] = {"class_type": "DGXMonarchSamplerCustom", "inputs": {"latent_image": ["10", 0]}}
    degree = loader_graph.activation_sp_degree(rig._Mesh(preset, 2), "ltx")
    priced = rig._terms(graph, sp=degree).activation_bytes / GIB
    assert priced == pytest.approx(_price(canvas, preset)[0] / GIB + 0.59, abs=0.01)
    reserve = driver_footprint.reserve_bytes({}) / GIB
    assert priced < held < priced + reserve / 2, f"{model}: {held} GiB held by one of {workers} Workers"


def test_the_floor_alone_was_under_every_record_of_a_shared_render():
    """Why the term is there, and that it is not needed where each rank renders clips of its own."""
    for _model, canvas, preset, _workers, held in TEXT_TO_VIDEO:
        shared = preset != "dp2"
        alone = (LTX_RANK_FLOOR_BYTES + _rows_alone(canvas, 2 if shared else 1)) / GIB
        assert (alone < held) is shared, (canvas, preset)


@pytest.mark.parametrize("preset,world,shared", [
    ("uly2", 2, True), ("ring2", 2, True), ("uly2+fsdp", 2, True), ("auto", 2, True), ("auto", 4, True),
    ("cfg2", 2, True), ("uly2+cfg2", 4, True), ("uly2", 4, True),
    ("dp2", 2, False), ("single", 2, False), ("single", 1, False), ("auto", 1, False), ("uly2", 1, False),
    ("stock", 2, False),
])
def test_only_ranks_that_share_a_render_pay_the_term(artifacts, preset, world, shared):
    """Sequence and cfg ranks exchange tensors inside a render. A dp rank and one GPU do not."""
    priced, note, degree = _price(CLIP, preset, world)
    assert priced == (LTX_RANK_FLOOR_BYTES + _rows_alone(CLIP, int(degree))
                      + (LTX_SHARED_RENDER_BYTES if shared else 0))
    clause = f"and {LTX_SHARED_RENDER_BYTES / GIB:.1f} GiB that a Worker holds where ranks share one render"
    assert (clause in note) is shared


def test_auto_pays_the_term_for_a_batch_it_splits_and_still_shards(artifacts):
    """Four Sparks and two clips: two ranks share each clip."""
    assert _price(CLIP, "auto", 4, batch=2)[0] == _price(CLIP, "uly2", 2)[0]


@pytest.mark.parametrize("preset,world", [("uly2", 2), ("cfg2", 2), ("dp2", 2), ("single", 1), ("auto", 4)])
@pytest.mark.parametrize("canvas", [CLIP, rig.CONFIG_4K])
def test_the_longest_clip_and_the_price_agree(artifacts, preset, world, canvas):
    """``max_video_rows`` reads the price backwards: at a clip's own price it names that clip."""
    priced, _note, degree = _price(canvas, preset, world)
    rows = ltx25_activation.video_rows(*canvas)
    assert ltx25_activation.max_video_rows(priced, degree) == rows
    assert ltx25_activation.max_video_rows(priced - 1, degree) < rows


# At the loader node, by the memory each case asks for.

def _asks(monkeypatch, mesh, canvas, gib: float, sound: bool = True) -> str:
    """The refusal at this much free memory, or nothing where the loader lets it through."""
    rig._set_mem(monkeypatch, gib)
    try:
        loader_preflight.preflight_loader_footprint(mesh, rig.DIT_BF16_NAME, {},
                                                    rig._graph(canvas, audio_canvas=sound))
    except driver_footprint.DriverFootprintCapacityError as exc:
        return str(exc)
    return ""


def _mesh(preset: str, world: int = 2):
    """A mesh with one GPU on each of its boxes, the first of them this one, so a shard build is priced as one."""
    mesh = rig._Mesh(preset, world)
    mesh.handle.owns_hosts, mesh.handle.world, mesh.handle.gpus_per_host = True, world, 1
    mesh.handle.config = SimpleNamespace(worker_args={}, hosts=tuple(
        SimpleNamespace(name=name) for name in ("localhost", "192.0.2.2", "192.0.2.3", "192.0.2.4")[:world]))
    return mesh


def _beside_the_weights(canvas, degree: int, sound: bool = True) -> int:
    """The reserve, the driver's models, the worker floor and the rows: everything but the term."""
    stack = rig._terms(rig._graph(canvas, audio_canvas=sound), sp=degree)
    return (driver_footprint.reserve_bytes({}) + stack.models_bytes + stack.activation_bytes
            - (LTX_SHARED_RENDER_BYTES if degree > 1 else 0))


@pytest.mark.parametrize("sound", [True, False], ids=["sound", "silent"])
@pytest.mark.parametrize("preset,degree", [("uly2", 2), ("auto", 2), ("cfg2", 1), ("uly2+fsdp", 2)])
def test_a_model_the_workers_hold_is_not_charged_the_term_again(monkeypatch, loader_rig, preset, degree, sound):
    """The Workers held this model at the last reading, so free memory has the term already. Asking
    for it twice would refuse a second queue of a render that just ran. A batch without sound can
    split over data-parallel ranks, so its degree is worked out again and must keep that word."""
    mesh = _mesh(preset)
    assert not _asks(monkeypatch, mesh, CLIP, 200.0, sound)
    loader_graph.reset_charged_artifacts()  # ComfyUI dropped the driver's own models, the Workers kept theirs
    held = _beside_the_weights(CLIP, degree, sound) / GIB
    assert not _asks(monkeypatch, mesh, CLIP, held + 0.01, sound)
    loader_graph.reset_charged_artifacts()
    said = _asks(monkeypatch, mesh, CLIP, held - 0.01, sound)
    assert "render activations" in said and "where ranks share one render" not in said

    # Once the fleet's Workers are gone the load is to come again, and the term with it.
    loader_preflight.reset_memos()
    assert "where ranks share one render" in _asks(monkeypatch, mesh, CLIP, held + 0.01, sound)


def _least(monkeypatch, mesh, canvas, wanted) -> float:
    """The least free memory, to 0.01 GiB, from which on the loader's answer is ``wanted``."""
    low, high = 5.0, 300.0
    while high - low > 0.01:
        middle = (low + high) / 2
        loader_preflight.reset_memos()
        low, high = (low, middle) if wanted(_asks(monkeypatch, mesh, canvas, middle)) else (middle, high)
    return high


@pytest.mark.parametrize("canvas", [CLIP, rig.CONFIG_4K, (3840, 2176, 361)])
@pytest.mark.parametrize("batch", [2, 4])
def test_a_shared_layout_never_needs_less_than_dp_on_the_same_sparks(canvas, batch):
    """So the advice names neither for a render on a dp preset, unless it gets more Sparks."""
    assert "From a dp preset neither helps on the same number of Sparks" in driver_footprint.SPLIT_SEQUENCE
    graph = rig._graph(canvas, audio_canvas=False, batch=batch)
    price = {preset: rig._terms(graph, sp=ltx25_degree.sp_degree_for_mesh(rig._Mesh(preset, 2))).activation_bytes
             for preset in ("dp2", "uly2", "cfg2")}
    assert price["dp2"] < min(price["uly2"], price["cfg2"])


def test_a_model_that_comfyui_manages_is_not_charged_the_term(monkeypatch, loader_rig):
    """It need not fit whole. Its price is one Spark's with the rows of two, in the refusal and in its offers."""
    monkeypatch.setattr(graph_twins, "twins_on_disk", lambda _folders, name, _below: (
        [(rig.TE_INT8_NAME, rig.TE_INT8)] if name == rig.TE_BF16_NAME else []))
    managed = _mesh("uly2")
    managed.worker_args["comfy_managed"] = True
    fits, offered = (lambda said: not said), (lambda said: not said or f"in place of {rig.TE_BF16_NAME}" in said)
    needs, offers = (_least(monkeypatch, managed, rig.CONFIG_4K, wanted) for wanted in (fits, offered))
    monkeypatch.setattr("dgx_monarch.ltx25_activation.LTX_SHARED_RENDER_BYTES", 0)
    assert needs == _least(monkeypatch, managed, rig.CONFIG_4K, fits)
    assert offers == _least(monkeypatch, managed, rig.CONFIG_4K, offered) < needs - 1


def test_an_offer_beside_a_held_model_leaves_the_term_out_too(monkeypatch, loader_rig):
    """The refusal names the INT8 text encoder up to what it saves, 11.7 GiB in the loader's price.
    With the term in the price of the offer that would end at 4.9."""
    monkeypatch.setattr(graph_twins, "twins_on_disk", lambda _folders, name, _below: (
        [(rig.TE_INT8_NAME, rig.TE_INT8)] if name == rig.TE_BF16_NAME else []))
    mesh = _mesh("uly2")
    assert not _asks(monkeypatch, mesh, CLIP, 200.0)
    loader_graph.reset_charged_artifacts()
    held = _beside_the_weights(CLIP, 2) / GIB
    saves = (rig._terms(rig._graph(CLIP), sp=2).models_bytes
             - rig._terms(rig._graph(CLIP, te=rig.TE_INT8_NAME), sp=2).models_bytes) / GIB
    offer = f"{rig.TE_INT8_NAME} (14.3 GiB) in place of {rig.TE_BF16_NAME}"
    assert offer in _asks(monkeypatch, mesh, CLIP, held - saves + 0.01)
    assert offer not in _asks(monkeypatch, mesh, CLIP, held - saves - 0.01)


@pytest.mark.parametrize("preset,degree", [("uly2", 2), ("cfg2", 1)])
def test_a_load_to_come_asks_for_the_term(monkeypatch, loader_rig, preset, degree):
    """At 4K the memory after the load decides, so the term is all of it asked for."""
    need = (rig.DIT_BF16 + _beside_the_weights(rig.CONFIG_4K, degree) + LTX_SHARED_RENDER_BYTES) / GIB
    assert _asks(monkeypatch, rig._Mesh(preset), rig.CONFIG_4K, need - 0.01)
    assert not _asks(monkeypatch, rig._Mesh(preset), rig.CONFIG_4K, need + 0.01)


def test_a_box_with_no_worker_is_not_charged_the_term(monkeypatch, loader_rig):
    monkeypatch.setattr(box_names, "driver_has_worker", lambda mesh: False)
    need = _beside_the_weights(CLIP, 2) / GIB
    assert not _asks(monkeypatch, rig._Mesh(), CLIP, need + 0.01)
    assert "where ranks share one render" not in _asks(monkeypatch, rig._Mesh(), CLIP, need - 0.01)


def test_a_worker_warm_with_another_model_pays_the_whole_term(monkeypatch, loader_rig):
    """It has part of the term already. The driver cannot see that, so the price errs high there."""
    mesh = rig._Mesh()
    rig._set_mem(monkeypatch, 200.0)
    loader_preflight.preflight_loader_footprint(mesh, rig.DIT_INT8_NAME, {}, rig._graph(CLIP, dit=rig.DIT_INT8_NAME))
    loader_graph.reset_charged_artifacts()
    need = (rig.DIT_BF16 + _beside_the_weights(rig.CONFIG_4K, 2) + LTX_SHARED_RENDER_BYTES) / GIB
    assert _asks(monkeypatch, mesh, rig.CONFIG_4K, need - 0.01)


@pytest.mark.parametrize("canvas", [CLIP, (1920, 1088, 121), (2560, 1440, 121), rig.CONFIG_4K])
@pytest.mark.parametrize("preset,world", [("dp2", 2), ("single", 1), ("cfg2", 2), ("uly2", 2), ("uly4", 4)])
def test_the_shard_build_is_offered_only_where_its_own_price_fits(monkeypatch, loader_rig, preset, world, canvas):
    """A refusal offers a pair's shard build. Its ranks share the render whatever this mesh's do."""
    offered = 0
    for half in range(100, 260):
        loader_preflight.reset_memos()
        if f"topology set to {graph_load_price.PAIR_PRESET}" in _asks(
                monkeypatch, _mesh(preset, world), canvas, half / 2):
            offered += 1
            loader_preflight.reset_memos()
            assert not _asks(monkeypatch, _mesh(graph_load_price.PAIR_PRESET), canvas, half / 2), half / 2
    assert offered
