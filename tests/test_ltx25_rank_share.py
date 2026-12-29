"""The loader's LTX activation price asks for the clips one rank samples.

A data-parallel rank is handed its slice of the latent batch
(``actor/sampling.split_batch_for_dp``) before sequence parallelism shards the rows,
so both terms of the price, the sharded rows and the rows no sequence degree divides,
are that slice's. Every expected price here is made from the latent the shipped split
hands a rank and from the topology the submit resolves for the same batch. The price
stays that of the whole batch where no rank would hold a share: a batch dp does not
divide, which a named preset refuses and ``auto`` runs as sequence parallelism, and
video packed with audio, which dp refuses.
"""
from __future__ import annotations

import logging

import pytest
import torch

import test_ltx25_activation_preflight as rig
from dgx_monarch import ltx25_activation, ltx25_degree, topology
from dgx_monarch.actor import sampling
from dgx_monarch.ltx25_calibration import LTX_SHARED_RENDER_BYTES
from dgx_monarch.nodes import loader_graph, loader_preflight
from dgx_monarch.topology import PRESETS, Topology, choose_auto_topology, topology_from_preset

_clean_module_state, artifacts, loader_rig = rig._clean_module_state, rig.artifacts, rig.loader_rig

CLIP = (1280, 704, 121)    # 16 latent frames of 880 rows


def _priced(graph, preset: str, world: int) -> tuple[int, str]:
    """The charge as the loader preflight makes it for this mesh."""
    terms = loader_graph.driver_stack_terms(
        graph, family="ltx",
        sp_degree=loader_graph.activation_sp_degree(rig._Mesh(preset, world), "ltx"))
    return terms.activation_bytes, terms.activation_note


def _whole(batch: int, degree: int, canvas=CLIP) -> int:
    return ltx25_activation.activation_bytes(ltx25_activation.LTXRows(
        video=ltx25_activation.video_rows(*canvas, batch), resolved=True), degree)


def _degree(topology: Topology) -> ltx25_degree.SequenceDegree:
    """One rank's sequence degree on this layout, with the layout beside it."""
    degree = ltx25_degree.SequenceDegree(topology.sequence_parallel)
    degree.layout = topology
    return degree


def _submitted(preset: str, world: int, batch: int, quant: str = "bf16") -> Topology:
    if preset == "auto":
        return choose_auto_topology("ltx", quant, 0.9, world, batch_size=batch).topology
    return topology_from_preset(preset, world)


def _held(monkeypatch, topology: Topology, batch: int, canvas=CLIP) -> list[int]:
    """What each data-parallel rank's own slice costs, from the split the Workers run."""
    width, height, length = canvas
    latent = torch.zeros((batch, 128, (length - 1) // 8 + 1, height // 32, width // 32), device="meta")
    prices = []
    for rank in range(topology.dp):
        monkeypatch.setattr(sampling, "_dp_info", lambda rank=rank: (rank, topology.dp))
        clips, _channels, frames, rows, columns = sampling.split_batch_for_dp(latent).shape
        prices.append(ltx25_activation.activation_bytes(ltx25_activation.LTXRows(
            video=clips * frames * rows * columns, resolved=True), _degree(topology)))
    return prices


def _tiles(preset: str, world: int) -> bool:
    if preset == "auto":
        return True
    try:
        topology_from_preset(preset, world)
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("preset,world", [
    (preset, world) for preset in ("auto", *PRESETS) for world in (1, 2, 3, 4, 6, 8)
    if _tiles(preset, world)])
def test_the_price_is_what_one_rank_holds(monkeypatch, preset, world):
    for batch in (1, 2, 3, 4, 6, 8):
        topology = _submitted(preset, world, batch)
        priced, note = _priced(rig._graph(CLIP, batch=batch, audio_canvas=False), preset, world)
        if batch % topology.dp:
            with pytest.raises(RuntimeError, match="needs latent batch size divisible"):
                _held(monkeypatch, topology, batch)
            assert priced == _whole(batch, _degree(topology))
        else:
            assert {priced} == set(_held(monkeypatch, topology, batch)), (batch, topology)
        split = topology.dp > 1 and not batch % topology.dp
        assert (f"one of {topology.dp} data-parallel shares" in note) is split


@pytest.mark.parametrize("preset,world,batch,whole,share,joint", [
    ("dp2", 2, 4, 22_934_454_272, 15_091_105_792, False),
    ("dp2+fsdp", 2, 4, 22_934_454_272, 15_091_105_792, False),
    ("single", 2, 4, 22_934_454_272, 15_091_105_792, False),
    ("single", 4, 4, 22_934_454_272, 11_169_431_552, False),
    ("uly2", 4, 4, 16_705_912_832, 11_976_835_072, True),
    ("cfg2", 4, 4, 22_934_454_272, 15_091_105_792, True),
    ("uly4", 8, 4, 13_591_642_112, 10_419_699_712, True),
    ("auto", 4, 2, 10_419_699_712, 9_612_296_192, True),
    ("auto", 8, 4, 12_034_506_752, 9_612_296_192, True),
])
def test_the_price_in_bytes(preset, world, batch, whole, share, joint):
    """What the rows and the worker floor cost for the whole batch, and for one rank's share.
    A price as low as the whole batch's clips divided by dp and still sharded by the world
    would sit under what a rank holds. ``joint``: ranks still share each clip, which costs
    a Worker the same fixed part more in both."""
    more = LTX_SHARED_RENDER_BYTES if joint else 0
    degree = loader_graph.activation_sp_degree(rig._Mesh(preset, world), "ltx")
    assert _whole(batch, degree) == whole + more
    graph = rig._graph(CLIP, batch=batch, audio_canvas=False)
    assert _priced(graph, preset, world)[0] == share + more


@pytest.mark.parametrize("preset,world", [
    ("dp2", 2), ("single", 2), ("uly2", 4), ("ring2", 4), ("cfg2", 4), ("auto", 4), ("auto", 8)])
def test_video_packed_with_audio_keeps_the_whole_batch(monkeypatch, preset, world):
    """Data parallelism refuses a packed latent, so no rank holds a share of one."""
    batch = 4
    degree = loader_graph.activation_sp_degree(rig._Mesh(preset, world), "ltx")
    whole = ltx25_activation.activation_bytes(ltx25_activation.LTXRows(
        video=ltx25_activation.video_rows(*CLIP, batch),
        audio=ltx25_activation.audio_rows(CLIP[2], rig.FPS, batch), resolved=True), degree)
    assert _priced(rig._graph(CLIP, batch=batch), preset, world)[0] == whole

    packed = type("NestedTensor", (), {"unbind": lambda self: ()})()
    monkeypatch.setattr(sampling, "_dp_info", lambda: (0, 2))
    with pytest.raises(RuntimeError, match="packed multi-modality latents"):
        sampling.split_batch_for_dp(packed)


@pytest.mark.parametrize("world,batch,share,costliest", [
    (4, 4, 2, "folded"),    # 3 clips over 4 ranks cost more than 2 clips over 2
    (8, 8, 2, "split"),     # 3 clips over 8 ranks cost less than 2 clips over 2
])
def test_the_costliest_canvas_is_chosen_by_what_a_rank_holds(world, batch, share, costliest):
    """``auto`` folds every rank into the sequence degree for a batch of 3 and splits the
    other batch. A rank then holds 3 clips of the one and 2 of the other, and either can be
    the dearer, so neither the clips nor the rows in all name the canvas to charge."""
    graph = rig._graph(CLIP, batch=batch, audio_canvas=False)
    other = {"class_type": "EmptyLTXVLatentVideo", "inputs": {
        "width": 1280, "height": 704, "length": 121, "batch_size": 3}}
    prices = {"folded": _whole(3, world), "split": _whole(share, 2)}
    assert max(prices, key=prices.__getitem__) == costliest
    for nodes in ({**graph, "30": other}, {"30": other, **graph}):
        assert _priced(nodes, "auto", world)[0] == prices[costliest]


def test_a_guide_is_charged_whole_beside_the_split_batch():
    """A guide appends a batch-1 latent, which no rank splits."""
    graph = rig._graph(CLIP, batch=2, audio_canvas=False, guides=1)
    rows = ltx25_activation.video_rows(*CLIP) + 880
    assert _priced(graph, "dp2", 2)[0] == ltx25_activation.activation_bytes(
        ltx25_activation.LTXRows(video=rows, resolved=True), 1)


def test_the_auto_layout_is_the_one_auto_resolves():
    """The price reads the table; every shape auto can be asked for must give that row's
    degrees to a batch that splits."""
    for world in (2, 4, 6, 8):
        layout = loader_graph.activation_sp_degree(rig._Mesh("auto", world), "ltx").layout
        for quant in ("bf16", "int8", "fp8", "nvfp4", ""):
            for megapixels in (0.2, 0.9, 2.1, 8.3):
                topology = choose_auto_topology("ltx", quant, megapixels, world,
                                                batch_size=world).topology
                assert (topology.sequence_parallel, topology.dp, topology.cfg) == (
                    layout.sequence_parallel, layout.dp, layout.cfg)


@pytest.fixture
def topology_lines():
    """What the topology module logs. The pack's loggers do not propagate, so the test listens there."""
    lines: list[str] = []

    class Listener(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    listener = Listener()
    topology.log.addHandler(listener)
    yield lines
    topology.log.removeHandler(listener)


def test_pricing_resolves_no_topology_aloud(topology_lines):
    """The render logs its topology. A price that logged one too would name a choice
    nothing has made yet."""
    for preset in ("auto", "single", "dp2"):
        _priced(rig._graph(CLIP, batch=4, audio_canvas=False), preset, 4)
    assert topology_lines == []
    for preset in ("auto", "single"):
        _submitted(preset, 4, 4)
    assert len(topology_lines) == 2, "the render's own choice is heard here"


def test_a_mesh_without_a_known_layout_keeps_the_whole_batch():
    graph = rig._graph(CLIP, batch=4, audio_canvas=False)
    for preset in ("stock", "local", "uly2+other"):
        degree = ltx25_degree.sp_degree_for_mesh(rig._Mesh(preset, 2))
        assert _priced(graph, preset, 2)[0] == _whole(4, int(degree))
    assert loader_graph.driver_stack_terms(
        graph, family="ltx", sp_degree=1).activation_bytes == _whole(4, 1)


@pytest.mark.parametrize("preset", ["dp2", "single"])
def test_the_loader_admits_a_batch_whose_share_fits(monkeypatch, loader_rig, preset):
    """The whole batch's price refused these below 96 GiB on a pair."""
    graph = rig._graph(CLIP, batch=4, audio_canvas=False)
    mesh = rig._Mesh(preset, 2)
    rig._set_mem(monkeypatch, 92.0)
    assert loader_preflight.preflight_loader_footprint(mesh, rig.DIT_BF16_NAME, {}, graph) is None
    loader_preflight.reset_memos()
    rig._set_mem(monkeypatch, 80.0)
    assert "data-parallel shares of the batch" in rig._refuse(mesh, rig.DIT_BF16_NAME, graph)
