"""Radiance on ``auto``: a pair of different text rows the driver reads skips the cfg rows.

The sampler's tag (nodes/called_rows.py) gives the driver every entry's rows,
so a pair of two entries, a ControlNet, a timestep range or an area is read as
the Worker reads it (tests/test_uly4_padded_fold.py). Only a conditioning the
tag cannot read at all still keeps cfg2 where the rows keep an equal pair.

Radiance reads as Chroma, and Chroma's cfg2 rows take only a prompt and a
negative of different text rows. cfg2 makes them one batch by padding the
shorter one with a joint attention mask, which a pixel-space latent has no grid
for, so the Worker refuses that pair on cfg2. One predicate decides both sides
(``cfg_parallel.pixel_space_pad_refused``): the Worker before it pads, and auto
before it picks a cfg row, which it then skips for the family's Ulysses route.
Both ask it about the grid after stock's empty-latent fix on the model's latent
format, so a stock Empty Latent Image of 4 channels reads as Radiance's 3, and
a 3-channel zero latent on Chroma's format reads as Chroma's 16. The driver
tests here hand the detection stand-in formats with stock's values; the
real-ComfyUI case reads ComfyUI's own formats.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import family_select, topology_cfg_evidence
from dgx_monarch.actor.sampling import equalize_cond_lengths
from dgx_monarch.adapters import cfg_parallel
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.adapters.flux_family import ChromaAdapter, FluxAdapter
from dgx_monarch.nodes import common
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.topology import choose_auto_topology

PIXEL = torch.zeros(1, 3, 1024, 1024)     # Radiance's latent: the picture itself
LATENT = torch.zeros(1, 16, 128, 128)     # Chroma's


def _pair(positive_rows, negative_rows):
    return ([[torch.zeros(1, positive_rows, 8), {}]], [[torch.zeros(1, negative_rows, 8), {}]])


@pytest.mark.parametrize(("adapter", "latent", "refused"), [
    (ChromaAdapter(), PIXEL, True), (ChromaAdapter(), LATENT, False),
    # Flux pads nothing, so no mask needs the latent grid.
    (FluxAdapter(), PIXEL, False), (FluxAdapter(), LATENT, False),
])
def test_one_predicate_decides_the_worker_refusal(adapter, latent, refused):
    """The Worker refuses a pair of different rows on cfg2 exactly where the predicate says."""
    assert cfg_parallel.pixel_space_pad_refused(adapter.cfg_cond_padding, latent.shape) is refused
    positive, negative = _pair(7, 4)
    if refused:
        with pytest.raises(UnsupportedModelError, match="pixel-space cfg-parallel"):
            equalize_cond_lengths(adapter, positive, negative, latent)
    else:
        equalize_cond_lengths(adapter, positive, negative, latent)
    # An equal pair needs no pad, so nothing refuses whatever the latent.
    equalize_cond_lengths(adapter, *_pair(7, 7), latent)


@pytest.mark.parametrize(("quant", "megapixels", "row", "route"), [
    # Below 1.2 MP Chroma has only its cfg2 row, so the pair takes the fallback row, as an
    # equal pair of the same kind does today; above it, the family's Ulysses rows.
    ("bf16", 1.05, 99, "uly2"), ("int8", 1.05, 99, "uly2"), ("fp8", 1.05, 99, "uly2"),
    ("bf16", 1.5, 22, "uly2"), ("int8", 1.5, 22, "uly2"), ("fp8", 1.5, 21, "uly2"),
])
def test_auto_skips_a_cfg_row_the_pair_would_be_refused_on(quant, megapixels, row, route):
    plain = choose_auto_topology("chroma", quant, megapixels, 2, cfg_value=4.0, pair_differs=True)
    assert plain.topology.describe() == "cfg2"
    decision = choose_auto_topology("chroma", quant, megapixels, 2, cfg_value=4.0,
                                    pair_differs=True, cfg_refused=True)
    assert decision.topology.describe() == route and decision.rule.row == row
    assert decision.sage is False  # row 21's SAGE does not give one GPU's picture
    assert f"cfg2 table row {plain.rule.row} cannot equalize this pair's prompt lengths" \
        in decision.reason


def test_a_pair_the_sequence_forward_refuses_keeps_the_cfg_row():
    """With no sequence route to fall to, the pair stays where it is today and meets the
    refusal that names what runs it."""
    decision = choose_auto_topology("chroma", "bf16", 1.05, 2, cfg_value=4.0, pair_differs=True,
                                    cfg_refused=True, sequence_refused=True)
    assert decision.topology.describe() == "cfg2"


# Stand-ins with the values of comfy.latent_formats.ChromaRadiance and .Flux (Chroma's).
RADIANCE_FORMAT = SimpleNamespace(latent_channels=3, spacial_downscale_ratio=1,
                                  latent_dimensions=2, temporal_downscale_ratio=1)
CHROMA_FORMAT = SimpleNamespace(latent_channels=16, spacial_downscale_ratio=8,
                                latent_dimensions=2, temporal_downscale_ratio=1)


def _resolve(monkeypatch, tmp_path, latent, pair_differs, *, latent_format, family="chroma",
             spatial_tag=None, weight_dtype="default", cfg=4.0):
    """resolve_topology on a header comfy's detection names with ``latent_format``."""
    from dgx_monarch import render_memory_price

    path = tmp_path / "model.safetensors"
    path.write_bytes(b"")
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_full_path = lambda _kind, _name: str(path)
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    monkeypatch.setattr(common, "sniff_checkpoint_for_topology", lambda _path: (family, "bf16"))
    if weight_dtype == "default":
        monkeypatch.setattr(common, "file_tags", lambda *_args: {})
    else:   # the file's own tags decide a cast file's route: one BF16 tensor, read for real
        header = json.dumps({"w": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}})
        path.write_bytes(len(header).to_bytes(8, "little") + header.encode() + b"\0\0")
        monkeypatch.setattr(common, "file_tags", topology_cfg_evidence.file_tags)
    monkeypatch.setattr(render_memory_price, "detect_comfy_model_config",
                        lambda _path: SimpleNamespace(latent_format=latent_format))
    model = ModelSpec(
        mesh=MeshSpec(handle=SimpleNamespace(world=2), topology_preset="auto",
                      attention="TORCH_FLASH", sync_ulysses=True,
                      worker_args={family_select.WORKER_ARG_KEY: family}),
        unet_name="model.safetensors", options={"weight_dtype": weight_dtype})
    return common.resolve_topology(model, latent, cfg, pair_differs=pair_differs,
                                   size_tags=(spatial_tag, None))


# What a Radiance graph hands the sampler: its own empty latent, stock's Empty Latent
# Image (4 channels, tagged 8) and a 16-channel empty latent (tagged 8), all 1024 square.
RADIANCE_LATENTS = {"radiance-empty": (PIXEL, None),
                    "empty-latent-image": (torch.zeros(1, 4, 128, 128), 8),
                    "sixteen-channels": (torch.zeros(1, 16, 128, 128), 8)}


@pytest.mark.parametrize("name", sorted(RADIANCE_LATENTS))
def test_the_driver_reads_the_fixed_grid_and_sends_a_radiance_pair_to_ulysses(
        monkeypatch, tmp_path, name):
    """The Worker fixes an empty latent to the model's format before it pads, so auto
    asks about that grid too: every empty latent a Radiance graph can wire reads as
    Radiance's 3 channels, and a pair of different rows skips cfg2."""
    latent, tag = RADIANCE_LATENTS[name]
    topology, _sage, reason = _resolve(monkeypatch, tmp_path, latent, True,
                                       latent_format=RADIANCE_FORMAT, spatial_tag=tag)
    assert topology.describe() == "uly2"
    assert "cannot equalize this pair's prompt lengths on a pixel-space latent" in reason
    # An equal pair takes Ulysses as before.
    assert _resolve(monkeypatch, tmp_path, latent, False, latent_format=RADIANCE_FORMAT,
                    spatial_tag=tag)[0].describe() == "uly2"


ROUTE_WORDS = {"uly2": "Ulysses", "cfg2": "cfg-parallel"}


def test_the_shipped_graphs_note_names_the_route_auto_takes(monkeypatch, tmp_path):
    """The template's note tells the user which route ``auto`` takes. The graph as
    committed is read for what decides that (the loader's cast, a negative zeroed
    from the prompt and so an equal pair, the canvas, the cfg), the route is
    resolved, and the note is held to it; then the same for the one change the
    note names, a cast to FP8 at load, on both sides of the size it gives."""
    graph = json.loads((Path(__file__).resolve().parents[1] / "example_workflows"
                        / "dgx-monarch-radiance-t2i.json").read_text(encoding="utf-8"))
    nodes = {node["type"]: node for node in graph["nodes"]}
    links = {link[0]: link for link in graph["links"]}

    def source(node_type, input_name):
        (slot,) = [i for i in nodes[node_type]["inputs"] if i["name"] == input_name]
        (origin,) = [n for n in graph["nodes"] if n["id"] == links[slot["link"]][1]]
        return origin

    assert nodes["DGXMonarchInit"]["widgets_values"][0] == "auto"
    assert nodes["DGXMonarchUNETLoader"]["widgets_values"][1] == "default"
    zeroed = source("DGXMonarchKSampler", "negative")
    assert zeroed["type"] == "ConditioningZeroOut"
    assert source("ConditioningZeroOut", "conditioning") is source("DGXMonarchKSampler",
                                                                  "positive")
    width, height, batch = nodes["EmptyChromaRadianceLatentImage"]["widgets_values"]
    cfg = nodes["DGXMonarchKSampler"]["widgets_values"][3]
    assert (width, height, batch, cfg) == (1024, 1024, 1, 3.5)

    def route(side, weight_dtype="default"):
        return _resolve(monkeypatch, tmp_path, torch.zeros(batch, 3, side, side), False,
                        latent_format=RADIANCE_FORMAT, weight_dtype=weight_dtype,
                        cfg=cfg)[0].describe()

    note = " ".join(nodes["Note"]["widgets_values"][0].split())
    shipped = route(height)
    assert f"this graph as shipped (a BF16 file and the zeroed negative, so an equal pair) " \
           f"takes {ROUTE_WORDS[shipped]} on topology=auto" in note
    other = ROUTE_WORDS[{"uly2": "cfg2", "cfg2": "uly2"}[shipped]]
    assert f"picks {other}" not in note and f"takes {other} on topology=auto" not in note
    # The one exception the note names, and the size it gives for it (1.64 MP).
    assert "auto takes cfg-parallel only when the file is cast to FP8 at load, up to 1.64 MP, " \
           "and asks for Ulysses above it" in note
    assert route(height, "fp8_e4m3fn") == "cfg2"
    assert 1280 * 1280 < 1.64e6 < 1288 * 1288
    assert route(1280, "fp8_e4m3fn") == "cfg2" and route(1288, "fp8_e4m3fn") == "uly2"
    assert route(1280) == route(1288) == shipped


@pytest.mark.parametrize("family", ["chroma", "longcat"])
def test_a_three_channel_zero_latent_on_a_latent_format_keeps_its_cfg2_row(
        monkeypatch, tmp_path, family):
    """The Worker turns a 3-channel zero latent into Chroma's or LongCat's 16-channel grid,
    which it pads, so auto keeps the cfg2 row for a pair of different rows."""
    latent = torch.zeros(1, 3, 128, 128)
    for candidate in (latent, LATENT):
        topology, _sage, reason = _resolve(monkeypatch, tmp_path, candidate, True,
                                           latent_format=CHROMA_FORMAT, family=family)
        assert topology.describe() == "cfg2", reason


def test_comfys_own_formats_give_the_same_grids():
    """The stand-ins carry ComfyUI's values (real ComfyUI; the comfy-canary job runs it)."""
    from dgx_monarch.sampling_contract import fixed_latent_shape
    from real_comfy_helpers import real_comfy

    with real_comfy("radiance-auto", "comfy.latent_formats") as (_ops, formats):
        for real, stand_in in ((formats.ChromaRadiance(), RADIANCE_FORMAT),
                               (formats.Flux(), CHROMA_FORMAT)):
            for latent, tag in [*RADIANCE_LATENTS.values(), (torch.zeros(1, 3, 128, 128), None)]:
                assert fixed_latent_shape(latent, real, tag) == \
                    fixed_latent_shape(latent, stand_in, tag)
