"""Radiance on ``auto``: a pair of different text rows never lands on a cfg row it refuses.

Radiance reads as Chroma, and Chroma's cfg2 rows take only a prompt and a
negative of different text rows. cfg2 makes them one batch by padding the
shorter one with a joint attention mask, which a pixel-space latent has no grid
for, so the Worker refuses that pair on cfg2. One predicate decides both sides
(``cfg_parallel.pixel_space_pad_refused``): the Worker before it pads, and auto
before it picks a cfg row, which it then skips for the family's Ulysses route.
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import family_select, latent_scale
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
    (FluxAdapter(), PIXEL, True), (FluxAdapter(), LATENT, False),
])
def test_one_predicate_decides_the_worker_refusal(adapter, latent, refused):
    """The Worker refuses a pair of different rows on cfg2 exactly where the predicate says."""
    assert cfg_parallel.pixel_space_pad_refused(adapter.cfg_cond_padding, latent) is refused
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
    assert f"cfg2 table row {plain.rule.row} cannot equalize this pair's prompt lengths" \
        in decision.reason


def test_a_pair_the_sequence_forward_refuses_keeps_the_cfg_row():
    """With no sequence route to fall to, the pair stays where it is today and meets the
    refusal that names what runs it."""
    decision = choose_auto_topology("chroma", "bf16", 1.05, 2, cfg_value=4.0, pair_differs=True,
                                    cfg_refused=True, sequence_refused=True)
    assert decision.topology.describe() == "cfg2"


def _resolve(monkeypatch, tmp_path, latent, pair_differs, family="chroma"):
    path = tmp_path / "radiance.safetensors"
    path.write_bytes(b"")
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_full_path = lambda _kind, _name: str(path)
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    monkeypatch.setattr(common, "sniff_checkpoint_for_topology", lambda _path: (family, "bf16"))
    monkeypatch.setattr(common, "file_tags", lambda *_args: {})
    monkeypatch.setattr(latent_scale, "comfy_spatial_downscale",
                        lambda _path: 1 if latent.shape[1] == 3 else 8)
    model = ModelSpec(
        mesh=MeshSpec(handle=SimpleNamespace(world=2), topology_preset="auto",
                      attention="TORCH_FLASH", sync_ulysses=True,
                      worker_args={family_select.WORKER_ARG_KEY: family}),
        unet_name="radiance.safetensors", options={})
    return common.resolve_topology(model, latent, 4.0, pair_differs=pair_differs)


def test_the_driver_reads_the_latent_and_sends_a_radiance_pair_to_ulysses(monkeypatch, tmp_path):
    topology, _sage, reason = _resolve(monkeypatch, tmp_path, PIXEL, pair_differs=True)
    assert topology.describe() == "uly2"
    assert "cannot equalize this pair's prompt lengths on a pixel-space latent" in reason
    # Chroma's own latent keeps its cfg2 row, and an equal pair takes Ulysses as before.
    assert _resolve(monkeypatch, tmp_path, LATENT, pair_differs=True)[0].describe() == "cfg2"
    assert _resolve(monkeypatch, tmp_path, PIXEL, pair_differs=False)[0].describe() == "uly2"
