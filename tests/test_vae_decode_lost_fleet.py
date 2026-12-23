"""A fleet lost while a split VAE decode is under way costs time, never the decode.

The mesh handle, the fault hook and its cleanup are the real ones, from the
driver fixture of test_restart_reattach (no Monarch, no ssh).
"""
from __future__ import annotations

import logging

import torch

from dgx_monarch import vae_decode_remote, vae_decode_route, vae_decode_telemetry
from test_lost_fleet_cleanup import _MeshFailure, _until
from test_lost_fleet_cleanup import driver as driver
from test_lost_fleet_cleanup import hooked as hooked
from test_vae_decode_driver_side import TILED, load_vae
from test_vae_decode_driver_side import vae_file as vae_file
from test_vae_decode_driver_side import vae_folder as vae_folder
from test_vae_decode_driver_side import wrappers as wrappers
from test_vae_decode_route import _Chunked, _route_for, _Sends
from test_vae_decode_split_comfy import comfy as comfy
from test_vae_decode_split_comfy import same_bytes

LOST = "rank 1 could not be asked for a unit (Decline: the mesh was stopped while this decode was under way)"


def test_a_fleet_lost_before_the_first_unit_leaves_the_decode_to_the_driver(
        comfy, vae_file, vae_folder, wrappers, hooked, monkeypatch):
    (vae_folder / "wan_small.safetensors").write_bytes(vae_file.read_bytes())
    vae = load_vae("wan_small.safetensors")
    handle = hooked.handle
    handle.setup_key, handle.worker_args_key = ("topology",), ("policy",)
    hooked.release.set()
    monkeypatch.setattr(vae_decode_route, "_ARMED", (lambda: handle, "cluster.toml"))
    monkeypatch.setattr(vae_decode_route, "armed_handle", lambda: handle)
    monkeypatch.setattr(vae_decode_route, "_decode_device", lambda _vae: "cuda")
    monkeypatch.setattr(vae_decode_remote, "remote_ranks", lambda _handle: [1])
    asked, weighed = [], vae_decode_remote.weighed_source
    monkeypatch.setattr(vae_decode_remote, "sender", lambda *_: lambda *unit: asked.append(unit))

    def lose(weighing):
        source = weighed(weighing)
        hooked.hook(_MeshFailure())
        assert _until(lambda: handle.setup_key is None)
        return source

    monkeypatch.setattr(vae_decode_remote, "weighed_source", lose)
    latent = torch.randn(1, 16, 3, 12, 12)
    with torch.inference_mode():
        expected = comfy.sd.VAE.decode_tiled.__wrapped__(vae, latent, **TILED)
        image = vae.decode_tiled(latent, **TILED)
    record = vae_decode_telemetry.last()
    assert same_bytes(image, expected) and not asked
    assert not record["split"] and record["reason"] == LOST


def test_a_fleet_lost_between_two_h3_decodes_leaves_the_second_to_the_driver(monkeypatch, caplog):
    """ComfyUI decodes a batch of MiniMax H3 latents one after another inside one routed decode."""
    from types import SimpleNamespace

    from dgx_monarch.vae_decode_families import H3_CHUNK
    from vae_decode_witness import h3_example

    fsm = _Chunked()
    peer = _Sends(_Chunked()._adaptive_decode)
    route = _route_for(monkeypatch, SimpleNamespace(first_stage_model=fsm), H3_CHUNK, peer)
    h3_example(monkeypatch, route.vae, peer)
    z = torch.randn(1, 24, 23, 4, 4, generator=torch.Generator().manual_seed(9))
    expected = fsm.decode_temporal(z)
    counts = []

    def batch():
        first = route.split_h3(fsm, z)
        counts.append((route.record.units, len(peer.built)))
        route.handle.setup_key = None
        return first, route.split_h3(fsm, z)

    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    assert all(same_bytes(image, expected) for image in route.run(batch))
    (units, sent), = counts
    assert len(peer.built) == sent and route.record.units == 2 * units
    assert route.record.split and not route.record.failures
    line, = [record.getMessage() for record in caplog.records if "VAE decode" in record.getMessage()]
    assert line.startswith("VAE decode split over 2 ranks") and line.endswith(f"; not every part was split: {LOST}")
