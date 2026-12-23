"""Real ComfyUI: two hosts with a CUDA GPU hold more than two on the CPU, and a decode splits there all the same.

With a CUDA GPU, ComfyUI's attention hands torch a list of kernels, and
comfy-kitchen registers two more backends, one of which ComfyUI switches off.
No other test here holds that, so a check that refused it would stay unseen
until a GPU ran it. Both processes hold it here, made by ComfyUI's own code
(``vae_two_process_helpers.gpu_host``). They still compute on the CPU, so these
tests say nothing about a GPU's kernels. Skipped where ComfyUI is not
importable.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

import vae_host_changes as change
from dgx_monarch import vae_decode_telemetry
from test_vae_decode_driver_side import load_vae
from test_vae_decode_driver_side import vae_folder as vae_folder
from test_vae_decode_driver_side import wrappers as wrappers
from test_vae_decode_dynamic_loader import FAMILIES
from test_vae_decode_split_comfy import comfy as comfy
from test_vae_decode_split_comfy import same_bytes
from test_vae_decode_two_processes import _decode_of, _splits
from test_vae_decode_two_processes import ranks as ranks
from test_vae_decode_two_processes import worker as worker
from vae_two_process_helpers import (
    as_served,
    cpu_host,
    gpu_defaults,
    gpu_host,
    in_prompt,
    save_for_load_vae,
    small_sizes,
)


@pytest.fixture
def gpu_hosts(comfy, vae_folder, wrappers, worker, ranks, monkeypatch):
    """Both processes as on a CUDA host, and what loads a small VAE of a family and hands it to a decode in a prompt."""
    def decode(family, work, flag="default"):
        channels = save_for_load_vae(family, vae_folder / "small.safetensors")
        as_served(monkeypatch, flag=flag)

        def node():
            with small_sizes(), gpu_defaults():
                vae = load_vae("small.safetensors")
            return work(vae, *_decode_of(vae, family, channels))

        return in_prompt(node)

    worker.ask("drop")
    try:
        worker.ask("call", gpu_host)
        gpu_host()
        yield decode
    finally:
        for undo in (change.undo, cpu_host):
            undo()
            worker.ask("call", undo)
        worker.ask("drop")


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_splits_between_two_gpu_hosts(comfy, gpu_hosts, family):
    gpu_hosts(family, lambda vae, *decode: _splits(comfy, vae, *decode, decodes=1))


def test_the_families_here_are_those_of_the_table_in_the_docs():
    text = (Path(__file__).parents[1] / "docs" / "MODELS.md").read_text(encoding="utf-8")
    table = re.search(r"^\| family \| VAE files the templates load \|.*\n\|[-|]+\|\n((?:\|.*\n)+)", text, re.MULTILINE)
    assert len(table[1].splitlines()) == len(FAMILIES)


def test_a_decode_that_hands_torch_the_list_splits(comfy, gpu_hosts, monkeypatch):
    """ComfyUI uses its list of kernels for large inputs only, and the small decodes above are below that."""
    from torch.nn import attention

    put, lists = attention._sdpa_kernel, []

    def noted(kernels, *args):
        lists.append(kernels)
        return put(kernels, *args)

    def large(vae, entry, latent, options):
        latent = torch.randn(1, latent.shape[1], 2, 48, 72, generator=torch.Generator().manual_seed(3))
        options = {**options, "tile_x": 48, "tile_y": 48, "overlap": 8}
        with monkeypatch.context() as patch:
            patch.setattr(attention, "_sdpa_kernel", noted)
            getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options)
        assert len(lists[0]) == 4
        _splits(comfy, vae, entry, latent, options, decodes=1)

    gpu_hosts("wan21", large, "--fp32-vae")


@pytest.mark.parametrize("side", ["driver", "worker"])
@pytest.mark.parametrize("family, name, said", [
    ("wan21", "kernel_order", "comfy.ops.SDPA_BACKEND_PRIORITY"),
    ("minimax_h3", "kernel_order", "attention"),
    ("minimax_h3", "eager_in_this_thread", "in this thread eager first"),
    ("ltx_na", "eager_first", "eager,cuda"),
    ("minimax_h3", "own_rope", "a function from outside ComfyUI and torch"),
])
def test_one_host_that_picks_its_kernels_otherwise_adds_no_unit(comfy, gpu_hosts, worker, family, name, said, side):
    def decode(vae, entry, latent, options):
        if side == "worker":  # after it loaded the VAE
            _splits(comfy, vae, entry, latent, options, decodes=1)
            worker.ask("call", change.make, name)
        else:
            change.make(name)
        stock = getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options)
        return stock, getattr(vae, entry)(latent, **options)

    stock, image = gpu_hosts(family, decode)
    record = vae_decode_telemetry.last()
    assert not record["split"] and not record["remote"] and same_bytes(image, stock), record
    assert said in " ".join([record["reason"], *record["failures"]]), record


@pytest.mark.parametrize("family", ["wan21", "hunyuan_video15", "minimax_h3"])
def test_a_worker_without_memory_for_its_attention_sends_no_unit(comfy, gpu_hosts, worker, family):
    """After the error ComfyUI computes Wan's and HunyuanVideo's attention by another formula, which rounds differently."""
    def decode(vae, entry, latent, options):
        stock = getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options)
        worker.ask("call", change.make, "no_memory_for_attention")
        return stock, getattr(vae, entry)(latent, **options)

    stock, image = gpu_hosts(family, decode)
    record = vae_decode_telemetry.last()
    assert not record["split"] and not record["remote"] and same_bytes(image, stock), record
    assert "out of memory" in record["failures"][0], record
