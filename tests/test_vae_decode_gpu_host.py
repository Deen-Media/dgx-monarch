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
import threading
from pathlib import Path

import pytest
import torch

import vae_host_changes as change
from dgx_monarch import vae_decode_telemetry
from dgx_monarch.actor import vae_decode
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
    def decode(family, work, flag="default", streams=2, dynamic=True):
        channels = save_for_load_vae(family, vae_folder / "small.safetensors")
        as_served(monkeypatch, dynamic, flag, streams)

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


def test_a_family_splits_between_two_gpu_hosts_under_the_classic_loader(comfy, gpu_hosts):
    gpu_hosts("minimax_h3", lambda vae, *decode: _splits(comfy, vae, *decode, decodes=1), dynamic=False)


def test_the_families_here_are_those_of_the_table_in_the_docs():
    names = {"MiniMax H3 video": "minimax_h3", "Wan 2.1": "wan21", "Wan 2.2 TI2V 5B": "wan22",
             "HunyuanVideo 1.0": "hunyuan_video", "HunyuanVideo 1.5": "hunyuan_video15",
             "LTX 2.5, diffusion decoder": "ltx_na", "LTX 2.3, and LTX 2.5's convolutional VAE": "ltx"}
    text = (Path(__file__).parents[1] / "docs" / "MODELS.md").read_text(encoding="utf-8")
    table = re.search(r"^\| family \| VAE files the templates load \|.*\n\|[-|]+\|\n((?:\|.*\n)+)", text, re.MULTILINE)
    rows = [line.split("|")[1].partition(" (")[0].strip() for line in table[1].splitlines()]
    assert sorted(names.get(row, row) for row in rows) == sorted(FAMILIES)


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


def test_a_memory_error_that_the_gpu_would_raise_again_is_taken_away_with_the_unit(comfy, monkeypatch):
    """CUDA can keep such an error for the next call. ComfyUI makes a call of its own for that and drops what it raises."""
    management, kept = comfy.sd.model_management, []

    def synchronize():
        if kept:
            raise kept.pop()

    monkeypatch.setattr(management, "synchronize", synchronize)
    error, again = (management.ACCELERATOR_ERROR("CUDA error: out of memory") for _ in range(2))
    kept.append(again)
    with pytest.raises(management.ACCELERATOR_ERROR) as raised, vae_decode._one_formula(management):
        management.raise_non_oom(error)
    assert raised.value is error
    management.synchronize()  # what the Worker does next on its GPU


@pytest.mark.parametrize("family, said", [
    ("wan21", "the decoder reads comfy.model_management.raise_non_oom, which this ComfyUI does not have"),
    ("minimax_h3", "has no attribute 'raise_non_oom'"),  # its attention has no other formula, so the unit meets it
])
def test_a_worker_that_cannot_see_the_out_of_memory_error_sends_no_unit_and_says_so(comfy, gpu_hosts, worker, caplog,
                                                                                    family, said):
    def decode(vae, entry, latent, options):
        stock = getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options)
        worker.ask("call", change.make, "no_report_of_full_memory")
        return stock, getattr(vae, entry)(latent, **options)

    stock, image = gpu_hosts(family, decode)
    record = vae_decode_telemetry.last()
    assert not record["split"] and not record["remote"] and same_bytes(image, stock), record
    assert said in record["failures"][0], record
    assert any(said in entry.getMessage() for entry in caplog.records if entry.levelname == "WARNING")


@pytest.mark.parametrize("name, splits_again", [
    ("error_in_a_convolution", False),
    ("error_that_is_raised", True),
    ("error_in_a_convolution_and_one_that_is_raised", False),
])
def test_a_worker_whose_convolutions_met_full_memory_adds_no_unit_until_it_restarts(comfy, gpu_hosts, worker, name,
                                                                                    splits_again):
    """torch goes on with another plan, which rounds differently, and keeps it when there is memory again."""
    def decode(vae, entry, latent, options):
        stock, seen = getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options), []
        worker.ask("call", change.make, name)
        for full in (True, False):
            worker.ask("call", change.memory_is_full, full)
            image = getattr(vae, entry)(latent, **options)
            assert same_bytes(image, stock)
            seen.append(vae_decode_telemetry.last())
        return seen

    first, second = gpu_hosts("wan21", decode)
    assert not first["split"] and "out of" in first["failures"][0], first
    assert second["split"] is splits_again, second
    assert splits_again or "to split again, finish or stop every other render" in second["failures"][0], second


def test_the_errors_that_torch_counts_are_read_on_a_gpu_only(monkeypatch):
    """The Worker's status() says what it counted after its last unit, or that torch counts none."""
    counts = {"native": 3, "cudaMallocAsync": 0}
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: backend)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda _device: {"num_ooms": counts[backend]})
    monkeypatch.setattr(vae_decode, "_COUNTED", {"num_ooms": None})
    monkeypatch.setattr(vae_decode, "_OTHER_PLANS", threading.Event())
    said = []
    for device, backend in (("cuda", "native"), ("cuda", "cudaMallocAsync"), ("cpu", "native")):  # noqa: B007 - the two stand-ins read it
        with vae_decode._same_plans(torch.device(device)):
            pass
        said.append(vae_decode.status_block(object())["num_ooms"])
    assert said == [3, "not counted", "not counted"]
    backend = "native"
    with pytest.raises(vae_decode.Decline, match="ran out of GPU memory in a convolution"):
        with vae_decode._same_plans(torch.device("cuda")):
            counts["native"] += 1
    with pytest.raises(vae_decode.Decline, match="to split again, finish or stop every other render"):
        with vae_decode._same_plans(torch.device("cuda")):
            pytest.fail("a later unit ran")
