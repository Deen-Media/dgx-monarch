"""Real ComfyUI: every family splits between two hosts as people run them.

The driver has the options of ``scripts/comfy-driver.sh``, this pack's own
start on a GPU that shares the host's memory, and two node packs. The Worker
has its setup and the same two packs. A compare that one of these set off would
leave every decode on the driver, and no other test here would say so. The
hardware runs of 2026-12-08 ran with node packs, this pack's start and these options. Both processes still compute
on the CPU. Skipped where ComfyUI is not importable.
"""
from __future__ import annotations

import copy
import sys

import pytest

import vae_installed_host as installed
from dgx_monarch import driver_spend_price, fp8_compute, vae_decode_relief, vae_encode_item
from dgx_monarch.kernels import int8_gemm
from test_vae_decode_driver_side import vae_folder as vae_folder
from test_vae_decode_driver_side import wrappers as wrappers
from test_vae_decode_dynamic_loader import FAMILIES
from test_vae_decode_gpu_host import gpu_hosts as gpu_hosts
from test_vae_decode_split_comfy import comfy as comfy
from test_vae_decode_two_processes import _splits
from test_vae_decode_two_processes import ranks as ranks
from test_vae_decode_two_processes import worker as worker


@pytest.fixture(scope="module")
def hosts(comfy, worker, tmp_path_factory):
    """Both processes as installed. ComfyUI goes with the ``comfy`` fixture; what the pack notes for itself goes here."""
    packs = tmp_path_factory.mktemp("installed") / "custom_nodes"
    installed.write_packs(packs)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DGXM_DEMO_INPUTS", "off")
        patch.setattr(sys, "meta_path", list(sys.meta_path))
        for module in (vae_decode_relief, vae_encode_item, fp8_compute, driver_spend_price, int8_gemm):
            patch.setattr(module, "_STATE", copy.copy(module._STATE))
        assert installed.driver(packs) == [True, True]
        worker.ask("call", installed.worker, str(packs))
        yield installed.state(), worker.ask("call", installed.state)
    for name in [name for name, module in sys.modules.items() if str(packs) in (getattr(module, "__file__", None) or "")]:
        del sys.modules[name]


def test_both_processes_hold_what_an_installed_host_holds(hosts):
    mine, theirs = hosts
    assert mine.pop("process") != theirs.pop("process")
    assert mine.pop("options") and not theirs.pop("options")  # the split sends a decode's dtype with it
    assert mine == theirs == {"packs": 2, "sampler": True, "free memory": True}


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_splits_between_two_installed_hosts(comfy, hosts, gpu_hosts, family):
    gpu_hosts(family, lambda vae, *decode: _splits(comfy, vae, *decode, decodes=1), flag="--bf16-vae", streams=0)
