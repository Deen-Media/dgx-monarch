"""Real ComfyUI: a Worker whose maths library reads a variable that the driver lacks adds no unit.

oneDNN computes torch's products and convolutions on a CPU, and its variable
ONEDNN_DEFAULT_FPMATH_MODE lets it use bfloat16 for float32 inputs. It stands
for the variables of NVIDIA's libraries, which only a GPU can show: where the
CPU has instructions for it, the Worker's units have other bytes. Skipped
where ComfyUI is not importable.
"""
from __future__ import annotations

import pytest

from dgx_monarch import vae_decode_telemetry
from test_vae_decode_driver_side import load_vae
from test_vae_decode_driver_side import vae_folder as vae_folder
from test_vae_decode_driver_side import wrappers as wrappers
from test_vae_decode_split_comfy import comfy as comfy
from test_vae_decode_split_comfy import same_bytes
from test_vae_decode_two_processes import _decode_of
from test_vae_decode_two_processes import ranks as ranks
from vae_two_process_helpers import WorkerProcess, as_served, gpu_defaults, in_prompt, save_for_load_vae, small_sizes


@pytest.fixture(scope="module")
def worker(comfy):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ONEDNN_DEFAULT_FPMATH_MODE", "BF16")  # the library reads it once, when a process first computes
        process = WorkerProcess(comfy.comfy_dir)
    yield process
    process.close()


def test_a_variable_that_the_workers_maths_library_reads_ends_the_split(comfy, vae_folder, wrappers, ranks, monkeypatch):
    channels = save_for_load_vae("minimax_h3", vae_folder / "small.safetensors")
    as_served(monkeypatch, flag="--fp32-vae")

    def node():
        with small_sizes(), gpu_defaults():
            vae = load_vae("small.safetensors")
        entry, latent, options = _decode_of(vae, "minimax_h3", channels)
        return getattr(vae, entry)(latent, **options), getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options)

    image, stock = in_prompt(node)
    record = vae_decode_telemetry.last()
    assert same_bytes(image, stock), record
    assert not record["split"]
    assert "variables 'ONEDNN_DEFAULT_FPMATH_MODE=BF16' differs from the driver's 'none'" in record["failures"][0], record
