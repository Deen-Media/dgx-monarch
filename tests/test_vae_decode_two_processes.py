"""Real ComfyUI: a decode inside a running prompt splits with a Worker in another process.

The driver's side runs as a node of ComfyUI's own executor, with DynamicVRAM
on and in the default cache mode. The Worker is a second process that the
pack's own start sets up. Both hold settings that the other one lacks, and
none of them changes a pixel (``vae_decode_process.py``). Only the GPU and
comfy_aimdo's native library are stand-ins. Skipped where ComfyUI is not
importable.
"""
from __future__ import annotations

import pytest
import torch

from dgx_monarch import vae_decode_remote, vae_decode_route, vae_decode_telemetry
from dgx_monarch.vae_decode_census import census
from dgx_monarch.vae_decode_code import NoCensus
from dgx_monarch.vae_decode_compare import differences
from dgx_monarch.vae_decode_env import mismatches
from test_vae_decode_driver_side import TILED, load_vae
from test_vae_decode_driver_side import vae_folder as vae_folder
from test_vae_decode_driver_side import wrappers as wrappers
from test_vae_decode_dynamic_loader import FAMILIES
from test_vae_decode_split_comfy import _handle, _Ranks, same_bytes
from test_vae_decode_split_comfy import comfy as comfy
from vae_two_process_helpers import (
    WorkerProcess,
    as_served,
    family_vae,
    in_prompt,
    look,
    save_family,
    save_for_load_vae,
    small_sizes,
)


@pytest.fixture(scope="module")
def worker(comfy):
    process = WorkerProcess(comfy.comfy_dir)
    yield process
    process.close()


@pytest.mark.parametrize("family", FAMILIES)
def test_a_driver_inside_a_prompt_has_the_workers_census(comfy, worker, monkeypatch, tmp_path, family):
    path = tmp_path / "small.safetensors"
    save_family(family, path)
    theirs, their_environment = worker.ask("look", family, str(path))
    as_served(monkeypatch)
    mine, my_environment = in_prompt(lambda: look(family, path))
    assert differences(mine, theirs) == []
    assert mismatches(my_environment, their_environment) == []


@pytest.fixture
def ranks(worker, vae_folder, monkeypatch):
    """The split's transport, with every unit of rank 1 decoded in the Worker's process."""

    class Remote(_Ranks):
        def sender(self, handle, token, base, inputs):
            def send(rank, index):
                request = {**base, **vae_decode_remote.address(handle, rank, base["context"]),
                           "unit": index, "input": inputs[index]}
                return self.pool.submit(worker.ask, "decode", request)
            return send

    remote = Remote(compute=None)
    worker.ask("folder", str(vae_folder))
    monkeypatch.setattr(vae_decode_route, "_ARMED", (lambda: None, "cluster.toml"))
    monkeypatch.setattr(vae_decode_route, "armed_handle", _handle)
    monkeypatch.setattr(vae_decode_route, "_decode_device", lambda _vae: "cuda")
    monkeypatch.setattr(vae_decode_remote, "remote_ranks", lambda _handle: [1])
    monkeypatch.setattr(vae_decode_remote, "sender", remote.sender)
    monkeypatch.setattr(vae_decode_remote, "waiter", remote.waiter)
    yield remote
    remote.pool.shutdown(wait=True)


def _split_twice(comfy, vae, entry, latent, options):
    expected = getattr(comfy.sd.VAE, entry).__wrapped__(vae, latent, **options)
    assert expected.isfinite().all() and expected.std() > 0
    for _decode in range(2):
        image = getattr(vae, entry)(latent, **options)
        record = vae_decode_telemetry.last()
        assert record["split"] and record["remote"] and not record["failures"], record
        assert same_bytes(image, expected)


@pytest.mark.parametrize("family", FAMILIES)
def test_a_decode_inside_a_prompt_splits_with_the_drivers_bytes(
        comfy, vae_folder, wrappers, ranks, monkeypatch, family):
    """Every family, from ComfyUI's Load VAE node and a file, both sides loading as they do in use."""
    channels = save_for_load_vae(family, vae_folder / "small.safetensors")
    as_served(monkeypatch)
    generator = torch.Generator().manual_seed(3)

    def node():
        with small_sizes():
            vae = load_vae("small.safetensors")
        # LTX's decoder with neighborhood attention turns the dynamic loader off by itself.
        assert vae.patcher.is_dynamic() is (family != "ltx_na")
        if family == "minimax_h3":
            frames = 3 * vae.first_stage_model.tokens_chunk_size + 2
            _split_twice(comfy, vae, "decode", torch.randn(1, channels, frames, 4, 4, generator=generator), {})
        else:
            _split_twice(comfy, vae, "decode_tiled", torch.randn(1, channels, 3, 12, 12, generator=generator), TILED)

    in_prompt(node)


@pytest.fixture
def served(comfy, monkeypatch, tmp_path):
    """A small Wan 2.1 VAE of a driver as ComfyUI serves it, with its census."""
    path = tmp_path / "small.safetensors"
    save_family("wan21", path)
    as_served(monkeypatch)
    with torch.inference_mode():
        vae = family_vae("wan21", path)
        yield vae, census(vae)


def _same_text_elsewhere(fn, monkeypatch):
    """Rebind a ComfyUI function to a copy that does one more thing and reads the same names."""
    module = __import__("sys").modules[fn.__module__]
    code = fn.__code__.replace(co_consts=(*fn.__code__.co_consts, "changed"))
    monkeypatch.setattr(module, fn.__name__, type(fn)(code, fn.__globals__, fn.__name__, fn.__defaults__))


@pytest.mark.parametrize("name, value, entry", [
    ("aimdo_enabled", 1, "data comfy.memory_management.aimdo_enabled"),
    ("RAM_CACHE_HEADROOM", 1.5, "data comfy.memory_management.RAM_CACHE_HEADROOM"),
    ("NUM_STREAMS", "2", "data comfy.model_management.NUM_STREAMS"),
    ("STREAMS", ["stream"], "table comfy.model_management.STREAMS"),
])
def test_a_value_that_comfyui_never_sets_is_compared(served, monkeypatch, name, value, entry):
    import comfy.memory_management as memory
    import comfy.model_management as management

    vae, before = served
    assert entry not in before
    monkeypatch.setattr(memory if hasattr(memory, name) else management, name, value)
    assert entry in census(vae)


@pytest.mark.parametrize("reader, entry", [
    ("mark_mmap_dirty", "table comfy.model_management.DIRTY_MMAPS"),
    ("ensure_pin_registerable", "data comfy.model_management.MAX_PINNED_MEMORY"),
    ("sync_all_offload_streams", "data comfy.model_management.NUM_STREAMS"),
])
def test_a_changed_reader_has_its_values_compared(served, monkeypatch, reader, entry):
    import comfy.model_management as management

    vae, before = served
    management.STREAMS.clear()  # a stream has no text, so a table of them would refuse before the comparison
    _same_text_elsewhere(getattr(management, reader), monkeypatch)
    assert entry not in before
    try:
        assert entry in census(vae)
    except NoCensus:
        pass  # refused before the comparison


def _release(monkeypatch, change):
    import comfy.memory_management as memory
    from comfy_execution import caching

    cache = caching.RAMPressureCache(caching.CacheKeySetInputSignature)
    callback = cache.ram_release
    if change == "function":
        def callback(target, free_active=False):
            return 0
    elif change == "subclass":
        callback = type("Cache", (caching.RAMPressureCache,), {})(caching.CacheKeySetInputSignature).ram_release
    elif change == "method":
        monkeypatch.setattr(caching.RAMPressureCache, "ram_release", lambda self, target, free_active=False: 0)
        callback = cache.ram_release
    elif change == "helper":
        monkeypatch.setattr(caching, "all_outputs_dynamic", lambda outputs: False)
    elif change == "memory reading":
        monkeypatch.setattr(caching, "virtual_memory_available", lambda: 1 << 40)
    monkeypatch.setattr(memory, "extra_ram_release_callback", callback)


def test_comfyuis_own_release_of_cached_outputs_is_left_out(served, monkeypatch):
    vae, before = served
    _release(monkeypatch, None)
    assert census(vae) == before


@pytest.mark.parametrize("change", ["function", "subclass", "method", "helper", "memory reading"])
def test_a_release_that_is_not_comfyuis_own_is_never_left_out(served, monkeypatch, change):
    vae, before = served
    _release(monkeypatch, change)
    try:
        assert differences(census(vae), before)
    except NoCensus:
        pass


def test_a_cast_in_flight_is_compared(served):
    import comfy.model_management as management

    if not hasattr(management, "PENDING_VBAR_CASTS"):
        pytest.skip("this ComfyUI keeps no table of pending casts")
    vae, before = served
    management.PENDING_VBAR_CASTS[1] = (2, 3)
    try:
        assert differences(census(vae), before)
    finally:
        management.PENDING_VBAR_CASTS.clear()


@pytest.fixture
def lazy(comfy, monkeypatch, tmp_path):
    """A Linear with and one without a bias, in a decoder ComfyUI built without weights, and its census."""
    path = tmp_path / "small.safetensors"
    save_family("minimax_h3", path)
    as_served(monkeypatch)
    with torch.inference_mode():
        vae = family_vae("minimax_h3", path)
        layers = [layer for layer in vae.first_stage_model.modules() if "comfy_need_lazy_init_bias" in vars(layer)]
        yield vae, next(layer for layer in layers if layer.bias is not None), layers, census(vae)


def test_a_bias_that_was_never_filled_ends_the_split(lazy):
    vae, layer, _layers, _before = lazy
    layer.bias = None
    with pytest.raises(NoCensus, match="comfy_need_lazy_init_bias"):
        census(vae)
        _transfers(vae)


def test_a_plain_bias_that_is_not_none_ends_the_split(lazy):
    vae, layer, _layers, before = lazy
    del layer._parameters["bias"]
    vars(layer)["bias"] = 0.0
    try:
        assert differences(census(vae), before)
    except NoCensus:
        pass


def _transfers(vae):
    from dgx_monarch.vae_decode_stock import _review_transfers

    _review_transfers(vae, vae.first_stage_model, lazy=True)
