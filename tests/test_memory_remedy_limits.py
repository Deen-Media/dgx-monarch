"""Read the file size a refusal offers, then price that many bytes again."""
import re
from fractions import Fraction
from types import SimpleNamespace

import pytest

from dgx_monarch import driver_footprint
from dgx_monarch.nodes import graph_load_price, loader_preflight

_GIB = 1 << 30
_RESERVE = driver_footprint.reserve_bytes(None)
_PROFILE = driver_footprint.DRIVER_STACK_FAMILIES["minimax_h3"]
_FILE = 4 * _GIB


def _limit(message):
    amount, = re.findall(r"DiT artifact of at most (\d+(?:\.\d+)?) GiB", message)
    # The largest whole-byte file no larger than the printed decimal.
    size = int(Fraction(amount) * _GIB)
    assert size > 0
    return size


def _placement(mode, size, room, world):
    return driver_footprint.estimate_driver_footprint(
        profile=_PROFILE, mem_available=room + _RESERVE, reserve=_RESERVE,
        weight_bytes=size, slab_weights=mode == "slab", fsdp_world=world)


def _shard_world(monkeypatch):
    hosts = (SimpleNamespace(name="a"), SimpleNamespace(name="b"))
    handle = SimpleNamespace(config=SimpleNamespace(hosts=hosts), world=2, gpus_per_host=1)
    mesh = SimpleNamespace(handle=handle, world=2, topology_preset="uly2+fsdp")
    monkeypatch.setattr(driver_footprint, "host_is_local", lambda name: name == "a")
    world = loader_preflight.fsdp_shard_world(mesh, {}, "bf16")
    assert world == 2
    return world


@pytest.mark.parametrize("mode", ["slab", "stock", "shard"])
@pytest.mark.parametrize("size,extra", [
    pytest.param(104 * _GIB // 100, 0, id="1.04"),
    pytest.param(106 * _GIB // 100, 0, id="1.06"),
    pytest.param(11 * _GIB // 10, -1, id="below-1.1"),
    pytest.param(11 * _GIB // 10, 0, id="at-1.1"),
    pytest.param(11 * _GIB // 10, 1, id="above-1.1"),
    pytest.param(3 * _GIB // 2, -1, id="below-1.5"),
    pytest.param(3 * _GIB // 2, 0, id="at-1.5"),
    pytest.param(3 * _GIB // 2, 1, id="above-1.5"),
])
def test_advertised_file_fits_the_original_placement(monkeypatch, mode, size, extra):
    world = _shard_world(monkeypatch) if mode == "shard" else 0
    charge = _placement(mode, size, 0, world).projected
    if world:
        # The rounded share in the prose is not the rate the build charges.
        assert charge == size * 21 // 40 + driver_footprint.FSDP_BOUNCE_BUFFER_BYTES
    elif mode == "stock":
        assert charge == size + size * 11 // 10
    else:
        assert charge == size
    room = charge + extra
    assert _placement(mode, size, room, world).fits is (extra >= 0)
    original = _placement(mode, _FILE, room, world)
    assert not original.fits
    message = driver_footprint.render_refusal(original, "sample", _PROFILE)
    if world:
        assert "across world 2" in message
    offered = _limit(message)
    assert _placement(mode, offered, room, world).fits, (offered, room)


@pytest.mark.parametrize("room", [0, 1, _GIB // 10 - 1])
def test_no_displayable_artifact_keeps_the_memory_remedy(room):
    estimate = _placement("slab", _FILE, room, 0)
    message = driver_footprint.what_would_fit(estimate, _PROFILE)
    assert "artifact of at most" not in message
    assert _PROFILE.dit_note not in message
    assert "GiB more free memory" in message


@pytest.mark.parametrize("reverse", [False, True])
def test_graph_offer_clears_load_and_settled_windows(reverse):
    room = 24 * _GIB // 10

    def windows(size):
        shape = loader_preflight._Shape(
            profile=_PROFILE, mem_available=_RESERVE + room, weight_bytes=size,
            weights_resident=False, co_resident=True, floor_reserve=_RESERVE,
            stack_bytes=room - 106 * _GIB // 100)
        return loader_preflight._windows(shape, slab=False)

    load, settled = windows(_FILE)
    assert load.shortfall > settled.shortfall > 0
    assert settled.dit_ceiling < load.dit_ceiling
    pair = (settled, load) if reverse else (load, settled)
    offered = _limit(graph_load_price.what_would_fit(pair, _PROFILE))
    for window in windows(offered):
        assert graph_load_price.fits_box(window), (offered, window)


@pytest.mark.parametrize("missing", [128 << 20, 1])
def test_graph_file_offer_still_fits_when_the_shortfall_is_small(missing):
    room = _FILE - missing
    estimate = _placement("slab", _FILE, room, 0)
    offered = _limit(graph_load_price.what_would_fit((estimate,), _PROFILE))
    assert graph_load_price.fits_box(_placement("slab", offered, room, 0))


@pytest.mark.parametrize("missing,reported,remedy", [
    pytest.param(128 << 20, "0.1", "0.2", id="128-MiB"),
    pytest.param(1, "less than 0.1", "less than 0.1", id="tiny"),
])
def test_graph_distinguishes_a_difference_from_a_gain(missing, reported, remedy):
    estimate = _placement("slab", _FILE, _FILE - missing, 0)
    lead = graph_load_price.plain_lead(
        estimate, window=graph_load_price.WINDOW_SETTLED, unet_name="sample", models=(), deferred=False)
    assert f"is available, {reported} GiB short." in lead
    advice = graph_load_price.what_would_fit((estimate,), _PROFILE)
    assert f"or {remedy} GiB more free memory." in advice
