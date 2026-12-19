"""A displayed memory gain must clear the same budget that rejected the cast."""
import re
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest

from dgx_monarch import capacity_fit, driver_footprint, fsdp_reload_price, h3_activation, h3_rows, render_memory_price
from dgx_monarch.nodes import graph_load_price

_GIB = 1 << 30
_PROFILE = driver_footprint.DRIVER_STACK_FAMILIES["ltx"]
_SHORTFALLS = (
    pytest.param(1, id="tiny"),
    pytest.param(_GIB // 10, id="below-tenth"),
    pytest.param(_GIB // 10 + 1, id="above-tenth"),
    pytest.param(128 << 20, id="128-MiB"),
    pytest.param(192 << 20, id="round-up"),
    # Half a GiB is an exact tenth boundary in whole bytes, unlike 0.1.
    pytest.param(_GIB // 2 - 1, id="below-half"),
    pytest.param(_GIB // 2, id="half"),
    pytest.param(_GIB // 2 + 1, id="above-half"),
)


def _gain(text, missing):
    if text == "less than 0.1":
        assert 0 < 10 * missing < _GIB
        return _GIB // 10
    return int(Fraction(text) * _GIB)


def _remedy(message, missing):
    amount, = re.findall(r"((?:less than )?\d+(?:\.\d+)?) GiB more free memory", message)
    return _gain(amount, missing)


def _budget(estimate, missing):
    needed = estimate.projected + estimate.reserve
    return replace(estimate, mem_available=needed - missing)


def _placement(missing):
    # A wider device copy still stages the file at its original width.
    return _budget(driver_footprint.DriverFootprintEstimate(
        weight_bytes=8 * _GIB, cast_bytes=8 * _GIB, co_resident=True,
        arena_bytes=int(capacity_fit.STOCK_PLACEMENT_RATIO * 4 * _GIB),
        reserve=driver_footprint.reserve_bytes(None)), missing)


def _activation(missing):
    rows = h3_rows.H3Rows(video=4096, frame_rows=4096, latent_t=1, resolved=True)
    return _budget(h3_activation.H3ActivationEstimate(
        rows=rows, weight_bytes=8 * _GIB, weights_note="pending stock cast",
        reserve=driver_footprint.reserve_bytes(None)), missing)


def test_exact_room_needs_no_gain():
    placement = _placement(0)
    activation = _activation(0)
    assert placement.fits and graph_load_price.fits_box(placement) and activation.fits
    assert placement.shortfall == activation.shortfall == 0
    assert _gain(driver_footprint.shortfall_gib(0), 0) == 0


@pytest.mark.parametrize("missing", _SHORTFALLS)
def test_displayed_gain_covers_every_missing_byte(missing):
    assert _gain(driver_footprint.shortfall_gib(missing), missing) >= missing


@pytest.mark.parametrize("missing", _SHORTFALLS)
def test_driver_cast_remedy_funds_placement(missing):
    estimate = _placement(missing)
    assert not estimate.fits and estimate.shortfall == missing
    message = driver_footprint.render_refusal(estimate, "cast", _PROFILE)
    gain = _remedy(message, missing)
    assert replace(estimate, mem_available=estimate.mem_available + gain).fits


@pytest.mark.parametrize("missing", _SHORTFALLS)
def test_graph_cast_remedy_funds_both_windows(missing):
    load = _placement(missing)
    settled = replace(load, arena_bytes=0, reserve=load.reserve + load.arena_bytes - missing // 2)
    windows = (settled, load)
    assert all(not graph_load_price.fits_box(window) for window in windows)
    assert max(window.shortfall for window in windows) == missing
    gain = _remedy(graph_load_price.what_would_fit(windows, _PROFILE, cast=True), missing)
    for window in windows:
        assert graph_load_price.fits_box(replace(window, mem_available=window.mem_available + gain))


@pytest.mark.parametrize("missing", _SHORTFALLS)
def test_h3_cast_remedy_funds_activation(missing):
    estimate = _activation(missing)
    assert not estimate.fits and estimate.shortfall == missing
    gain = _remedy(h3_activation.h3_refusal(estimate, "cast"), missing)
    assert replace(estimate, mem_available=estimate.mem_available + gain).fits


@pytest.mark.parametrize("reading,expected", [
    pytest.param(1e308, None, id="finite-overflow"),
    pytest.param(12.125, (1, 12 * _GIB + (128 << 20), 0), id="ordinary"),
])
def test_reload_requires_a_usable_reading_from_every_rank(reading, expected):
    rows = [{"rank": rank, "host": {"mem_gib": {"MemAvailable": amount}}}
            for rank, amount in enumerate((16.0, reading))]
    assert fsdp_reload_price._leanest_rank(rows, world=2) == expected


def _stream(patch, remaining):
    token = object()
    reads = []

    def stat(fd):
        assert fd is token
        return SimpleNamespace(st_size=8 + remaining)

    def read(count):
        reads.append(count)
        assert 0 < count <= min(remaining, 4)
        return b"data"[:count]

    patch.setattr(render_memory_price, "os", SimpleNamespace(fstat=stat))
    return SimpleNamespace(fileno=lambda: token, read=read), reads


def test_declaration_below_cap_cannot_read_past_remaining_bytes(monkeypatch):
    declared = render_memory_price.MAX_HEADER_BYTES - 1
    stream, reads = _stream(monkeypatch, declared - 1)
    with pytest.raises(ValueError, match="header length"):
        render_memory_price._header_bytes(stream, declared)
    assert reads == []


@pytest.mark.parametrize("remaining", [4, 5])
def test_header_reads_only_the_declared_bytes(monkeypatch, remaining):
    stream, reads = _stream(monkeypatch, remaining)
    assert render_memory_price._header_bytes(stream, 4) == b"data"
    assert reads == [4]
