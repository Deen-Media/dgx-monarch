"""A GiB figure that is not finite reads as no figure, never as a crash.

Three conversions turn a GiB float into bytes: the operator's reserve at the
footprint checks, a Worker's MemAvailable in the FSDP reload price, and the
Init node's reserve widget in the spend price. ``int(nan)`` raises ValueError
and ``int(inf)`` OverflowError, and each site already reads an unreadable
value as absent, so a value that is not finite reads the same way.
"""

from __future__ import annotations

import pytest

from dgx_monarch import driver_footprint, driver_spend_settings, fsdp_reload_price

_ODD = [float("nan"), float("inf"), float("-inf")]


@pytest.mark.parametrize("value", _ODD)
def test_a_reserve_that_is_not_finite_reads_as_none_asked(value):
    floor = driver_footprint.reserve_bytes({})
    assert driver_footprint.reserve_bytes({"uma_reserve_gb": value}) == floor
    assert driver_footprint.reserve_bytes({"uma_reserve_gb": 20.0}) == 20 * 2**30


@pytest.mark.parametrize("value", _ODD)
def test_a_rank_reading_that_is_not_finite_reads_as_unread(value):
    row = {"host": {"mem_gib": {"MemAvailable": value}}}
    assert fsdp_reload_price._rank_mem_available_bytes(row) is None
    row = {"host": {"mem_gib": {"MemAvailable": 1.5}}}
    assert fsdp_reload_price._rank_mem_available_bytes(row) == int(1.5 * 2**30)


@pytest.mark.parametrize("value", _ODD)
def test_a_reserve_widget_that_is_not_finite_sets_no_reserve(value):
    key = driver_spend_settings.RESERVE_KEY
    assert key not in driver_spend_settings.spec_args({key: value})
    assert driver_spend_settings.spec_args({key: 12.0})[key] == 12.0


@pytest.mark.parametrize("key", ["uma_reserve_gb", "reserve_vram_gb"])
def test_a_reserve_widget_at_zero_says_that_the_cluster_file_still_counts(monkeypatch, key):
    """0 sends nothing, so [worker_args] stays in force, and the node must not call that off."""
    from dgx_monarch.nodes import init

    monkeypatch.setattr(init, "get_mesh", lambda **_kw: object())
    monkeypatch.setattr(init.vae_decode_route, "arm", lambda *_a: None)
    (spec,) = init.DGXMonarchInit().init("auto", "local", **{key: 0.0})
    assert key not in spec.worker_args
    (spec,) = init.DGXMonarchInit().init("auto", "local", **{key: 12.0})
    assert spec.worker_args[key] == 12.0

    tooltip = init.DGXMonarchInit.INPUT_TYPES()["optional"][key][1]["tooltip"]
    assert "0 keeps the default: cluster.toml [worker_args] if set, else" in tooltip
    if key == "uma_reserve_gb":
        assert "never below 5 GiB" in tooltip and driver_footprint.reserve_bytes({key: 1.0}) == 5 * 2**30
