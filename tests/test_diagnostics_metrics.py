"""Projection uses bounded labels and does not report stale lifecycle facts."""
from __future__ import annotations

from dgx_monarch.nodes.metrics_route import _metrics_text
from dgx_monarch.runtime_diagnostics import PhaseMeasurements


def _diagnostics():
    store = PhaseMeasurements()
    store.record("rdma_read", 0.02, return_mode="rdma")
    store.record("rdma_read", 2, return_mode="rdma")
    return store.snapshot()


def test_phase_metrics_are_cumulative_histograms():
    result = _metrics_text({"diagnostics": _diagnostics()})
    labels = 'scope="driver",phase="rdma_read",outcome="ok",return_mode="rdma"'
    assert f'dgxm_phase_duration_seconds_count{{{labels}}} 2' in result
    assert f'dgxm_phase_duration_seconds_sum{{{labels}}} 2.02' in result
    assert f'dgxm_phase_duration_seconds_bucket{{le="0.1",{labels}}} 1' in result
    assert f'dgxm_phase_duration_seconds_bucket{{le="+Inf",{labels}}} 2' in result


def test_worker_diagnostics_do_not_require_host_gpu_poll():
    result = _metrics_text({"workers": [{"diagnostics": _diagnostics()}]})
    assert 'scope="worker",worker_index="0"' in result
    assert "rdma_read" in result


def test_mesh_current_counts_come_from_existing_fresh_snapshot():
    result = _metrics_text({"mesh": {
        "state": "dirty", "active_leases": 2, "abandoned_samples": 1,
        "pending": False, "poisoned": False,
    }})
    assert 'dgxm_mesh_state{state="dirty"} 1' in result
    assert "dgxm_mesh_active_leases 2" in result
    assert "dgxm_mesh_abandoned_samples 1" in result


def test_stale_payload_does_not_claim_current_mesh_or_phase_state():
    result = _metrics_text({"telemetry_error": "RefreshInFlight",
                           "mesh": {"state": "idle", "active_leases": 0},
                           "diagnostics": _diagnostics()})
    assert "dgxm_telemetry_stale 1" in result
    assert "dgxm_mesh_" not in result
    assert 'dgxm_diagnostics_available{scope="driver"} 0' in result
    assert "dgxm_phase_" not in result


def test_unknown_state_does_not_export_zero_counts():
    result = _metrics_text({"mesh": {"state": "unknown", "active_leases": 0}})
    assert 'dgxm_mesh_state{state="unknown"} 1' in result
    assert "dgxm_mesh_active_leases" not in result


def test_untrusted_phase_labels_and_inconsistent_buckets_are_omitted():
    block = _diagnostics()
    good = block["phases"][0]
    block["phases"] = [
        {**good, "phase": "secret\nrequest"},
        {**good, "phase": ["hostile"]},
        {**good, "count": 100},
        {**good, "count": 10**10000},
    ]
    result = _metrics_text({"diagnostics": block})
    assert "dgxm_phase_" not in result
    assert "secret" not in result


def test_duplicate_series_is_emitted_once():
    block = _diagnostics()
    block["phases"] *= 2
    result = _metrics_text({"diagnostics": block})
    assert result.count("dgxm_phase_duration_seconds_count{") == 1


def test_return_ownership_omits_missing_fields_and_counts_only_fixed_reasons():
    result = _metrics_text({"return_ownership": {
        "schema": 1, "available": True, "pending_read_jobs": 2,
    }, "workers": [{"return_ownership": {
        "schema": 1, "available": True, "live_handoffs": 1, "tombstones": 4,
        "return_counts": [
            {"kind": "message", "reason": "registry_capacity", "count": 3},
            {"kind": "rdma", "reason": "native", "count": 8},
            {"kind": "rdma", "reason": "native", "count": 9},
            {"kind": "message", "reason": "private detail", "count": 1},
            {"kind": ["invalid"], "reason": "native", "count": 1}],
    }}]})
    assert 'dgxm_return_pending_read_jobs{scope="driver"} 2' in result
    assert 'dgxm_return_live_handoffs{scope="driver"}' not in result
    assert 'dgxm_return_live_handoffs{scope="worker",worker_index="0"} 1' in result
    assert result.count('reason="native"') == 1
    assert 'reason="registry_capacity"' in result
    assert "private detail" not in result
    assert "return_poison_owners" not in result


def test_stale_or_unavailable_return_ownership_does_not_report_zero_state():
    block = {"schema": 1, "available": True, "live_handoffs": 0}
    worker = 'scope="worker",worker_index="0"'
    for payload, scope in (({"return_ownership": block, "telemetry_error": "stale"}, 'scope="driver"'),
                           ({"workers": [{"return_ownership": block, "telemetry_error": "stale"}]}, worker),
                           ({"return_ownership": {**block, "available": False}}, 'scope="driver"')):
        result = _metrics_text(payload)
        assert "dgxm_return_live_handoffs" not in result
        # An `== 0` alert fires for it.
        assert f"dgxm_return_ownership_available{{{scope}}} 0\n" in result


def test_failed_or_inflight_worker_poll_hides_cached_phase_and_ownership_counts():
    worker = {"diagnostics": _diagnostics(), "return_ownership": {
        "schema": 1, "available": True, "live_handoffs": 0}}
    for payload in (
        {"workers": [worker], "status_poll": {"fresh": False, "state": "busy"}},
        {"workers": [worker], "status_poll": {"state": "unknown"}},
        {"workers": [{**worker, "status_error": ""}]},
        {"workers": [{**worker, "status_poll": {"fresh": False}}]},
    ):
        result = _metrics_text(payload)
        assert "dgxm_phase_duration_seconds_count" not in result
        assert "dgxm_return_live_handoffs" not in result
    result = _metrics_text({"workers": [worker], "status_poll": {"fresh": True}})
    assert "dgxm_phase_duration_seconds_count" in result


def test_a_worker_on_older_source_reports_unavailable_rather_than_no_series():
    current = {"diagnostics": _diagnostics(),
               "return_ownership": {"schema": 1, "available": True, "live_handoffs": 0}}
    for older in ({}, {"diagnostics": None, "return_ownership": "absent"}):
        result = _metrics_text({"diagnostics": _diagnostics(), "workers": [current, older]})
        # An `== 0` alert fires for the worker that lacks the blocks after a partial deploy.
        assert 'dgxm_diagnostics_available{scope="worker",worker_index="0"} 1' in result
        assert 'dgxm_diagnostics_available{scope="worker",worker_index="1"} 0' in result
        assert 'dgxm_return_ownership_available{scope="worker",worker_index="0"} 1' in result
        assert 'dgxm_return_ownership_available{scope="worker",worker_index="1"} 0' in result
        assert 'worker_index="1",phase=' not in result
        assert 'dgxm_return_live_handoffs{scope="worker",worker_index="1"}' not in result
    driverless = _metrics_text({})
    assert 'dgxm_diagnostics_available{scope="driver"} 0' in driverless
    assert 'dgxm_return_ownership_available{scope="driver"} 0' in driverless


def test_step_interval_is_exported_only_when_the_render_block_has_one():
    result = _metrics_text({"render": {"active": True, "step": 4, "sec_per_step": 1.25}})
    assert "dgxm_render_step 4" in result
    assert "dgxm_render_sec_per_step 1.25" in result
    for payload in ({"render": {"active": True, "step": 0}}, {"render": {"active": False}}, {},
                    {"render": {"active": True, "sec_per_step": float("nan")}},
                    {"render": {"active": True, "sec_per_step": "1.2"}}):
        assert "dgxm_render_sec_per_step" not in _metrics_text(payload)


def _latch(**fields):
    return {"schema": 1, "latched": False, "reason": None, "latched_unix_s": None,
            "fault_count": 0, "last_fault_unix_s": None, "clears_on": "driver_restart",
            **fields}


def test_native_return_latch_exports_state_and_fault_count():
    result = _metrics_text({"native_return_latch": _latch(
        latched=True, reason="TimeoutError", latched_unix_s=1.0, fault_count=3,
        last_fault_unix_s=2.0)})
    assert "dgxm_native_return_latched 1" in result
    assert "dgxm_native_return_fault_count 3" in result
    # The class name stays in /dgxm/telemetry: an open set makes no bounded label.
    assert "TimeoutError" not in result
    clear = _metrics_text({"native_return_latch": _latch()})
    assert "dgxm_native_return_latched 0" in clear
    assert "dgxm_native_return_fault_count 0" in clear


def test_absent_or_malformed_latch_block_exports_no_latch_series():
    for payload in ({}, {"native_return_latch": None}, {"native_return_latch": "latched"},
                    {"native_return_latch": _latch(schema=2, latched=True)},
                    {"native_return_latch": _latch(latched="yes", fault_count=1)}):
        result = _metrics_text(payload)
        assert "dgxm_native_return_" not in result
    result = _metrics_text({"native_return_latch": _latch(latched=True, fault_count=10**10000)})
    assert "dgxm_native_return_latched 1" in result
    assert "dgxm_native_return_fault_count" not in result


def test_stale_payload_reports_a_set_latch_but_never_a_clear_one():
    clear = _metrics_text({"telemetry_error": "RefreshInFlight",
                           "native_return_latch": _latch(fault_count=0)})
    assert "dgxm_telemetry_stale 1" in clear
    assert "dgxm_native_return_" not in clear
    # The latch clears only with the driver process, so a cached set latch still holds.
    latched = _metrics_text({"telemetry_error": "RefreshInFlight",
                             "native_return_latch": _latch(latched=True, fault_count=2)})
    assert "dgxm_native_return_latched 1" in latched
    assert "dgxm_native_return_fault_count 2" in latched


def test_latch_series_follow_the_published_snapshot():
    from dgx_monarch import native_return_latch

    assert "dgxm_native_return_latched 0" in _metrics_text(
        {"native_return_latch": native_return_latch.snapshot()})
    native_return_latch.record(TimeoutError("peer detail"))
    native_return_latch.record(TimeoutError("peer detail"))
    result = _metrics_text({"native_return_latch": native_return_latch.snapshot()})
    assert "dgxm_native_return_latched 1" in result
    assert "dgxm_native_return_fault_count 2" in result
    assert "peer detail" not in result


def _series_identity(line: str) -> str:
    """The metric name and its label set, which Prometheus requires to be unique."""
    return line.rsplit(" ", 1)[0]


def test_two_ranks_on_one_host_emit_unique_series_and_keep_both_gpu_readings():
    """A multi-GPU host runs one rank per GPU, and each rank reports its own GPU.

    Host-wide readings (memory, rails) appear once per host; rank-local ones
    (GPU, the actor's memory counters) carry the rank's worker_index.
    """
    def rank(index: int, util: int, power: float) -> dict:
        return {
            "rank": index,
            "host": {
                "host": "box", "gpu": {"util_pct": util, "power_w": power},
                "mem_gib": {"MemAvailable": 80.0 - index},
                "rails": {"mlx5_0": {"rx_bytes": 10 + index, "tx_bytes": 20 + index}},
            },
            "memory": {"swap_verify_failures": index, "unbake_file_backed_gib": 1.5 * index},
        }

    text = _metrics_text({"workers": [rank(0, 91, 40.0), rank(1, 7, 12.5)],
                          "status_poll": {"fresh": True}})
    lines = [line for line in text.splitlines() if line]
    identities = [_series_identity(line) for line in lines]
    assert len(identities) == len(set(identities)), sorted(
        identity for identity in identities if identities.count(identity) > 1)
    assert 'dgxm_gpu_util_pct{host="box",worker_index="0"} 91' in lines
    assert 'dgxm_gpu_util_pct{host="box",worker_index="1"} 7' in lines
    assert 'dgxm_gpu_power_w{host="box",worker_index="1"} 12.5' in lines
    assert 'dgxm_swap_verify_failures{host="box",worker_index="1"} 1' in lines
    assert 'dgxm_unbake_file_backed_gib{host="box",worker_index="1"} 1.5' in lines
    # The first rank's host-wide reading stands for the host, once.
    assert [line for line in lines if line.startswith("dgxm_mem_available_gib")] == [
        'dgxm_mem_available_gib{host="box"} 80.0']
    assert [line for line in lines if line.startswith("dgxm_rail_rx_bytes_total")] == [
        'dgxm_rail_rx_bytes_total{host="box",rail="mlx5_0"} 10']


def test_ranks_on_two_hosts_each_keep_their_host_wide_readings():
    workers = [{"host": {"host": name, "mem_gib": {"MemAvailable": value}}}
               for name, value in (("head", 70.0), ("sibling", 60.0))]
    text = _metrics_text({"workers": workers})
    assert 'dgxm_mem_available_gib{host="head"} 70.0' in text
    assert 'dgxm_mem_available_gib{host="sibling"} 60.0' in text


def test_a_rank_without_a_host_reading_leaves_it_to_the_next_rank_on_that_host():
    """The first rank's missing reading must not hide the second rank's valid one,
    and the reading still appears once."""
    workers = [
        {"host": {"host": "box", "gpu": {"util_pct": 5}, "mem_gib": {},
                  "rails": {"mlx5_0": {"rx_bytes": 11}}}},
        {"host": {"host": "box", "gpu": {"util_pct": 6}, "mem_gib": {"MemAvailable": 70.0},
                  "rails": {"mlx5_0": {"rx_bytes": 12, "tx_bytes": 22}, "mlx5_1": {"rx_bytes": 3}}}},
    ]
    lines = [line for line in _metrics_text({"workers": workers}).splitlines() if line]
    identities = [_series_identity(line) for line in lines]
    assert len(identities) == len(set(identities))
    assert [line for line in lines if line.startswith("dgxm_mem_available_gib")] == [
        'dgxm_mem_available_gib{host="box"} 70.0']
    rails = sorted(line for line in lines if line.startswith("dgxm_rail_"))
    assert rails == [
        'dgxm_rail_rx_bytes_total{host="box",rail="mlx5_0"} 11',
        'dgxm_rail_rx_bytes_total{host="box",rail="mlx5_1"} 3',
        'dgxm_rail_tx_bytes_total{host="box",rail="mlx5_0"} 22',
    ]
