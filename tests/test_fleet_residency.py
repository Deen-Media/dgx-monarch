"""Only confirmed local jobs settle residency, across complete and partial waves."""
import pytest
import torch

from dgx_monarch import driver_footprint
from dgx_monarch.nodes import residency_record
from test_fleet import _run_fleet_result
from test_fleet_quotes import _ready

MODEL = "model.safetensors"


@pytest.fixture(autouse=True)
def empty():
    residency_record.reset()
    yield
    residency_record.reset()


@pytest.mark.parametrize("local,jobs,failed,expect", [
    ((), 2, None, False), ((1,), 1, None, False),
    ((0, 1), 1, None, False), ((0, 1), 2, None, True),
    ((0, 1), 3, None, True), ((0, 1), 4, 3, False),
    ((1,), 2, 0, True), ((1,), 2, 1, False),
    ((0,), 2, 1, True), ((0, 1), 2, 1, False),
])
def test_the_record_needs_every_local_actor(monkeypatch, local, jobs, failed, expect):
    names = tuple(("worker-a", "worker-b")[i] for i in local)
    monkeypatch.setattr(driver_footprint, "host_is_local", lambda name: name in names)
    outputs = [torch.zeros(1, 1)] * jobs
    rows = [{"rank": 0} for _ in outputs]
    if failed is not None:
        rows[failed]["latent"] = None
        with pytest.raises(RuntimeError, match="returned no latent"):
            _run_fleet_result(monkeypatch, outputs, worker_rows=rows)
    else:
        _run_fleet_result(monkeypatch, outputs, worker_rows=rows)
    assert residency_record.held(MODEL) is expect


@pytest.mark.parametrize("order", [(1, 0), (0, 1)])
@pytest.mark.parametrize("failed", [0, 1, None])
def test_outcomes_do_not_depend_on_completion_order(order, failed):
    from dgx_monarch.nodes.fleet_jobs import WaveResidency

    claim = WaveResidency((0, 1), 2, {"unet_name": MODEL}, _ready())
    claim.dispatch(0)
    claim.dispatch(1)
    assert not residency_record.held(MODEL)
    for index in order:
        if index != failed:
            claim.confirm(index, {"host": str(index), "rank": 0})
    claim.finish()
    assert residency_record.held(MODEL) is (failed is None)


def test_an_interrupted_wave_cannot_undo_a_newer_drop_or_delivery():
    from dgx_monarch.nodes.fleet_jobs import WaveResidency

    claim = WaveResidency((0, 1), 2, {"unet_name": MODEL}, _ready())
    claim.dispatch(0)
    claim.confirm(0, {"host": "0", "rank": 0})
    residency_record.note_unloaded()
    residency_record.placed({"cond": "replacement"})
    claim.finish()
    assert residency_record.held("replacement")


@pytest.mark.parametrize("local", [0, 1])
@pytest.mark.parametrize("mutation", ["host", "remote", "rank", "boolean", "float", "missing", "empty"])
def test_a_result_can_be_kept_without_proving_residency(monkeypatch, local, mutation):
    from dgx_monarch import telemetry_fleet

    ledger = telemetry_fleet.FleetJobs()
    monkeypatch.setattr(telemetry_fleet, "fleet_jobs", ledger)
    names = ("worker-a", "worker-b")
    monkeypatch.setattr(driver_footprint, "host_is_local", lambda name: name == names[local])
    # A full successful wave and a second wave ending on this local actor.
    outputs = [torch.tensor([[i]]) for i in range(3 + local)]
    rows = [{"rank": 0} for _ in outputs]
    if mutation == "remote":
        rows[1 - local]["host"] = names[local]
    elif mutation == "host":
        rows[-1]["host"] = names[1 - local]
    elif mutation == "empty":
        rows[-1]["host"] = ""
    elif mutation == "missing":
        del rows[-1]["rank"]
    else:
        rows[-1]["rank"] = {"rank": 1, "boolean": False, "float": 0.0}[mutation]
    result = _run_fleet_result(monkeypatch, outputs, worker_rows=rows)
    assert result["samples"].flatten().tolist() == list(range(len(outputs)))
    assert residency_record.held(MODEL) is (mutation == "remote")
    if mutation == "host":
        assert ledger.snapshot()["jobs"][-1]["host_reported"] == names[1 - local]


def test_a_replaced_setup_cannot_confirm_an_old_result():
    from dgx_monarch.nodes.fleet_jobs import WaveResidency

    handle = _ready()
    claim = WaveResidency((0,), 1, {"unet_name": MODEL}, handle)
    claim.dispatch(0)
    claim.confirm(0, {"host": "0", "rank": 0})
    handle.setup_generation += 1
    claim.finish()
    assert not residency_record.held(MODEL)
