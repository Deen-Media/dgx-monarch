"""Every occupied slot reports a valid identity. Only local models need to match."""
from types import SimpleNamespace

import pytest

import test_local_worker_demand as local
from dgx_monarch.actor import worker_status
from dgx_monarch.actor.model_store import ModelStore
from dgx_monarch.actor.store_detect import LivePrecisionEvidence
from dgx_monarch.actor.stored_model import StoredModel
from dgx_monarch.nodes import pending_load_relief, residency_record
from test_driver_unload import UNET
from test_residency_status import _question

_isolated, _fresh, _isolated_status = local._isolated, local._fresh, local._isolated_status
_OPTIONS = {"nested": {"choices": [True, None, ("a'b", "x\ny")]}, "count": 3}


def _stored(name, options):
    base, key = ModelStore.make_keys(name, options, [{"name": "aux", "strength": -0.125}], "int8")
    return StoredModel(
        base_key=base, request_key=key, base_patcher=None, active_patcher=None,
        quant_kind="int8", precision_evidence=LivePrecisionEvidence("int8", "int8"),
        family="minimax_h3", artifact_identity={}, lora_sig=key[2])


def _status(rank, world, here):
    store = ModelStore()
    store.current = _stored(UNET if here else "other.safetensors", _OPTIONS if here else {"case": None})
    store.uncond = _stored("second.safetensors", {"raw": "tuple(1, 2)"})
    worker = SimpleNamespace(rank=rank, world=world, topology={}, store=store,
                             _setup_key=("ready",), _memory_detail=lambda: {})
    return worker_status.status_impl(worker, figures={"vram_error": "synthetic"})


@pytest.mark.parametrize("hosts", [("a", "b"), ("b", "a")])
@pytest.mark.parametrize("fleet", [True, False])
@pytest.mark.parametrize("slot", ["cond", "uncond"])
@pytest.mark.parametrize("case", [
    "different", "evicted", "vacant", "missing", "empty", "bad_options", "bad_stack", "expression",
])
def test_the_remote_workload_must_be_readable_but_can_be_different(hosts, fleet, slot, case):
    model, rows = _question(hosts, fleet=fleet)
    model.options = _OPTIONS
    for index, row in enumerate(rows):
        rows[index] = _status(row["rank"], row["world"], hosts[index] == "a")
    remote = rows[hosts.index("b")]["models"]
    if case == "evicted":
        remote["gpu_evicted"] = [slot]
    elif case == "vacant":
        remote[slot] = None
    elif case == "missing":
        del remote[slot]["request_key"]
    elif case == "empty":
        remote[slot]["request_key"] = ""
    elif case == "bad_options":
        remote[slot]["request_key"] = repr(("other", (("count", 3),), (), "int8"))
    elif case == "bad_stack":
        remote[slot]["request_key"] = repr(("other", (), (("aux", True),), "int8"))
    elif case == "expression":
        remote[slot]["request_key"] = "('other', tuple(), (), 'int8')"
    accepted = case in ("different", "evicted", "vacant")
    assert pending_load_relief.credit(model)[0] is accepted
    assert residency_record.held(UNET, options=_OPTIONS) is accepted


def test_an_unreadable_remote_identity_cannot_prove_the_local_store_empty():
    model, rows = _question(("a", "b"))
    rows[0] = local._status(0, 2, None)
    rows[1] = _status(1, 2, False)
    assert pending_load_relief._holds_nothing(model.mesh.handle)
    rows[1]["models"]["uncond"]["request_key"] = ""
    assert not pending_load_relief._holds_nothing(model.mesh.handle)
