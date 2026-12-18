"""All local actors matter to the driver's budget, regardless of host order."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

import test_residency_rule as rule
from dgx_monarch import capacity_agreement, driver_footprint, mesh_safety, swap_credit
from dgx_monarch.actor import worker_status
from dgx_monarch.actor.model_store import ModelStore
from dgx_monarch.actor.store_detect import LivePrecisionEvidence
from dgx_monarch.actor.stored_model import StoredModel
from dgx_monarch.nodes import (
    gate_capacity_stop,
    loader_preflight,
    old_model_clear,
    pending_load_relief,
    recycle_drain,
    residency_record,
)
from test_driver_unload import UNET, _h3_latent, _h3_request
from test_loader_swap_credit import _held
from test_residency_status import _question

_isolated, box, _fresh, h3 = rule._isolated, rule.box, rule._fresh, rule.h3


@pytest.fixture(autouse=True)
def _isolated_status(monkeypatch, tmp_path):
    monkeypatch.setattr("dgx_monarch.consent_store.MEMO_PATH", str(tmp_path / "memo.json"))
    monkeypatch.setattr(driver_footprint, "host_is_local", lambda name: name in ("a", "alias"))
    monkeypatch.setattr(worker_status, "source_manifest_sha256", lambda: "synthetic")
    monkeypatch.setattr(worker_status, "socket", SimpleNamespace(gethostname=lambda: "actor"))
    monkeypatch.setattr("dgx_monarch.telemetry.host_stats", lambda: {"host": "actor"})
    monkeypatch.setattr("dgx_monarch.monarch_capabilities.diagnostic_identity", lambda: {})


def _status(rank, world, name):
    store = ModelStore()
    if name:
        store.current = StoredModel(
            base_key=(name, ()), request_key=(name, (), (), "int8"),
            base_patcher=None, active_patcher=None, quant_kind="int8",
            precision_evidence=LivePrecisionEvidence("int8", "int8"),
            family="minimax_h3", artifact_identity={})
    worker = SimpleNamespace(rank=rank, world=world, topology={}, store=store,
                             _setup_key=None if rank is None else ("ready",),
                             _memory_detail=lambda: {})
    return worker_status.status_impl(worker, figures={"vram_error": "synthetic"})


@pytest.mark.parametrize("local", [0, 1])
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("case", ["alias", "swapped", "other", "remote", "missing", "evicted", "empty"])
def test_independent_status_must_identify_the_local_actor(monkeypatch, local, fallback, case):
    names = ("a", "b") if local == 0 else ("b", "a")
    model, rows = _question(names, fleet=True)
    handle = model.mesh.handle
    for index in range(2):
        raw = "actor" if index == local else "peer"
        handle.worker_capabilities[index]["host"] = raw
        if (case == "other" and index == local) or (case == "remote" and index != local):
            raw = "elsewhere"
        monkeypatch.setattr(worker_status, "socket", SimpleNamespace(gethostname=lambda raw=raw: raw))

        def stats(raw=raw):
            if fallback:
                raise OSError("synthetic telemetry failure")
            return {"host": raw}

        monkeypatch.setattr("dgx_monarch.telemetry.host_stats", stats)
        rows[index] = _status(0, 1, None if case == "empty" else UNET)
        assert rows[index]["host"] == (raw if fallback else {"host": raw})
    if case == "missing":
        del rows[local]["host"]
    if case in ("evicted", "swapped"):
        rows[local]["models"]["gpu_evicted"] = ["cond"]
    if case == "swapped":
        rows.reverse()
    assert pending_load_relief.credit(model)[0] is (case in ("alias", "remote"))
    if case == "empty":
        assert pending_load_relief._holds_nothing(handle)
        rows.reverse()
        assert not pending_load_relief._holds_nothing(handle)


@pytest.mark.parametrize("fleet", [False, True])
@pytest.mark.parametrize("field", [
    "clean", "missing_remote_store", "missing_remote_slot", "missing_local_slot",
    "missing_latch", "null_latch", "null_pending", "empty_string", "bool_count",
    "wrong_eviction_type", "wrong_cleanup_type", "negative_count", "malformed_dimensions",
    "changed_dimensions", "generation", "dirty_driver",
])
def test_a_discount_needs_a_complete_worker_reply(fleet, field):
    model, rows = _question(("b", "a"), fleet=fleet)
    handle = model.mesh.handle
    handle.setup_generation = 2
    for index, row in enumerate(rows):
        rows[index] = _status(row["rank"], row["world"], UNET if index else "other.safetensors")
    local = rows[1]["models"]
    if field == "missing_remote_store":
        del rows[0]["models"]
    elif field == "missing_remote_slot":
        del rows[0]["models"]["cond"]
    elif field == "missing_local_slot":
        del local["uncond"]
    elif field == "missing_latch":
        del rows[1]["setup_cleanup_failed"]
    elif field == "null_latch":
        rows[1]["setup_in_progress"] = None
    elif field == "null_pending":
        local["failed_load_cleanup_pending"] = None
    elif field == "empty_string":
        local["retained_failed_load_slabs"] = ""
    elif field == "bool_count":
        local["retained_failed_load_resources"] = False
    elif field == "wrong_eviction_type":
        local["gpu_evicted"] = ()
    elif field == "wrong_cleanup_type":
        local["cleanup_failed_slots"] = {}
    elif field == "negative_count":
        rows[0]["models"]["retained_failed_load_slabs"] = -1
    elif field == "malformed_dimensions":
        handle.gpus_per_host = True
    elif field == "dirty_driver":
        handle.setup_cleanup_state = object()
    elif field in ("changed_dimensions", "generation"):
        def changing(*args, **kwargs):
            if field == "generation":
                handle.setup_generation += 1
            else:
                handle.config.hosts = tuple(reversed(handle.config.hosts))
            return rows

        handle.call_all = changing
    assert pending_load_relief.credit(model)[0] is (field == "clean")
    local["cond"] = None
    assert pending_load_relief._holds_nothing(handle) is (field == "clean")


def test_a_worker_before_setup_can_confirm_only_an_empty_store():
    model, rows = _question(("b", "a"))
    model.mesh.handle.setup_key = None
    rows[:] = [_status(None, None, None) for _ in rows]
    assert pending_load_relief.workers_stop(model.mesh, {}, UNET, {})
    assert not pending_load_relief.credit(model)[0]
    rows[1]["models"]["retained_failed_load_resources"] = None
    assert not pending_load_relief.workers_stop(model.mesh, {}, UNET, {})


@pytest.mark.parametrize("hosts", [("a", "b"), ("b", "a"), ("b", "c")])
@pytest.mark.parametrize("site", ["loader", "render", "gate"])
def test_a_local_copy_costs_the_same_in_either_host_order(monkeypatch, h3, hosts, site):
    binding, rows = _question(hosts)
    for index in range(2):
        rows[index] = _status(index, 2, None if hosts[index] == "a" else UNET)
    vars(h3.mesh.handle).update(vars(binding.mesh.handle))
    loader_preflight.reset_memos()
    monkeypatch.setattr("dgx_monarch.adapters.detect.sniff_checkpoint", lambda _: ("minimax_h3", "int8"))

    def check():
        if site == "loader":
            loader_preflight.preflight_loader_footprint(h3.mesh, UNET, {})
        elif site == "render":
            rule._render(h3)
        else:
            gate_capacity_stop.ceremony_activation_preflight(h3, _h3_request(), _h3_latent())

    if "a" in hosts:
        with pytest.raises(mesh_safety.StockLoadCapacityError):
            check()
    else:
        check()


@pytest.mark.parametrize("hosts,expected", [(("a", "b"), 2), (("b", "a"), 0), (("b", "c"), 0)])
def test_only_one_local_shard_on_the_first_host_earns_the_documented_discount(hosts, expected):
    model, _ = _question(hosts)
    mesh = model.mesh
    mesh.world = mesh.handle.world
    mesh.topology_preset = "uly2+fsdp"
    assert loader_preflight.fsdp_shard_world(mesh, {}, "bf16") == expected


def test_after_replacement_the_new_host_order_controls_demand(monkeypatch, h3):
    old, _ = _question(("b", "c"))
    live, _ = _question(("b", "a"))
    vars(h3.mesh.handle).update(vars(old.mesh.handle))
    h3.mesh.handle.defunct = True
    monkeypatch.setattr(recycle_drain, "attached_fleet", lambda _: live.mesh.handle)
    residency_record.note_unloaded()
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        rule._render(h3)


@pytest.mark.parametrize("hosts", [("a", "b"), ("b", "a")])
@pytest.mark.parametrize("fault", ["none", "partial", "silent", "duplicate", "replaced",
                                   "reordered", "generation", "wrong_slot"])
def test_local_quotes_must_cover_each_local_gpu_and_stay_current(monkeypatch, hosts, fault):
    model, _ = _question(hosts, gpus=2)
    handle = model.mesh.handle
    handle.setup_generation = 4
    handle.workers = object()
    start = hosts.index("a") * 2
    answers = []
    for rank in range(4):
        quote = _held("old.safetensors", 1 if rank in (start, start + 1) else 2)
        if rank == start + 1:
            quote = replace(quote, verdict="refuse")
        answers.append(capacity_agreement.RankAnswer(rank, handle.worker_capabilities[rank]["host"], quotes=(quote,)))
    if fault == "partial":
        answers.pop(start + 1)
    elif fault == "silent":
        answers[start + 1] = capacity_agreement.RankAnswer(start + 1, silent="timeout")
    elif fault == "duplicate":
        answers[start + 1] = answers[start]
    elif fault == "wrong_slot":
        answers[start + 1] = replace(answers[start + 1], quotes=(_held("old.safetensors", 1, slot="uncond"),))
    elif fault == "reordered":
        answers.reverse()
    active = [handle]
    monkeypatch.setattr(recycle_drain, "attached_fleet", lambda _: active[0])

    def collect(*args, **kwargs):
        if fault == "generation":
            handle.setup_generation += 1
        if fault == "replaced":
            active[0] = SimpleNamespace(**vars(handle))
        return answers

    monkeypatch.setattr(capacity_agreement, "collect", collect)
    asked = old_model_clear.driver_host_answers(model.mesh, UNET, {})
    if fault == "none":
        assert [answer.rank for answer in asked.mine] == [start, start + 1]
        assert swap_credit.from_answers(asked.mine, "cond").bytes == 2**30
        assert pending_load_relief.workers_stop(model.mesh, {}, UNET, {})
    else:
        assert asked is None
