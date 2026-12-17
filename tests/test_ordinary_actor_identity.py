"""Synthetic ordinary collectives. Exercise the status and agreement readers separately."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

import test_local_worker_demand as local
from dgx_monarch import capacity_agreement, delivery_faults, driver_unload, mesh_setup, swap_credit
from dgx_monarch.actor import worker_capacity, worker_status
from dgx_monarch.actor.model_store import ModelStore
from dgx_monarch.actor.store_detect import LivePrecisionEvidence
from dgx_monarch.actor.stored_model import StoredModel
from dgx_monarch.capacity_fit import StockFit
from dgx_monarch.nodes import loader_relief, pending_load_relief, residency_record
from test_capacity_agreement import _FakeHandle
from test_driver_unload import UNET
from test_loader_swap_credit import _held, _shape, _stock, _stock_windows
from test_residency_status import _question

_isolated, _fresh, _isolated_status = local._isolated, local._fresh, local._isolated_status
_GIB = 2**30


@pytest.fixture(params=[0, 1])
def group(monkeypatch, request):
    """Use the real setup key and report publication. The host config uses aliases."""
    here = request.param
    model, _ = _question(("a", "b") if here == 0 else ("b", "a"), loaded=(here,))
    mesh = model.mesh
    initial = mesh.handle
    handle = _FakeHandle(2, {}, config=initial.config)
    handle.owns_hosts = True
    handle.setup_key = initial.setup_key
    handle.setup_generation = 4
    mesh.handle = handle
    mesh.topology_preset = "uly2"
    mesh.worker_args = {}
    names = tuple("render" if i == here else "peer" for i in range(2))
    mesh_setup.publish_worker_capabilities(handle, [
        {"rank": rank, "world": 2, "host": name} for rank, name in enumerate(names)])
    monkeypatch.setenv(driver_unload.DRIVER_UNLOAD_DISABLE_ENV, "1")
    monkeypatch.delenv(swap_credit.DISABLE_ENV, raising=False)
    monkeypatch.setattr(delivery_faults, "fleet_addresses", lambda _: [])
    return model, handle, here, names


@pytest.mark.parametrize("fallback", [True, False])
@pytest.mark.parametrize("change", [
    "alias", "missing", "wrong", "swapped", "bad_stats", "no_reports", "rank", "world", "workers",
    "during_read", "remote_telemetry", "unrelated_cleanup",
])
def test_local_status_needs_its_own_setup_report(group, monkeypatch, change, fallback):
    model, handle, here, names = group
    rows = []
    for rank, name in enumerate(names):
        monkeypatch.setattr(worker_status, "socket", SimpleNamespace(gethostname=lambda name=name: name))

        def stats(name=name):
            if fallback:
                raise OSError("no telemetry")
            return {"host": name}

        monkeypatch.setattr("dgx_monarch.telemetry.host_stats", stats)
        row = local._status(rank, 2, UNET)
        assert row["host"] == (name if fallback else {"host": name})
        rows.append(row)
    if change == "missing":
        del rows[here]["host"]
    elif change == "wrong":
        rows[here]["host"] = names[1 - here] if fallback else {"host": names[1 - here]}
    elif change == "swapped":
        rows.reverse()
    elif change == "bad_stats":
        rows[here]["host"] = {"host": None}
    elif change == "no_reports":
        handle.worker_capabilities = []
    elif change in ("rank", "world"):
        handle.worker_capabilities[here][change] = bool(here)
    elif change == "remote_telemetry":
        del rows[1 - here]["host"]
    elif change == "unrelated_cleanup":
        rows[1 - here]["models"]["cleanup_failed_slots"] = ["uncond"]
    calls = []

    def read(method, **kwargs):
        calls.append(method)
        if change == "workers":
            handle.workers = object()
        elif change == "during_read":
            handle.worker_capabilities[here]["host"] = "new"
        return rows

    handle.call_all = read
    valid = change in ("alias", "remote_telemetry", "unrelated_cleanup")
    assert pending_load_relief.credit(model)[0] is valid
    assert residency_record.held(UNET) is valid
    assert calls == ["status"]


def _worker_quotes(monkeypatch, group, change):
    """Keep real physical slicing, collection and quote parsing around a synthetic price."""
    _, handle, here, names = group
    monkeypatch.setattr(worker_capacity, "_pinned_staging", lambda: False)

    def price(worker, store, spec, **kwargs):
        if spec["slot"] == "cond":
            return _held("old.safetensors", 3 if worker.rank == here else 7)
        return replace(
            _stock("fits", size_gib=1.0, avail_gib=200.0, resident=None, word=None, slot="uncond"),
            measured=dict(StockFit(True, True, 1 * _GIB, 200 * _GIB).measured()))

    monkeypatch.setattr(worker_capacity, "_price", price)
    original = handle._send

    def send(rank, request):
        future = original(rank, request)
        monkeypatch.setattr(worker_capacity, "_host", lambda: names[rank])
        worker = SimpleNamespace(store=ModelStore(), _setup_key=handle.setup_key,
                                 rank=rank, world=2, topology={})
        # quote derives the resident from the store, independently of _price.
        old = "old.safetensors"
        worker.store.current = StoredModel(
            base_key=(old, ()), request_key=(old, (), (), "int8"),
            base_patcher=None, active_patcher=None, quant_kind="int8",
            precision_evidence=LivePrecisionEvidence("int8", "int8"),
            family="minimax_h3", artifact_identity={}, resident_bytes=(3 if rank == here else 7) * _GIB)
        row = worker_capacity.quote(worker, request)
        assert row["quotes"][0]["resident_bytes"]["cond"] == (3 if rank == here else 7) * _GIB
        if rank == here:
            if change == "host":
                row["host"] = names[1 - rank]
            elif change == "absent":
                del row["host"]
            elif change in ("rank", "world", "setup"):
                row[change] = False
            elif change == "second_slot" and len(request["specs"]) > 1:
                row["host"] = names[1 - rank]
        elif change == "remote_missing":
            del row["host"]
        elif change == "remote_silent":
            handle.replies[rank] = TimeoutError()
            return future
        handle.replies[rank] = row
        return future

    monkeypatch.setattr(handle, "_send", send)


@pytest.mark.parametrize("change", [
    "alias", "host", "absent", "rank", "world", "setup", "no_reports", "missing_setup_host",
    "wrong_box", "bad_setup_flag", "remote_missing", "remote_silent", "mixed", "second_slot",
])
def test_only_a_confirmed_local_actor_can_fund_the_swap(monkeypatch, group, change):
    model, handle, here, names = group
    if change == "no_reports":
        handle.worker_capabilities = None
    elif change == "missing_setup_host":
        del handle.worker_capabilities[here]["host"]
    elif change == "bad_setup_flag":
        handle.setup_key = (*handle.setup_key[:-1], 0)
    elif change == "wrong_box":
        handle.config.hosts[1 - here].name = names[here]
    _worker_quotes(monkeypatch, group, change)
    mixed = change in ("mixed", "second_slot")
    request = {"uncond_model": {"unet_name": "aux.safetensors"}} if mixed else {}
    result = loader_relief.render_credit(model, request)
    assert handle.events[:2] == [("send", 0), ("send", 1)]
    assert len(handle.requests) == (4 if mixed else 2)
    expected = {"alias": 3, "remote_silent": 3, "remote_missing": 3, "mixed": 2}
    assert result.bytes == expected.get(change, 0) * _GIB


@pytest.mark.parametrize("change", ["stable", "host", "policy", "generation", "drop"])
def test_credited_loader_window_cannot_outlive_the_report(monkeypatch, group, change):
    model, handle, here, _ = group
    _worker_quotes(monkeypatch, group, "alias")
    base = _shape("ltx", avail=25, file=10)
    readings = []

    def windows(shape):
        readings.append(shape.mem_available)
        if shape.mem_available > base.mem_available:
            if change == "host":
                handle.worker_capabilities[here]["host"] = "another"
            elif change == "policy":
                handle.worker_args_key = ("new",)
            elif change == "generation":
                handle.setup_generation += 1
            elif change == "drop":
                residency_record.note_unloaded()
        return _stock_windows(shape)

    result = loader_relief.relieve(base, windows, mesh=model.mesh, unet_name=UNET, options={}, slot="cond")
    assert readings == [25 * _GIB, 28 * _GIB]
    assert result.fits is (change == "stable")
    assert bool(result.credit) is (change == "stable")


@pytest.mark.parametrize("change", [{"rank": False}, {"world": True}, {"setup": False}, {"host": 1}])
def test_a_held_model_row_alone_cannot_confirm_setup(change):
    # collect normally checks the group before parsing. Exercise the
    # parser independently so it cannot erase a malformed identity.
    row = _held("old.safetensors", 3).to_row()
    reply = {"host": "actor", "rank": 0, "world": 1, "setup": True, "quotes": [row]}
    assert capacity_agreement._answer_from(0, reply, 0, world=1).quotes
    reply.update(change)
    answer = capacity_agreement._answer_from(0, reply, 0, world=1)
    assert answer.silent and not answer.quotes


def test_a_full_price_that_fits_needs_no_setup_report(group, monkeypatch, tmp_path):
    import sys

    from dgx_monarch import mesh_safety
    from dgx_monarch.nodes import loader_preflight
    from test_capacity_old_model import NEW, _loader_rig

    model, handle, _, _ = group
    handle.worker_capabilities = None
    _loader_rig(monkeypatch, tmp_path, held_gib=0)
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_full_path=lambda *_: str(tmp_path / NEW)))
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: 200 * _GIB)
    calls = []
    monkeypatch.setattr(capacity_agreement, "collect", lambda *a, **kw: calls.append(a))
    try:
        loader_preflight.preflight_loader_footprint(model.mesh, NEW, {}, None, slot="cond")
        assert loader_preflight._memo_key(NEW, 0) in loader_preflight._CLEARED_UNETS
        assert not calls
    finally:
        loader_preflight.reset_memos()
