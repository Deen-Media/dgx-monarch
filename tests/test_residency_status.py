"""A status answer covers the mesh. Only this box's slots can settle its price."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

import test_cast_load_price as casts
import test_residency_rule as rule
from dgx_monarch import capacity_fit, h3_activation, mesh_safety, mesh_setup
from dgx_monarch.actor import capacity_quote, store_detect, store_residency
from dgx_monarch.nodes import gate_capacity_stop, pending_load_relief, residency_record
from residency_status_helpers import status_row
from test_driver_unload import UNET, _h3_latent

_isolated, box, _fresh, h3 = rule._isolated, rule.box, rule._fresh, rule.h3
unified = casts.unified


@pytest.fixture(autouse=True)
def _locality(monkeypatch):
    monkeypatch.setattr("dgx_monarch.driver_footprint.host_is_local", lambda name: name == "a")


def _question(hosts=("a", "b"), gpus=1, *, fleet=False, loaded=(0,)):
    count = len(hosts) or 1
    world = count * gpus
    topology = SimpleNamespace(ulysses=1 if fleet else world, ring=1, cfg=1, dp=1,
                               fsdp=False, world=1 if fleet else world)
    setup = mesh_setup.nccl_setup_key(topology, "auto", False)
    rows = []
    for index in range(world):
        slot = {"request_key": repr((UNET, (), (), "int8"))} if index in loaded else None
        rows.append(status_row(0 if fleet else index, topology.world, cond=slot))
        alias = hosts[index // gpus] if hosts else "a"
        rows[-1]["host"] = "actor" if alias == "a" else alias
    handle = SimpleNamespace(
        world=world, n_hosts=count, gpus_per_host=gpus, owns_hosts=bool(hosts),
        config=SimpleNamespace(hosts=tuple(SimpleNamespace(name=host) for host in hosts)),
        setup_key=(*setup, "fleet") if fleet else setup,
        worker_capabilities=[{k: r[k] for k in ("rank", "world", "host")} for r in rows],
        call_all=lambda method, **kwargs: rows,
    )
    residency_record.failed(residency_record.dispatched({"cond": UNET}))
    return SimpleNamespace(mesh=SimpleNamespace(handle=handle), unet_name=UNET, options={}), rows


@pytest.mark.parametrize("broken", ["swap", "missing", "extra", "duplicate", "wrong_world",
                                    "rank_bool", "world_float", "world_bool", "progress",
                                    "cleanup", "unknown_flag", "bad_remote", "dimensions"])
def test_an_unreliable_status_cannot_authorize_reuse_or_an_empty_box(broken):
    model, rows = _question()
    handle = model.mesh.handle
    if broken == "swap":
        rows.reverse()
    elif broken == "missing":
        rows.pop()
    elif broken == "extra":
        rows.append(dict(rows[-1]))
    elif broken == "duplicate":
        rows[-1]["rank"] = 0
    elif broken == "wrong_world":
        rows[0]["world"] = 3
    elif broken == "rank_bool":
        rows[0]["rank"] = False
    elif broken == "world_float":
        rows[0]["world"] = 2.0
    elif broken == "world_bool":
        rows[0]["world"] = True
    elif broken == "progress":
        rows[0]["setup_in_progress"] = True
    elif broken == "cleanup":
        rows[0]["setup_cleanup_failed"] = True
    elif broken == "unknown_flag":
        rows[0]["setup_cleanup_failed"] = 0
    elif broken == "bad_remote":
        rows[-1]["rank"] = 14
    else:
        handle.n_hosts = 1
    assert pending_load_relief.credit(model) == (False, residency_record.DOUBT_NOTE)
    for row in rows:
        row["models"]["cond"] = None
    assert not pending_load_relief._holds_nothing(handle)


@pytest.mark.parametrize("fleet", [False, True])
@pytest.mark.parametrize("hosts,gpus", [((), 1), ((), 2), (("a",), 2), (("a", "b"), 2)])
def test_every_local_actor_must_hold_the_base_even_in_independent_groups(hosts, gpus, fleet):
    model, rows = _question(hosts, gpus, fleet=fleet, loaded=range(gpus))
    assert pending_load_relief.credit(model) == (True, "")
    residency_record.unload_unanswered()
    rows[gpus - 1]["models"]["cond"] = None
    assert not pending_load_relief.credit(model)[0]


@pytest.mark.parametrize("fleet", [False, True])
def test_the_other_box_cannot_lend_its_model_or_prevent_empty_relief(fleet):
    model, _ = _question(fleet=fleet, loaded=(1,))
    assert not pending_load_relief.credit(model)[0]
    assert pending_load_relief._holds_nothing(model.mesh.handle)


@pytest.mark.parametrize("fleet", [False, True])
@pytest.mark.parametrize("hosts,loaded,credit", [
    (("b", "a"), (2, 3), True),
    (("b", "a"), (0, 1), False),
    (("b", "c"), (0, 1, 2, 3), False),
])
def test_the_driver_can_be_second_or_have_no_workers(fleet, hosts, loaded, credit):
    model, rows = _question(hosts, 2, fleet=fleet, loaded=loaded)
    assert pending_load_relief.credit(model)[0] is credit
    for row in rows:
        row["models"]["cond"] = None
    assert pending_load_relief._holds_nothing(model.mesh.handle) is ("a" in hosts)


@pytest.mark.parametrize("field", ["cleanup_failed_slots", "failed_load_cleanup_pending",
                                   "retained_failed_load_slabs", "retained_failed_load_resources"])
def test_cleanup_debt_prevents_credit_and_empty_relief(field):
    model, rows = _question()
    models = rows[0]["models"]
    models[field] = {"cleanup_failed_slots": ["cond"], "failed_load_cleanup_pending": True}.get(field, 1)
    assert not pending_load_relief.credit(model)[0]
    models["cond"] = None
    assert not pending_load_relief._holds_nothing(model.mesh.handle)


def test_unconfigured_actors_can_confirm_only_an_empty_store():
    model, rows = _question(loaded=())
    handle = model.mesh.handle
    handle.setup_key = None
    for row in rows:
        row.update(rank=None, world=None)
    assert pending_load_relief._holds_nothing(handle)
    rows[0]["models"]["cond"] = {"request_key": repr((UNET, (), (), "int8"))}
    assert not pending_load_relief._holds_nothing(handle)
    assert not pending_load_relief.credit(model)[0]
    rows[0]["models"]["cond"] = None
    rows[-1].update(rank=1, world=2)
    assert not pending_load_relief._holds_nothing(handle)


def test_gate_carries_the_remedy_from_its_only_status_read(monkeypatch, h3):
    request = rule._sampler_request(monkeypatch, h3)
    calls = []
    h3.mesh.handle.call_all = lambda method, **kwargs: calls.append(method)
    residency_record.failed(residency_record.dispatched({"cond": UNET}))
    with pytest.raises(mesh_safety.StockLoadCapacityError) as raised:
        gate_capacity_stop.ceremony_activation_preflight(h3, request, _h3_latent())
    assert calls == ["status"]
    assert residency_record.DOUBT_NOTE in str(raised.value)


@pytest.mark.parametrize("dtype", ["bf16", "fp8_e4m3fn"])
def test_a_cast_is_pending_while_the_render_estimate_prices_activations(monkeypatch, h3, dtype):
    h3.mesh.worker_args["comfy_managed"] = True  # No contracted stock copy.
    residency_record.placed({"cond": h3})
    changed = replace(h3, options={"weight_dtype": dtype})
    request = rule._sampler_request(monkeypatch, changed)
    gate_capacity_stop.ceremony_activation_preflight(changed, request, _h3_latent())
    assert not residency_record.held(UNET, options=changed.options)
    assert pending_load_relief.load_pending(changed, None)
    estimates = []
    preflight = h3_activation.h3_activation_preflight

    def capture(estimate, **kwargs):
        estimates.append(estimate)
        return preflight(estimate, **kwargs)

    monkeypatch.setattr(h3_activation, "h3_activation_preflight", capture)
    rule._render(changed)
    estimate, = estimates
    assert estimate.activation_bytes > 0
    assert (estimate.weight_bytes, estimate.weights_note) == (0, h3_activation.CAST_NOTE)


@pytest.mark.parametrize("dtype,width", [("bf16", 2), ("fp8_e4m3fn", 1)])
def test_stock_worker_prices_the_cast_copy_at_quote_and_before_load(tmp_path, unified, dtype, width):
    file = tmp_path / "example.safetensors"
    path = casts._write(file, {"w": ("F16", [16])})
    options = store_detect._to_comfy_model_options({"weight_dtype": dtype})
    required = capacity_fit.stock_required_bytes(file.stat().st_size, 16 * width)
    inputs = casts._ladder(path, options)
    quote = capacity_quote.price(**inputs)
    assert quote.priced and quote.measured["cast_bytes"] == 16 * width
    decision = store_residency.resolve(**inputs)
    assert decision.fit.required_bytes == required
    unified["bytes"] = required - 1
    with pytest.raises(mesh_safety.StockLoadCapacityError):
        store_residency.preload_capacity_check(
            decision, path, file.name, options,
            preflight=lambda *_args: pytest.fail("cast bytes lost before load"))
