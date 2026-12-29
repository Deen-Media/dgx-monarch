"""An all-rank unload that ends with no answer never leaves a credit standing.

A Worker drops both model slots before its own cleanup can raise
(``actor/model_store``: the release of an earlier failed load's memory runs
after the drops), one rank can drop while another refuses, and a call refused
before it was sent dropped nothing. So a call that raises proves nothing
either way, and the driver's record (``nodes/residency_record``) must not go on
crediting what the slot named: it turns MAY HOLD, and the render site credits
only a name this box's Workers confirm.

Each door is driven through its own code with ``call_all`` raising, on the
rigs of ``test_residency_doors``; the last test reads the source for a call of
``call_all`` that sends an unload, or an endpoint it cannot read, past the one
function that keeps the rule. CPU only.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

import dgx_monarch
import test_residency_doors as doors
from dgx_monarch.nodes import ops, pending_load_relief, residency_record
from residency_status_helpers import ready_group, status_row
from test_driver_unload import UNET, _h3_latent
from test_residency_doors import LTX, LTX_LATENT, _loaded, _refused, _render, _rendered

_isolated, box, journal, _fresh, h3, ltx = (
    doors._isolated, doors.box, doors.journal, doors._fresh, doors.h3, doors.ltx)

# What a Worker raises once unload_all has dropped both slots: an ordinary
# exception, so the mesh keeps no DIRTY latch and the fleet stays usable.
AFTER_DROP = "failed-load cleanup remains blocked; reset the Attached mesh"


def _row(cond: str | None, rank: int = 0) -> dict:
    held = None if cond is None else {"request_key": repr((cond, (), (), "fp8"))}
    return status_row(rank, 2, cond=held)


def _fleet(status) -> SimpleNamespace:
    """A fleet whose unload raises after the send and whose status answers ``status()``."""
    calls: list = []

    def call_all(endpoint, *_a, **_k):
        calls.append(endpoint)
        if endpoint == "status":
            return status()
        raise RuntimeError(AFTER_DROP)

    return SimpleNamespace(call_all=call_all, calls=calls)


def _charged_in_doubt(model) -> None:
    """The next H3 render: the DiT is charged, and the refusal says why (the
    rig's own fleet gives the status read no rows)."""
    text = _refused(model, _h3_latent())
    assert f"DiT weights 19.5 GiB ({residency_record.DOUBT_NOTE})" in text


def _hard_clear_raises(monkeypatch, model, status) -> None:
    handle = model.mesh.handle
    ready_group(handle)
    monkeypatch.setattr(ops, "ensure_live", lambda _handle: handle)
    handle.call_all = _fleet(status).call_all
    with pytest.raises(RuntimeError, match="failed-load cleanup"):
        ops.DGXMonarchClearVRAM().clear(model.mesh, "hard", include_driver=False)


# --- the two doors an operator opens --------------------------------------------------------


def test_a_hard_clear_that_raises_after_the_workers_dropped_ends_the_credit(monkeypatch, ltx):
    _rendered(LTX)
    _render(ltx, LTX_LATENT)            # credited: the box reads 8 GiB, the DiT inside it
    _hard_clear_raises(monkeypatch, ltx, lambda: [_row(None), _row(None, 1)])
    assert not residency_record.held(LTX)
    assert "driver-side footprint preflight" in _refused(ltx, LTX_LATENT)
    assert "cond" not in residency_record._SLOTS, "the Workers' answer settles the slot: empty"


def test_a_hard_clear_one_rank_obeyed_ends_the_credit(monkeypatch, ltx):
    """On one box with two ranks, one dropped and the other still holds the model."""
    _rendered(LTX)
    _hard_clear_raises(monkeypatch, ltx, lambda: [_row(LTX), _row(None, 1)])
    assert "driver-side footprint preflight" in _refused(ltx, LTX_LATENT)


def test_a_hard_clear_whose_workers_cannot_be_asked_charges_and_says_why(monkeypatch, ltx):
    _rendered(LTX)

    def wedged():
        raise TimeoutError("status timed out")

    _hard_clear_raises(monkeypatch, ltx, wedged)
    text = _refused(ltx, LTX_LATENT)
    assert residency_record.DOUBT_NOTE in text
    assert residency_record._SLOTS["cond"].state == residency_record.MAY_HOLD, "asked again next time"


def test_a_hard_clear_that_never_reached_the_workers_keeps_the_credit_they_confirm(
        monkeypatch, ltx):
    """A call refused before it was sent dropped nothing: once every rank on
    this box confirms the model, the render is credited as before, so a clear
    that could not run does not make every later render pay for a resident model."""
    _rendered(LTX)
    _hard_clear_raises(monkeypatch, ltx, lambda: [_row(LTX), _row(LTX, 1)])
    assert not residency_record.held(LTX), "no credit before the Workers are asked"
    _render(ltx, LTX_LATENT)
    assert residency_record.held(LTX)


def test_the_rescues_slot_drop_that_raises_ends_the_credit(h3):
    from dgx_monarch.nodes import consent_rescue

    _loaded(UNET)
    _render(h3, _h3_latent())
    fleet = _fleet(lambda: [])
    consent_rescue._drop_uncertified_slot(SimpleNamespace(unet_name=UNET), fleet)
    assert fleet.calls == ["unload"]
    assert not residency_record.held(UNET)
    _charged_in_doubt(h3)


# --- the gate's own unloads ------------------------------------------------------------------


def _fall_through(fleet) -> None:
    from dgx_monarch.nodes import gate_nothing_to_gate

    gate_nothing_to_gate._fall_through_unloaded(fleet, "a test")


def _return_to_slab(fleet) -> None:
    from dgx_monarch.nodes import gate_cross_mode

    fleet.world = 1
    fleet.setup_generation = 1
    whole = [{"rank": 0, "world": 1, "setup_generation": 1,
              "memory": {"full_load": True},
              "models": {"cond": {"residency": "stock", "full_load": True}, "uncond": None}}]
    inner = fleet.call_all
    fleet.call_all = lambda endpoint, *a, **k: whole if endpoint == "status" else inner(endpoint, *a, **k)
    gate_cross_mode.return_to_proved_residency(
        fleet, SimpleNamespace(active=True), {"verdict": "PASS"}, UNET,
        SimpleNamespace(info=lambda *_a: None, warning=lambda *_a: None))


def _fsdp_cleanup(fleet) -> None:
    from dgx_monarch.nodes import gate_fsdp

    fleet.world, fleet.defunct, fleet.setup_cleanup_state = 2, False, None
    fleet._latch_ambiguous_mutation = lambda *_a: None
    logger = SimpleNamespace(error=lambda *_a: None, info=lambda *_a: None)
    assert gate_fsdp.cleanup_aborted_fsdp_proof(
        fleet, RuntimeError("proof aborted"), logger=logger, state={}) is False


@pytest.mark.parametrize("door", [_fall_through, _return_to_slab, _fsdp_cleanup])
def test_a_gate_unload_that_raises_ends_the_credit(h3, door):
    _loaded(UNET)
    fleet = _fleet(lambda: [])
    door(fleet)
    assert "unload" in fleet.calls
    assert not residency_record.held(UNET)
    _charged_in_doubt(h3)


# --- the one function every all-rank unload goes through -------------------------------------


def test_an_unload_that_raises_puts_every_slot_in_doubt_and_an_answer_empties_them():
    residency_record.reset()
    residency_record.placed({"cond": UNET, "uncond": LTX})
    with pytest.raises(RuntimeError, match="failed-load cleanup"):
        pending_load_relief.all_ranks_unload(_fleet(lambda: []))
    assert {slot: (now.state, set(now.names)) for slot, now in residency_record._SLOTS.items()} == {
        "cond": (residency_record.MAY_HOLD, {UNET}), "uncond": (residency_record.MAY_HOLD, {LTX})}
    answered = SimpleNamespace(call_all=lambda *_a, **_k: [{"unloaded": True}])
    assert pending_load_relief.all_ranks_unload(answered) == [{"unloaded": True}]
    assert residency_record._SLOTS == {} and residency_record.unloaded()


def test_a_dispatch_in_flight_does_not_settle_a_slot_an_unanswered_unload_doubted():
    """Its settle would credit a model the unload may have dropped under it."""
    residency_record.reset()
    token = residency_record.dispatched({"cond": UNET})
    with pytest.raises(RuntimeError):
        pending_load_relief.all_ranks_unload(_fleet(lambda: []))
    residency_record.settled(token)
    assert not residency_record.held(UNET)
    assert residency_record._SLOTS["cond"].state == residency_record.MAY_HOLD


def _unload_calls() -> dict[str, list[str]]:
    """Per source file outside the Workers' own code: the functions whose own
    ``call_all`` sends every rank an ``unload`` or a ``clear_vram``, or an endpoint
    that is neither a text nor a constant of the module (its expression is given)."""
    root = Path(dgx_monarch.__file__).parent
    found: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if relative.startswith("actor/"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        constants = {target.id: node.value.value for node in tree.body
                     if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                     for target in node.targets if isinstance(target, ast.Name)}
        for function in (n for n in ast.walk(tree)
                         if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)):
            for call in (n for n in ast.walk(function) if isinstance(n, ast.Call)):
                if not (isinstance(call.func, ast.Attribute) and call.func.attr == "call_all"):
                    continue
                named = [*call.args[:1], *(item.value for item in call.keywords
                                           if item.arg == "endpoint_name")][0]
                sent = (named.value if isinstance(named, ast.Constant)
                        else constants.get(ast.unparse(named), f"<{ast.unparse(named)}>"))
                if sent in ("unload", "clear_vram") or sent.startswith("<"):
                    found.setdefault(relative, []).append(f"{function.name}:{sent}")
    return found


def test_every_all_rank_unload_goes_through_the_one_function_that_keeps_the_record():
    """``pending_load_relief.all_ranks_unload`` names its endpoint by a
    parameter, so no ``call_all("unload", ...)`` is left anywhere. Two calls send
    ``clear_vram`` themselves, at levels that unload nothing: the Clear VRAM node,
    whose hard level is held by the tests above, and the driver's trim. The
    handle's own ``call_all`` passes on what it was given, and the loaders' ENDPOINT
    is a load."""
    from dgx_monarch.nodes import loaders

    assert _unload_calls() == {
        "driver_unload.py": ["trim_actors:clear_vram"],
        "mesh.py": ["call_all:<self>"],
        "nodes/loaders.py": ["load:<self.ENDPOINT>", "eager_load:<self.ENDPOINT>"],
        "nodes/ops.py": ["clear:clear_vram"],
        "nodes/pending_load_relief.py": ["all_ranks_unload:<endpoint>"],
    }
    assert {loaders.DGXMonarchUNETLoader.ENDPOINT, loaders.DGXMonarchUncondUNETLoader.ENDPOINT} == {
        "load_model", "load_uncond_model"}
