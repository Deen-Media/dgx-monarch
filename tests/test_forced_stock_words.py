"""A refusal never asks for a setting the driver itself turned off.

The driver sends ``slab_weights`` and ``lora_low_rss`` off for a combination
with no Identity Gate PASS, and a Worker that then refuses sees only that they
arrived off. Fleet does it on the Init node's defaults too, because it runs no
check of its own, and so does a render under a SOL_ATTN kernel, which gets none.
Each text here is the one the Worker raises, met under the node method's own
wrapper, so a changed sentence on either side fails here.

CPU only: no Worker process and no ComfyUI.
"""
from __future__ import annotations

import types
from dataclasses import replace

import pytest

from dgx_monarch import mesh_safety
from dgx_monarch.actor import backup_agreement, lora_partial_load, partial_load_guard, rank_readiness
from dgx_monarch.nodes import (
    common,
    consent_projection,
    consent_rescue,
    fleet_policy,
    gate,
    gate_identity,
    gate_inconclusive,
    gate_quarantine_scope,
    refusal_lead,
    render_submit,
)
from dgx_monarch.nodes.pending import PendingRenderHandoff
from dgx_monarch.refusal import RefusalClass, parse_leading_refusal_tag
from dgx_monarch.topology import Topology
from render_sessions_helpers import _real_handle, _stub_direct_submit
from test_comfy_managed_gate import _fleet_environment
from test_graph_load_price import _actor_error, _worker_stock_refusal

MODEL = "a.safetensors"
STACK = ({"name": "style.safetensors", "strength": 1.0},)
GIB = 2 ** 30
FORCED = "lora_low_rss was off for this render whatever the Init node says: "


@pytest.fixture(autouse=True)
def _no_quarantine_left_over():
    gate_quarantine_scope.reset_quarantine_scope()
    yield
    gate_quarantine_scope.reset_quarantine_scope()


def _read(error: BaseException, before) -> str:
    """The prompt error of a node call that runs ``before`` and then meets ``error``."""
    @refusal_lead.lead_with_refusal
    def node():
        before()
        raise _actor_error(error)

    with pytest.raises(type(error)) as raised:
        node()
    return str(raised.value)


# --- what the Workers say -----------------------------------------------------

def _raised(call) -> BaseException:
    with pytest.raises(RuntimeError) as raised:
        call()
    return raised.value


def _partial_load(monkeypatch, case: str) -> BaseException:
    """One of the three refusals of a partial load with a LoRA stack."""
    module = types.SimpleNamespace(quant_format="float8_e4m3fn")
    patcher = types.SimpleNamespace(
        model=types.SimpleNamespace(model_lowvram=True, modules=lambda: [module]))
    with monkeypatch.context() as patch:
        def make_whole(_patcher):
            if case == "failed":
                raise MemoryError("out of memory")
            return None if case == "wrong" else "this box has no room for the backups"

        for name, value in {
                "carries_stack": lambda _p: True, "_registered": lambda _p: True,
                "make_whole": make_whole, "inexact": lambda _p: [("blocks.0.weight", None)],
                "quantizes_input": lambda _m: True,
                "_what_is_wrong_after_the_route":
                    lambda *_a: "ComfyUI counts none of it as loaded"}.items():
            patch.setattr(lora_partial_load, name, value)
        return _raised(lambda: lora_partial_load.check(patcher))


def _pair_short(state: str) -> BaseException:
    mine = backup_agreement.Vote(rank=0, room=3 * GIB, need=9 * GIB)
    return _raised(lambda: backup_agreement._refuse_room(-6.0, 0, mine, state))


def _pair_wrong() -> BaseException:
    """This rank could not free its backup whole, so its model is not to be sampled."""
    mine = backup_agreement.Vote(rank=0, short=True, room=30 * GIB, need=7 * GIB,
                                 freeable=[(object(), object())])
    return _raised(lambda: backup_agreement.settle(mine, mine.elements, lambda values: values))


def _asks_for_lora_on(monkeypatch) -> dict[str, BaseException]:
    return {
        "the full load failed": _partial_load(monkeypatch, "failed"),
        "wrong after the route": _partial_load(monkeypatch, "wrong"),
        "no room for the route": _partial_load(monkeypatch, "no room"),
        "the pair is short": _pair_short("kept"),
        "a pair's model is wrong": _pair_wrong(),
        "the peer's words": _raised(lambda: rank_readiness.peer_failed("rank 1 is wrong", 1, 0)),
    }


# --- Fleet, on the Init node's defaults ---------------------------------------

def _fleet_call(monkeypatch, worker_args: dict, loras=STACK, config: dict | None = None):
    """Fleet's own authorization of a combination whose ledger cannot be read."""
    def unreadable(*_args, **_kwargs):
        raise RuntimeError("ledger unreadable")

    monkeypatch.setattr(gate, "_effective_worker_args", unreadable)
    spec = types.SimpleNamespace(
        mesh=types.SimpleNamespace(worker_args=worker_args),
        request_dict=lambda: {"unet_name": MODEL, "loras": list(loras)})
    handle = types.SimpleNamespace(config=types.SimpleNamespace(worker_args=config or {}))

    def authorize():
        sent = fleet_policy._fleet_worker_policy(spec, handle).worker_args
        assert sent["slab_weights"] is False and sent["lora_low_rss"] is False

    return authorize


@pytest.mark.parametrize("config", [{}, {"slab_weights": True}], ids=["auto", "on in cluster.toml"])
def test_fleet_on_the_init_defaults_names_the_gate_and_not_the_setting(monkeypatch, config):
    error = mesh_safety.StockLoadCapacityError(_worker_stock_refusal(monkeypatch))
    text = _read(error, _fleet_call(monkeypatch, {}, config=config))
    assert "Slab residency was not used: this combination has no Identity Gate PASS" in text
    assert "What would fit: run Identity Gate (DGX Monarch) on this model with slab_weights=on" in text
    # A PASS with the setting on covers a render with it on, so the way out names it for both.
    assert "then queue the render again with slab_weights=on, or use a pruned" in text
    assert "or set slab_weights=on when" not in text and "effective worker args" not in text
    assert "the Init node sets slab_weights=on" not in text, "nobody set it there"


def test_fleet_says_the_init_node_set_slab_on_where_it_did(monkeypatch):
    error = mesh_safety.StockLoadCapacityError(_worker_stock_refusal(monkeypatch))
    text = _read(error, _fleet_call(monkeypatch, {"slab_weights": True}))
    assert "Slab residency was not used, although the Init node sets slab_weights=on: " in text


@pytest.mark.parametrize("graph,config", [({"slab_weights": False}, {}), ({}, {"slab_weights": False})],
                         ids=["Init node", "cluster.toml"])
def test_a_slab_setting_the_user_turned_off_keeps_the_workers_words(monkeypatch, graph, config):
    error = mesh_safety.StockLoadCapacityError(_worker_stock_refusal(monkeypatch))
    text = _read(error, _fleet_call(monkeypatch, graph, config=config))
    assert text == str(error), "there the setting is the cause"


# --- lora_low_rss: every text that asks for it --------------------------------

def test_every_worker_text_that_asks_for_lora_low_rss_says_the_driver_turned_it_off(monkeypatch):
    for name, error in _asks_for_lora_on(monkeypatch).items():
        text = _read(error, _fleet_call(monkeypatch, {}))
        assert (f"{FORCED}this combination has no Identity Gate PASS for its current state "
                "(unknown), so the driver ran this render on stock residency. Run Identity Gate "
                "(DGX Monarch) on this model and LoRA stack with the same Init settings, then "
                "queue the render again.") in text, name
        tag = parse_leading_refusal_tag(text)
        assert tag == parse_leading_refusal_tag(str(error)) and tag is not None, name
        assert text.count(FORCED) == 1, name
        assert any(advice in str(error) for advice in refusal_lead.LORA_ON_ADVICE), name
        if " See docs/" in str(error):
            assert text.endswith(str(error)[str(error).index(" See docs/"):]), name


def test_a_text_that_does_not_ask_for_it_is_left_alone(monkeypatch):
    baked = _pair_short("freed")
    assert "Turning lora_low_rss on does not help" in str(baked)
    assert _read(baked, _fleet_call(monkeypatch, {})) == str(baked)


@pytest.mark.parametrize("graph,config", [({"lora_low_rss": False}, {}), ({}, {"lora_low_rss": False})],
                         ids=["Init node", "cluster.toml"])
def test_a_lora_setting_the_user_turned_off_keeps_the_workers_words(monkeypatch, graph, config):
    error = _partial_load(monkeypatch, "no room")
    assert _read(error, _fleet_call(monkeypatch, graph, config=config)) == str(error)


# --- a normal render ----------------------------------------------------------

def _no_pass(monkeypatch, requested: dict, config: dict | None = None, *, loras=STACK,
             attention: str = "TORCH_FLASH"):
    """The dispatch of a normal render whose combination holds no PASS."""
    monkeypatch.setattr(consent_rescue, "render_consent_wire", lambda _model: None)
    monkeypatch.setattr(gate_inconclusive, "dispatch_grants_skip", lambda *_a: False)

    def authorize():
        assert consent_projection.capacity_consent_authorization(
            object(), requested, {"loras": list(loras)}, {}, "combo",
            {"worker_args": {**(config or {}), **requested}, "resolved_attention": attention},
            types.SimpleNamespace(state="stale"), ("token",), None) is None
        refusal_lead.note_if_slab_dropped(
            requested, {**requested, "slab_weights": False, "lora_low_rss": False})
    return authorize


def test_a_normal_render_with_no_pass_says_the_driver_turned_lora_low_rss_off(monkeypatch):
    text = _read(_partial_load(monkeypatch, "failed"), _no_pass(monkeypatch, {}))
    # The ledger state stands, not the later and less exact "unknown".
    assert f"{FORCED}this combination has no Identity Gate PASS for its current state (stale, read in" in text


def test_a_normal_render_on_auto_keeps_the_slab_option_that_works_there(monkeypatch):
    """slab_weights=on is a context of its own, and a normal render's first use checks it."""
    error = mesh_safety.StockLoadCapacityError(_worker_stock_refusal(monkeypatch))
    assert _read(error, _no_pass(monkeypatch, {})) == str(error)


def test_a_normal_render_with_slab_on_in_the_config_file_names_the_gate(monkeypatch):
    """The setting is on already, so the Worker's advice to turn it on would change nothing."""
    error = mesh_safety.StockLoadCapacityError(_worker_stock_refusal(monkeypatch))
    text = _read(error, _no_pass(monkeypatch, {}, {"slab_weights": True}))
    assert "Slab residency was not used: this combination has no Identity Gate PASS" in text
    assert "or set slab_weights=on when" not in text


@pytest.mark.parametrize("graph,config", [({"lora_low_rss": False}, {}), ({}, {"lora_low_rss": False})],
                         ids=["Init node", "cluster.toml"])
def test_a_normal_render_with_lora_low_rss_turned_off_by_the_user_keeps_the_advice(monkeypatch, graph, config):
    error = _partial_load(monkeypatch, "failed")
    assert _read(error, _no_pass(monkeypatch, graph, config)) == str(error)


@pytest.mark.parametrize("state,cause,remedy", [
    (refusal_lead.DUAL_MODEL, "a render with two models on a cfg-parallel topology", None),
    (refusal_lead.DUAL_UNPROVEN, "this pair of models has no dual identity-gate PASS",
     "Queue this render again where its first-use identity gate can prove both models."),
])
def test_a_dual_model_render_names_its_own_cause_and_no_identity_gate_node(monkeypatch, state, cause, remedy):
    text = _read(_partial_load(monkeypatch, "failed"), lambda: refusal_lead.note_if_slab_dropped(
        {}, {"slab_weights": False, "lora_low_rss": False}, state=state))
    assert f"{FORCED}{cause}" in text
    assert "Run Identity Gate (DGX Monarch)" not in text
    assert remedy is None or remedy in text


@pytest.mark.parametrize("preset", ["uly2", "auto"])
@pytest.mark.parametrize(("gate_mode", "init"), [
    ("off", {}), ("off", {"slab_weights": True}), ("off", {"slab_weights": True, "lora_low_rss": True}),
    ("first_use", {"slab_weights": True, "lora_low_rss": True})])
def test_a_pair_of_models_with_the_gate_off_keeps_the_workers_words(monkeypatch, gate_mode, init, preset):
    """The driver turned both settings off, and no first use checks the pair: a text that blamed the
    Init node and promised that check sent the user in a circle. With the gate on it can run."""
    monkeypatch.setattr(consent_projection, "withdraw_stale_projection", lambda _model: None)
    error = mesh_safety.StockLoadCapacityError(_worker_stock_refusal(monkeypatch))
    sent: list[dict] = []

    def submit_sample(_handle, request, *_args, **_kwargs):
        sent.append(request)
        raise _actor_error(error)

    handle = _real_handle()
    model = _stub_direct_submit(monkeypatch, handle, submit_sample)
    handle.world = 2
    pair = Topology(ulysses=2, world=2)
    monkeypatch.setattr(common, "resolve_topology", lambda *_a, **_k: (pair, False, "test"))
    model = replace(model, mesh=replace(
        model.mesh, topology_preset=preset, auto_gate=gate_mode, worker_args=dict(init)))
    uncond = {"unet_name": "uncond.safetensors", "options": {}, "loras": []}

    @refusal_lead.lead_with_refusal
    def node():
        render_submit.submit_render(model, {"kind": "custom", "uncond_model": uncond},
                                    {"samples": object()}, 1.0, 2, handoff=PendingRenderHandoff())

    with pytest.raises(mesh_safety.StockLoadCapacityError) as raised:
        node()
    assert len(sent) == 1
    if gate_mode == "off":
        assert str(raised.value) == str(error)
    else:
        assert refusal_lead.DUAL_GATE_REMEDY in str(raised.value)
        assert refusal_lead.SLAB_NEEDS_BOTH_ON not in str(raised.value)


def _handle(config: dict):
    return types.SimpleNamespace(config=types.SimpleNamespace(worker_args=config))


def test_a_pair_of_models_with_lora_low_rss_off_in_the_config_file_keeps_the_advice(monkeypatch):
    """A PASS of the pair would leave the setting off."""
    error = _partial_load(monkeypatch, "failed")
    assert _read(error, lambda: refusal_lead.note_if_slab_dropped(
        {}, {"slab_weights": False, "lora_low_rss": False}, state=refusal_lead.DUAL_UNPROVEN,
        handle=_handle({"lora_low_rss": False}))) == str(error)


def _ranks_disagree() -> BaseException:
    """What every rank raises where one of them holds the model only partly."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(partial_load_guard, "_distributed_world", lambda: 2)
        patch.setattr(partial_load_guard, "_all_ranks_full", lambda _mine: 0)
        return _raised(lambda: partial_load_guard.check(types.SimpleNamespace(model_lowvram=True)))


@pytest.mark.parametrize("loras", [STACK, ()], ids=["a stack", "no stack"])
def test_the_ranks_disagree_text_says_it_only_where_the_render_carries_a_stack(monkeypatch, loras):
    """The same text meets a render with no LoRA, where lora_low_rss changes nothing."""
    error = _ranks_disagree()
    assert refusal_lead.LORA_BAKE_ADVICE in str(error)
    text = _read(error, _no_pass(monkeypatch, {}, loras=loras))
    if loras:
        assert f"{FORCED}this combination has no Identity Gate PASS" in text
        assert text.endswith(str(error)[str(error).index(" See docs/"):])
    else:
        assert text == str(error)


# --- lora_low_rss off by the user, under which no Worker runs slab ------------

LORA_OFF = pytest.mark.parametrize("graph,config", [({"lora_low_rss": False}, {}), ({}, {"lora_low_rss": False})],
                                   ids=["Init node", "cluster.toml"])
NEEDS_IT_ON = ("Slab residency was not used: lora_low_rss is off, on the Init node or in cluster.toml, and "
               "slab residency needs it on. What would fit: set lora_low_rss=on on the Init node, then ")
THEN_THE_GATE = NEEDS_IT_ON + "run Identity Gate (DGX Monarch) on this model with slab_weights=on in a graph"


def _stock_text(monkeypatch, before) -> str:
    text = _read(mesh_safety.StockLoadCapacityError(_worker_stock_refusal(monkeypatch)), before)
    assert "or set slab_weights=on when" not in text and "restart ComfyUI" not in text
    return text


@pytest.mark.parametrize("slab", ["auto", True])
def test_a_worker_runs_no_slab_before_the_setting_the_text_names_is_on(slab):
    """What the text rests on: the Worker's own defaults, and the words it then sends."""
    from dgx_monarch.actor import comfy_bridge, worker_env

    off = comfy_bridge._uma_memory_defaults({"slab_weights": slab, "lora_low_rss": False}, integrated=True)
    assert off["slab_weights"] is False
    assert f"because {worker_env.slab_mode_reason(off, {})}." in refusal_lead.SLAB_OFF_BLOCKER
    on = comfy_bridge._uma_memory_defaults({"slab_weights": slab, "lora_low_rss": True}, integrated=True)
    assert on["slab_weights"] == slab and worker_env.slab_mode_reason(on, {}) == ""


@LORA_OFF
@pytest.mark.parametrize("way", ["Fleet", "normal", "normal, nothing turned off"])
def test_with_lora_low_rss_off_a_stock_refusal_names_that_setting_first(monkeypatch, way, graph, config):
    """The gate alone would end with no slab exercised, and slab_weights=on alone loads stock again."""
    before = {"Fleet": lambda: _fleet_call(monkeypatch, graph, config=config),
              "normal": lambda: _no_pass(monkeypatch, graph, config),
              "normal, nothing turned off": lambda: lambda: refusal_lead.note_if_slab_dropped(
                  graph, dict(graph), handle=_handle(config))}[way]()
    assert THEN_THE_GATE in _stock_text(monkeypatch, before)


def test_with_lora_low_rss_off_the_text_still_says_that_the_init_node_set_slab_on(monkeypatch):
    graph = {"slab_weights": True, "lora_low_rss": False}
    for before in (_fleet_call(monkeypatch, graph), _no_pass(monkeypatch, graph)):
        assert THEN_THE_GATE.replace("not used:", "not used, although the Init node sets slab_weights=on:") \
            in _stock_text(monkeypatch, before)


@LORA_OFF
def test_a_fleet_call_with_a_pass_names_lora_low_rss_too(monkeypatch, graph, config):
    """Nothing is turned off for that call and it takes no PASS up: the Worker turns slab off itself."""
    spec, handle = _fleet_environment(monkeypatch, state="pass", effective={**config, **graph})
    spec.mesh.worker_args.update(graph)

    def before():
        policy = fleet_policy._fleet_worker_policy(spec, handle)
        assert (policy.residency_grant, policy.worker_args) == (None, spec.mesh.worker_args)

    assert THEN_THE_GATE in _stock_text(monkeypatch, before)


def test_with_lora_low_rss_off_a_sol_kernel_is_the_second_step(monkeypatch):
    text = _stock_text(monkeypatch, _no_pass(monkeypatch, {"lora_low_rss": False}, attention=SOL))
    assert f"{NEEDS_IT_ON}set attention to an exact kernel and slab_weights=on on the Init node" in text
    assert "Identity Gate" not in text


@pytest.mark.parametrize("noted_first", [False, True], ids=["one note", "after the authorization's own"])
def test_with_lora_low_rss_off_a_pair_of_models_queues_again_after_it(monkeypatch, noted_first):
    def before():
        if noted_first:  # nodes/gate_dual.py, where the graph sets slab_weights=on
            refusal_lead.note_forced_stock(refusal_lead.DUAL_UNPROVEN, asked=False)
        refusal_lead.note_if_slab_dropped(
            {"lora_low_rss": False}, {"slab_weights": False, "lora_low_rss": False},
            state=refusal_lead.DUAL_UNPROVEN)

    text = _stock_text(monkeypatch, before)
    assert f"{NEEDS_IT_ON}queue this render again in a graph" in text and "Identity Gate" not in text


@pytest.mark.parametrize("graph", [{}, {"lora_low_rss": False}], ids=["auto", "low-RSS off"])
def test_a_pair_on_a_cfg_parallel_topology_gets_no_way_back_to_slab(monkeypatch, graph):
    """No check runs for it with slab_weights=on either, and lora_low_rss on would not change that."""
    text = _stock_text(monkeypatch, lambda: refusal_lead.note_if_slab_dropped(
        graph, {"slab_weights": False, "lora_low_rss": False}, state=refusal_lead.DUAL_MODEL))
    assert "Slab residency was not used: a render with two models on a cfg-parallel topology" in text
    assert "What would fit: use a pruned or quantized artifact" in text


BOTH_OFF = {"slab_weights": False, "lora_low_rss": False}
NEEDS_BOTH_ON = ("Slab residency was not used: lora_low_rss and slab_weights are off, on the Init node or in "
                 "cluster.toml, and slab residency needs both on. What would fit: set lora_low_rss=on and "
                 "slab_weights=on on the Init node, then ")


@pytest.mark.parametrize("graph,config", [(BOTH_OFF, {}), ({}, BOTH_OFF),
                                          ({"slab_weights": False}, {"lora_low_rss": False})],
                         ids=["Init node", "cluster.toml", "one in each"])
@pytest.mark.parametrize("way", ["Fleet", "normal"])
def test_with_both_settings_off_by_the_user_a_stock_refusal_names_both(monkeypatch, way, graph, config):
    """slab_weights=on alone, which the Worker asks for, would load stock again."""
    before = _fleet_call(monkeypatch, graph, config=config) if way == "Fleet" else _no_pass(monkeypatch, graph, config)
    assert f"{NEEDS_BOTH_ON}run Identity Gate (DGX Monarch) on this model" in _stock_text(monkeypatch, before)
    error = _partial_load(monkeypatch, "failed")
    assert _read(error, before) == str(error), "there the user's own setting is the cause"


# --- the fleet card, which prints the options without the Worker's sentence ----

def _fleet_card() -> BaseException:
    """What the driver raises before any rank loads, where one rank priced stock and is short."""
    from dgx_monarch import capacity_agreement
    from dgx_monarch.actor import rescue_offer, worker_env
    from test_capacity_agreement import _answer, _fits, _price

    blocker = rescue_offer.rescue_blocker(
        slab_capable_path=True, lora_low_rss=False, fsdp_launch=False, compile_dit=False,
        explicit_stock=True, blocked_reason=worker_env.slab_mode_reason({}, {}))
    answers = [_fits(0), _answer(1, _price("refuse", avail_gib=75.2, blocker=blocker))]
    return _raised(lambda: capacity_agreement.decide(answers, 2, unet_name=MODEL))


def test_the_fleet_card_names_the_cause_ahead_of_the_way_out(monkeypatch):
    error = _fleet_card()
    assert refusal_lead.SLAB_OFF_BLOCKER not in str(error)
    assert refusal_lead.FITS + refusal_lead.EXPLICIT_STOCK_OPTIONS in str(error)
    text = _read(error, _fleet_call(monkeypatch, {}))
    assert ("Slab residency was not used: this combination has no Identity Gate PASS for its current state "
            "(unknown), so the driver ran this render on stock residency. What would fit: run Identity Gate") in text
    text = _read(error, _fleet_call(monkeypatch, {"lora_low_rss": False}))
    assert THEN_THE_GATE in text
    held = _unfinished({}).mesh.worker_args
    text = _read(error, lambda: refusal_lead.note_if_slab_dropped(held, dict(held)))
    assert f"Slab residency was not used: the identity gate for {MODEL}" in text
    assert "restart ComfyUI to clear it" in text and "set slab_weights=on" not in text
    assert text.count("What would fit: ") == 1


# --- a SOL_ATTN kernel, under which no identity check runs --------------------

SOL = "SOL_ATTN_TAU0.7"


def test_under_a_sol_kernel_a_lora_text_names_the_kernel_and_not_the_gate(monkeypatch):
    """The Identity Gate node answers NOT RUN there, so running it would change nothing."""
    from dgx_monarch.adapters.sol_attention import sol_ceremony_skip_reason

    assert sol_ceremony_skip_reason(SOL) and not sol_ceremony_skip_reason("TORCH_FLASH")
    text = _read(_pair_short("kept"), _no_pass(monkeypatch, {}, attention=SOL))
    assert (f"{FORCED}no identity check runs under a SOL_ATTN attention kernel, so the driver ran this "
            "render on stock residency. With an exact attention kernel on the Init node the render's "
            "first use runs that check, and a PASS gives the setting back.") in text
    assert "Identity Gate" not in text


@pytest.mark.parametrize("asked", [{}, {"slab_weights": True}], ids=["auto", "on"])
def test_under_a_sol_kernel_a_stock_refusal_names_the_kernel_on_auto_too(monkeypatch, asked):
    """No first use checks slab_weights=on there, so it would arrive off again."""
    error = mesh_safety.StockLoadCapacityError(_worker_stock_refusal(monkeypatch))
    text = _read(error, _no_pass(monkeypatch, asked, attention=SOL))
    although = ", although the Init node sets slab_weights=on" if asked else ""
    assert f"Slab residency was not used{although}: no identity check runs under a SOL_ATTN" in text
    assert "What would fit: set attention to an exact kernel and slab_weights=on on the Init node" in text
    assert "identity ceremony" not in text and "Identity Gate" not in text


def test_under_a_sol_kernel_settings_the_user_turned_off_are_named_as_the_cause(monkeypatch):
    off = {"slab_weights": False, "lora_low_rss": False}
    for graph, config in ((off, {}), ({}, off)):
        before = _no_pass(monkeypatch, graph, config, attention=SOL)
        error = _partial_load(monkeypatch, "failed")
        assert _read(error, before) == str(error)
        assert f"{NEEDS_BOTH_ON}set attention to an exact kernel" in _stock_text(monkeypatch, before)


def test_the_note_ends_with_the_node_call(monkeypatch):
    error = _partial_load(monkeypatch, "failed")
    assert FORCED in _read(error, _fleet_call(monkeypatch, {}))
    assert _read(error, lambda: None) == str(error)


# --- a check that could not finish holds both off for the session -------------

def _unfinished(worker_args: dict):
    """A graph whose identity check stopped with an error, as the driver leaves it."""
    mesh = types.SimpleNamespace(worker_args=worker_args)
    model = types.SimpleNamespace(mesh=mesh, unet_name=MODEL, options={}, loras=STACK)
    gate_identity.quarantine_unproven_paths(model, RuntimeError("the check stopped"))
    return model


@pytest.mark.parametrize("asked", [{}, {"slab_weights": True, "lora_low_rss": True}], ids=["auto", "on"])
@pytest.mark.parametrize("way", ["normal", "fleet"])
def test_after_an_unfinished_check_the_text_names_it_and_what_clears_it(monkeypatch, asked, way):
    model = _unfinished(dict(asked))
    held = model.mesh.worker_args
    assert held["slab_weights"] is False and held["lora_low_rss"] is False

    def before():
        if way == "normal":  # what the submit path sends is what the graph now holds
            refusal_lead.note_if_slab_dropped(held, dict(held))
            return
        monkeypatch.setattr(gate, "_effective_worker_args", lambda *_a, **_k: dict(held))
        spec = types.SimpleNamespace(mesh=model.mesh, request_dict=lambda: {
            "unet_name": MODEL, "loras": list(STACK)})
        assert fleet_policy._fleet_worker_policy(spec, object()).worker_args == held

    clears = "restart ComfyUI to clear it"
    stock = _read(mesh_safety.StockLoadCapacityError(_worker_stock_refusal(monkeypatch)), before)
    assert f"Slab residency was not used: the identity gate for {MODEL}" in stock and clears in stock
    assert "What would fit: use a pruned or quantized artifact" in stock
    assert "set slab_weights=on" not in stock and "identity ceremony" not in stock
    lora = _read(_partial_load(monkeypatch, "no room"), before)
    assert f"{FORCED}the identity gate for {MODEL}" in lora and clears in lora
    assert "Run Identity Gate (DGX Monarch)" not in lora, "it runs with both settings off in this session"


@pytest.mark.parametrize("off,graph", [("slab_weights", {}), ("lora_low_rss", {}),
                                       ("slab_weights", {"slab_weights": True})],
                         ids=["slab off", "low-RSS off", "slab off, on in the graph"])
@pytest.mark.parametrize("way", ["normal", "fleet"])
def test_after_an_unfinished_check_a_setting_the_config_file_turned_off_is_not_the_checks(
        monkeypatch, off, graph, way):
    """The check wrote both settings off, but a restart gives back only what cluster.toml leaves on."""
    model, handle = _unfinished(dict(graph)), _handle({off: False})
    held = model.mesh.worker_args
    assert held["slab_weights"] is False and held["lora_low_rss"] is False
    monkeypatch.setattr(gate, "_effective_worker_args", lambda *_a, **_k: {off: False, **held})

    def before():
        if way == "normal":
            refusal_lead.note_if_slab_dropped(held, dict(held), handle=handle)
            return
        spec = types.SimpleNamespace(mesh=model.mesh, request_dict=lambda: {
            "unet_name": MODEL, "loras": list(STACK)})
        assert fleet_policy._fleet_worker_policy(spec, handle).worker_args == held

    clears = "restart ComfyUI to clear it"
    for lever, error in (
            ("slab_weights", mesh_safety.StockLoadCapacityError(_worker_stock_refusal(monkeypatch))),
            ("lora_low_rss", _partial_load(monkeypatch, "no room"))):
        text = _read(error, before)
        if lever == off and lever not in graph:
            assert text == str(error), "the setting itself still works on the Init node"
        elif off == "lora_low_rss":  # a restart would leave it off, and slab with it
            assert THEN_THE_GATE in text and clears not in text
        else:
            assert f"the identity gate for {MODEL}" in text and clears in text


def test_an_unfinished_check_is_not_blamed_for_a_setting_the_graph_turned_off(monkeypatch):
    model = _unfinished({"lora_low_rss": False})
    held = model.mesh.worker_args
    assert held["slab_weights"] is False

    def before():
        refusal_lead.note_if_slab_dropped(held, dict(held))

    error = _partial_load(monkeypatch, "no room")
    assert _read(error, before) == str(error)
    assert THEN_THE_GATE in _stock_text(monkeypatch, before), "a restart alone would load stock again"


def test_an_unfinished_check_on_another_graph_is_not_named(monkeypatch):
    _unfinished({})
    error = _partial_load(monkeypatch, "failed")
    own = {"slab_weights": False, "lora_low_rss": False}
    assert _read(error, lambda: refusal_lead.note_if_slab_dropped(own, dict(own))) == str(error)


def test_a_peer_refusal_stays_class_p(monkeypatch):
    error = _raised(lambda: rank_readiness.peer_failed("rank 1 is wrong", 1, 0))
    tag = parse_leading_refusal_tag(_read(error, _fleet_call(monkeypatch, {})))
    assert tag is not None and tag.refusal_class is RefusalClass.PHYSICS
