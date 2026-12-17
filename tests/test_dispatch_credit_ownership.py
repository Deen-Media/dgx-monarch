"""Residency prices across interrupted dispatch publication and handoff."""

from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from dgx_monarch import telemetry
from dgx_monarch.nodes import common, fleet_jobs, render_submit, residency_record, submit_guard


class Interrupted(BaseException):
    pass


def _noop(*args, **kwargs):
    pass


def _pair(prefix):
    return {
        slot: {"unet_name": f"{prefix}-{slot}", "options": {"weight_dtype": dtype}}
        for slot, dtype in (("cond", "default"), ("uncond", "fp8_e4m3fn"))
    }


def _held(slot, spec):
    return residency_record.held(spec["unet_name"], slot, options=spec["options"])


def _credit(slot, spec, ask):
    return residency_record.credit(spec["unet_name"], ask, slot, options=spec["options"])


def _exact(slot, spec):
    def unexpected():
        pytest.fail("unnecessary Worker inquiry")

    wrong = {**spec, "options": {"weight_dtype": "fp8_e5m2"}}
    assert _held(slot, spec) and not _held(slot, wrong)
    assert _credit(slot, spec, unexpected) == (True, "")
    assert _credit(slot, wrong, unexpected) == (False, "")


def _inquiry(slot, spec):
    calls = []

    def ask():
        calls.append(slot)
        if len(calls) == 1:
            return []
        key = spec["unet_name"], tuple(sorted(spec["options"].items())), (), "stock"
        return [{"models": {slot: {"request_key": repr(key)}, "gpu_evicted": []}}]

    assert not _held(slot, spec)
    assert _credit(slot, spec, ask) == (False, residency_record.DOUBT_NOTE)
    assert calls == [slot]
    assert _credit(slot, spec, ask) == (True, "")
    assert calls == [slot, slot]
    _exact(slot, spec)


def _before_entry(state, slots):
    # No attempt started. The previous exact proof may survive, otherwise
    # even that previous base needs a fresh answer.
    reads = []
    observed = {
        slot: (_held(slot, state.pair[slot]),
               _credit(slot, state.pair[slot], lambda s=slot: reads.append(s))[0])
        for slot in slots
    }
    assert observed == dict.fromkeys(slots, (False, False))
    for slot in slots:
        spec = state.previous[slot]
        if _held(slot, spec):
            _exact(slot, spec)
        else:
            _inquiry(slot, spec)


class _Slots(dict):
    interrupt = None

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        if key == self.interrupt:
            self.interrupt = None
            raise self.error


@pytest.fixture
def state(monkeypatch):
    slots = _Slots()
    slots.error = Interrupted()
    monkeypatch.setattr(residency_record, "_LOCK", nullcontext())
    monkeypatch.setattr(residency_record, "_SLOTS", slots)
    monkeypatch.setattr(residency_record, "_UNLOADED", False)
    monkeypatch.setattr(residency_record, "_DROPS", 0)
    previous = _pair("old")
    residency_record.settled(residency_record.dispatched(previous))
    return NS(pair=_pair("new"), previous=previous, error=slots.error, slots=slots,
              entries=[], failures=[], handoff=None, at_entry=_noop)


def _render(monkeypatch, state):
    # Keep submit_render, its real guard, failure handling and render_slots.
    # Substitute the effects before constructing the guard or session.
    patch = monkeypatch.setattr
    handle = NS(world=1)
    topo = NS(cfg=1, describe=lambda: "dual")
    mesh = NS(worker_args={}, attention="TORCH_FLASH", sync_ulysses=True)
    model = NS(mesh=mesh, unet_name=state.pair["cond"]["unet_name"])
    auth = NS(worker_args={}, model_request=state.pair["cond"],
              residency_mode="stock", residency_grant=None)

    class Guard(submit_guard.SubmitRenderGuard):
        def __setattr__(self, name, value):
            if name == "residency" and value is not None:
                if state.handoff == "before":
                    raise state.error
                super().__setattr__(name, value)
                if state.handoff == "after":
                    raise state.error
                return
            super().__setattr__(name, value)

        def _retire_waiver_audit(self):
            pass

    def send(_, request, *args):
        state.entries.append((request["model"], request["uncond_model"]))
        state.at_entry()
        return object()

    patch(submit_guard, "RenderSession", lambda: NS(activate=nullcontext, close=_noop, track=_noop))
    patch(submit_guard, "reconcile_running", NS(hand_to_stop=_noop))
    patch(submit_guard, "mesh_setup", NS(abandon_sample=_noop))
    patch(submit_guard, "log", NS(error=_noop))
    patch(telemetry, "render_progress", NS(start=_noop, finish=_noop))
    patch(common, "_bind_packed_render_model", lambda *a: (model, handle))
    patch(common, "_resolve_topology_for_latent", lambda *a: (topo, False, "dual"))
    patch(common, "resolve_sample_attention", lambda *a: mesh.attention)
    submit = render_submit
    patch(submit, "_SubmitRenderGuard", Guard)
    patch(submit, "uuid", NS(uuid4=lambda: NS(hex="a" * 32)))
    patch(submit, "mesh_setup", NS(
        LifecycleBusyError=submit.mesh_setup.LifecycleBusyError,
        ensure_request_setup=_noop, prepare_sample=_noop, submit_sample=send))
    patch(submit, "PendingRender", lambda *a, **kw: NS())
    patch(submit, "ProgressReceiver", lambda *a, **kw: NS(port=None, __enter__=_noop, __exit__=_noop))
    patch(submit, "cancel_landing", NS(Monitor=_noop))
    patch(submit, "runtime_observer", NS(
        prepare=_noop, dispatch=_noop, finish=_noop,
        submission_failed=lambda guard, exc: state.failures.append(exc)))
    patch(submit, "log", NS(info=_noop))
    patch(submit, "claim_render_session", lambda h, candidate: (candidate, True))
    patch(submit, "authorize_normal_render", lambda *a, **kw: auth)
    patch(submit, "model_for_request", lambda *a: model)
    patch(submit, "model_with_worker_overrides", lambda *a, **kw: model)
    patch(submit, "telemetry_facts", lambda *a: {})
    patch(submit, "_reattach_facts", lambda: {})
    patch(submit, "render_rows", NS(sample_deadline_s=lambda *a: 1))
    patch(submit, "cfg_pair_notice", NS(REQUEST_KEY=submit.cfg_pair_notice.REQUEST_KEY, announce=_noop))
    patch(submit, "consent_waiver", NS(stamp_request=_noop))
    patch(submit, "refusal_lead", NS(note_if_slab_dropped=_noop))
    patch(submit, "vae_decode_relief", NS(note_serving=_noop))
    patch(submit, "model_patch_preflight", NS(
        preflight_moss_image_reference_images=_noop, preflight_moss_image_attention_bias=_noop,
        preflight_flux_views=_noop, preflight_model_patches=_noop, preflight_h3_sigma_shift=_noop))
    patch(submit, "render_preflight", NS(
        preflight_krea2_reference_latents=_noop, preflight_minimax_h3_topology=_noop,
        preflight_sol_attention=_noop, price_again_after_drop=_noop))
    for name in (
        "_claim_adoption_context", "_consume_adoption_context_claim", "active_render_session",
        "_collect_earlier_results_before_setup_change", "forced_stock_state",
        "stamp_in_place_bake_permission", "_enforce_persisted_quarantine",
        "validate_render_topology", "_latent_without_topology_metadata", "pack_latent",
    ):
        patch(submit, name, _noop)

    request = {"uncond_model": state.pair["uncond"]}
    return submit.submit_render(model, request, {"samples": object()}, 1.0, 1)


def _attempt(monkeypatch, state, route):
    if route == "render":
        return _render(monkeypatch, state)
    with residency_record.loading(state.pair):
        state.entries.append(tuple(state.pair.values()))
        state.at_entry()


def _interrupted(monkeypatch, state, route, *, entered=False):
    with pytest.raises(Interrupted) as caught:
        _attempt(monkeypatch, state, route)
    assert caught.value is state.error
    assert state.entries == ([tuple(state.pair.values())] if entered else [])
    assert state.failures == ([state.error] if route == "render" else [])


def _lose_return(monkeypatch, state, before_raise=_noop):
    publish = residency_record.dispatched

    def lost(*args, **kwargs):
        token = publish(*args, **kwargs)
        assert token is not None
        before_raise(publish)
        raise state.error

    monkeypatch.setattr(residency_record, "dispatched", lost)


@pytest.mark.parametrize("route", ["sync", "render"])
@pytest.mark.parametrize("fault", ["second-options", "cond", "uncond", "return"])
def test_interrupted_publication(monkeypatch, state, route, fault):
    class Options(dict):
        def items(self):
            raise state.error

    if fault == "return":
        _lose_return(monkeypatch, state)
    elif fault == "second-options":
        spec = state.pair["uncond"]
        original = spec["options"]
        spec["options"] = Options(original)
    else:
        state.slots.interrupt = fault
    _interrupted(monkeypatch, state, route)
    if fault == "second-options":
        spec["options"] = original
    _before_entry(state, state.pair)


@pytest.mark.parametrize("side", ["before", "after"])
def test_guard_assignment(monkeypatch, state, side):
    state.handoff = side
    _interrupted(monkeypatch, state, "render")
    _before_entry(state, state.pair)


@pytest.mark.parametrize("route", ["sync", "render"])
def test_successful_return(monkeypatch, state, route):
    pending = _attempt(monkeypatch, state, route)
    assert state.entries == [tuple(state.pair.values())]
    if route == "render":
        assert pending.residency is not None
        residency_record.settled(pending.residency)
    for slot, spec in state.pair.items():
        _exact(slot, spec)


@pytest.mark.parametrize("route", ["sync", "render"])
@pytest.mark.parametrize("newer", [False, True])
def test_uncertain_entry_and_late_completion(monkeypatch, state, route, newer):
    older = residency_record.dispatched(state.previous)
    successor = []

    def interrupted():
        if newer:
            successor.append(residency_record.dispatched({"cond": state.pair["cond"]}))
        raise state.error

    state.at_entry = interrupted
    _interrupted(monkeypatch, state, route, entered=True)
    residency_record.settled(older)
    if newer:
        _exact("cond", state.pair["cond"])
        residency_record.settled(successor[0])
        _exact("cond", state.pair["cond"])
    else:
        _inquiry("cond", state.pair["cond"])
    _inquiry("uncond", state.pair["uncond"])


@pytest.mark.parametrize("route", ["sync", "render"])
def test_successor_during_lost_return(monkeypatch, state, route):
    def replace(publish):
        residency_record.settled(publish({"cond": state.pair["cond"]}))

    _lose_return(monkeypatch, state, replace)
    _interrupted(monkeypatch, state, route)
    _exact("cond", state.pair["cond"])
    _before_entry(state, ["uncond"])


@pytest.mark.parametrize("complete", [False, True])
@pytest.mark.parametrize("lose", [False, True])
def test_independent_wave_during_other_publication(monkeypatch, state, complete, lose):
    handle = NS(world=2, workers=object(), setup_generation=1, worker_args_key=(), owns_hosts=False,
                setup_key=(1, 1, 1, 1, False, 1, "TORCH_FLASH", True, "fleet"),
                worker_capabilities=[{"host": "local", "rank": 0, "world": 1} for _ in range(2)])
    spec = state.pair["cond"]
    wave = fleet_jobs.WaveResidency((0, 1), 2, spec, handle)
    wave.dispatch(0)
    wave.confirm(0, {"host": "local", "rank": 0})
    # A different interrupted dispatch must not unconditionally settle or
    # forget an independent wave in the other slot.
    state.pair = {"uncond": state.pair["uncond"]}
    if lose:
        _lose_return(monkeypatch, state)
        _interrupted(monkeypatch, state, "sync")
    else:
        _attempt(monkeypatch, state, "sync")
    reads = []
    assert _credit("cond", spec, lambda: reads.append("asked")) == (False, "")
    assert not reads
    if complete:
        wave.dispatch(1)
        wave.confirm(1, {"host": "local", "rank": 0})
    wave.finish()
    if complete:
        _exact("cond", spec)
    else:
        _inquiry("cond", spec)
    if lose:
        _before_entry(state, ["uncond"])
    else:
        _exact("uncond", state.pair["uncond"])
