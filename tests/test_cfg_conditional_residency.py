"""Dual-model cfg2 split credits conditional residency only on confirmed rank-0 hosts."""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from dgx_monarch import driver_footprint, telemetry
from dgx_monarch.nodes import common, render_submit, residency_record, sigma_load, submit_guard

MODEL_A = "cond_a.safetensors"
MODEL_A_ALT = "cond_a_alt.safetensors"
MODEL_B = "uncond_b.safetensors"
MODEL_C = "prior_c.safetensors"
OPT_FP8 = {"weight_dtype": "fp8_e4m3fn"}


def _split_topo(*, cfg: int = 2, ulysses: int = 1, ring: int = 1, dp: int = 1,
                world: int = 2, fsdp: bool = False) -> NS:
    return NS(cfg=cfg, ulysses=ulysses, ring=ring, dp=dp, world=world, fsdp=fsdp,
              describe=lambda: f"uly{ulysses}_ring{ring}_cfg{cfg}")


def _dual_request(cond: str = MODEL_A, uncond: str = MODEL_B, *, options: dict | None = None) -> dict:
    return {
        "model": {"unet_name": cond, "options": dict(options or {})},
        "uncond_model": {"unet_name": uncond, "options": dict(options or {})},
    }


def _two_host_handle(monkeypatch, local_host: str, *, world: int = 2, gpus: int = 1) -> NS:
    hosts = (NS(name="host0"), NS(name="host1"))
    monkeypatch.setattr(driver_footprint, "host_is_local", lambda name: name == local_host)
    return NS(world=world, gpus_per_host=gpus, n_hosts=2, owns_hosts=True,
              config=NS(hosts=hosts), setup_generation=1, setup_key=())


@pytest.fixture(autouse=True)
def _clean_record():
    residency_record.reset()
    yield
    residency_record.reset()


@pytest.mark.parametrize("prior", [None, MODEL_C])
def test_rank_one_only_cfg2_split_earns_no_conditional_credit_and_drops_prior(monkeypatch, prior):
    handle = _two_host_handle(monkeypatch, "host1")
    topo = _split_topo()
    if prior is not None:
        residency_record.placed({"cond": prior, "uncond": prior})
        assert residency_record.held(prior)

    # First split dispatch (A/B) on rank-1-only host: neither cond nor uncond may credit.
    slots = residency_record.render_slots(_dual_request(MODEL_A, MODEL_B), topo, handle=handle)
    assert slots == {"cond": residency_record.UNKNOWN, "uncond": residency_record.UNKNOWN}
    token = residency_record.dispatched(slots)
    assert token is None
    assert not residency_record.held(MODEL_A)
    assert not residency_record.held(MODEL_B)
    assert not residency_record.held(MODEL_C)
    assert not residency_record._SLOTS
    residency_record.settled(token)
    assert not residency_record.held(MODEL_A)

    # Follow-up changed conditional A' after failure and unload still grants no credit.
    residency_record.failed(token)
    residency_record.note_unloaded()
    slots_alt = residency_record.render_slots(_dual_request(MODEL_A_ALT, MODEL_B), topo, handle=handle)
    assert slots_alt == {"cond": residency_record.UNKNOWN, "uncond": residency_record.UNKNOWN}
    assert residency_record.dispatched(slots_alt) is None
    assert not residency_record.held(MODEL_A_ALT) and residency_record.unloaded()


def test_rank_zero_only_cfg2_split_retains_conditional_credit_and_invalidates_uncond(monkeypatch):
    handle = _two_host_handle(monkeypatch, "host0")
    residency_record.placed({"uncond": MODEL_C})
    token = residency_record.dispatched(
        residency_record.render_slots(_dual_request(MODEL_A, MODEL_B, options=OPT_FP8), _split_topo(), handle=handle))
    assert token is not None
    assert residency_record.held(MODEL_A, options=OPT_FP8)
    assert not residency_record.held(MODEL_A, options={})
    assert "uncond" not in residency_record._SLOTS
    residency_record.settled(token)
    assert residency_record.held(MODEL_A, options=OPT_FP8)
    residency_record.failed(residency_record.dispatched(
        residency_record.render_slots(_dual_request(MODEL_A_ALT, MODEL_B), _split_topo(), handle=handle)))
    assert not residency_record.held(MODEL_A_ALT)
    residency_record.note_unloaded()
    assert not residency_record.held(MODEL_A, options=OPT_FP8)


@pytest.mark.parametrize("ranks", [(0, 1), (), None], ids=["mixed-both", "no-local", "unknown-handle"])
def test_mixed_or_unconfirmed_locality_invalidates_split_conditional_credit(monkeypatch, ranks):
    residency_record.placed({"cond": MODEL_C, "uncond": MODEL_C})
    if ranks is None:
        slots = residency_record.render_slots(_dual_request(), _split_topo(), handle=NS(world=2, owns_hosts=True))
    elif ranks == (0, 1):
        handle = NS(world=2, gpus_per_host=2, n_hosts=1, owns_hosts=False, setup_generation=1, setup_key=())
        slots = residency_record.render_slots(_dual_request(), _split_topo(), handle=handle)
    else:
        handle = _two_host_handle(monkeypatch, "neither")
        slots = residency_record.render_slots(_dual_request(), _split_topo(), handle=handle)
    assert slots == {"cond": residency_record.UNKNOWN, "uncond": residency_record.UNKNOWN}
    assert residency_record.dispatched(slots) is None
    assert not residency_record.held(MODEL_C) and not residency_record._SLOTS


def test_single_model_cfg2_and_non_split_topologies_preserve_credit(monkeypatch):
    handle = _two_host_handle(monkeypatch, "host1")
    # Single-model cfg2 loads cond on every rank.
    single = residency_record.render_slots({"model": {"unet_name": MODEL_A}}, _split_topo(), handle=handle)
    assert single == {"cond": {"unet_name": MODEL_A}, "uncond": None}
    residency_record.settled(residency_record.dispatched(single))
    assert residency_record.held(MODEL_A)

    # Dual-model uly2 (cfg=1) loads both slots on every rank.
    uly2 = _split_topo(cfg=1, ulysses=2, world=2)
    both = residency_record.render_slots(_dual_request(MODEL_A_ALT, MODEL_B), uly2, handle=handle)
    residency_record.settled(residency_record.dispatched(both))
    assert residency_record.held(MODEL_A_ALT) and residency_record.held(MODEL_B, "uncond")

    # Non-split uly2+cfg2 (world=4) loads cond on every rank and keeps uncond conservative.
    wide = _split_topo(cfg=2, ulysses=2, world=4)
    wide_handle = _two_host_handle(monkeypatch, "host1", world=4, gpus=2)
    wide_slots = residency_record.render_slots(_dual_request(MODEL_A, MODEL_B), wide, handle=wide_handle)
    residency_record.settled(residency_record.dispatched(wide_slots))
    assert residency_record.held(MODEL_A) and "uncond" not in residency_record._SLOTS


def test_live_submit_render_passes_handle_locality_for_rank_one_cfg2_split(monkeypatch):
    residency_record.placed({"cond": MODEL_C, "uncond": MODEL_C})
    handle = _two_host_handle(monkeypatch, "host1")
    topo = _split_topo()
    mesh = NS(worker_args={}, attention="TORCH_FLASH", sync_ulysses=True)
    model = NS(mesh=mesh, unet_name=MODEL_A)
    cond_req = {"unet_name": MODEL_A, "options": {}}
    auth = NS(worker_args={}, model_request=cond_req, residency_mode="stock", residency_grant=None)

    class Guard(submit_guard.SubmitRenderGuard):
        def _retire_waiver_audit(self):
            pass

    def noop(*_a, **_kw):
        return None
    patch = monkeypatch.setattr
    patch(submit_guard, "RenderSession", lambda: NS(activate=nullcontext, close=noop, track=noop))
    patch(submit_guard, "reconcile_running", NS(hand_to_stop=noop))
    patch(submit_guard, "mesh_setup", NS(abandon_sample=noop))
    patch(telemetry, "render_progress", NS(start=noop, finish=noop))
    patch(common, "_bind_packed_render_model", lambda *a: (model, handle))
    patch(common, "_resolve_topology_for_latent", lambda *a: (topo, False, "cfg2"))
    patch(common, "resolve_sample_attention", lambda *a: mesh.attention)
    patch(render_submit, "_SubmitRenderGuard", Guard)
    patch(render_submit, "uuid", NS(uuid4=lambda: NS(hex="b" * 32)))
    patch(render_submit, "mesh_setup", NS(
        LifecycleBusyError=render_submit.mesh_setup.LifecycleBusyError,
        ensure_request_setup=noop, prepare_sample=noop, submit_sample=lambda *a: object()))
    patch(render_submit, "PendingRender", lambda *a, **kw: NS())
    patch(render_submit, "ProgressReceiver", lambda *a, **kw: NS(port=None, __enter__=noop, __exit__=noop))
    patch(render_submit, "cancel_landing", NS(Monitor=noop))
    patch(render_submit, "runtime_observer", NS(prepare=noop, dispatch=noop, finish=noop, submission_failed=noop))
    patch(render_submit, "log", NS(info=noop))
    patch(render_submit, "claim_render_session", lambda h, candidate: (candidate, True))
    patch(render_submit, "authorize_normal_render", lambda *a, **kw: auth)
    patch(render_submit, "model_for_request", lambda *a: model)
    patch(render_submit, "model_with_worker_overrides", lambda *a, **kw: model)
    patch(render_submit, "telemetry_facts", lambda *a: {})
    patch(render_submit, "_reattach_facts", lambda: {})
    patch(render_submit, "render_rows", NS(sample_deadline_s=lambda *a: 60.0))
    patch(render_submit, "cfg_pair_notice", NS(
        REQUEST_KEY=render_submit.cfg_pair_notice.REQUEST_KEY, announce=noop))
    patch(render_submit, "consent_waiver", NS(assert_ceremony_not_blocked=noop, stamp_request=noop))
    patch(render_submit, "refusal_lead", NS(note_if_slab_dropped=noop))
    patch(render_submit, "vae_decode_relief", NS(note_serving=noop))
    patch(render_submit, "render_preflight", NS(
        preflight_krea2_reference_latents=noop, preflight_minimax_h3_topology=noop,
        preflight_sol_attention=noop, price_again_after_drop=noop))
    patch(render_submit, "model_patch_preflight", NS(
        preflight_moss_image_reference_images=noop, preflight_moss_image_attention_bias=noop,
        preflight_flux_views=noop, preflight_model_patches=noop, preflight_h3_sigma_shift=noop))
    for name in (
        "_claim_adoption_context", "_consume_adoption_context_claim", "active_render_session",
        "_collect_earlier_results_before_setup_change", "forced_stock_state",
        "stamp_in_place_bake_permission", "_enforce_persisted_quarantine",
        "validate_render_topology", "_latent_without_topology_metadata", "pack_latent",
    ):
        patch(render_submit, name, noop)

    request = {"uncond_model": {"unet_name": MODEL_B, "options": {}}}
    pending = render_submit.submit_render(model, request, {"samples": object()}, 4.0, 10)
    assert pending.residency is None
    assert not residency_record.held(MODEL_A) and not residency_record.held(MODEL_C)
    assert not residency_record._SLOTS


def test_skipped_local_rank_in_scheduler_grants_no_conditional_credit(monkeypatch):
    handle = _two_host_handle(monkeypatch, "host1")
    mesh = NS(attention="TORCH_FLASH", sync_ulysses=True)
    topo = _split_topo()
    auth = NS(model_request={"unet_name": MODEL_A, "options": {}},
              residency_mode="stock", residency_grant=None, worker_args={})
    setup = sigma_load.mesh_setup
    token = setup.SetupToken(1, setup.nccl_setup_key(topo, mesh.attention, True), ())
    monkeypatch.setattr(sigma_load, "mesh_setup", NS(
        SetupToken=setup.SetupToken, nccl_setup_key=setup.nccl_setup_key,
        ensure_request_setup=lambda *a: token, current_setup_token=lambda h: token))
    monkeypatch.setattr(sigma_load, "_authorize", lambda *a: (auth, mesh.attention))
    price = NS(skipped=(1,), require_current=lambda *a, **kw: None, wire=lambda: {"operation": "sigmas"})
    monkeypatch.setattr(sigma_load, "capacity_agreement", NS(agree_sigma_load=lambda *a, **kw: price))
    grid = object()
    monkeypatch.setattr(sigma_load, "_schedule", lambda *a: (grid, {0}))
    handle.call_all = lambda *a, **kw: []
    handle._verify_request_artifacts = lambda *a: None
    assert sigma_load.compute(handle, NS(mesh=mesh), topo, "sigmas", 2, 1.0) is grid
    assert not residency_record.held(MODEL_A) and not residency_record._SLOTS
