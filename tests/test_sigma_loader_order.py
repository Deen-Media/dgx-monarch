"""Exercise the driver schedule request without starting a Worker."""

import sys
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import capacity_agreement, first_render, mesh_setup
from dgx_monarch.adapters import detect
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.nodes import (
    abandoned_heal,
    consent_projection,
    loader_preflight,
    loaders,
    render_session,
    residency_record,
    samplers,
)
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.refusal import RefusalClass, refusal

_NAME = "synthetic.safetensors"


def _Schedule(values=()):
    return torch.tensor(values, dtype=torch.float32, device="cpu")


@dataclass(frozen=True)
class _Actor:
    rank: int
    host: str
    cfg_rank: int | None
    family: str | None
    effective_digest: str = "e" * 64


def _actors(family, *, split=True):
    return tuple(_Actor(i, f"worker-{i}", i if split else None, family) for i in range(2))


@dataclass(frozen=True)
class _Price:
    token: mesh_setup.SetupToken
    skipped: tuple[int, ...]
    world: int = 2

    @property
    def actors(self):
        return _actors("ideogram4" if self.skipped else None, split=self.token.key[2] == 2)

    def require_current(self, handle, model_request, *, setup_token):
        assert setup_token is self.token and setup_token == mesh_setup.current_setup_token(handle)
        assert model_request["unet_name"] == _NAME

    def wire(self):
        return {"version": 1, "world": self.world, "skipped": list(self.skipped),
                    "actors": [asdict(actor) for actor in self.actors],
                    "operation": "c" * 32,
                    "generation": self.token.generation, "setup": list(self.token.key),
                    "model_digest": "a" * 64, "policy_digest": "b" * 64,
                    "family": "ideogram4" if self.skipped else None}


class _Mesh:
    world = 2
    owns_hosts = False

    def __init__(self):
        self.events = []
        self.tokens = []
        self.header = ("ideogram4", "bf16")
        self.schedule = _Schedule((1.0, 0.5, 0.0))
        self.responses = [_Schedule(), self.schedule]
        self.short = False
        self.fault = None
        self.worker_capabilities = [
            {"rank": i, "host": f"worker-{i}", "world": self.world} for i in range(self.world)
        ]

    def setup(self, handle, topology, attention, sync, policy):
        assert handle is self
        self.setup_generation = len(self.tokens) + 1
        self.setup_key = mesh_setup.nccl_setup_key(topology, attention, sync)
        self.active_worker_args = dict(policy)
        self.worker_args_key = tuple(sorted(policy.items()))
        token = mesh_setup.SetupToken(self.setup_generation, self.setup_key, self.worker_args_key)
        self.tokens.append(token)
        self.events.append(("setup", topology.cfg, token))
        return token

    def agree(self, handle, model_request, *, setup_token):
        assert handle is self
        assert setup_token is self.tokens[-1]
        assert not residency_record.held(_NAME)
        self.events.append(("quote", model_request["unet_name"], "cond", model_request["loras"]))
        if self.short:
            raise capacity_agreement.FleetCapacityError("conditional load cannot fit")
        self.price = _Price(setup_token, (1,) if self.setup_key[2] == 2 else ())
        return self.price

    def _verify_request_artifacts(self, request):
        assert request["model"]["unet_name"] == _NAME

    def call_all(self, endpoint, request, scheduler, steps, denoise, *, timeout_s, setup_token, sigma_request):
        self.events.append((endpoint, setup_token))
        assert setup_token is self.tokens[-1]
        assert sigma_request["_dgxm_sigma_price"] == self.price.wire()
        assert sigma_request["model"] == request
        assert request["unet_name"] == _NAME
        assert (scheduler, steps) == ("normal", 2)
        if self.fault is not None:
            raise self.fault
        ranks = (1, 0) if self.price.skipped and self.responses and self.responses[-1] is self.schedule else (0, 1)
        return [dict(self.worker_capabilities[rank], generation=setup_token.generation,
                     operation=sigma_request["_dgxm_sigma_price"]["operation"],
                     skipped=rank in self.price.skipped, sigmas=value)
                for rank, value in zip(ranks, self.responses, strict=False)]


@pytest.fixture
def mesh(monkeypatch):
    from dgx_monarch import box_names
    from dgx_monarch.nodes import consent_waiver, gate_identity, render_quarantine

    handle = _Mesh()
    monkeypatch.setattr(residency_record, "_SLOTS", {})
    monkeypatch.setattr(residency_record, "_UNLOADED", False)
    monkeypatch.setattr(mesh_setup, "ensure_request_setup", handle.setup)
    monkeypatch.setattr(capacity_agreement, "agree_sigma_load", handle.agree, raising=False)
    monkeypatch.setattr(box_names, "local_actor_indices", lambda h: (0,))
    monkeypatch.setattr(render_quarantine, "_enforce_persisted_quarantine", lambda *a, **kw: None)
    monkeypatch.setattr(consent_waiver, "assert_ceremony_not_blocked", lambda *a: None)
    monkeypatch.setattr(gate_identity, "authorize_normal_render", lambda model, h, **kwargs:
                        gate_identity.NormalRenderAuthorization({}, model.request_dict(), None, "stock"))
    monkeypatch.setattr(render_session, "mutation_render_session", lambda _: nullcontext())
    monkeypatch.setattr(abandoned_heal, "heal_before_eager_setup", lambda h, **kw: h)
    for module in (loaders, samplers):
        monkeypatch.setattr(module, "ensure_live", lambda h, **kw: handle)
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_full_path=lambda _, name: name))
    monkeypatch.setattr(detect, "sniff_checkpoint", lambda path: handle.header)
    monkeypatch.setattr("dgx_monarch.attention_pin_scope.read_safetensors_pin_configs", lambda _path: {})
    return MeshSpec(handle, "cfg2", "TORCH_FLASH", True)


def _deferred(monkeypatch, mesh):
    handle = mesh.handle
    for name in ("preflight_upstream_gated_artifact", "preflight_loader_footprint",
                 "preflight_comfy_managed_topology"):
        monkeypatch.setattr(loader_preflight, name, lambda *args, **kw: None)
    monkeypatch.setattr(consent_projection, "project_for_loader", lambda *args, **kw: None)
    monkeypatch.setattr(consent_projection, "restore_before_price", lambda *args, **kw: None)
    monkeypatch.setattr(first_render, "load_deferred",
                        lambda endpoint, reason: handle.events.append(("defer", endpoint)))
    model, = loaders.DGXMonarchUNETLoader().load(mesh, _NAME)
    assert handle.events == [("setup", 2, handle.tokens[0]), ("defer", "load_model")]
    assert not residency_record.held(_NAME)
    handle.events.clear()
    return model


def _request(model, denoise=1.0):
    return samplers.DGXMonarchBasicScheduler().get_sigmas(model, "normal", 2, denoise)


def test_deferred_leader_shortfall_prevents_the_first_load(monkeypatch, mesh):
    model = _deferred(monkeypatch, mesh)
    handle = mesh.handle
    handle.short = True
    with pytest.raises(capacity_agreement.FleetCapacityError, match="conditional load"):
        _request(model)
    assert handle.events == [("setup", 2, handle.tokens[1]), ("quote", _NAME, "cond", [])]
    assert not residency_record.held(_NAME)


@pytest.mark.parametrize("reverse", [False, True])
def test_deferred_schedule_keeps_the_populated_reply_and_current_token(monkeypatch, mesh, reverse):
    model = _deferred(monkeypatch, mesh)
    handle = mesh.handle
    if reverse:
        handle.responses.reverse()
    result, = _request(model)
    assert result is handle.schedule
    assert handle.tokens[1] is not handle.tokens[0]
    assert handle.events[0] == ("setup", 2, handle.tokens[1])
    assert handle.events[-1] == ("compute_sigmas", handle.tokens[1])


def test_permitted_stack_is_priced_before_dispatch(mesh):
    handle = mesh.handle
    mesh = MeshSpec(handle, "uly2", "TORCH_FLASH", True)
    handle.responses = [handle.schedule, handle.schedule]
    model = ModelSpec(mesh, _NAME).with_lora("synthetic", 0.5)
    result, = _request(model)
    assert result is handle.schedule
    assert handle.events == [
        ("setup", 1, handle.tokens[0]),
        ("quote", _NAME, "cond", list(model.loras)),
        ("compute_sigmas", handle.tokens[0]),
    ]
    assert residency_record.held(_NAME)


def test_incompatible_stack_never_reaches_setup(mesh):
    mesh.handle.header = ("moss_image", "w4a8")
    model = ModelSpec(mesh, _NAME).with_lora("synthetic", 0.5)
    with pytest.raises(UnsupportedModelError, match="W4A8"):
        _request(model)
    assert mesh.handle.events == []
    assert not residency_record.held(_NAME)


def test_sol_without_sequence_parallelism_never_reaches_setup(mesh):
    spec = MeshSpec(mesh.handle, "cfg2", "SOL_ATTN_TAU0.6", True)
    with pytest.raises(UnsupportedModelError, match="sequence-parallel"):
        _request(ModelSpec(spec, _NAME))
    assert mesh.handle.events == []
    assert not residency_record.held(_NAME)


@pytest.mark.parametrize("responses", [[], [None, None], [_Schedule(), _Schedule()]])
def test_missing_positive_schedule_cannot_confirm_a_load(mesh, responses):
    mesh.handle.responses = responses
    with pytest.raises(RuntimeError, match=r"(?i)sigma|schedule"):
        _request(ModelSpec(mesh, _NAME))
    assert mesh.handle.events[-1][0] == "compute_sigmas"
    assert not residency_record.held(_NAME)


def test_zero_denoise_preserves_an_empty_schedule(mesh):
    mesh.handle.responses = [_Schedule(), _Schedule()]
    result, = _request(ModelSpec(mesh, _NAME), denoise=0.0)
    assert result.numel() == 0


def test_wrapped_worker_refusal_leads_the_error_without_confirming_residency(mesh):
    inner = UnsupportedModelError(refusal(RefusalClass.PHYSICS, "Synthetic refusal."))
    wrapper = RuntimeError("remote call failed")
    wrapper.exception = inner  # type: ignore[attr-defined]
    mesh.handle.fault = wrapper
    with pytest.raises(UnsupportedModelError, match="Synthetic refusal") as raised:
        _request(ModelSpec(mesh, _NAME))
    assert raised.value.__cause__ is wrapper
    assert not residency_record.held(_NAME)


@pytest.fixture
def priced(monkeypatch, mesh):
    """An abandoned handle is replaced before admission. Only the new one can answer."""
    from dgx_monarch import box_names
    from dgx_monarch.nodes import consent_waiver, gate_identity, render_quarantine

    old = mesh.handle
    live = _Mesh()
    policy = {"slab_weights": True, "lora_low_rss": True}
    stock = dict.fromkeys(policy, False)
    model = ModelSpec(MeshSpec(old, "cfg2", "TORCH_FLASH", True, policy), _NAME,
                      options={"weight_dtype": "bf16"}).with_lora("synthetic", 0.5)
    live.owns_hosts = False
    live.worker_capabilities = [
        {"rank": i, "host": f"worker-{i}", "world": 2} for i in range(2)
    ]
    live.responses = [
        dict(row, generation=7, operation="c" * 32, skipped=i == 1, sigmas=_Schedule() if i else live.schedule)
        for i, row in enumerate(live.worker_capabilities)
    ]
    state = SimpleNamespace(model=model, live=live, local=(0,), discount=True,
                            stale=False, blocked=False, calls=[], drift=None)
    monkeypatch.setattr(detect, "sniff_checkpoint", lambda path: live.header)

    def authorize(candidate, handle, *, gate_active, resolved_topology, **kwargs):
        assert handle is live and not gate_active and resolved_topology.cfg == 2
        assert kwargs.get("uncond_model_request") is None
        assert candidate.request_dict() == model.request_dict()
        state.calls.append("authorize")
        return gate_identity.NormalRenderAuthorization(stock.copy(), candidate.request_dict(), None, "stock")

    def check(candidate, handle, authorization):
        assert handle is live and authorization.residency_mode == "stock"
        state.calls.append("consent")
        if state.blocked:
            raise UnsupportedModelError("missing evidence")

    def setup(handle, topology, attention, sync, worker_args):
        assert handle is live and worker_args == stock
        state.calls.append("setup")
        live.setup_key = mesh_setup.nccl_setup_key(topology, attention, sync)
        live.setup_generation = 7
        live.worker_args_key = tuple(sorted(stock.items()))
        live.active_worker_args = stock.copy()
        token = mesh_setup.SetupToken(7, live.setup_key, live.worker_args_key)
        live.tokens.append(token)
        return token

    def current(handle, model_request, *, setup_token):
        assert handle is live and setup_token is live.tokens[-1]
        assert not residency_record.held(_NAME, options=model.options)
        if live.active_worker_args != stock or model_request != model.request_dict():
            state.calls.append("current")
            raise RuntimeError("stale scheduler price after dispatch")
        assert model_request == model.request_dict()
        state.calls.append("current")
        if live.setup_generation != setup_token.generation:
            raise RuntimeError("stale scheduler price")

    def agree(handle, model_request, *, setup_token):
        assert handle is live and setup_token is live.tokens[-1]
        assert model_request == model.request_dict()
        assert not residency_record.held(_NAME, options=model.options)
        state.calls.append("price")
        skipped = (1,) if state.discount else ()
        actors = _actors(live.header[0])
        wire = {"version": 1, "world": 2, "skipped": list(skipped), "generation": 7, "operation": "c" * 32,
                    "actors": [asdict(actor) for actor in actors],
                    "setup": list(setup_token.key), "model_digest": "a" * 64,
                    "policy_digest": "b" * 64, "family": "ideogram4" if skipped else None}
        state.wire = wire
        return SimpleNamespace(world=2, skipped=skipped, actors=actors, wire=wire.copy, require_current=current,
                               model_digest=wire["model_digest"], family=wire["family"])

    def verify(request):
        state.calls.append("verify")
        assert request["model"] == model.request_dict()
        if state.stale:
            live.setup_generation += 1

    def dispatch(endpoint, request, scheduler, steps, denoise, *, timeout_s, setup_token, sigma_request):
        assert endpoint == "compute_sigmas" and setup_token is live.tokens[-1]
        assert (scheduler, steps, timeout_s) == ("normal", 2, 1800)
        assert request == sigma_request["model"] == model.request_dict()
        assert sigma_request["_dgxm_sigma_price"] == state.wire
        assert sigma_request["_dgxm_normal_residency_mode"] == "stock"
        assert "_dgxm_normal_residency_grant" not in sigma_request
        assert "_dgxm_render_id" not in sigma_request
        assert not residency_record.held(_NAME, options=model.options)
        state.calls.append("dispatch")
        if state.drift == "model":
            request["options"]["weight_dtype"] = "default"
        elif state.drift == "policy":
            live.active_worker_args["slab_weights"] = True
        return live.responses

    monkeypatch.setattr(abandoned_heal, "heal_before_eager_setup", lambda h, **kw: live)
    monkeypatch.setattr(render_quarantine, "_enforce_persisted_quarantine", lambda *a, **kw: None)
    monkeypatch.setattr(gate_identity, "authorize_normal_render", authorize)
    monkeypatch.setattr(consent_waiver, "assert_ceremony_not_blocked", check)
    monkeypatch.setattr(box_names, "local_actor_indices", lambda handle: state.local)
    monkeypatch.setattr(mesh_setup, "ensure_request_setup", setup)
    monkeypatch.setattr(capacity_agreement, "agree_sigma_load", agree, raising=False)
    monkeypatch.setattr(live, "_verify_request_artifacts", verify, raising=False)
    monkeypatch.setattr(live, "call_all", dispatch)
    return state


def _fresh_before_and_after(priced):
    assert priced.calls == ["authorize", "consent", "setup", "price", "verify",
                            "current", "dispatch", "current"]


@pytest.mark.parametrize("reverse", [False, True])
def test_replacement_prices_authorized_stock_once_and_keeps_graph_policy(priced, reverse):
    if reverse:
        priced.live.responses.reverse()
    result, = _request(priced.model)
    assert result is priced.live.schedule
    assert result.dtype == torch.float32 and result.shape == (3,)
    assert result.tolist() == [1.0, 0.5, 0.0]
    _fresh_before_and_after(priced)
    assert priced.model.mesh.worker_args == {"slab_weights": True, "lora_low_rss": True}
    assert residency_record.held(_NAME, options=priced.model.options)


@pytest.mark.parametrize("discount", [False, True])
def test_skipping_local_rank_never_confirms_cond_even_if_charged(priced, discount):
    priced.local = (1,)
    priced.discount = discount
    result, = _request(priced.model)
    assert result is priced.live.schedule
    assert not residency_record.held(_NAME, options=priced.model.options)
    _fresh_before_and_after(priced)


def test_consent_refusal_precedes_setup_and_price(priced):
    priced.blocked = True
    with pytest.raises(UnsupportedModelError, match="missing evidence"):
        _request(priced.model)
    assert priced.calls == ["authorize", "consent"]


def test_setup_change_after_price_stops_dispatch(priced):
    priced.stale = True
    with pytest.raises(RuntimeError, match="stale scheduler price"):
        _request(priced.model)
    assert priced.calls[-2:] == ["verify", "current"]
    assert not residency_record.held(_NAME, options=priced.model.options)


@pytest.mark.parametrize("change", [
    {"rank": True}, {"rank": 0}, {"host": "worker-0"}, {"world": 1}, {"generation": 6},
    {"skipped": 1}, {"skipped": False}, {"sigmas": _Schedule((1.0,))}, {"sigmas": None},
    {"sigmas": object()}, {"sigmas": SimpleNamespace(numel=lambda: False)},
    {"operation": "d" * 32}, {"sigmas": _Schedule().reshape(0, 1)}, {"sigmas": _Schedule().long()},
])
def test_valid_leader_cannot_hide_a_bad_peer_reply(priced, change):
    priced.live.responses[1].update(change)
    with pytest.raises(RuntimeError, match=r"(?i)sigma|schedule"):
        _request(priced.model)
    assert priced.calls[-1] == "dispatch"
    assert not residency_record.held(_NAME, options=priced.model.options)


def test_discount_still_requires_a_reply_from_every_rank(priced):
    priced.live.responses.pop()
    with pytest.raises(RuntimeError, match=r"(?i)sigma|schedule"):
        _request(priced.model)
    assert priced.calls[-1] == "dispatch"
    assert not residency_record.held(_NAME, options=priced.model.options)


def test_zero_denoise_accepts_empty_owner_and_skipped_peer(priced):
    priced.live.responses[0]["sigmas"] = _Schedule()
    result, = _request(priced.model, denoise=0.0)
    assert result.numel() == 0
    assert residency_record.held(_NAME, options=priced.model.options)
    _fresh_before_and_after(priced)


def _two_owners(priced, reverse=False):
    priced.live.header = ("krea2", "bf16")
    priced.discount = False
    peer = priced.live.responses[1]
    peer.update(skipped=False, sigmas=priced.live.schedule.clone())
    if reverse:
        priced.live.responses.reverse()
    return peer


@pytest.mark.parametrize("reverse", [False, True])
def test_equal_shape_cannot_hide_a_disagreement_between_owners(priced, reverse):
    peer = _two_owners(priced, reverse)
    peer["sigmas"][1] = 0.25
    with pytest.raises(RuntimeError, match=r"(?i)sigma|schedule"):
        _request(priced.model)
    assert priced.calls.count("dispatch") == 1
    assert not residency_record.held(_NAME, options=priced.model.options)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("denoise,values", [
    (1.0, (1.0, 0.5, 0.0)),
    (0.0001, (0.125, 0.0)),
    (0.0, ()),
])
def test_independent_owner_schedules_keep_their_actual_length(priced, reverse, denoise, values):
    priced.live.schedule = _Schedule(values)
    priced.live.responses[0]["sigmas"] = priced.live.schedule
    _two_owners(priced, reverse)
    result, = _request(priced.model, denoise=denoise)
    assert result.dtype == torch.float32
    assert torch.equal(result, priced.live.schedule)
    assert residency_record.held(_NAME, options=priced.model.options)
    _fresh_before_and_after(priced)


@pytest.mark.parametrize("drift", ["policy", "model"])
def test_changed_price_inputs_after_dispatch_cannot_settle(priced, drift):
    priced.drift = drift
    with pytest.raises(RuntimeError, match="stale scheduler price after dispatch"):
        _request(priced.model)
    _fresh_before_and_after(priced)
    assert not residency_record.held(_NAME, options=priced.model.options)


@pytest.mark.parametrize("change", ["missing_owner", "extra_owner", "unbilled", "duplicate"])
def test_reported_owner_must_match_the_quoted_role(priced, change):
    leader, peer = priced.live.responses
    if change == "missing_owner":
        _two_owners(priced)
        peer.update(skipped=True, sigmas=_Schedule())
    elif change == "duplicate":
        _two_owners(priced)
        peer.update(leader)
    else:
        priced.discount = change == "unbilled"
        peer.update(skipped=False, sigmas=priced.live.schedule.clone())
    with pytest.raises(RuntimeError, match=r"(?i)sigma|schedule"):
        _request(priced.model)
    assert priced.calls.count("dispatch") == 1
    assert not residency_record.held(_NAME, options=priced.model.options)


def test_overflowing_schedule_expansion_refuses_before_setup(priced):
    # The mesh is synthetic and never allocates a schedule based on denoise.
    with pytest.raises(ValueError, match=r"(?i)steps|denoise|schedule"):
        _request(priced.model, denoise=1e-320)
    assert "setup" not in priced.calls
    assert "dispatch" not in priced.calls
    assert not residency_record.held(_NAME, options=priced.model.options)


@pytest.mark.parametrize("skip", [False, True])
def test_unknown_family_is_billed_and_cannot_skip(priced, skip):
    peer = _two_owners(priced)
    priced.live.header = (None, "bf16")
    if skip:
        peer.update(skipped=True, sigmas=_Schedule())
        with pytest.raises(RuntimeError, match=r"(?i)sigma|schedule"):
            _request(priced.model)
        assert not residency_record.held(_NAME, options=priced.model.options)
    else:
        result, = _request(priced.model)
        assert torch.equal(result, priced.live.schedule)
        _fresh_before_and_after(priced)
    assert priced.wire["skipped"] == []
    assert priced.calls.count("dispatch") == 1


def _worker_input(model, scheduler, steps, denoise):
    from dgx_monarch.actor import sigma_load

    spec = model.request_dict()
    request = {"model": spec, "_dgxm_sigma_price": {}, "_dgxm_artifact_sets": [{}],
                   "_dgxm_normal_residency_mode": "stock"}
    sigma_load.validate(spec, request, scheduler, steps, denoise)


@pytest.mark.parametrize("side", ["node", "worker"])
@pytest.mark.parametrize("scheduler,steps,denoise", [
    ("normal", 0, 1.0), ("normal", 10001, 1.0), ("normal", True, 1.0),
    ("normal", 2.5, 1.0), ("normal", "2", 1.0), ("normal", None, 1.0),
    ("normal", 2, True), ("normal", 2, "1.0"), ("normal", 2, None),
    ("normal", 2, -0.001), ("normal", 2, 1.001), ("normal", 2, float("nan")),
    ("normal", 2, float("inf")), ("normal", 2, 1e-320), ("normal", 2, 2 / 1_000_001.5),
    ("", 2, 1.0), (None, 2, 1.0),
])
def test_invalid_schedule_inputs_stop_before_heal_or_submission(
        priced, monkeypatch, side, scheduler, steps, denoise):
    monkeypatch.setattr(samplers, "ensure_live", lambda *_a, **_k: pytest.fail("unexpected healing"))
    with pytest.raises(ValueError, match=r"(?i)steps|denoise|schedule"):
        if side == "worker":
            _worker_input(priced.model, scheduler, steps, denoise)
        else:
            samplers.DGXMonarchBasicScheduler().get_sigmas(priced.model, scheduler, steps, denoise)
    assert priced.calls == []


@pytest.mark.parametrize("steps,denoise", [
    (1, 1), (10_000, 0), (10_000, 0.01), (2, 2 / 1_000_000.75), (2, 0.0001),
])
def test_numeric_boundaries_preserve_the_request_without_allocating_a_grid(mesh, monkeypatch, steps, denoise):
    model = ModelSpec(mesh, _NAME)
    _worker_input(model, "simple", steps, denoise)
    sent = []
    values = _Schedule((1.0, 0.0)) if denoise else _Schedule()

    def dispatch(endpoint, request, name, count, strength, *, timeout_s, setup_token, sigma_request):
        sent.append((endpoint, name, count, strength))
        operation = sigma_request["_dgxm_sigma_price"]["operation"]
        return [dict(row, operation=operation, generation=setup_token.generation,
                     skipped=i == 1, sigmas=_Schedule() if i else values)
                for i, row in enumerate(mesh.handle.worker_capabilities)]

    monkeypatch.setattr(mesh.handle, "call_all", dispatch)
    result, = samplers.DGXMonarchBasicScheduler().get_sigmas(model, "simple", steps, denoise)
    assert result is values
    assert sent == [("compute_sigmas", "simple", steps, denoise)]


@pytest.mark.parametrize("asks, after, slab", [
    ("another LoRA stack", "one model's check", True), ("the same stack", "one model's check", False),
    ("the conditional model", "a pair's check", False), ("the other model", "a pair's check", False),
    ("another LoRA stack", "a pair's check", True),
])
def test_the_scheduler_authorizes_with_the_levers_its_own_combination_asked_for(monkeypatch, mesh, asks, after, slab):
    """After a cancelled check it is the first node to read them where ComfyUI kept the loader's output, so
    another stack was authorized for stock on every queue. A pair's quarantine is for the sampler to end: this
    node sees one model of the two."""
    from dgx_monarch.nodes import gate_identity, gate_quarantine_scope

    monkeypatch.setattr(gate_quarantine_scope, "_RECORDS", [])
    monkeypatch.setattr(gate_identity, "apply_worker_policy", lambda *_args, **_kwargs: [])
    spec = MeshSpec(mesh.handle, "cfg2", "TORCH_FLASH", True, {"slab_weights": True, "lora_low_rss": True})
    checked = ModelSpec(spec, _NAME).with_lora("one", 1.0)
    other = {"unet_name": "uncond.safetensors", "options": {}, "loras": []} if after == "a pair's check" else None
    gate_identity.quarantine_unproven_paths(checked, KeyboardInterrupt(), uncond=other)
    assert spec.worker_args["slab_weights"] is False
    model = {"another LoRA stack": ModelSpec(spec, _NAME).with_lora("two", 1.0),
             "the other model": ModelSpec(spec, "uncond.safetensors")}.get(asks, checked)
    read = []

    class Read(Exception):
        pass

    def authorize(model, _handle, **_kwargs):
        read.append(dict(model.mesh.worker_args))
        raise Read

    monkeypatch.setattr(gate_identity, "authorize_normal_render", authorize)
    with pytest.raises(Read):
        _request(model)
    assert read == [{"slab_weights": slab, "lora_low_rss": slab}]
    assert len(gate_quarantine_scope._RECORDS) == (0 if slab else 1)
