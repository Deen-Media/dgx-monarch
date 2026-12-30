"""Every rank reads the same shared NVFP4 scale switch, and the ranks prove they agree.

Each Linear the shared scale wraps issues one max all-reduce per call
(adapters/quant_activation_scale.py), so a rank that wraps where its peer does
not waits in a collective the peer never issues. Before 1.5.0 a Worker kept its
own ``DGXM_SHARED_ACT_SCALE`` when the worker args left ``shared_act_scale``
out, and a variable exported on one box stalled the render.

Now a Worker writes its variable from the worker args it was sent, an absent
key reading on, and every rank is sent the same args. The payload stays the
published policy: a residency grant names the published policy and the Worker
compares it with the one it recorded (mesh_residency.py), so a payload that
differed from it would refuse every vouched render. Behind that, the post-load
readiness exchange crosses each rank's ordered plan of wrapped Linears (their
count, names, order, slots and reducers) and refuses, class P, on every rank
when they differ.
"""
from __future__ import annotations

import types

import pytest

from dgx_monarch.actor import partial_load_guard, rank_readiness
from dgx_monarch.adapters import quant_activation_scale as qas
from dgx_monarch.adapters import quant_scale_plan
from dgx_monarch.refusal import RefusalClass, parse_refusal_tag
from test_worker_drop_report import AUTO, STOCK, worker  # noqa: F401  (the Worker fixture)


def test_setup_sends_every_rank_the_published_policy(monkeypatch):
    """The setup dispatch's own payload, one per rank, with the key left absent."""
    from dgx_monarch import mesh_safety, mesh_setup, native_return_latch

    sent: list = []

    class _Worker:
        class setup:  # the actor endpoint's name
            @staticmethod
            def call_one(env):
                sent.append(env)

    class _Workers:
        extent = types.SimpleNamespace(labels=["hosts", "gpus"])

        @staticmethod
        def slice(**_coords):
            return _Worker()

    monkeypatch.setattr(native_return_latch, "native_enabled", lambda _flag: False)
    monkeypatch.setattr(mesh_safety, "worker_comfy_dir", lambda *_args: "/comfy")
    handle = types.SimpleNamespace(
        config=types.SimpleNamespace(rdma_latent_return=False, rdma_min_bytes=0),
        workers=_Workers(), n_hosts=2, gpus_per_host=1, world=2, setup_generation=1,
        comfy_dir="/comfy")
    topology = types.SimpleNamespace(ulysses=2, ring=1, cfg=1, dp=1, fsdp=False)
    mesh_setup.dispatch_setup(handle, topology, "TORCH_FLASH", True, {"slab_weights": False},
                              {}, "127.0.0.1", 29500, False)
    assert [env["worker_args"] for env in sent] == [{"slab_weights": False}] * 2


@pytest.fixture
def published_and_ranks(worker):  # noqa: F811  (the fixture imported below)
    """The real driver apply into two real Worker applies: the policy the driver
    published, and the two Workers as that apply left them."""
    from dgx_monarch.actor import worker_env
    from topology_transition_helpers import _Future, _handle, _ValueMesh, _Workers

    def run(new: dict):
        ranks = [worker(AUTO, STOCK), worker(AUTO, STOCK)]

        class _RealWorkers:
            def call(self, effective):
                return _Future(_ValueMesh([worker_env.apply_worker_args_impl(rig, dict(effective))
                                           for rig in ranks]))

        workers = _Workers([])
        workers.apply_worker_args = _RealWorkers()
        handle, _old, _new = _handle(workers)
        handle.active_worker_args = {}
        handle.apply_worker_args(new, merge_config=False)
        return dict(handle.active_worker_args), ranks

    return run


SWITCHES = [pytest.param({}, id="switch left absent"),
            pytest.param({qas.ENABLE_ARG: True}, id="switch on"),
            pytest.param({qas.ENABLE_ARG: False}, id="switch off")]


@pytest.mark.parametrize("new", SWITCHES)
def test_a_gate_grant_bound_to_the_published_policy_holds_on_every_worker(
        published_and_ranks, new):
    """A residency grant's context names the driver's published policy, and each
    Worker compares it with the policy it recorded (mesh_residency.py)."""
    from dgx_monarch import __version__
    from dgx_monarch.gate_ledger import GATE_PROTOCOL_VERSION, gate_verdict_token
    from dgx_monarch.mesh_residency import (
        NORMAL_RENDER_RESIDENCY_CAPABILITY,
        assert_normal_render_residency_grant,
        request_combo_key,
    )

    published, ranks = published_and_ranks(new)
    model = {"unet_name": "m.safetensors", "options": {"weight_dtype": "default"}, "loras": []}
    identity = {"digest": "primary", "comfy": "commit", "artifacts": []}
    context = {"worker_args": published, "world": 2}
    combo = request_combo_key(model)
    request = {"model": model, "_dgxm_normal_residency_mode": "required",
               "_dgxm_normal_residency_grant": {
                   "capability": NORMAL_RENDER_RESIDENCY_CAPABILITY,
                   "gate_protocol": GATE_PROTOCOL_VERSION, "dgx_monarch": __version__,
                   "capability_context": context, "combo_key": combo,
                   "model_request": dict(model), "uncond_model_request": None,
                   "artifact_sets": [identity], "comfy": "commit", "artifact_digest": "primary",
                   "gate_token": list(gate_verdict_token(combo, "primary", "commit", context))}}
    for rig in ranks:
        assert assert_normal_render_residency_grant(
            request, [identity], effective_worker_args=dict(rig._active_worker_args),
            rank_world=2)


@pytest.mark.parametrize("new", SWITCHES)
def test_a_fleet_grant_bound_to_the_published_policy_holds_on_every_worker(
        published_and_ranks, new):
    from dgx_monarch.mesh_residency import (
        FLEET_RESIDENCY_CAPABILITY,
        assert_fleet_residency_grant,
    )
    from test_model_sampling_binding import _fleet_gate_grant

    published, ranks = published_and_ranks(new)
    model = {"unet_name": "m.safetensors", "options": {"weight_dtype": "default"}, "loras": []}
    artifacts = [{"digest": "primary", "comfy": "commit", "artifacts": []}]
    context = {"capability": FLEET_RESIDENCY_CAPABILITY, "rank_world": 1, "worker_args": published}
    request = {"model": model, "_dgxm_fleet_job": True,
               "_dgxm_fleet_residency_grant": _fleet_gate_grant(model, artifacts, context)}
    for rig in ranks:
        assert assert_fleet_residency_grant(
            request, artifacts, effective_worker_args=dict(rig._active_worker_args), rank_world=1)


@pytest.mark.parametrize("switch", [pytest.param({}, id="switch left absent"),
                                    pytest.param({qas.ENABLE_ARG: True}, id="switch on")])
def test_a_capacity_consent_bound_to_the_published_policy_holds_on_every_worker(
        published_and_ranks, switch):
    from dgx_monarch import __version__
    from dgx_monarch.mesh_capacity_consent import (
        CAPACITY_CONSENT_CONTRACT,
        RESIDENCY_MODE_CAPACITY_CONSENT,
    )
    from dgx_monarch.mesh_residency import (
        CAPACITY_RESCUE_CONSENT_CAPABILITY,
        assert_normal_render_residency_grant,
        request_combo_key,
    )

    # A consent projects slab residency into the render's policy.
    published, ranks = published_and_ranks({"slab_weights": True, "lora_low_rss": True, **switch})
    model = {"unet_name": "m.safetensors", "options": {"weight_dtype": "default"}, "loras": []}
    identity = {"digest": "primary", "comfy": "commit", "artifacts": []}
    request = {"model": model, "_dgxm_normal_residency_mode": RESIDENCY_MODE_CAPACITY_CONSENT,
               "_dgxm_normal_residency_grant": {
                   "capability": CAPACITY_RESCUE_CONSENT_CAPABILITY, "dgx_monarch": __version__,
                   "consent_contract": CAPACITY_CONSENT_CONTRACT,
                   "consent": {"kind": "rescue-slab", "id": "c" * 32},
                   "capability_context": {"worker_args": published, "world": 2},
                   "combo_key": request_combo_key(model), "model_request": dict(model),
                   "artifact_sets": [identity], "comfy": "commit", "artifact_digest": "primary"}}
    for rig in ranks:
        assert assert_normal_render_residency_grant(
            request, [identity], effective_worker_args=dict(rig._active_worker_args),
            rank_world=2)


_SWITCH = {"absent": {}, "on": {qas.ENABLE_ARG: True}, "off": {qas.ENABLE_ARG: False}}


@pytest.mark.parametrize("before", list(_SWITCH))
@pytest.mark.parametrize("after", list(_SWITCH))
def test_the_drivers_drop_inference_reads_the_switch_as_the_worker_applies_it(
        worker, before, after):  # noqa: F811
    """The driver marks a drop (mesh_setup_transition.drops_residents) exactly
    where the real Worker apply drops its resident for the switch alone."""
    from dgx_monarch.mesh_setup_transition import drops_residents
    from test_worker_drop_report import _apply

    rig = worker(_SWITCH[before], STOCK)
    dropped = _apply(rig, dict(_SWITCH[after])) == ["cond"]
    assert dropped is (before != after and "off" in (before, after))
    assert drops_residents(dict(_SWITCH[before]), dict(_SWITCH[after])) is dropped


def test_a_worker_never_reads_its_own_variable_for_the_switch(monkeypatch):
    monkeypatch.setenv(qas.ENABLE_ENV, "0")      # exported by hand on this box
    qas.env_from_worker_args({})                 # the published policy left it absent
    assert qas.enabled_now() is True
    monkeypatch.setenv(qas.ENABLE_ENV, "1")
    qas.env_from_worker_args({qas.ENABLE_ARG: False})
    assert qas.enabled_now() is False


def test_the_readiness_exchange_refuses_ranks_that_wrap_differently(monkeypatch):
    """Every rank reads the same MIN of (count, -count, plan chunks), so all refuse together."""
    from dgx_monarch.adapters.quant_scale_plan import encode_plan_words

    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: flag)
    peers = {"plan": 0}
    monkeypatch.setattr(
        partial_load_guard, "all_ranks_min",
        lambda values: [min(a, b) for a, b in zip(values, encode_plan_words(peers["plan"]), strict=True)],
    )
    peers["plan"] = 198
    rank_readiness.note_shared_scale(198)
    assert rank_readiness.ready_or_raise() is None
    rank_readiness.note_shared_scale(0)
    with pytest.raises(rank_readiness.SharedScaleDisagreementError) as caught:
        rank_readiness.ready_or_raise()
    tag = parse_refusal_tag(str(caught.value))
    assert tag is not None and tag.refusal_class is RefusalClass.PHYSICS
    assert "0 on one rank, 198 on another" in str(caught.value)


def test_shared_scale_plan_agreement_refuses_equal_count_mismatches_and_tracks_runtime_order(
        monkeypatch):
    """Equal totals with changed projection, permutation, slot, or reducer refuse before reduction."""
    import torch

    from dgx_monarch.adapters.quant_scale_plan import encode_plan_words

    class _Nvfp4Lin(torch.nn.Module):
        layout_type = "TensorCoreNVFP4Layout"

        def __init__(self, label: str, trace: list[str] | None = None):
            super().__init__()
            self.label = label
            self.trace = trace
            self.input_scale = None
            self.weight_function = []
            self.bias_function = []

        def forward(self, x):
            if self.trace is not None:
                self.trace.append(self.label)
            return x

    class _Model(torch.nn.Module):
        def __init__(self, names: tuple[str, ...], trace: list[str] | None = None):
            super().__init__()
            for name in names:
                setattr(self, name, _Nvfp4Lin(name, trace))
            self._order = names

        def forward(self, x):
            for name in self._order:
                x = getattr(self, name)(x)
            return x

    def _build(names: tuple[str, ...], topo: dict, *, enabled: bool = True, trace: list[str] | None = None):
        monkeypatch.setattr(qas, "enabled_now", lambda: enabled)
        model = _Model(names, trace)
        reducers = {"sp": lambda t: t, "cfg": lambda t: t}
        qas.install(model, topo, family="flux", reducers=reducers)
        return types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=model))

    def _exchange(plan_a, plan_b):
        monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: True)
        words_a, words_b = encode_plan_words(plan_a), encode_plan_words(plan_b)
        reduced = [min(a, b) for a, b in zip(words_a, words_b, strict=True)]
        monkeypatch.setattr(partial_load_guard, "all_ranks_min", lambda _vals: reduced)
        outcomes = []
        for plan in (plan_a, plan_b):
            rank_readiness.note_shared_scale(plan)
            try:
                rank_readiness.ready_or_raise()
                outcomes.append("ok")
            except rank_readiness.SharedScaleDisagreementError as exc:
                assert parse_refusal_tag(str(exc)).refusal_class is RefusalClass.PHYSICS
                outcomes.append(str(exc))
        return outcomes

    uly2 = {"ulysses": 2, "ring": 1, "cfg": 1, "dp": 1}
    uly2_cfg2 = {"ulysses": 2, "ring": 1, "cfg": 2, "dp": 1}

    # Same plan across distinct objects passes, and runtime forward traces match order.
    trace_a, trace_b = [], []
    pa = _build(("proj_q", "proj_k"), uly2, trace=trace_a)
    pb = _build(("proj_q", "proj_k"), uly2, trace=trace_b)
    plan_a, plan_b = qas.wrapped_plan(pa, None), qas.wrapped_plan(pb, None)
    assert plan_a.wrapped == 2 and plan_a == plan_b
    assert _exchange(plan_a, plan_b) == ["ok", "ok"]
    pa.model.diffusion_model(torch.ones(2, 2))
    pb.model.diffusion_model(torch.ones(2, 2))
    assert trace_a == trace_b == ["proj_q", "proj_k"]

    # 1. Changed projection with equal total (2 == 2) refuses on both ranks.
    p_other = _build(("proj_q", "proj_v"), uly2)
    plan_other = qas.wrapped_plan(p_other, None)
    assert plan_other.wrapped == 2 and plan_other.digest != plan_a.digest
    assert all("different ordered reduction plans" in out for out in _exchange(plan_a, plan_other))

    # 2. Permutation with equal total (2 == 2) refuses and runtime traces diverge.
    trace_perm = []
    p_perm = _build(("proj_k", "proj_q"), uly2, trace=trace_perm)
    plan_perm = qas.wrapped_plan(p_perm, None)
    assert plan_perm.wrapped == 2 and plan_perm.digest != plan_a.digest
    assert all("different ordered reduction plans" in out for out in _exchange(plan_a, plan_perm))
    p_perm.model.diffusion_model(torch.ones(2, 2))
    assert trace_perm == ["proj_k", "proj_q"] != trace_a

    # 3. Changed slot with equal total (2+0 vs 1+1) refuses on both ranks.
    p_split_cond = _build(("proj_q",), uly2)
    p_split_uncond = _build(("proj_k",), uly2)
    plan_slot = qas.wrapped_plan(p_split_cond, p_split_uncond)
    assert plan_slot.wrapped == 2 and plan_slot.digest != plan_a.digest
    assert all("different ordered reduction plans" in out for out in _exchange(plan_a, plan_slot))

    # 4. Changed reducer group with equal total (sp vs sp+cfg) refuses on both ranks.
    p_cfg = _build(("proj_q", "proj_k"), uly2_cfg2)
    plan_cfg = qas.wrapped_plan(p_cfg, None)
    assert plan_cfg.wrapped == 2 and plan_cfg.digest != plan_a.digest
    assert all("different ordered reduction plans" in out for out in _exchange(plan_a, plan_cfg))

    # 5. Disabled scales (0 wrapped on both ranks) pass cleanly.
    p_off_a = _build(("proj_q", "proj_k"), uly2, enabled=False)
    p_off_b = _build(("proj_q", "proj_k"), uly2, enabled=False)
    plan_off_a, plan_off_b = qas.wrapped_plan(p_off_a, None), qas.wrapped_plan(p_off_b, None)
    assert plan_off_a.wrapped == 0 and plan_off_a == plan_off_b
    assert _exchange(plan_off_a, plan_off_b) == ["ok", "ok"]


def test_a_rank_that_failed_its_load_crosses_no_scale_exchange(monkeypatch):
    """The second exchange runs only where every rank read ready, so a failed
    rank and its peers issue the same collectives."""
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: False)
    crossed: list = []
    monkeypatch.setattr(partial_load_guard, "all_ranks_min",
                        lambda values: crossed.append(values) or values)
    rank_readiness.note_shared_scale(7)
    with pytest.raises(rank_readiness.PeerLoadFailureError):
        rank_readiness.ready_or_raise()
    with pytest.raises(ValueError):
        rank_readiness.not_ready(ValueError("this box"))
    assert crossed == []


def test_the_sample_path_notes_its_count_before_the_exchange():
    """Read from the source: the plan is noted right before the readiness call."""
    import inspect

    from dgx_monarch.actor import sample_protocol

    source = inspect.getsource(sample_protocol)
    noted = source.index("rank_readiness.note_shared_scale(")
    assert noted < source.index("readiness.ready_or_raise()")
    assert "quant_activation_scale.wrapped_plan(patcher, uncond_patcher)" in source


def _patcher(model):
    return types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=model))


def test_the_plan_counts_the_live_marks_and_not_the_coverage_record():
    """What a rank crosses is what its modules will reduce now: a mark that no longer reduces is out."""
    import torch

    model = torch.nn.ModuleDict({name: torch.nn.Linear(2, 2) for name in ("one", "two", "gone")})
    for layer in model.values():
        setattr(layer, quant_scale_plan._WRAPPED_ATTR, ("sp",))
    model["gone"].weight_function = [lambda weight: weight]
    setattr(model, qas.COVERAGE_ATTR, types.SimpleNamespace(wrapped=99, reducers=("sp",)))
    plan = quant_scale_plan.wrapped_plan(_patcher(model), None)
    assert plan.wrapped == 2 and [path for _slot, path, _reducers in plan.entries] == ["one", "two"]


def test_the_plan_reads_the_coverage_record_of_a_model_without_a_module_walk():
    def covered(wrapped, reducers=("sp",)):
        model = types.SimpleNamespace()
        setattr(model, qas.COVERAGE_ATTR, types.SimpleNamespace(wrapped=wrapped, reducers=reducers))
        return _patcher(model)

    plan = quant_scale_plan.wrapped_plan(covered(198), None, covered(2))
    assert plan.wrapped == 200
    assert plan.digest != quant_scale_plan.wrapped_plan(covered(198), covered(2)).digest        # another slot
    assert plan.digest != quant_scale_plan.wrapped_plan(covered(198), None, covered(2, ("cfg",))).digest
    assert quant_scale_plan.wrapped_plan(types.SimpleNamespace(model=None)).wrapped == 0
