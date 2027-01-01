"""Post-load readiness exchange for multi-rank, non-FSDP topologies.

Memory can change between fleet agreement and allocation. If one rank's load
fails, a successful peer would otherwise wait alone in partial_load_guard.check
until the process-group timeout.

CPU-local tests cover the predicate, refusals and run_sample call site. Two-rank
Gloo tests compare the exchange with a negative control: the healthy rank must
refuse before the 5 s group timeout when the exchange runs, and wait for that
timeout when it is disabled.
"""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from dgx_monarch.actor import (
    dm_cfg2_residency,
    partial_load_guard,
    rank_readiness,
    sample_fleet,
    sample_protocol,
)
from dgx_monarch.refusal import parse_refusal_tag
from rank_exit_helpers import ENDING

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"


def _worker(*, world=2, ulysses=1, ring=1, cfg=1, dp=1, fsdp=False, rank=0):
    return types.SimpleNamespace(
        _setup_key=object(),
        topology={"ulysses": ulysses, "ring": ring, "cfg": cfg, "dp": dp, "fsdp": fsdp},
        world=world, rank=rank, store=types.SimpleNamespace(family_override=None),
        _attn=None, _inject_for_topology=object(), _check_uma_reserve=lambda: None)


def test_every_multi_rank_topology_that_holds_the_whole_model_owes_an_exchange():
    assert rank_readiness.whole_model_topology(_worker(ulysses=2)) is True
    assert rank_readiness.whole_model_topology(_worker(ring=2)) is True
    assert rank_readiness.whole_model_topology(_worker(dp=2)) is True
    assert rank_readiness.whole_model_topology(_worker(cfg=2)) is True


def test_a_single_rank_and_an_fsdp_fleet_owe_no_exchange():
    # One rank cannot disagree with itself and has no peer to release.
    assert rank_readiness.whole_model_topology(_worker(world=1)) is False
    # The rank_readiness module docstring says why an FSDP fleet owes none.
    assert rank_readiness.whole_model_topology(_worker(ulysses=2, fsdp=True)) is False
    assert rank_readiness.whole_model_topology(_worker(dp=2, fsdp=True)) is False


def test_the_predicate_never_raises_on_a_worker_that_answers_nothing():
    # A gate that can raise on one rank and not the other would strand the
    # fleet at the exchange it guards.
    assert rank_readiness.whole_model_topology(types.SimpleNamespace()) is False
    assert rank_readiness.whole_model_topology(
        types.SimpleNamespace(topology=None, world=None)) is False


def test_ready_or_raise_proceeds_when_every_rank_loaded(monkeypatch):
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: True)
    assert rank_readiness.ready_or_raise() is None


def test_ready_or_raise_refuses_class_p_and_names_the_single_box(monkeypatch):
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: False)
    with pytest.raises(rank_readiness.PeerLoadFailureError) as caught:
        rank_readiness.ready_or_raise()
    message = str(caught.value)
    tag = parse_refusal_tag(message)
    assert tag is not None and tag.refusal_class.value == "P"
    # Class P must point somewhere reachable, and must not name a card: MIN
    # carries agreement, not identity, so this rank cannot know the cause.
    assert "on a single box instead" in message
    assert tag.guard is None
    assert "Nothing was sampled" in message


def test_not_ready_joins_the_exchange_before_it_reraises(monkeypatch):
    seen: list[bool] = []
    monkeypatch.setattr(
        partial_load_guard, "all_ranks_true", lambda flag: seen.append(flag) or False)
    with pytest.raises(RuntimeError, match="could not place the weights"):
        rank_readiness.not_ready(RuntimeError("could not place the weights"))
    assert seen == [False]  # the failed rank sent its flag before re-raising


class _Boom(Exception):
    """What a broken exchange raises: not a refusal, and not the local cause."""


class _Recorder:
    def __init__(self):
        self.warnings = []

    def info(self, *a):
        pass

    def warning(self, message, *args):
        self.warnings.append(message % args)


@pytest.mark.parametrize(
    "module,cause",
    [
        (rank_readiness, "could not place the weights"),
        # dm-cfg2 shares the rule, so a drift between the two shapes fails one
        # of these two cases.
        (dm_cfg2_residency, "header truncated on this box"),
    ],
)
def test_a_broken_exchange_never_replaces_the_local_cause(monkeypatch, module, cause):
    """An exchange that fails on the box that ran short must not replace its
    typed local cause with a CUDA or NCCL error (the comment in
    ``rank_readiness.not_ready`` says why)."""
    def broken(flag):
        raise _Boom("no memory left for the exchange buffer")

    recorder = _Recorder()
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", broken)
    monkeypatch.setattr(module, "log", recorder)
    with pytest.raises(RuntimeError, match=cause):
        module.not_ready(RuntimeError(cause))
    # The journal says the peer is on its own, so a group timeout on the other
    # box reads as a consequence of this fault, not a second one.
    assert any("readiness flag not crossed" in line and "group timeout" in line
               for line in recorder.warnings), recorder.warnings


@pytest.mark.parametrize("module", [rank_readiness, dm_cfg2_residency])
def test_a_failed_rank_that_meets_a_peers_cancel_says_so_and_names_no_wait(monkeypatch, module):
    """The flag was crossed and the peer stopped: no rank waits on the group timeout."""
    infos: list[str] = []
    recorder = _Recorder()
    recorder.info = lambda message, *args: infos.append(message % args)
    monkeypatch.setattr(partial_load_guard, "_distributed_world", lambda: 2)
    monkeypatch.setattr(partial_load_guard, "_all_ranks_full", lambda _flag: partial_load_guard.CANCELLED)
    monkeypatch.setattr(module, "log", recorder)
    with pytest.raises(RuntimeError, match="this box could not load"):
        module.not_ready(RuntimeError("this box could not load"))
    assert recorder.warnings[1:] == [], recorder.warnings  # only the load failure's own line
    assert any("a peer was cancelled" in line for line in infos), infos


def test_both_shapes_issue_one_and_the_same_exchange(monkeypatch):
    """dm-cfg2 and the generic shape must not drift into two collectives.

    A second exchange primitive would be a second collective, and a fleet whose
    ranks issued different ones would deadlock where this releases it.
    """
    seen: list[bool] = []
    monkeypatch.setattr(
        partial_load_guard, "all_ranks_true", lambda flag: seen.append(flag) or True)
    rank_readiness.ready_or_raise()
    dm_cfg2_residency.ready_or_raise()
    assert seen == [True, True]


def test_the_dm_cfg2_message_stays_its_own(monkeypatch):
    """The two texts answer different questions and must not be merged.

    dm-cfg2's names the two-checkpoint split and offers uly2; the generic one
    cannot offer uly2, because uly2 is one of the topologies it fires on.
    """
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: False)
    with pytest.raises(dm_cfg2_residency.DualModelLoadDivergenceError) as dm2:
        dm_cfg2_residency.ready_or_raise()
    with pytest.raises(rank_readiness.PeerLoadFailureError) as generic:
        rank_readiness.ready_or_raise()
    assert "dual-model cfg2" in str(dm2.value)
    assert "topology uly2" in str(dm2.value)
    assert "topology uly2" not in str(generic.value)


@pytest.mark.parametrize(
    "kwargs,dual,single",
    [
        # dm-cfg2 keeps its own message; cfg2 with one checkpoint has no half to name
        ({"cfg": 2}, dm_cfg2_residency, rank_readiness),
        ({"ulysses": 2}, rank_readiness, rank_readiness),
        ({"ring": 2}, rank_readiness, rank_readiness),
        ({"dp": 2}, rank_readiness, rank_readiness),
        ({"cfg": 2, "fsdp": True}, None, None),   # cfg-parallel under FSDP: shards
        ({"ulysses": 2, "fsdp": True}, None, None),
        ({"world": 1}, None, None),
    ],
)
def test_the_selector_picks_one_shape_per_topology(kwargs, dual, single):
    worker = _worker(**kwargs)
    assert sample_protocol._post_load_readiness(worker, {"uncond_model": {"unet_name": "u"}}) is dual
    assert sample_protocol._post_load_readiness(worker, {"uncond_model": None}) is single
    assert sample_protocol._post_load_readiness(worker, {}) is single


def test_the_selector_never_raises():
    assert sample_protocol._post_load_readiness(types.SimpleNamespace(), {}) is None


def _run_env(monkeypatch):
    import dgx_monarch.adapters as adapters_pkg
    from dgx_monarch import adoption_evidence
    from dgx_monarch.actor import sampling, worker_env

    monkeypatch.setattr(worker_env, "verify_sample_artifact_authorization",
                        lambda w, r, fn: [{"id": "cond"}, {"id": "uncond"}])
    monkeypatch.setattr(worker_env, "activate_accuracy_waivers", lambda r: None)
    monkeypatch.setattr(worker_env, "assert_resident_artifact_identity",
                        lambda w, s, e: None)
    monkeypatch.setattr(worker_env, "sample_rescue_consent", lambda r: {})
    monkeypatch.setattr(worker_env, "accuracy_waiver_stamps", lambda: [])
    monkeypatch.setattr(adapters_pkg, "adapter_for",
                        lambda model, override=None: types.SimpleNamespace(
                            cfg_cond_padding="none", dp_cond_exempt_keys=frozenset()))
    monkeypatch.setattr(sampling, "_dp_info", lambda: (0, 1))
    monkeypatch.setattr(adoption_evidence, "build_worker_evidence",
                        lambda *a, **k: None)
    return sample_protocol


def _request():
    return {
        "kind": "ksampler",
        "model": {"unet_name": "flux2-dev.safetensors",
                  "model_sampling": {"kind": "sd3", "shift": 3.0}},
        "positive": None,
        "negative": None,
        "latent": {"samples": torch.zeros(2, 4, 8, 8)},
    }


def _run(protocol, worker, request, run_ksampler=None):
    return protocol.run_sample(
        worker, request, None, None,
        equalize_cond_lengths=lambda *a: (None, None),
        model_sampling_render_clone=lambda pat, s: types.SimpleNamespace(
            model=pat.model, cloned_from=pat),
        request_artifact_identity=lambda name, loras: {"id": name},
        run_ksampler=run_ksampler or (lambda *a, **k: (torch.zeros(1, 2), None)),
        run_custom=lambda *a, **k: (torch.zeros(1, 2), None),
        latent_signature=lambda s: {"sig": 1})


def _ensure_ok(*a, **k):
    # The sample path reads model.diffusion_model on a sharded topology.
    return (types.SimpleNamespace(model=types.SimpleNamespace(
        diffusion_model=types.SimpleNamespace())), "hot")


def _ensure_boom(*a, **k):
    raise RuntimeError("this box could not place the weights")


@pytest.mark.parametrize("kwargs", [{"ulysses": 2}, {"dp": 2}, {"cfg": 2}])
def test_the_healthy_rank_refuses_instead_of_entering_the_collective(monkeypatch, kwargs):
    """Without the exchange, a healthy uly2 or dp2 rank samples on alone.

    It reaches partial_load_guard.check with a peer that already refused and
    waits there until the process group times out.
    """
    protocol = _run_env(monkeypatch)
    monkeypatch.setattr(protocol.store_fsdp, "ensure", _ensure_ok)
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: False)

    def never(*a, **k):
        raise AssertionError("the sampler must not run when a peer failed")

    with pytest.raises(rank_readiness.PeerLoadFailureError, match="a peer rank"):
        _run(protocol, _worker(**kwargs), _request(), run_ksampler=never)


@pytest.mark.parametrize("kwargs", [{"ulysses": 2}, {"dp": 2}, {"cfg": 2}])
def test_the_failed_rank_joins_the_exchange_then_reraises_its_own_cause(
        monkeypatch, kwargs):
    protocol = _run_env(monkeypatch)
    monkeypatch.setattr(protocol.store_fsdp, "ensure", _ensure_boom)
    joined: list[bool] = []
    monkeypatch.setattr(
        partial_load_guard, "all_ranks_true", lambda flag: joined.append(flag) or False)
    with pytest.raises(RuntimeError, match="could not place the weights"):
        _run(protocol, _worker(**kwargs), _request())
    # It re-raised its own cause, not the peer's refusal, after sending its flag.
    assert joined == [False]


def test_a_whole_model_fleet_that_loaded_everywhere_samples(monkeypatch):
    protocol = _run_env(monkeypatch)
    monkeypatch.setattr(protocol.store_fsdp, "ensure", _ensure_ok)
    crossed: list[bool] = []
    monkeypatch.setattr(
        partial_load_guard, "all_ranks_true", lambda flag: crossed.append(flag) or True)
    result = _run(protocol, _worker(ulysses=2), _request())
    assert crossed == [True]  # exactly one exchange, and the render went on
    assert result["rank"] == 0


def test_ring_native_preparation_finishes_before_existing_readiness(monkeypatch):
    protocol = _run_env(monkeypatch)
    events = []

    def loaded(*args, **kwargs):
        events.append("loaded")
        return _ensure_ok(*args, **kwargs)

    worker = _worker(ring=2)
    worker._attn = types.SimpleNamespace(
        prepare_native_attention=lambda: events.append("native-prepared"))
    monkeypatch.setattr(protocol.store_fsdp, "ensure", loaded)
    monkeypatch.setattr(partial_load_guard, "all_ranks_true",
                        lambda flag: events.append(("ready", flag)) or True)
    _run(protocol, worker, _request())
    assert events == ["loaded", "native-prepared", ("ready", True)]


def test_ring_native_failure_votes_not_ready_before_reraising(monkeypatch):
    protocol = _run_env(monkeypatch)
    monkeypatch.setattr(protocol.store_fsdp, "ensure", _ensure_ok)
    crossed = []
    monkeypatch.setattr(partial_load_guard, "all_ranks_true",
                        lambda flag: crossed.append(flag) or False)

    def unavailable():
        raise RuntimeError("native cuDNN normalization unavailable")

    worker = _worker(ring=2)
    worker._attn = types.SimpleNamespace(prepare_native_attention=unavailable)
    with pytest.raises(RuntimeError, match="normalization unavailable"):
        _run(protocol, worker, _request())
    assert crossed == [False]


def test_ring_peer_native_failure_prevents_sampling(monkeypatch):
    protocol = _run_env(monkeypatch)
    monkeypatch.setattr(protocol.store_fsdp, "ensure", _ensure_ok)
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: False)
    worker = _worker(ring=2)
    worker._attn = types.SimpleNamespace(prepare_native_attention=lambda: None)

    def never(*args, **kwargs):
        raise AssertionError("peer native failure must prevent sampling")

    with pytest.raises(rank_readiness.PeerLoadFailureError):
        _run(protocol, worker, _request(), run_ksampler=never)


class _Dispatch:
    """The per-render kernel switch: one rank's build fails, or its Sage package is missing."""

    def __init__(self, fail=None, effective="SAGE_AUTO"):
        self.fail, self.effective_kernel = fail, effective

    def configure(self, *_a, **_k):
        if self.fail is not None:
            raise self.fail


@pytest.mark.parametrize("why", ["build", "missing sage"])
def test_a_kernel_this_rank_cannot_run_refuses_on_every_rank_inside_the_load_guard(monkeypatch, why):
    """The switch and the package check run inside the load guard: a refusal joins the readiness exchange."""
    from dgx_monarch.adapters import attention_capability
    from dgx_monarch.adapters.base import UnsupportedModelError

    protocol = _run_env(monkeypatch)
    loads: list = []
    monkeypatch.setattr(protocol.store_fsdp, "ensure", lambda *a, **k: loads.append(1) or _ensure_ok())
    crossed: list[bool] = []
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: crossed.append(flag) or flag)
    worker = _worker(ulysses=2)
    worker._setup_generation = 1
    if why == "build":
        worker._attn = _Dispatch(fail=UnsupportedModelError("[dgxm:P] the attention kernel SAGE_AUTO could "
                                                             "not be built on this Worker"))
    else:
        monkeypatch.setattr(attention_capability, "_sage_importable", lambda: False)
        worker._attn = _Dispatch()
    request = dict(_request(), sage_kernel="SAGE_AUTO")
    with pytest.raises(UnsupportedModelError, match="SAGE_AUTO"):
        _run(protocol, worker, request)
    # A build that fails refuses before the load; a missing Sage package after it, once the
    # loaded family's head dimension says SAGE_AUTO really runs (here a reused resident).
    assert crossed == [False] and loads == ([] if why == "build" else [1])


def _sage_less_fleet(monkeypatch, head_dim):
    """A fresh uly2 Worker whose Python lacks SageAttention, with a real dispatcher.

    Its load does what ``GPUWorker._inject_for_topology`` does on a fresh load: bind
    the family's head dimension, then check the kernel that will run. A reuse binds
    nothing. ``head_dim`` is one dimension for every load, or a list, one per fresh
    load (a request whose ``model`` names another file loads fresh). Returns the
    sample-path module, the worker, the loads and the crossings.
    """
    from dgx_monarch.actor import attention_dispatch
    from dgx_monarch.adapters import attention_capability

    protocol = _run_env(monkeypatch)
    monkeypatch.setattr(attention_capability, "_sage_importable", lambda: False)
    monkeypatch.setattr("dgx_monarch.adapters.make_usp_attention", lambda kernel, _sync: ("built", kernel))
    worker = _worker(ulysses=2)
    worker._setup_generation = 1
    worker._attn = attention_dispatch._AttentionDispatch()
    # Setup configures before any model loads, so no head dimension is known yet.
    worker._attn.configure("SAGE_AUTO", True, topology=worker.topology, world=2, setup_generation=1)
    loads: list[str] = []
    dims = list(head_dim) if isinstance(head_dim, list) else [head_dim]
    resident: list[str] = []
    fresh_loads = [0]

    def load(worker_, unet_name, *a, **k):
        fresh = resident[-1:] != [unet_name]  # another file than the resident loads fresh
        loads.append("load" if fresh else "reuse")
        if fresh:
            fresh_loads[0] += 1
            dim = dims[min(fresh_loads[0], len(dims)) - 1]
            prev_family = worker._attn._family
            prev_dim = worker._attn._head_dim
            try:
                # Follow actor/store_load.py: inject and check capability BEFORE publishing the resident.
                worker._attn.bind_capability(f"family-{dim}", dim)
                attention_capability.raise_if_unbuilt(worker._attn.effective_kernel, dim)
            except BaseException:
                worker._attn.bind_capability(prev_family, prev_dim)
                raise
            resident.append(unet_name)
        return _ensure_ok()

    monkeypatch.setattr(protocol.store_fsdp, "ensure", load)
    crossed: list[bool] = []
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: crossed.append(flag) or flag)
    return protocol, worker, loads, crossed


def test_a_fresh_worker_without_sage_renders_a_family_sage_cannot_carry_on_torch_flash(monkeypatch):
    """Head dimension 256 (Ideogram4, the one family that declares more than SAGE_AUTO's 128):
    SAGE_AUTO is substituted by TORCH_FLASH, which needs no SageAttention, first render and warm."""
    protocol, worker, loads, crossed = _sage_less_fleet(monkeypatch, 256)
    request = dict(_request(), sage_kernel="SAGE_AUTO")
    _run(protocol, worker, request)
    assert worker._attn.effective_kernel == "TORCH_FLASH" and worker._attn._impl == ("built", "TORCH_FLASH")
    _run(protocol, worker, dict(_request(), sage_kernel="SAGE_AUTO"))  # the second render, warm
    assert loads == ["load", "reuse"] and crossed == [True, True]


@pytest.mark.parametrize("head_dim", [128, None], ids=["head-128", "undeclared"])
def test_a_fresh_worker_without_sage_refuses_a_family_that_keeps_sage_on_every_rank(monkeypatch, head_dim):
    """Head dimension 128 (flux3, mage_flow, moss_image), or none declared, keeps SAGE_AUTO: a
    failed fresh load never publishes to the store, so both attempts refuse cold at injection inside
    the guard, while a successful TORCH_FLASH load followed by switch supplies the warm refusal."""
    from dgx_monarch.adapters.base import UnsupportedModelError

    protocol, worker, loads, crossed = _sage_less_fleet(monkeypatch, head_dim)
    for attempt in ("first", "retry-cold"):
        with pytest.raises(UnsupportedModelError, match="SAGE_AUTO cannot run the sharded attention") as refused:
            _run(protocol, worker, dict(_request(), sage_kernel="SAGE_AUTO"))
        assert "it needs SageAttention" in str(refused.value), attempt
    # Neither failed load published a resident, so the retry loads cold again.
    assert loads == ["load", "load"] and crossed == [False, False]

    # A successful TORCH_FLASH load publishes the resident; switching to SAGE_AUTO is the true warm refusal.
    _run(protocol, worker, dict(_request(), sage_kernel="TORCH_FLASH"))
    with pytest.raises(UnsupportedModelError, match="SAGE_AUTO cannot run the sharded attention") as warm_refused:
        _run(protocol, worker, dict(_request(), sage_kernel="SAGE_AUTO"))
    assert "it needs SageAttention" in str(warm_refused.value)
    assert loads == ["load", "load", "load", "reuse"] and crossed == [False, False, True, False]


@pytest.mark.parametrize("head_dim,runs", [(128, None), (256, "TORCH_FLASH")], ids=["head-128", "ideogram4"])
def test_a_warm_worker_switching_to_sage_auto_refuses_or_substitutes_by_the_resident(monkeypatch, head_dim, runs):
    """A warm Worker renders on TORCH_FLASH, then a render switches to SAGE_AUTO on the same resident:
    a head-128 family refuses on every rank, Ideogram4 runs on TORCH_FLASH."""
    from dgx_monarch.adapters.base import UnsupportedModelError

    protocol, worker, loads, crossed = _sage_less_fleet(monkeypatch, head_dim)
    _run(protocol, worker, dict(_request(), sage_kernel="TORCH_FLASH"))
    switched = dict(_request(), sage_kernel="SAGE_AUTO")
    if runs:
        _run(protocol, worker, switched)
        assert worker._attn.effective_kernel == runs and crossed == [True, True]
    else:
        with pytest.raises(UnsupportedModelError, match="SAGE_AUTO cannot run the sharded attention"):
            _run(protocol, worker, switched)
        assert crossed == [True, False]
    assert loads == ["load", "reuse"]


class _ConfigureOnly:
    """A stand-in dispatch whose configure records nothing anywhere, as the Wan ring ordering test's does."""

    def __init__(self, effective=None):
        if effective is not None:
            self.effective_kernel = effective

    def configure(self, *_a, **_k):
        pass

    def prepare_native_attention(self):  # the ring path's own preparation, nothing to prepare here
        pass


def test_a_sage_refusal_an_earlier_configure_made_never_refuses_a_later_render(monkeypatch):
    """The CI failure's shape, past the load: no check reads what an earlier configure recorded.

    With the package absent, a real dispatch configured SAGE_FP8 first; on 8a75d85 that left a
    process-wide entry. Then two stand-in renders run through the sample path past the load:
    one whose effective kernel is TORCH_FLASH (a substitution) while the package is still absent,
    and one asking for SAGE_FP8 with the package present. Both must render. The second is the one
    the stale entry refused.
    """
    from dgx_monarch.actor import attention_dispatch
    from dgx_monarch.adapters import attention_capability

    protocol = _run_env(monkeypatch)
    monkeypatch.setattr(protocol.store_fsdp, "ensure", _ensure_ok)
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: flag)
    monkeypatch.setattr(attention_capability, "_sage_importable", lambda: False)
    monkeypatch.setattr("dgx_monarch.adapters.make_usp_attention", lambda kernel, _sync: ("built", kernel))
    attention_dispatch._AttentionDispatch().configure(
        "SAGE_FP8", True, topology={"ulysses": 1, "ring": 2, "cfg": 1, "dp": 1}, world=2, setup_generation=1)

    substituted = _worker(ring=2)
    substituted._setup_generation, substituted._attn = 3, _ConfigureOnly(effective="TORCH_FLASH")
    _run(protocol, substituted, dict(_request(), sage_kernel="SAGE_FP8"))

    monkeypatch.setattr(attention_capability, "_sage_importable", lambda: True)  # this Python has the package
    plain = _worker(ring=2)
    plain._setup_generation, plain._attn = 3, _ConfigureOnly()
    _run(protocol, plain, dict(_request(), sage_kernel="SAGE_FP8"))


def test_a_warm_worker_without_sage_switching_to_a_family_sage_cannot_carry_renders(monkeypatch):
    """The binding a refused head-128 family left behind never refuses the next family's load:
    the check reads the head dimension of the model this render loaded."""
    from dgx_monarch.adapters.base import UnsupportedModelError

    protocol, worker, loads, crossed = _sage_less_fleet(monkeypatch, [128, 256])
    with pytest.raises(UnsupportedModelError, match="SAGE_AUTO cannot run the sharded attention"):
        _run(protocol, worker, dict(_request(), sage_kernel="SAGE_AUTO"))
    wide = dict(_request(), sage_kernel="SAGE_AUTO")
    wide["model"] = dict(wide["model"], unet_name="ideogram4.safetensors")
    _run(protocol, worker, wide)
    assert worker._attn.effective_kernel == "TORCH_FLASH"
    assert loads == ["load", "load"] and crossed == [False, True]


def test_an_fsdp_rank_that_fails_before_sampling_votes_in_the_guards_exchange(monkeypatch):
    """FSDP has no readiness exchange: the failing rank votes where its peer meets it first."""
    protocol = _run_env(monkeypatch)
    monkeypatch.setattr(protocol.store_fsdp, "ensure", _ensure_boom)
    voted: list[bool] = []
    monkeypatch.setattr(partial_load_guard, "vote_prepare_failed", voted.append)

    def in_fleet(worker):
        return sample_fleet.run_sample_in_fleet(
            worker, _request(), None, None, equalize_cond_lengths=lambda *a: (None, None),
            model_sampling_render_clone=lambda pat, s: pat, request_artifact_identity=lambda n, loras: {"id": n},
            run_ksampler=lambda *a, **k: None, run_custom=lambda *a, **k: None, latent_signature=lambda s: {})

    with pytest.raises(RuntimeError, match="could not place the weights"):
        in_fleet(_worker(ulysses=2, fsdp=True))
    assert voted == [False]  # one flag: the FSDP guard's exchange carries no backup agreement
    voted.clear()
    with pytest.raises(RuntimeError, match="could not place the weights"):
        in_fleet(_worker(world=1))
    with pytest.raises(RuntimeError, match="could not place the weights"):
        in_fleet(_worker(ulysses=2))  # a whole-model fleet crossed the readiness flag instead
    assert voted == []


def test_an_fsdp_fleet_issues_no_readiness_exchange(monkeypatch):
    protocol = _run_env(monkeypatch)
    monkeypatch.setattr(protocol.store_fsdp, "ensure", _ensure_boom)
    crossed: list[bool] = []
    monkeypatch.setattr(
        partial_load_guard, "all_ranks_true", lambda flag: crossed.append(flag) or True)
    with pytest.raises(RuntimeError, match="could not place the weights"):
        _run(protocol, _worker(ulysses=2, fsdp=True), _request())
    assert crossed == []


def test_a_single_rank_render_issues_no_readiness_exchange(monkeypatch):
    protocol = _run_env(monkeypatch)
    monkeypatch.setattr(protocol.store_fsdp, "ensure", _ensure_boom)
    crossed: list[bool] = []
    monkeypatch.setattr(
        partial_load_guard, "all_ranks_true", lambda flag: crossed.append(flag) or True)
    with pytest.raises(RuntimeError, match="could not place the weights"):
        _run(protocol, _worker(world=1), _request())
    assert crossed == []


def test_a_cancelled_render_crosses_its_cancel_never_the_ready_flag(monkeypatch):
    """A cancel is not a refusal, so it never crosses the ready flag's not-ready answer.

    Reversed on purpose from "a cancel crosses nothing": a rank that stops on
    its own cancel left its peer in the readiness exchange. It now crosses
    CANCELLED in that exchange's shape, which the peer reads as its own cancel
    (actor/cancel_agreement.py), and re-raises the cancel untouched.
    """
    protocol = _run_env(monkeypatch)
    from dgx_monarch.actor.sampling import RenderCancelledError

    def cancel(*a, **k):
        raise RenderCancelledError("cancelled mid-load")

    monkeypatch.setattr(protocol.store_fsdp, "ensure", cancel)
    crossed: list[bool] = []
    monkeypatch.setattr(
        partial_load_guard, "all_ranks_true", lambda flag: crossed.append(flag) or True)
    voted: list = []
    monkeypatch.setattr(partial_load_guard, "_distributed_world", lambda: 2)
    monkeypatch.setattr(partial_load_guard, "_all_ranks_min", lambda values: voted.append(values) or values)
    with pytest.raises(RenderCancelledError, match="cancelled mid-load"):
        _run(protocol, _worker(ulysses=2), _request())
    assert crossed == []
    assert voted == [[partial_load_guard.CANCELLED]]


def _fleet_run(fake_run_sample, worker, monkeypatch):
    """``run_sample_in_fleet`` around ``fake_run_sample``, with no seam of the real body."""
    monkeypatch.setattr(sample_protocol, "run_sample", fake_run_sample)
    return sample_fleet.run_sample_in_fleet(worker, _request(), None, None)


def _exchange_alone(monkeypatch):
    """The guard's real one-flag exchange, its all-reduce a no-op on this one process."""
    import torch.distributed as dist

    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op=None, group=None: None)
    partial_load_guard._all_ranks_full(True)


def test_an_fsdp_failure_after_this_rank_has_exchanged_votes_nothing(monkeypatch):
    """Its peer is past that exchange; a one-flag vote would meet the peer's next all-gather."""
    voted: list[bool] = []
    monkeypatch.setattr(partial_load_guard, "vote_prepare_failed", voted.append)

    def fails_after_the_guard(*a, **k):
        _exchange_alone(monkeypatch)
        raise RuntimeError("failed after the guard's exchange")

    with pytest.raises(RuntimeError, match="after the guard"):
        _fleet_run(fails_after_the_guard, _worker(ulysses=2, fsdp=True), monkeypatch)
    assert voted == []

    def fails_before_any_exchange(*a, **k):
        raise RuntimeError("failed before any exchange")

    with pytest.raises(RuntimeError, match="before any exchange"):
        _fleet_run(fails_before_any_exchange, _worker(ulysses=2, fsdp=True), monkeypatch)
    assert voted == [False]


def test_two_renders_on_one_thread_the_second_ones_early_failure_still_votes(monkeypatch):
    """Each render starts with no exchange made: the last render's exchange never mutes this one's vote."""
    voted: list[bool] = []
    monkeypatch.setattr(partial_load_guard, "vote_prepare_failed", voted.append)

    def renders(*a, **k):
        _exchange_alone(monkeypatch)
        return {"rendered": True}

    assert _fleet_run(renders, _worker(ulysses=2, fsdp=True), monkeypatch) == {"rendered": True}

    def fails_early(*a, **k):
        raise RuntimeError("the second render failed before any exchange")

    with pytest.raises(RuntimeError, match="second render"):
        _fleet_run(fails_early, _worker(ulysses=2, fsdp=True), monkeypatch)
    assert voted == [False]


def test_a_cancel_landing_after_the_readiness_exchange_reaches_the_sampler(monkeypatch):
    """A rank that stopped there alone would leave its peer in the guard's exchange.

    The cancel lands during the readiness exchange: the rank goes on to the
    sampler, whose first step boundary crosses it with the peer (cancel_agreement).
    """
    import threading

    protocol = _run_env(monkeypatch)
    monkeypatch.setattr(protocol.store_fsdp, "ensure", _ensure_ok)
    event = threading.Event()

    def ready_while_the_cancel_lands():
        event.set()

    monkeypatch.setattr(rank_readiness, "ready_or_raise", ready_while_the_cancel_lands)
    reached: list[bool] = []

    def sampler(patcher, request, progress_port, cancel_event=None, dp_cond_exempt_keys=frozenset()):
        reached.append(cancel_event.is_set())
        return (torch.zeros(1, 2), None)

    protocol.run_sample(
        _worker(ulysses=2), _request(), None, event,
        equalize_cond_lengths=lambda *a: (None, None),
        model_sampling_render_clone=lambda pat, s: types.SimpleNamespace(model=pat.model, cloned_from=pat),
        request_artifact_identity=lambda name, loras: {"id": name},
        run_ksampler=sampler, run_custom=lambda *a, **k: (torch.zeros(1, 2), None),
        latent_signature=lambda s: {"sig": 1})
    assert reached == [True]


def test_the_exchange_is_the_first_collective_of_the_render():
    """Nothing collective may run between the load and the exchange.

    A rank already inside another collective when its peer reaches this one
    would deadlock at the exchange. So every collective of the package that the
    scan can see stands in a file known to run its own after the exchange. The
    scan sees a call on ``dist`` or ``torch.distributed``, one on the group that
    a ``get_*_group()`` call returns, and ``sp_gather``; a group that was first
    kept under another name is not seen.
    """
    import ast

    collectives = {"all_reduce", "all_gather", "all_gather_into_tensor", "all_gather_object",
                   "barrier", "batch_isend_irecv", "broadcast", "broadcast_object_list",
                   "irecv", "isend", "reduce", "reduce_scatter", "gather", "scatter",
                   "send", "recv", "monitored_barrier"}
    # Exempt by design: the guard the exchange runs ahead of; ring attention,
    # which runs inside the sampler after the exchange; the cond batch
    # agreement, which runs inside the sampler's model calls, after
    # ``rank_readiness.exchange_ready`` in ``run_sample`` and after the guard;
    # and every FSDP file, since an FSDP fleet takes no exchange. The Qwen Image
    # 2.1 cache agreement reduces only over sharded weights, inside a model call.
    exempt = {"actor/partial_load_guard.py", "adapters/wan_ring_attention.py",
              "adapters/wan_ring_full_context.py",
              "actor/cond_batch_agreement.py", "adapters/qwen_image21_cache_agreement.py"}
    # Collectives on xfuser's sequence and cfg groups: the adapters' run inside
    # the model's forward, and the split guider's inside the sampler's noise
    # prediction, both after the exchange.
    in_the_sampler = ("adapters/", "actor/dual_model_cfg.py")

    def _is_distributed(func: ast.Attribute) -> bool:
        target = func.value
        if isinstance(target, ast.Name):
            return target.id in ("dist", "torch")
        return isinstance(target, ast.Attribute) and target.attr == "distributed"

    def _is_on_a_group(func: ast.expr) -> bool:
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Call):
            return func.attr in collectives and ast.unparse(func.value.func).endswith("_group")
        return ast.unparse(func).rpartition(".")[2] == "sp_gather"

    offenders = []
    for path in sorted((SRC / "dgx_monarch").rglob("*.py")):
        name = path.relative_to(SRC / "dgx_monarch").as_posix()
        # The engine runs in processes of its own and never inside a ComfyUI render.
        if name in exempt or "fsdp" in name or name.startswith("engine/"):
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in collectives and _is_distributed(node.func)):
                offenders.append(f"{name}:{node.lineno}")
            elif (isinstance(node, ast.Call) and _is_on_a_group(node.func)
                    and not name.startswith(in_the_sampler)):
                offenders.append(f"{name}:{node.lineno}")
    assert offenders == []
    # Not vacuous: the guard's own all_reduce is found when it is not exempt.
    guard = ast.parse((SRC / "dgx_monarch/actor/partial_load_guard.py").read_text())
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
               and node.func.attr in collectives and _is_distributed(node.func)
               for node in ast.walk(guard))
    split = ast.parse((SRC / "dgx_monarch/actor/dual_model_cfg.py").read_text())
    assert any(isinstance(node, ast.Call) and _is_on_a_group(node.func) for node in ast.walk(split))


_CHILD = '''
import datetime, json, pathlib, sys, time, types

sys.path.insert(0, sys.argv[6])
rank, store, mode, out, hold_s = (
    int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]))

import torch
import torch.distributed as dist

import dgx_monarch.adapters as adapters_pkg
from dgx_monarch import adoption_evidence
from dgx_monarch.actor import (
    partial_load_guard, rank_readiness, sample_fleet, sample_protocol, sampling, worker_env)

worker_env.verify_sample_artifact_authorization = (
    lambda w, r, fn: [{"id": "cond"}, {"id": "uncond"}])
worker_env.activate_accuracy_waivers = lambda r: None
worker_env.assert_resident_artifact_identity = lambda w, s, e: None
worker_env.sample_rescue_consent = lambda r: {}
worker_env.accuracy_waiver_stamps = lambda: []
adapters_pkg.adapter_for = lambda model, override=None: types.SimpleNamespace(
    cfg_cond_padding="none", dp_cond_exempt_keys=frozenset())
sampling._dp_info = lambda: (0, 1)
adoption_evidence.build_worker_evidence = lambda *a, **k: None

if mode == "auth_refuse" and rank == 1:
    def _replaced_after_preflight(w, r, fn):
        raise RuntimeError("a checkpoint identity changed after the driver's parity preflight on this box")
    worker_env.verify_sample_artifact_authorization = _replaced_after_preflight

if mode == "no_exchange":
    # No post-load readiness exchange (as under FSDP), and no failed vote either:
    # the shape before both, where the healthy rank strands.
    rank_readiness.whole_model_topology = lambda worker: False
    partial_load_guard.vote_prepare_failed = lambda agreeing: None


class _Model:
    model_lowvram = False
    diffusion_model = types.SimpleNamespace()


def ensure(worker, unet_name, options, loras, slot="cond", **kw):
    if rank == 1 and mode != "auth_refuse":
        raise RuntimeError("the second box could not place the weights")
    return (types.SimpleNamespace(model=_Model()), "hot")


sample_protocol.store_fsdp = types.SimpleNamespace(ensure=ensure)


def run_ksampler(patcher, request, progress_port, cancel_event=None,
                 dp_cond_exempt_keys=frozenset()):
    if mode == "fsdp_refuse":
        # A refusal this rank meets before the guard, as an unknown sampler name would be.
        raise ValueError("this render refuses before its first exchange")
    # The render's first collective: where a stranded peer waits today.
    partial_load_guard.check(patcher.model)
    return (torch.zeros(1, 2), None)


worker = types.SimpleNamespace(
    _setup_key=object(),
    topology={"ulysses": 2, "ring": 1, "cfg": 1, "dp": 1, "fsdp": mode.startswith("fsdp")},
    world=2, rank=rank, store=types.SimpleNamespace(family_override=None),
    _attn=None, _inject_for_topology=object(), _check_uma_reserve=lambda: None)
request = {
    "kind": "ksampler",
    "model": {"unet_name": "flux2-dev.safetensors",
              "model_sampling": {"kind": "sd3", "shift": 3.0}},
    "positive": None, "negative": None,
    "latent": {"samples": torch.zeros(1, 4, 8, 8)},
}

# Each rank waits here until both have their imports behind them, so neither the
# window measured below nor the group's 5 s holds the time a process took to start.
folder = pathlib.Path(out).parent
(folder / f"started{rank}").touch()
start_by = time.monotonic() + 60
while not (folder / f"started{1 - rank}").exists():
    if time.monotonic() > start_by:
        raise TimeoutError("the other rank did not start within 60 s")
    time.sleep(0.01)
dist.init_process_group(
    "gloo", rank=rank, world_size=2, init_method="file://" + store,
    timeout=datetime.timedelta(seconds=5))
# The harness lining the ranks up, not a collective the render issues.
dist.barrier()

record = {"rank": rank, "mode": mode}
t0 = time.perf_counter()
try:
    sample_fleet.run_sample_in_fleet(  # what GPUWorker._sample_impl calls
        worker, request, None, None,
        equalize_cond_lengths=lambda *a: (None, None),
        model_sampling_render_clone=lambda pat, s: types.SimpleNamespace(
            model=pat.model, cloned_from=pat),
        request_artifact_identity=lambda name, loras: {"id": name},
        run_ksampler=run_ksampler,
        run_custom=lambda *a, **k: (torch.zeros(1, 2), None),
        latent_signature=lambda s: {"sig": 1})
    record["outcome"] = "rendered"
except BaseException as exc:
    record["outcome"] = type(exc).__name__
    record["message"] = str(exc)[:600]
record["elapsed_s"] = round(time.perf_counter() - t0, 2)
pathlib.Path(out).write_text(json.dumps(record))
# A refused worker stays alive and keeps its group, so the peer's wait is the
# group's timeout rather than a dropped connection. It holds until the peer
# has written its own record, capped at hold_s, instead of sleeping the whole
# cap: the peer no longer needs the group once it has answered.
peer_record = pathlib.Path(out).with_name(f"rank{1 - rank}.json")
deadline = time.monotonic() + hold_s
while time.monotonic() < deadline and not peer_record.exists():
    time.sleep(0.05)
''' + ENDING


def _two_ranks(tmp_path, mode, hold_s, wait_s):
    """Run one render on two real gloo ranks; rank 1 fails its load."""
    child = tmp_path / "rank_child.py"
    child.write_text(_CHILD)
    store = tmp_path / "gloo_store"
    outs = [tmp_path / f"rank{r}.json" for r in (0, 1)]
    # A pipe nobody drains fills and blocks the child, so the logs land in files.
    logs = [tmp_path / f"rank{r}.log" for r in (0, 1)]
    handles = [log.open("w") for log in logs]
    procs = [
        subprocess.Popen(
            [sys.executable, str(child), str(r), str(store), mode, str(outs[r]),
             str(hold_s), str(SRC)],
            stdout=handles[r], stderr=subprocess.STDOUT, text=True)
        for r in (0, 1)
    ]
    try:
        for proc in procs:
            proc.wait(timeout=wait_s)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
        for handle in handles:
            handle.close()
    missing = [out for out in outs if not out.exists()]
    if missing:
        tails = "\n".join(log.read_text()[-2000:] for log in logs)
        pytest.fail(f"a rank wrote no record ({missing}):\n{tails}")
    return [json.loads(out.read_text()) for out in outs]


def test_two_real_ranks_one_refuses_late_and_the_peer_answers_at_once(tmp_path):
    """Over a real process group the healthy rank answers a typed refusal, not a strand.

    Rank 1's load fails after the fleet agreed. Rank 0 loaded cleanly and knows
    nothing of it. With the exchange, rank 0 crosses one MIN all_reduce, learns
    the fleet is not ready, and refuses well inside the 5 s group timeout.
    """
    head, peer = _two_ranks(tmp_path, mode="exchange", hold_s=0.0, wait_s=90)
    assert peer["outcome"] == "RuntimeError"
    assert "could not place the weights" in peer["message"]
    assert head["outcome"] == "PeerLoadFailureError"
    assert "a peer rank could not load" in head["message"]
    assert parse_refusal_tag(head["message"]).refusal_class.value == "P"
    assert head["elapsed_s"] < 4.0, "the healthy rank must not wait on the timeout"


def test_two_real_ranks_where_one_refuses_its_authorization_before_the_load(tmp_path):
    """A file replaced on one box after the parity preflight: that rank refuses before it loads.

    Its refusal runs inside the load guard, so it crosses the readiness flag and
    the peer, which loaded, refuses well inside the 5 s group timeout. Both stay
    alive after answering, as actors do.
    """
    head, peer = _two_ranks(tmp_path, mode="auth_refuse", hold_s=8.0, wait_s=120)
    assert peer["outcome"] == "RuntimeError" and "parity preflight" in peer["message"]
    assert head["outcome"] == "PeerLoadFailureError"
    assert head["elapsed_s"] < 4.0, (head, peer)


def test_two_real_ranks_with_no_readiness_exchange_meet_the_failed_vote_in_the_guard(tmp_path):
    """FSDP's shape: no readiness exchange, so the failing rank votes in the guard's exchange.

    Rank 0 loads cleanly, walks into partial_load_guard.check and its one-element
    MIN meets rank 1's failed vote there, so it refuses well inside the 5 s group
    timeout instead of waiting it out.
    """
    head, peer = _two_ranks(tmp_path, mode="fsdp_vote", hold_s=0.0, wait_s=90)
    assert peer["outcome"] == "RuntimeError" and "could not place the weights" in peer["message"]
    assert head["outcome"] == "PeerLoadFailureError"
    assert "a peer rank failed before sampling" in head["message"]
    assert head["elapsed_s"] < 4.0, "the healthy rank must not wait on the timeout"


def test_two_real_fsdp_ranks_where_both_fail_before_any_exchange_both_answer_at_once(tmp_path):
    """Rank 1's load fails and it votes; rank 0 loads and refuses before its first exchange.

    Rank 0 votes too, so the two votes meet: neither waits on the group timeout
    for an exchange the other never enters. Both stay alive after answering, as
    actors do, so a vote left alone would wait out the 5 s group timeout.
    """
    head, peer = _two_ranks(tmp_path, mode="fsdp_refuse", hold_s=8.0, wait_s=120)
    assert peer["outcome"] == "RuntimeError" and "could not place the weights" in peer["message"]
    assert head["outcome"] == "ValueError" and "refuses before its first exchange" in head["message"]
    assert head["elapsed_s"] < 4.0 and peer["elapsed_s"] < 4.0, (head, peer)


def test_without_the_exchange_the_same_two_ranks_strand_the_healthy_one(tmp_path):
    """The negative control: the same failure with the exchange and the failed vote disabled.

    Rank 0 walks past the load into partial_load_guard.check, all-reduces alone,
    and answers only when the 5 s group timeout expires.
    """
    head, peer = _two_ranks(tmp_path, mode="no_exchange", hold_s=8.0, wait_s=120)
    assert peer["outcome"] == "RuntimeError"  # rank 1 refuses just the same
    assert head["outcome"] != "PeerLoadFailureError"
    assert head["outcome"] != "rendered"
    assert "timed out" in head["message"].lower(), head["message"]
    assert head["elapsed_s"] >= 4.0, (
        "the healthy rank waited on the group timeout, which is the strand")


class _HeadedDiffModel(torch.nn.Module):
    def __init__(self, *counts: int):
        super().__init__()
        self.blocks = torch.nn.ModuleList()
        for count in counts:
            blk = torch.nn.Module()
            blk.heads = count
            self.blocks.append(blk)


@pytest.mark.parametrize("ulysses,world", [(4, 4), (8, 8)])
def test_run_sample_dual_ulysses_refusals_join_readiness_before_attention(
        monkeypatch, ulysses, world):
    """Dual-model uly4/uly8 head mismatches refuse inside the readiness guard before attention."""
    from dgx_monarch.actor import dual_model_cfg
    from dgx_monarch.adapters.base import UnsupportedModelError

    proto = _run_env(monkeypatch)
    monkeypatch.setattr(proto, "dual_model_cfg2_slot", lambda w, r: None)

    def _dual_req():
        req = _request()
        req["model"] = {"unet_name": "cond.safetensors"}
        req["uncond_model"] = {"unet_name": "uncond.safetensors"}
        return req

    def _patcher(*heads: int):
        return types.SimpleNamespace(
            model=types.SimpleNamespace(diffusion_model=_HeadedDiffModel(*heads)))

    # 1. Pre-load Worker header refusal happens BEFORE either store_fsdp.ensure load and joins not_ready.
    loads: list[str] = []
    monkeypatch.setattr(proto.store_fsdp, "ensure",
                        lambda *a, slot="cond", **k: (loads.append(slot), (_patcher(48), "load"))[1])
    joined: list[bool] = []
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: joined.append(flag) or False)

    def fail_preload(_w, _r):
        raise UnsupportedModelError("Ulysses degree 4 (uly4): 30 attention heads do not divide 4")

    monkeypatch.setattr(dual_model_cfg, "preflight_worker_dual_ulysses_headers", fail_preload)
    with pytest.raises(UnsupportedModelError, match="30 attention heads"):
        _run(proto, _worker(world=world, ulysses=ulysses), _dual_req())
    assert loads == [] and joined == [False]

    # 2. Post-load (unreadable header / warm reuse) refuses 48 + 30 inside readiness before attention.
    monkeypatch.setattr(dual_model_cfg, "preflight_worker_dual_ulysses_headers", lambda w, r: None)
    sampled: list[str] = []
    joined.clear()
    monkeypatch.setattr(
        proto.store_fsdp, "ensure",
        lambda *a, slot="cond", **k: (_patcher(48 if slot == "cond" else 30), "reuse"),
    )
    with pytest.raises(UnsupportedModelError) as exc:
        _run(proto, _worker(world=world, ulysses=ulysses), _dual_req(),
             run_ksampler=lambda *a, **k: (sampled.append("sampled"), (torch.zeros(1), None))[1])
    msg = str(exc.value)
    assert parse_refusal_tag(msg).refusal_class.value == "P"
    assert "30 attention heads" in msg and "uly2" in msg and "topology 'single'" in msg
    assert joined == [False] and sampled == []

    # 3. Unknown second model heads with incompatible cond (30) never promises uly2.
    joined.clear()
    monkeypatch.setattr(
        proto.store_fsdp, "ensure",
        lambda *a, slot="cond", **k: (_patcher(30) if slot == "cond" else _patcher(), "reuse"),
    )
    with pytest.raises(UnsupportedModelError) as unk_exc:
        _run(proto, _worker(world=world, ulysses=ulysses), _dual_req(),
             run_ksampler=lambda *a, **k: (sampled.append("sampled"), (torch.zeros(1), None))[1])
    assert "topology 'single'" in str(unk_exc.value) and "uly2" not in str(unk_exc.value)
    assert joined == [False] and sampled == []

    # 4. Compatible twins (48 + 48) reach ready_or_raise and sample cleanly.
    joined.clear()
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: joined.append(flag) or True)
    monkeypatch.setattr(
        proto.store_fsdp, "ensure",
        lambda *a, slot="cond", **k: (_patcher(48), "reuse"),
    )
    _run(proto, _worker(world=world, ulysses=ulysses), _dual_req(),
         run_ksampler=lambda *a, **k: (sampled.append("sampled"), (torch.zeros(1), None))[1])
    assert joined == [True] and sampled == ["sampled"]
