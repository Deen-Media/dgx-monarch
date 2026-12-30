"""Compare local adoption and preparation order with a finite peer transcript."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from dgx_monarch import accuracy_waiver, adapters, adoption_evidence
from dgx_monarch.actor import (
    backup_agreement,
    comfy_bridge,
    comfy_ephemeral,
    rank_readiness,
    sample_fleet,
    sample_protocol,
    sampling,
    worker_compile,
    worker_env,
)
from dgx_monarch.actor import partial_load_guard as guard
from dgx_monarch.adapters import base, cfg_dispatch, cfg_pad_rows


class _AfterGuard(Exception):
    """Stop before denoising, exercising the sampler's cleanup path."""


def _run(patch, rank, *, fsdp, compile_on=True, evidence=True, drift=False,
         split=False, world=2, peer=None, trace=None, fault=None, result=None,
         second=False, failed_slot=None, exchange_state=None):
    events = [] if trace is None else trace
    sent = []
    models = {}
    topology = {"ulysses": 1 if split else world, "ring": 1, "dp": 1,
                "cfg": 2 if split else 1, "fsdp": fsdp}
    worker = SimpleNamespace(
        world=world, rank=rank, topology=topology, _setup_key=object(), _setup_generation=1,
        _inject_for_topology=None, _check_uma_reserve=lambda: None,
        store=SimpleNamespace(current=None, uncond=None))
    request = {"kind": "ksampler", "model": {"unet_name": "first"}, "_dgxm_render_id": "d" * 32}
    expected = [{"id": "first"}]
    if split or second:
        request["uncond_model"] = {"unet_name": "second"}
        expected.append({"id": "second"})
    if evidence:
        request[adoption_evidence.CONTEXT_REQUEST_KEY] = {
            "schema": adoption_evidence.CONTEXT_SCHEMA,
            "prompt_id": "123e4567-e89b-12d3-a456-426614174000",
            "capsule_sha256": "a" * 64, "pre_attestation_sha256": "b" * 64, "leg_nonce": "c" * 64,
        }

    def load(owner, name, *args, slot, **kwargs):
        events.append(slot)
        if fault == "load":
            raise ValueError("load refused")
        resident = SimpleNamespace(artifact_identity={"id": name}, artifact_stat_keys=("bound",))
        setattr(owner.store, "current" if slot == "cond" else "uncond", resident)
        model = models[slot] = SimpleNamespace()
        if failed_slot:
            model.forward = "compiled"
            setattr(model, worker_compile._DONE_ATTR, [(model, "forward", "eager")])
            setattr(model, worker_compile._FAILED_ATTR, slot == failed_slot)
        return SimpleNamespace(model=SimpleNamespace(diffusion_model=model)), "hot"

    def read(path, *, label, opened_key):
        assert opened_key == "bound"
        if failed_slot:
            assert [model.forward for model in models.values()] == ["eager", "eager"]
        events.append("read")
        if fault == "cancel":
            raise sampling.RenderCancelledError("local cancellation")
        if fault == "interrupt":
            raise KeyboardInterrupt("local interruption")
        return {"sha256": "1" * 64, "resolved_path_sha256": "2" * 64, "resolved_stat_sha256": "3" * 64}

    def identity(name, loras):
        changed = drift and (not second or name == "second")
        events.append("drift" if changed else "verified")
        return {"id": "changed" if changed else name}

    def tensor(values, *, dtype, device):
        assert dtype == torch.int32 and device == "cpu"
        if fault == "allocate":
            events.append("allocation failed")
            raise MemoryError("flag allocation failed")
        data = list(values)
        return SimpleNamespace(data=data, item=lambda: data[0], tolist=lambda: list(data))

    def reduce(flag, *, op):
        assert op == dist.ReduceOp.MIN
        values = tuple(flag.data)
        events.append(values)
        sent.append(values)
        if fault == "exchange":
            raise RuntimeError("exchange failed")
        if peer is not None and len(sent) <= len(peer):
            other = peer[len(sent) - 1]
            assert len(values) == len(other)
            flag.data[:] = list(map(min, values, other))
        # Once the peer ends, leave local values intact to expose unmatched sends.

    def sample(patcher, *args, **kwargs):
        events.append("prepare")
        wrapper = guard.make_prepare_sampling_guard(whole_model=not fsdp)
        wrapper(lambda *a: (patcher.model,), patcher, (1,), {})
        events.append("passed")
        if result is not None:
            return object(), None
        raise _AfterGuard

    patch.setattr(guard, "_EXCHANGED", exchange_state if exchange_state is not None else SimpleNamespace())
    patch.setattr(rank_readiness, "_NOTED", SimpleNamespace())
    patch.setattr(guard, "_distributed_world", lambda: world)
    patch.setattr(guard, "_rank", lambda: rank)
    patch.setattr(torch, "tensor", tensor)
    patch.setattr(dist, "get_backend", lambda: "synthetic")
    patch.setattr(dist, "all_reduce", reduce)
    patch.setattr(backup_agreement, "vote", lambda *a: backup_agreement.Vote(rank=rank))
    patch.setattr(worker_compile, "os", SimpleNamespace(environ={"DGXM_COMPILE_DIT": str(int(compile_on))}))
    patch.setattr(worker_env, "verify_sample_artifact_authorization", lambda *a: expected)
    patch.setattr(worker_env, "activate_accuracy_waivers", lambda request: None)
    patch.setattr(worker_env, "accuracy_waiver_stamps", lambda: [])
    patch.setattr(sample_protocol, "socket", SimpleNamespace(gethostname=lambda: ""))
    patch.setattr(sample_protocol.context_windows_render, "stock_node", lambda: None)
    patch.setattr(sample_protocol.store_fsdp, "ensure", load)
    patch.setattr(comfy_bridge, "resolve_model_path", lambda kind, name: name)
    patch.setattr(adoption_evidence, "stable_file_identity", read)
    patch.setattr(comfy_bridge, "gpu_load_seconds_reset", lambda: 0)
    patch.setattr(comfy_ephemeral, "release_ephemeral_models", lambda: events.append("released"))
    patch.setattr(sampling, "_dp_info", lambda: (0, 1))
    patch.setattr(cfg_dispatch, "record_cfg_pair_lengths", lambda lengths: None)
    patch.setattr(cfg_pad_rows, "record_render", lambda family: None)
    if split:
        patch.setattr(sample_protocol, "_sniff_request_family", lambda *a: "ideogram4")
        patch.setattr(base, "cfg_rank", lambda: rank)
        patch.setattr(accuracy_waiver, "bind_model", lambda *a, **kw: None)
        patch.setattr(adapters, "adapter_for", lambda *a: None)
        # tests/test_dual_model_cfg.py holds what the two models' samplings add to the exchange.
        patch.setattr(sample_protocol.effective_sampling, "note", lambda *a: None)

    try:
        returned = sample_fleet.run_sample_in_fleet(
            worker, request, None, None,
            equalize_cond_lengths=None, model_sampling_render_clone=lambda model, spec: model,
            request_artifact_identity=identity, run_ksampler=sample, run_custom=None, latent_signature=lambda _: {})
    except adoption_evidence.ResidentAdoptionEvidenceError as exc:
        assert "identity changed during evidence" in str(exc)
        events.append("refused")
    except rank_readiness.PeerLoadFailureError:
        events.append("peer refused")
    except _AfterGuard:
        events.append("stopped")
    else:
        if result is None:
            pytest.fail("the sampler stop was lost")
        result.update(returned)
    return events, sent


def _compare_drift(monkeypatch, fsdp, compile_on):
    with monkeypatch.context() as patch:
        failed, votes = _run(patch, 1, fsdp=fsdp, compile_on=compile_on, drift=True)
    with monkeypatch.context() as patch:
        healthy, replies = _run(patch, 0, fsdp=fsdp, compile_on=compile_on, peer=votes)
    assert failed[0] == "cond" and "drift" in failed and failed[-1] == "refused"
    assert "verified" in healthy
    assert "prepare" not in failed and "released" not in failed
    assert [len(v) for v in votes] == [len(v) for v in replies], (failed, healthy)
    assert votes[-1] == (guard.PREPARE_FAILED,) and replies[-1] == (1,)
    assert "prepare" not in healthy
    assert "passed" not in healthy and healthy[-1] == "peer refused"
    assert healthy.count("released") == healthy.count("prepare")


@pytest.mark.parametrize("compile_on", [True, False])
def test_sharded_evidence_drift_leaves_no_unmatched_vote(monkeypatch, compile_on):
    _compare_drift(monkeypatch, True, compile_on)


@pytest.mark.parametrize("compile_on", [True, False])
def test_whole_model_evidence_drift_leaves_no_unmatched_vote(monkeypatch, compile_on):
    _compare_drift(monkeypatch, False, compile_on)


@pytest.mark.parametrize("fsdp", [True, False])
@pytest.mark.parametrize("evidence", [True, False])
def test_adoption_reaches_preparation_and_releases_once(monkeypatch, fsdp, evidence):
    from dgx_monarch.adapters import quant_scale_plan

    empty_plan = tuple(quant_scale_plan.encode_plan_words(quant_scale_plan.wrapped_plan()))
    peer = None
    for rank in (0, 1):
        with monkeypatch.context() as patch:
            events, sent = _run(patch, rank, fsdp=fsdp, evidence=evidence, peer=peer)
        prefix = ["cond"] + ([] if fsdp else [(1,), empty_plan]) + [(1,)]
        if evidence:
            prefix.extend(["read", "verified", (1,)])
        assert events == [*prefix, "prepare", sent[-1], "passed", "released", "stopped"]
        assert len(sent[-1]) == (1 if fsdp else 6)
        peer = sent


def test_single_rank_drift_stays_local(monkeypatch):
    events, sent = _run(monkeypatch, 0, fsdp=False, world=1, drift=True)
    assert events == ["cond", "read", "drift", "refused"]
    assert not sent


@pytest.mark.parametrize("rank, slot", [(0, "cond"), (1, "uncond")])
def test_split_residency_skips_combined_evidence(monkeypatch, rank, slot):
    from dgx_monarch.adapters import quant_scale_plan

    empty_plan = tuple(quant_scale_plan.encode_plan_words(quant_scale_plan.wrapped_plan()))
    events, sent = _run(monkeypatch, rank, fsdp=False, split=True, drift=True)
    assert events == [slot, (1,), empty_plan, (1,), (1,), "prepare", sent[-1], "passed", "released", "stopped"]
    assert len(sent[-1]) == 6


@pytest.mark.parametrize("split, evidence", [(False, True), (False, False), (True, True), (True, False)])
def test_only_requested_combined_proof_is_returned(monkeypatch, split, evidence):
    result = {}
    events, sent = _run(monkeypatch, 0, fsdp=False, split=split, evidence=evidence, result=result)
    assert len(sent) == 4 + int(evidence)
    assert events.count("released") == 1 and result["rank"] == 0
    if split or not evidence:
        assert "read" not in events and "verified" not in events
        assert "resident_adoption_evidence" not in result
    else:
        assert result["resident_adoption_evidence"]["models"][0]["artifacts"][0]["sha256"] == "1" * 64


@pytest.mark.parametrize("failed_slot", ["cond", "uncond"])
def test_eager_recovery_on_both_ranks_precedes_second_slot_drift(monkeypatch, failed_slot):
    with monkeypatch.context() as patch:
        failed, votes = _run(patch, 1, fsdp=True, second=True, failed_slot=failed_slot, drift=True)
    with monkeypatch.context() as patch:
        healthy, replies = _run(patch, 0, fsdp=True, second=True, failed_slot="neither", peer=votes)
    assert failed == ["cond", "uncond", (0,), "read", "verified", "read", "drift", (-1,), "refused"]
    assert healthy == ["cond", "uncond", (1,), "read", "verified", "read", "verified", (1,), "peer refused"]
    assert votes == [(0,), (-1,)] and replies == [(1,), (1,)]


@pytest.mark.parametrize("fault, error", [("allocate", MemoryError), ("exchange", RuntimeError)])
@pytest.mark.parametrize("drift", [True, False])
def test_adoption_exchange_is_never_retried(monkeypatch, fault, error, drift):
    trace = []
    state = SimpleNamespace()
    with monkeypatch.context() as patch:
        if drift:
            _run(patch, 0, fsdp=True, compile_on=False, trace=trace, fault=fault, drift=True, exchange_state=state)
            assert trace.pop() == "refused"
        else:
            with pytest.raises(error, match="failed"):
                _run(patch, 0, fsdp=True, compile_on=False, trace=trace, fault=fault, exchange_state=state)
    last = "allocation failed" if fault == "allocate" else (-1 if drift else 1,)
    assert trace == ["cond", "read", "drift" if drift else "verified", last]
    trace = []
    with pytest.raises(ValueError, match="load refused"):
        _run(monkeypatch, 0, fsdp=True, compile_on=False, trace=trace, fault="load", exchange_state=state)
    assert trace == ["cond", (-1,)]


@pytest.mark.parametrize("compile_on", [True, False])
@pytest.mark.parametrize("fsdp", [True, False])
def test_load_failure_still_meets_the_first_vote(monkeypatch, fsdp, compile_on):
    trace = []
    with monkeypatch.context() as patch, pytest.raises(ValueError, match="load refused"):
        _run(patch, 1, fsdp=fsdp, compile_on=compile_on, trace=trace, fault="load")
    assert trace == ["cond", (-1,) if fsdp else (0,)]
    events, sent = _run(monkeypatch, 0, fsdp=fsdp, compile_on=compile_on, peer=trace[1:])
    assert sent == [(1,)] and events[-1] == "peer refused"
    assert "prepare" not in events
    assert ("read" in events) == (fsdp and not compile_on)


@pytest.mark.parametrize("fault, error, flag", [
    ("cancel", sampling.RenderCancelledError, guard.CANCELLED),
    ("interrupt", KeyboardInterrupt, guard.PREPARE_FAILED),
])
def test_evidence_interruption_crosses_once_and_keeps_its_cause(monkeypatch, fault, error, flag):
    trace = []
    with monkeypatch.context() as patch, pytest.raises(error, match="local"):
        _run(patch, 1, fsdp=True, trace=trace, fault=fault)
    assert trace == ["cond", (1,), "read", (flag,)]
    peer = [(1,), (flag,)]
    trace = []
    if fault == "cancel":
        with pytest.raises(sampling.RenderCancelledError):
            _run(monkeypatch, 0, fsdp=True, trace=trace, peer=peer)
    else:
        _run(monkeypatch, 0, fsdp=True, trace=trace, peer=peer)
        assert trace.pop() == "peer refused"
    assert trace == ["cond", (1,), "read", "verified", (1,)]
