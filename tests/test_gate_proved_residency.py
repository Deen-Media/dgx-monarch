"""After a ceremony the session returns to the residency the gate proved.

The cross-residency leg renders last, on stock residency. Before, the user's
render and the rest of the session kept that stock copy though the gate had
proved slab: more memory, and with the levers off a slow LoRA change. A PASS
whose last proof render loaded stock now drops that copy with the Workers' own
unload (copy-free on unified memory for a model held whole), and nothing loads
until a render asks. A copy held in part stays, and so does the stock copy after
an INCONCLUSIVE or a FAIL.
"""
from __future__ import annotations

import logging

import pytest
import torch

from gate_orchestration_helpers import (  # noqa: F401  # autouse fixture import.
    _clear_process_gate_verdicts,
    _cross_mode_rig,
    _run,
)

SLAB_ON = {"lora_low_rss": True, "slab_weights": True}


def _slab_rig(monkeypatch, tmp_path, renders, *, full_load=True, uncond=None,
              uncond_full_load=None, setup_generation=4):
    handle, ledger, model = _cross_mode_rig(monkeypatch, tmp_path, renders, dict(SLAB_ON))
    original = handle.call_all

    def call_all(method, *args, **kwargs):
        if method == "status":  # what each rank holds after the last proof render
            mem = {"full_load": full_load}
            if uncond_full_load is not None:
                mem["uncond_full_load"] = uncond_full_load
            return [{"rank": 0, "world": 1, "setup_generation": setup_generation,
                     "host": {"host": "spark-a"},
                     "memory": mem,
                     "models": {"cond": {"family": "krea2", "residency": "stock",
                                         "full_load": full_load},
                                "uncond": uncond}}]
        if method == "gate_swap_cycle":
            handle.calls.append((method, args))
            return [{"rank": 0, "world": 1, "setup_generation": 4, "conclusive": True,
                     "transitions": ["lazy"], "family": "krea2", "slab_active": True}]
        return original(method, *args, **kwargs)

    handle.call_all = call_all
    return handle, ledger, model


def _after_last_render(handle) -> list[str]:
    methods = [method for method, _args in handle.calls]
    last = max(index for index, method in enumerate(methods) if method == "render")
    return methods[last + 1:]


def test_a_pass_drops_the_stock_copy_its_cross_check_left(monkeypatch, tmp_path, caplog):
    handle, _ledger, model = _slab_rig(
        monkeypatch, tmp_path, [torch.zeros(1), torch.zeros(1), torch.zeros(1)])

    with caplog.at_level(logging.INFO):
        result = _run(model)

    assert result["verdict"] == "PASS"
    assert "unload" in _after_last_render(handle)
    assert "load_model" not in _after_last_render(handle)  # nothing loads until a render asks
    assert any("loads the slab residency the gate proved" in record.getMessage()
               for record in caplog.records)


def test_the_pass_row_is_written_before_the_stock_copy_is_dropped(monkeypatch, tmp_path):
    """The verdict is the evidence and the drop is optional: an unload that hangs
    or is interrupted must not delay or lose the PASS row."""
    handle, ledger, model = _slab_rig(
        monkeypatch, tmp_path, [torch.zeros(1), torch.zeros(1), torch.zeros(1)])
    inner = handle.call_all

    def call_all(method, *args, **kwargs):
        renders = sum(1 for called, _args in handle.calls if called == "render")
        if method == "unload" and renders == 3:  # the drop after the PASS
            raise KeyboardInterrupt
        return inner(method, *args, **kwargs)

    handle.call_all = call_all
    with pytest.raises(KeyboardInterrupt):
        _run(model)
    assert any(record[3] == "PASS" for record in ledger.records)


@pytest.mark.parametrize("held", ["in part", "beside a second model", "unreported"])
def test_a_pass_keeps_a_copy_whose_drop_would_copy_weights_to_the_host(
        monkeypatch, tmp_path, caplog, held):
    """The unload pins only a model held whole; a partly loaded one (or a second
    model the status does not describe) would leave through ComfyUI's offload,
    which copies its device part to the host. The copy stays, as before."""
    handle, _ledger, model = _slab_rig(
        monkeypatch, tmp_path, [torch.zeros(1), torch.zeros(1), torch.zeros(1)],
        full_load=None if held == "unreported" else held != "in part",
        uncond={"family": "krea2"} if held == "beside a second model" else None)

    with caplog.at_level(logging.INFO):
        result = _run(model)

    assert result["verdict"] == "PASS"
    assert "unload" not in _after_last_render(handle)
    assert any("that copy stays" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("stock", ["differs", "same-but-swaps-diverge"])
def test_a_verdict_other_than_pass_keeps_the_stock_copy(monkeypatch, tmp_path, stock):
    renders = ([torch.zeros(1), torch.zeros(1), torch.ones(1)] if stock == "differs"
               else [torch.zeros(1), torch.ones(1), torch.zeros(1)])
    handle, _ledger, model = _slab_rig(monkeypatch, tmp_path, renders)

    result = _run(model)

    assert result["verdict"] == "FAIL"
    assert "unload" not in _after_last_render(handle)


def test_dual_slab_pass_drops_when_both_slots_are_proved_whole_and_keeps_on_partial_or_stale():
    from types import SimpleNamespace

    from dgx_monarch.actor import model_store, worker_status
    from dgx_monarch.nodes import gate_cross_mode

    def _run_return(rows, *, expected_uncond=True, gen=4, world=2, with_reports=True):
        calls = []
        reports = [{"rank": r, "world": world, "host": f"spark-{r}"} for r in range(world)]
        handle = SimpleNamespace(
            world=world, setup_generation=gen,
            setup_key=("t", "p", 1, 1, False, world, "f", False) if with_reports else ("k",),
            worker_capabilities=reports if with_reports else None,
            owns_hosts=False,
            worker_args_key=("w",),
            call_all=lambda method, *a, **k: rows if method == "status" else calls.append(method),
        )
        log = SimpleNamespace(info=lambda *_a: None, warning=lambda *_a: None)
        gate_cross_mode.return_to_proved_residency(
            handle, SimpleNamespace(active=True), {"verdict": "PASS"}, "dual.safetensors",
            log, expected_uncond=expected_uncond,
        )
        return calls

    def _row(rank, *, host=None, world=2, gen=4, cond_res="stock", cond_full=True,
             uncond_res="stock", uncond_full=True, include_uncond=True,
             mem_full=True, mem_uncond_full=True, extra_models=None, extra=None):
        models = {
            "cond": {"residency": cond_res, "full_load": cond_full},
            "uncond": ({"residency": uncond_res, "full_load": uncond_full}
                       if include_uncond else None),
            "gpu_evicted": [],
            "cleanup_failed_slots": [],
            "failed_load_cleanup_pending": False,
        }
        if extra_models:
            models.update(extra_models)
        memory = {"full_load": mem_full}
        if include_uncond:
            memory["uncond_full_load"] = mem_uncond_full
        row = {
            "rank": rank, "world": world, "setup_generation": gen,
            "host": {"host": f"spark-{rank}"} if host is None else host,
            "memory": memory, "models": models,
        }
        if extra:
            row.update(extra)
        return row

    # Realistic dict host validated through capacity_reply.status_matches -> drops cleanly.
    good_rows = [_row(0), _row(1)]
    assert _run_return(good_rows) == ["unload"]
    single_rows = [_row(0, include_uncond=False), _row(1, include_uncond=False)]
    assert _run_return(single_rows, expected_uncond=False) == ["unload"]

    # Wrong host in dict host -> rejected by status_matches -> keeps stock.
    assert _run_return([_row(0), _row(1, host={"host": "wrong-box"})]) == []

    # Partial uncond, conflicting flags, slab residency, missing cond -> keeps stock.
    assert _run_return([_row(0), _row(1, uncond_full=False, mem_uncond_full=False)]) == []
    assert _run_return([_row(0), _row(1, uncond_full=False, mem_uncond_full=True)]) == []
    assert _run_return([_row(0), _row(1, cond_res="slab")]) == []
    assert _run_return([_row(0), _row(1, extra_models={"cond": None})]) == []

    # Dirty store state (evicted, cleanup_failed, pending, setup_in_progress) -> keeps stock.
    assert _run_return([_row(0), _row(1, extra_models={"gpu_evicted": ["cond"]})]) == []
    assert _run_return([_row(0), _row(1, extra_models={"cleanup_failed_slots": ["uncond"]})]) == []
    assert _run_return([_row(0), _row(1, extra_models={"failed_load_cleanup_pending": True})]) == []
    assert _run_return([_row(0), _row(1, extra={"setup_in_progress": True})]) == []

    # Stale generation, bool generation, unordered ranks, missing rank -> keeps stock.
    assert _run_return([_row(0), _row(1, gen=3)]) == []
    assert _run_return([_row(0, gen=True), _row(1, gen=True)], gen=1) == []
    assert _run_return([_row(1), _row(0)]) == []
    assert _run_return([_row(0)]) == []

    # Single-slot ceremony with uncond slot OR unexpected memory-only uncond -> keeps stock.
    assert _run_return(good_rows, expected_uncond=False) == []
    for extra_mem in (
        {"uncond_model": "other"},
        {"uncond_weight_residency": "stock"},
        {"uncond_full_load": True},
        {"uncond_model_loaded_weight_gib": 1.25},
    ):
        mem_only_uncond = [
            _row(0, include_uncond=False),
            {**_row(1, include_uncond=False), "memory": {"full_load": True, **extra_mem}},
        ]
        assert _run_return(mem_only_uncond, expected_uncond=False) == []

    # Exercise actual ModelStore.snapshot() output end-to-end for single and dual stock whole loads.
    from dgx_monarch.actor.store_detect import LivePrecisionEvidence
    from dgx_monarch.actor.stored_model import StoredModel

    real_patcher = SimpleNamespace(model=SimpleNamespace(model_lowvram=False))
    real_store = model_store.ModelStore()
    real_store.current = StoredModel(
        base_key=("c", ()), request_key=("c", (), (), "bf16"), base_patcher=real_patcher,
        active_patcher=real_patcher, quant_kind="bf16",
        precision_evidence=LivePrecisionEvidence("bf16", "bf16"), family="krea2",
        artifact_identity={},
    )
    single_snap = real_store.snapshot()
    assert single_snap["cond"]["residency"] == "stock" and single_snap["cond"]["full_load"] is True
    assert _run_return([
        {"rank": r, "world": 2, "setup_generation": 4, "host": {"host": f"spark-{r}"},
         "memory": {"full_load": True}, "models": single_snap}
        for r in (0, 1)
    ], expected_uncond=False) == ["unload"]

    real_store.uncond = StoredModel(
        base_key=("u", ()), request_key=("u", (), (), "bf16"), base_patcher=real_patcher,
        active_patcher=real_patcher, quant_kind="bf16",
        precision_evidence=LivePrecisionEvidence("bf16", "bf16"), family="krea2",
        artifact_identity={},
    )
    dual_snap = real_store.snapshot()
    assert dual_snap["uncond"]["residency"] == "stock" and dual_snap["uncond"]["full_load"] is True
    assert _run_return([
        {"rank": r, "world": 2, "setup_generation": 4, "host": {"host": f"spark-{r}"},
         "memory": {"full_load": True, "uncond_full_load": True}, "models": dual_snap}
        for r in (0, 1)
    ], expected_uncond=True) == ["unload"]

    # Pre-setup worker (_setup_generation is None) reports setup_generation=None without TypeError.
    store = model_store.ModelStore()
    store.current = StoredModel(
        base_key=("k", ()), request_key=("k", (), (), "bf16"), base_patcher=object(),
        active_patcher=object(), quant_kind="bf16",
        precision_evidence=LivePrecisionEvidence("bf16", "bf16"), family="krea2",
        artifact_identity={},
    )
    snap = store.snapshot()
    assert snap["cond"]["full_load"] is None

    fake_worker = SimpleNamespace(
        rank=0, world=1, _setup_key=None, _setup_generation=None, topology={}, store=store,
        _switches=(), _setup_cleanup_failed=False, _setup_changing=False,
    )
    status_row = worker_status.status_impl(fake_worker, figures={})
    assert status_row["setup_generation"] is None
