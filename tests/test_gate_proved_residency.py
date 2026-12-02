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


def _slab_rig(monkeypatch, tmp_path, renders, *, full_load=True, uncond=None):
    handle, ledger, model = _cross_mode_rig(monkeypatch, tmp_path, renders, dict(SLAB_ON))
    original = handle.call_all

    def call_all(method, *args, **kwargs):
        if method == "status":  # what each rank holds after the last proof render
            return [{"rank": 0, "memory": {"full_load": full_load},
                     "models": {"cond": {"family": "krea2"}, "uncond": uncond}}]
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
