"""One classic quote keeps its read evidence and a build checks again."""
import os

import pytest

from dgx_monarch import mesh_safety
from store_ensure_helpers import rig as rig
from test_classic_stack_read import FLOOR, GIB, READ
from test_classic_stack_read import quote as quote
from test_classic_stack_read import swap as swap


def _slot(case, slot):
    if slot == "uncond":
        case.store.uncond, case.store.current = case.store.current, None
        case.spec["slot"] = slot


@pytest.mark.parametrize("failures", [{1, 2, 3}, {4, 5, 6}, {2}, {1, 5}])
@pytest.mark.parametrize("slot", ["cond", "uncond"])
def test_known_reads_survive_a_failed_lookup_in_the_same_quote(swap, monkeypatch, failures, slot):
    _slot(swap, slot)
    size = os.path.getsize
    visits = []

    def intermittent(path):
        if str(path) == str(swap.path):
            visits.append(path)
            if len(visits) in failures:
                raise OSError("size unavailable")
        return size(path)

    monkeypatch.setattr(os.path, "getsize", intermittent)
    short, = swap.ask(FLOOR + READ - 1)
    assert visits and short.refuses() and short.measured["stack_read_bytes"] == READ
    assert "backup_bytes" not in short.measured
    monkeypatch.setattr(os.path, "getsize", size)
    equal, = swap.ask(FLOOR + READ)
    assert equal.verdict == "fits" and equal.measured["headroom_bytes"] == 0
    with swap.path.open("wb") as handle:
        handle.truncate(READ // 3 + 1)
    with pytest.raises(mesh_safety.StockLoadCapacityError, match="read the LoRA stack"):
        swap.ensure()
    assert not swap.calls


def test_one_partial_observation_cannot_buy_a_backup_credit(swap, monkeypatch):
    with swap.path.open("wb") as handle:
        handle.truncate(GIB)
    size = os.path.getsize
    visits = []

    def intermittent(path):
        if str(path) == str(swap.path):
            visits.append(path)
            if len(visits) == 2:
                raise OSError("size unavailable")
        return size(path)

    monkeypatch.setattr(os.path, "getsize", intermittent)
    incomplete, = swap.ask(200 * GIB)
    assert "backup_bytes" not in incomplete.measured
    complete, = swap.ask(200 * GIB)
    assert complete.measured["backup_bytes"] > 3 * GIB
    assert complete.measured["required_bytes"] < incomplete.measured["required_bytes"]
