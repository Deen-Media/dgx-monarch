"""The Worker must settle recoverable file costs before charging any slot."""
import json
import os
import sys

import pytest

from classic_replay_helpers import decision as decision
from classic_replay_helpers import files as files
from classic_replay_helpers import ordered
from classic_replay_helpers import paired as paired
from classic_replay_helpers import replay as replay
from classic_replay_helpers import stock as stock
from dgx_monarch import capacity_agreement, capacity_classic_bake, capacity_fit, mesh_safety, old_model
from dgx_monarch.actor import capacity_quote
from store_ensure_helpers import rig as rig
from test_classic_read_bound import fresh as fresh
from test_classic_read_bound import partial as partial
from test_classic_stack_read import GIB, READ
from test_classic_stack_read import quote as quote
from test_classic_stack_read import swap as swap
from test_dual_open import A, X


def _quote(case, monkeypatch, room, earlier, permitted, misses):
    size = os.path.getsize
    attempts = []

    def measure(path):
        if str(path) == str(case.path):
            attempts.append(path)
            if len(attempts) <= misses:
                raise OSError("temporary size failure")
        return size(path)

    with monkeypatch.context() as patch:
        patch.setattr(os.path, "getsize", measure)
        rows = case.ask(room, *earlier, proven=permitted)
    assert attempts
    return tuple(capacity_quote.RankPrice.from_row(json.loads(json.dumps(row.to_row()))) for row in rows)


@pytest.mark.parametrize("misses", [0, 1, 3])
@pytest.mark.parametrize("position", ["alone", "first", "last"])
@pytest.mark.parametrize("choice", ["classic", "in_place", "refuse"])
def test_a_recovered_read_reprices_the_bake_and_the_rest_of_the_request(
        request, monkeypatch, misses, position, choice):
    if position != "alone" and choice != "refuse":
        pair = request.getfixturevalue("replay")
        pair.sizes[X] = READ // 3
        specs = ordered(position == "first", unknown=True)
        index = int(position == "last")
        cost = capacity_fit.stock_required_bytes(GIB)
        permitted = choice == "in_place"
        term = (capacity_classic_bake.CLASSIC_BAKE_FIXED_BYTES
                + capacity_classic_bake.UNREADABLE_STACK_WEIGHTS * capacity_classic_bake.CLASSIC_BAKE_BYTES_PER_WEIGHT)
        full = capacity_fit.stock_required_bytes(pair.sizes[A]) + term + READ
        target = (pair.sizes[A] + capacity_classic_bake.IN_PLACE_BAKE_FIXED_BYTES
                  + capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES + READ) if permitted else full
        room = target + cost
        bare = pair.raw(specs, room, True)[index]
        assert bare["measured"]["required_bytes"] == full and bare["measured"]["bake"] == "classic"
        assert (bare["verdict"] == "refuse") is permitted
        rows = pair.run(specs, room, allowed=permitted, misses=misses)
        assert pair.attempts == [X] * (3 + misses)
        assert pair.error is None
        _compare(rows, pair.peer, specs, index, position, choice, permitted, target, room, cost, full)
        return
    fresh = request.getfixturevalue("fresh")
    other = "next.safetensors"
    with (fresh.path.parent.parent / other).open("wb") as handle:
        handle.truncate(GIB)
    plain = {"slot": "uncond", "unet_name": other, "options": {}, "loras": []}
    earlier = []
    cost = capacity_fit.stock_required_bytes(GIB)
    if position == "first":
        earlier.append(fresh.spec.copy())
        fresh.spec.update(plain)
    elif position == "last":
        earlier.append(dict(plain, slot="cond"))
        fresh.spec["slot"] = "uncond"
    index = int(position == "last")
    permitted = choice == "in_place"
    target = fresh.in_place if permitted else fresh.full
    room = target + (cost if position != "alone" else 0)
    if choice == "refuse":
        room = target + index * cost - 1
    rows = _quote(fresh, monkeypatch, room, earlier, permitted, misses)
    peer = tuple(fresh.ask(300 * GIB, *earlier, proven=permitted))
    _compare(rows, peer, [*earlier, fresh.spec], index, position, choice, permitted, target, room, cost,
             fresh.full, fresh, monkeypatch)


def _compare(rows, peer, specs, index, position, choice, permitted, target, room, cost, full,
             fresh=None, monkeypatch=None):
    answers = [capacity_agreement.RankAnswer(0, "a", rows, box="one"),
               capacity_agreement.RankAnswer(1, "b", peer, box="two")]

    def decide():
        capacity_agreement.decide(answers, 2, unet_name=specs[0]["unet_name"], keep=old_model.named_in(specs),
                                  requested={spec["slot"]: 1 for spec in specs})

    if choice == "refuse":
        with pytest.raises(mesh_safety.StockLoadCapacityError):
            decide()
        fresh.spec.update(specs[index])
        monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: target - 1)
        monkeypatch.setattr(sys.modules["comfy.sd"], "load_diffusion_model",
                            lambda *a, **kw: pytest.fail("load began"))
        with pytest.raises(mesh_safety.StockLoadCapacityError):
            fresh.ensure()
        assert not fresh.opened and fresh.store._stored(fresh.spec["slot"]) is None
    else:
        decide()
    row = rows[index]
    assert row.refuses() == (choice == "refuse")
    assert row.measured["required_bytes"] == target
    assert row.measured["bake"] == ("in_place" if permitted else "classic")
    assert row.measured["mem_available_bytes"] == room - index * cost
    if position == "first":
        assert row.measured["cleared_classic_bytes"] == full
        assert rows[1].measured["mem_available_bytes"] == room - target
        assert rows[1].measured["required_bytes"] == cost


def test_an_unrecoverable_entry_still_leaves_the_known_lower_bound(fresh, monkeypatch):
    row, = _quote(fresh, monkeypatch, fresh.full - READ, [], False, 100)
    assert row.measured["required_bytes"] == fresh.full - READ
    assert "backup_bytes" not in row.measured and not row.refuses()
    recovered, = fresh.ask(fresh.full - 1)
    assert recovered.refuses() and recovered.measured["required_bytes"] == fresh.full
