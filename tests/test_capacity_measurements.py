"""Synthetic JSON controls for the two real agreement callers."""
import pytest

from dgx_monarch import capacity_agreement, mesh_safety, residency_mode
from dgx_monarch.actor import model_store
from dgx_monarch.nodes import old_model_clear
from store_ensure_helpers import rig as rig
from test_classic_clear_evidence import stale as stale
from test_classic_read_bound import partial as partial
from test_classic_request_replay import _agree
from test_classic_stack_read import FLOOR, GIB, READ, request_cast
from test_classic_stack_read import quote as quote
from test_classic_stack_read import swap as swap

UNAVAILABLE = capacity_agreement.FleetQuoteUnavailableError


def test_a_fitting_verdict_cannot_reverse_a_failed_probe_even_with_room():
    from test_capacity_old_model import _stock

    raw = _stock("fits", size_gib=1.0, avail_gib=200.0).to_row()
    assert raw["measured"]["fits"] is False and raw["measured"]["headroom_bytes"] > 0
    answer = capacity_agreement._answer_from(0, {"rank": 0, "quotes": [raw]}, 0)
    assert answer.silent and not answer.quotes
    with pytest.raises(UNAVAILABLE):
        capacity_agreement.decide([answer, capacity_agreement.RankAnswer(1)], 2)


def _prepare(case, patch, mode):
    if mode == "read":
        return FLOOR + READ
    if mode in ("credit", "bake"):
        if mode == "bake":
            case.store.current = None
        with case.path.open("wb") as out:
            out.truncate(GIB)
    else:
        case.store.current = None
        case.spec["loras"] = []
    if mode == "slab":
        case.store.lora_low_rss = case.store.slab_weights = True
        patch.setattr(model_store, "_slab_capable_path", lambda _: True)
    if mode == "managed":
        patch.setattr(residency_mode, "active", lambda: True)
    priced, = case.ask(300 * GIB)
    block = priced.slab_measured if priced.use_slab else priced.measured
    assert priced.priced and block["fits"]
    if mode == "credit":
        assert block["credit_bytes"] and "bake_bytes" not in block
    if mode == "bake":
        assert block["bake_bytes"] and block["bake"] == "classic"
    return block["required_bytes"]


@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("mode", ["credit", "bake", "stock", "slab", "read", "managed"])
@pytest.mark.parametrize("change", ["unchanged_short", "unchanged_exact", "unchanged_above", "invert",
                                    "both", "headroom", "avail", "size", "flags", "absent",
                                    "fake_skip", "screen", "shape", "forged", "legacy"])
def test_deciding_price(stale, monkeypatch, mode, eager, change):
    limit = _prepare(stale, monkeypatch, mode)
    short = change in ("unchanged_short", "invert", "both", "absent", "fake_skip")
    gap = -1 if short else int(change == "unchanged_above")
    expected = (mesh_safety.StockLoadCapacityError if change == "unchanged_short" else
                None if change.startswith("unchanged") or change == "legacy" else UNAVAILABLE)
    attempted = []
    monkeypatch.setattr(old_model_clear, "card_possible", lambda *args: attempted.append(1) or False)

    def edit(rank, rows):
        if rank:
            return
        row, = rows
        b = row["slab_measured"] if row["use_slab"] else row["measured"]
        assert b["headroom_bytes"] == gap and b["fits"] is (gap >= 0)
        assert row["verdict"] == ("refuse" if short else "fits")
        if change == "invert":
            row["verdict"] = "fits"
        elif change == "both":
            row.update(verdict="fits", blocker=None)
            b["fits"] = True
        elif change == "headroom":
            b["headroom_bytes"] = 1
        elif change == "avail":
            b["mem_available_bytes"] += 1
        elif change == "size":
            b["checkpoint_bytes"] -= 1
        elif change == "flags":
            b["fits"] = False
        elif change == "absent":
            row.update(measured=None, slab_measured=None)
        elif change == "fake_skip":
            row.update(measured=None, slab_measured=None, priced=False, verdict="fits", blocker=None)
        elif change == "screen":
            b["headroom_gib"] = 80.0
        elif change == "shape":
            row["holds_resident"]["cond"] = []
        elif change == "forged":
            for key in ("required_bytes", "mem_available_bytes"):
                b[key] -= 1
        elif change == "legacy":
            for key in ("resident_names", "arena_bytes", "resident_bytes"):
                del row[key]

    offer = _agree(stale, monkeypatch, limit + gap, edit=edit, eager=eager, expected=expected)
    if expected is UNAVAILABLE:
        assert offer is None and not attempted


@pytest.mark.parametrize("key,value", [
    ("credit_bytes", "bad"), ("credit_bytes", True), ("credit_bytes", -1), ("credit_bytes", 1 << 63),
    ("bake_bytes", "bad"), ("bake_bytes", []), ("bake_bytes", False), ("bake", "unknown"),
    ("backup_bytes", 2), ("stack_bytes", "1"), ("cast_bytes", []), ("cast_gib", 1),
    ("dropped", {}), ("in_place_note", []), ("stack_read_bytes", True),
])
def test_partial_or_wrong_credit(stale, monkeypatch, key, value):
    limit = _prepare(stale, monkeypatch, "bake" if key in ("bake", "bake_bytes", "in_place_note") else "credit")

    def edit(rank, rows):
        if not rank:
            rows[0]["measured"][key] = value

    assert _agree(stale, monkeypatch, limit - 1, edit=edit, expected=UNAVAILABLE) is None


@pytest.mark.parametrize("mode,key", [
    ("read", "stack_read_bytes"), ("slab", "floor_bytes"), ("slab", "lora_bytes"),
    ("credit", "credit_bytes"), ("bake", "bake_bytes"), ("bake", "bake"),
])
@pytest.mark.parametrize("loss", ["missing", "negative", "boolean"])
def test_deciding_terms(stale, monkeypatch, mode, key, loss):
    limit = _prepare(stale, monkeypatch, mode)

    def edit(rank, rows):
        if not rank:
            row, = rows
            b = row["slab_measured"] if row["use_slab"] else row["measured"]
            assert key in b
            if loss == "missing":
                del b[key]
            else:
                b[key] = -2 if loss == "negative" else True

    assert _agree(stale, monkeypatch, limit, edit=edit, expected=UNAVAILABLE) is None


@pytest.mark.parametrize("eager", [True, False])
@pytest.mark.parametrize("mode", ["no_claim", "reuse", "reuse_absent", "cast_blocked", "managed_skip"])
def test_untouched_nonpriced_prices(stale, monkeypatch, eager, mode):
    if mode.startswith("reuse"):
        stale.spec["loras"] = [{"name": name, "strength": strength} for name, strength in stale.store.current.lora_sig]
    elif mode == "no_claim":
        stale.worker._setup_key = None
    else:
        request_cast(stale, monkeypatch)
        stale.store.current = None
        stale.spec["loras"] = []
        if mode == "cast_blocked":
            stale.store.slab_weights = stale.store.lora_low_rss = True
            monkeypatch.setattr(model_store, "_slab_capable_path", lambda _: True)
        else:
            monkeypatch.setattr(residency_mode, "active", lambda: True)

    def edit(rank, rows):
        row, = rows
        assert row["priced"] is False
        if mode.startswith("reuse"):
            assert row["would_load"] == "reuse"
            if mode == "reuse_absent" and not rank:
                assert row["measured"] is None
        else:
            assert row["verdict"] == ("refuse" if mode == "cast_blocked" else "no_claim")

    expected = mesh_safety.StockLoadCapacityError if mode == "cast_blocked" else None
    room = None if mode == "reuse_absent" else FLOOR
    assert _agree(stale, monkeypatch, room, eager=eager, edit=edit, expected=expected) is None
