"""Keep a dominant classic read separate from the stock placement it outprices."""

import json

import pytest

from dgx_monarch import capacity_fit, capacity_measurements, clear_replay, mesh_safety, swap_credit
from dgx_monarch.actor import capacity_quote, stack_read, worker_capacity
from dgx_monarch.capacity_question import Load, Question
from dgx_monarch.capacity_quote_errors import FleetQuoteUnavailableError
from dgx_monarch.nodes import fleet_price
from test_fleet_classic_read import ACTIVATION, BACKUP, BAKE, BASE, FLOOR, LARGE, SIZE, SMALL, _job, _terms
from test_fleet_classic_read import price as price

KEY = "read_stock_v1"
ROOM = ACTIVATION + FLOOR
WALL = LARGE + FLOOR
CAST = 3 * SIZE // 2


def _wire(row):
    return json.loads(json.dumps(row.to_row(), allow_nan=False))


def _parse(raw, *, cast=False):
    load = Load("cond", BASE, True, cast)
    question = Question((load,), 1, False, False, False, False, False, False)
    row, = capacity_measurements.read_prices({"setup": True, "rank": 0, "world": 1}, [raw], question)
    return row


def _placement(row):
    return fleet_price._placement(row, SIZE, row.measured.get("cast_bytes", 0), {}, "test")


@pytest.fixture
def capture(price, monkeypatch):
    """Capture the genuine stock quote just before the Worker compares read costs."""
    originals = []
    compare = worker_capacity.price_stack_read

    def observe(row, *args, **kwargs):
        outcome = compare(row, *args, **kwargs)
        originals.append((row, outcome))
        return outcome

    monkeypatch.setattr(worker_capacity, "price_stack_read", observe)

    def ask(role="covered", files=LARGE, room=ROOM, **kwargs):
        originals.clear()
        parsed = price(role, files, room, **kwargs)
        ((before, after),) = originals
        assert before.measured["probe"] == capacity_fit.PROBE_STOCK_LOAD_FIT
        return before, after, parsed

    return ask


def _example(capture, role="covered", **kwargs):
    # Exercise the reader independently even when the producer omits the field.
    before, _, parsed = capture(role, **kwargs)
    raw = _wire(parsed)
    raw["measured"][KEY] = dict(before.measured)
    return raw


@pytest.mark.parametrize("role", ["covered", "cast", "unproved", "peer"])
@pytest.mark.parametrize("margin", [-1, 0])
def test_worker_preserves_the_lower_price_without_discounting_reads(capture, role, margin):
    before, after, parsed = capture(role, room=WALL + margin)
    assert before.measured["required_bytes"] < WALL
    assert after.measured["required_bytes"] == worker_capacity._charged_bytes(parsed) == WALL
    assert not {"credit_bytes", "dropped", "backup_bytes", "bake_bytes"}.intersection(parsed.measured)
    assert KEY in after.measured
    assert after.measured[KEY] == before.measured == parsed.measured[KEY]
    assert after.measured[KEY] is not before.measured
    before.measured.clear()
    assert after.measured[KEY] == parsed.measured[KEY]
    assert _placement(parsed) == (fleet_price.Phase(WALL, FLOOR), _terms(role, LARGE).sample)


@pytest.mark.parametrize("role", ["covered", "cast", "unproved"])
def test_serialization_detaches_outbound_read_stock_evidence(capture, role):
    _, after, parsed = capture(role)
    expected = dict(after.measured[KEY])
    wire = parsed.to_row()
    assert wire["measured"][KEY] == expected
    assert wire["measured"][KEY] is not parsed.measured[KEY]
    wire["measured"][KEY].clear()
    wire["measured"].clear()
    assert parsed.measured[KEY] == expected
    assert _placement(parsed) == (fleet_price.Phase(WALL, FLOOR), _terms(role, LARGE).sample)


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_only_a_strictly_larger_read_replaces_the_stock_price(capture, monkeypatch, offset):
    before, _, _ = capture()
    tie = before.measured["required_bytes"] - FLOOR
    # Vary only the measured sum for a stack above the backup allowance.
    monkeypatch.setattr(stack_read, "_read_bytes", lambda *_: tie + offset)
    stack = [{"name": "patch.safetensors", "strength": 0.5} for _ in range(3)]
    row = stack_read.price(before, None, stack, lambda name: name)
    assert row.measured["required_bytes"] == FLOOR + tie + max(offset, 0)
    if offset <= 0:
        assert row is before and KEY not in row.measured
    else:
        assert row.measured.get(KEY) == before.measured


@pytest.mark.parametrize("role", ["covered", "cast", "unproved"])
def test_parser_owns_its_accepted_measurement(capture, role):
    raw = _example(capture, role)
    expected = dict(raw["measured"][KEY])
    row = _parse(raw, cast=role != "covered")
    raw["measured"][KEY].clear()
    raw["measured"].clear()
    assert row.measured.get(KEY) == expected
    assert _placement(row)[1] == _terms(role, LARGE).sample


@pytest.mark.parametrize("role", ["covered", "cast", "unproved"])
@pytest.mark.parametrize("older", [False, True])
def test_legacy_wall_never_derives_credit_from_an_advisory_name(capture, role, older):
    raw = _example(capture, role)
    raw["measured"].pop(KEY)
    if older:
        for key in ("resident_bytes", "resident_names", "arena_bytes"):
            del raw[key]
    row = _parse(raw, cast=role != "covered")
    assert _placement(row) == (fleet_price.Phase(WALL, FLOOR), SIZE if role == "covered" else CAST)


def test_missing_advisories_preserve_the_original_read_refusal(capture):
    raw = _example(capture, room=WALL - 1)
    for key in ("resident_bytes", "resident_names", "arena_bytes"):
        del raw[key]
    row = _parse(raw)
    assert row.refuses() and row.measured["headroom_bytes"] == -1
    assert _placement(row) == (fleet_price.Phase(WALL, FLOOR), SIZE)


def test_disputed_two_slot_advisories_revoke_nested_read_credit(capture, price):
    first = _example(capture, "covered")
    second = _wire(price("fresh", SMALL, ROOM, slot="uncond"))
    second["resident_names"] = {"cond": None, "uncond": None}
    second["resident_bytes"] = {"cond": 0, "uncond": 0}
    question = Question(
        (Load("cond", BASE, True, False), Load("uncond", BASE, True, False)),
        1, False, False, False, False, False, False,
    )
    rows = capacity_measurements.read_prices({"setup": True, "rank": 0, "world": 1}, [first, second], question)
    assert "cond" not in rows[0].resident_names and "cond" not in rows[0].resident_bytes
    assert _placement(rows[0]) == (fleet_price.Phase(WALL, FLOOR), SIZE)


@pytest.mark.parametrize("fault", [
    "none", "list", "empty", "unknown", "recursive", "clear", "wrong_probe", "wrong_size",
    "availability", "headroom", "display", "fits", "applies", "bool_credit", "negative",
    "overflow", "missing", "bool_display", "slot", "wrong_cast", "different_credit",
    "drop", "wrong_backup", "equal", "higher", "unrelated_bake", "consistent_bake",
])
def test_invalid_present_stock_evidence_is_not_a_legacy_wall(capture, fault):
    raw = _example(capture)
    block = raw["measured"]
    child = block[KEY]
    if fault in ("none", "list", "empty"):
        block[KEY] = {"none": None, "list": [], "empty": {}}[fault]
    elif fault == "missing":
        del child["headroom_bytes"]
    elif fault in ("equal", "higher"):
        # Self-consistent read figures, but the Worker would keep the stock price.
        amount = child["required_bytes"] - int(fault == "higher")
        raw["measured"] = dict(capacity_fit.preflight_wall_measured(SIZE, ROOM, amount, True),
                               stack_read_bytes=amount - FLOOR, read_stock_v1=child)
    elif fault == "availability":
        block[KEY] = capacity_fit.StockFit(True, True, SIZE, ROOM - 1, credit_bytes=SIZE).measured()
    elif fault == "wrong_size":
        block[KEY] = capacity_fit.StockFit(True, True, SIZE - 1, ROOM, credit_bytes=SIZE - 1).measured()
    elif fault == "wrong_cast":
        block[KEY] = capacity_fit.StockFit(True, True, SIZE, ROOM, credit_bytes=SIZE, cast_bytes=CAST).measured()
    elif fault == "different_credit":
        block[KEY] = capacity_fit.StockFit(True, True, SIZE, ROOM, credit_bytes=SIZE - 1).measured()
    elif fault == "drop":
        # A matching name does not turn a covered stack change into a proved drop.
        child["dropped"] = BASE
    elif fault == "wrong_backup":
        block[KEY] = capacity_fit.StockFit(True, True, SIZE, ROOM, credit_bytes=SIZE + BACKUP - SMALL,
                                         backup_bytes=BACKUP, stack_bytes=SMALL).measured()
    elif fault == "unrelated_bake":
        child["bake_bytes"] = BAKE
    elif fault == "consistent_bake":
        block[KEY] = capacity_fit.StockFit(True, True, SIZE, ROOM, credit_bytes=SIZE, bake_bytes=BAKE).measured()
    else:
        key, value = {
            "unknown": ("extra", 1), "recursive": (KEY, dict(child)),
            "clear": ("cleared_required_bytes", WALL), "wrong_probe": ("probe", capacity_fit.PROBE_PREFLIGHT_WALL),
            "headroom": ("headroom_bytes", 0), "display": ("weights_gib", 0.0),
            "fits": ("fits", 1), "applies": ("applies", 1), "bool_credit": ("credit_bytes", True),
            "negative": ("credit_bytes", -1), "overflow": ("credit_bytes", 1 << 63),
            "bool_display": ("cast_gib", False), "slot": ("slot", "uncond"),
        }[fault]
        child[key] = value
    with pytest.raises(ValueError):
        _parse(raw)


@pytest.mark.parametrize("role", ["fresh", "changed", "uncovered", "covered"])
def test_no_hidden_stock_measurement_on_a_non_read_price(price, role):
    raw = _wire(price(role, SMALL, ROOM))
    assert KEY not in raw["measured"]
    raw["measured"][KEY] = dict(raw["measured"])
    with pytest.raises(ValueError):
        _parse(raw)


@pytest.mark.parametrize("mutation", ["name", "slot", "size", "cast", "backup"])
def test_cast_evidence_is_bound_to_the_quote(capture, mutation):
    raw = _example(capture, "cast")
    if mutation == "name":
        raw["resident_names"]["cond"] = "other.safetensors"
    elif mutation == "slot":
        raw["slot"] = "uncond"
    elif mutation == "size":
        raw["resident_bytes"]["cond"] -= 1
    elif mutation == "cast":
        raw["measured"]["cast_bytes"] -= 1
    else:
        raw["measured"][KEY].update(backup_bytes=BACKUP, stack_bytes=SMALL)
    with pytest.raises(ValueError):
        _parse(raw, cast=True)


@pytest.mark.parametrize("role", ["covered", "cast"])
def test_fresh_clear_is_independent_of_the_credited_price(capture, role):
    raw = _example(capture, role, room=WALL - 1)
    row = _parse(raw, cast=role == "cast")
    fresh = capacity_fit.stock_required_bytes(SIZE, CAST if role == "cast" else 0) + LARGE + BAKE
    assert row.refuses() and row.measured["cleared_stack_bytes"] == LARGE
    assert clear_replay._fresh_cost(row, ROOM, False) == fresh
    assert worker_capacity._charged_bytes(row) == WALL


@pytest.mark.parametrize("slot", ["cond", "uncond"])
def test_earlier_slot_debit_survives_in_both_windows(capture, price, slot):
    first = "uncond" if slot == "cond" else "cond"
    spent = worker_capacity._charged_bytes(price("fresh", SMALL, ROOM, first))
    before, _, row = capture(slot=slot, room=WALL - 1, charged=spent)
    assert row.refuses() and row.measured["mem_available_bytes"] == WALL - 1
    assert row.measured.get(KEY) == before.measured
    assert row.measured[KEY]["mem_available_bytes"] == WALL - 1


def _disable(monkeypatch):
    monkeypatch.setattr(mesh_safety, "env_enabled", lambda name: name == swap_credit.DISABLE_ENV)


@pytest.mark.parametrize("files", [SMALL, LARGE])
@pytest.mark.parametrize("offset", [-1, 1], ids=["load-wins", "sample-wins"])
def test_disabled_actual_drop_restores_the_full_classic_bake(price, monkeypatch, files, offset):
    row = price("changed", files, ROOM)
    assert row.measured["dropped"] == "other.safetensors"
    dropped = SIZE // 2
    full = capacity_fit.stock_required_bytes(SIZE) + files + BAKE
    activation = full - FLOOR - SIZE + offset
    enabled_phases = _job(row, activation)
    assert enabled_phases[0] == fleet_price.Phase(full - dropped, FLOOR)
    enabled_need = fleet_price.wave_bytes([enabled_phases])
    expected_enabled = (full - dropped) if offset < 0 else (full - dropped + 1)
    assert enabled_need == expected_enabled
    assert (enabled_need <= expected_enabled - 1, enabled_need <= expected_enabled) == (False, True)

    _disable(monkeypatch)
    disabled_phases = _job(row, activation)
    assert disabled_phases[0] == fleet_price.Phase(full, FLOOR)
    assert _placement(row) == (fleet_price.Phase(full, FLOOR), SIZE)
    disabled_need = fleet_price.wave_bytes([disabled_phases])
    expected_disabled = full if offset < 0 else full + 1
    assert disabled_need == expected_disabled == enabled_need + dropped
    assert (disabled_need <= expected_disabled - 1, disabled_need <= expected_disabled) == (False, True)


@pytest.mark.parametrize("files", [SMALL, LARGE])
def test_disabled_drop_does_not_turn_a_covered_swap_into_a_release(price, monkeypatch, files):
    row = price("covered", files, ROOM)
    _disable(monkeypatch)
    assert _placement(row) == (fleet_price.Phase(_terms("covered", files).load, FLOOR), 0)


@pytest.mark.parametrize("basis", ["known", "missing", "unnamed", "other_slot"])
def test_legacy_read_cannot_hide_a_disabled_drop(capture, monkeypatch, basis):
    raw = _example(capture)
    raw["measured"].pop(KEY)
    if basis == "missing":
        del raw["resident_bytes"]
    elif basis == "unnamed":
        del raw["resident_names"]
    elif basis == "other_slot":
        raw["resident_bytes"] = {"uncond": SIZE}
    row = _parse(raw)
    _disable(monkeypatch)
    try:
        load, resident = _placement(row)
    except FleetQuoteUnavailableError:
        return
    # With no stock evidence the only bounded reversal is the reported drop
    # in this very slot. Even a price one byte below the read could have won.
    assert basis == "known"
    assert load.total >= WALL - 1 + SIZE and resident == SIZE


def test_no_hidden_measurement_on_reuse(capture):
    raw = _example(capture)
    child = raw["measured"][KEY]
    raw.update(priced=False, would_load="reuse", measured=capacity_quote._reuse_measured(SIZE, 0))
    assert _parse(raw).would_load == "reuse"
    raw["measured"][KEY] = child
    with pytest.raises(ValueError):
        _parse(raw)


def test_no_hidden_measurement_on_a_slab_probe(capture):
    child = _example(capture)["measured"][KEY]
    raw = _wire(capacity_quote.RankPrice(
        "fits", capacity_quote.RUNG_EXPLICIT, use_slab=True, priced=True, checkpoint_bytes=SIZE,
        would_load="fresh", slab_measured=capacity_fit.SlabFit(
            True, True, SIZE, ROOM, capacity_fit.slab_floor_bytes(SIZE, None)).measured()))
    question = Question((Load("cond", BASE, False, False),), 1, False, False, True, True, False, False)
    answer = {"setup": True, "rank": 0, "world": 1}
    assert capacity_measurements.read_prices(answer, [raw], question)[0].use_slab
    raw["slab_measured"][KEY] = child
    with pytest.raises(ValueError):
        capacity_measurements.read_prices(answer, [raw], question)


def test_same_cast_has_distinct_sampling_costs_with_and_without_credit(capture):
    proven = _example(capture, "cast")
    unknown = _example(capture, "unproved")
    assert proven["measured"]["cast_bytes"] == unknown["measured"]["cast_bytes"] == CAST
    jobs = []
    for wire, expected_extra in ((proven, CAST - SIZE), (unknown, CAST)):
        row = _parse(wire, cast=True)
        load, extra = _placement(row)
        assert extra == expected_extra
        jobs.append([load, fleet_price.Phase(ROOM + extra, FLOOR)])
    expected = 2 * ACTIVATION + 2 * CAST - SIZE + FLOOR
    assert fleet_price.wave_bytes(jobs) == expected == fleet_price.wave_bytes(jobs[::-1])
