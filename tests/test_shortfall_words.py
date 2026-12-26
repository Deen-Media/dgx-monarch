"""No refusal calls a gap "0.0 GiB": one too small for a tenth reads "less than 0.1".

Each row of the table builds one message for a load that is short by a given
number of bytes. The gaps of 1 byte and 40 MiB both round to zero; the last
one keeps the figure that every message printed before.
"""
from __future__ import annotations

import re

import pytest

from dgx_monarch import capacity_agreement, capacity_fit, mesh_safety, swap_credit
from dgx_monarch.actor import backup_agreement, capacity_quote, stack_read, store_residency, store_slab_admit
from dgx_monarch.capacity_agreement import RankAnswer
from dgx_monarch.capacity_lora_change import IN_PLACE, in_place_block
from dgx_monarch.nodes import loader_relief

GIB = 1 << 30
SIZE = 20 * GIB
FLOOR = capacity_fit.ABSOLUTE_HOST_FLOOR_BYTES
UNET = "krea2.safetensors"


def _stock(gap, **price):
    """A stock price's block, ``gap`` bytes short."""
    whole = capacity_fit.StockFit(False, True, SIZE, 0, **price)
    return capacity_fit.StockFit(False, True, SIZE, whole.required_bytes - gap, **price).measured()


def _slab(gap):
    return capacity_fit.SlabFit(False, True, SIZE, SIZE + FLOOR - gap, FLOOR)


def _wall(gap):
    return capacity_fit.preflight_wall_measured(SIZE, SIZE + FLOOR - gap, SIZE + FLOOR, False)


def _fleet_card(rung, *, use_slab=False, **blocks):
    """The driver's whole card for one short rank of two."""
    price = capacity_quote.RankPrice(capacity_quote.VERDICT_REFUSE, rung, use_slab=use_slab, priced=True,
                                     checkpoint_bytes=SIZE, **blocks)
    fits = capacity_quote.RankPrice(capacity_quote.VERDICT_FITS, rung, use_slab=use_slab, priced=True,
                                    checkpoint_bytes=SIZE)
    with pytest.raises(capacity_agreement.FleetCapacityError) as raised:
        capacity_agreement.decide([RankAnswer(0, quotes=(price,)), RankAnswer(1, quotes=(fits,))], 2,
                                  unet_name=UNET, allow_clear=False)
    return str(raised.value)


def _fleet_stock(gap, *_):
    return _fleet_card(capacity_quote.RUNG_STOCK_FITS, measured=_stock(gap))


def _fleet_after_a_drop(gap, *_):
    return _fleet_card(capacity_quote.RUNG_STOCK_FITS,
                       measured=_stock(gap, credit_bytes=4 * GIB, dropped="flux1-dev.safetensors"))


def _fleet_hot_swap(gap, *_):
    return _fleet_card(capacity_quote.RUNG_STOCK_FITS, measured=_stock(gap, credit_bytes=SIZE))


def _fleet_slab(gap, *_):
    return _fleet_card(capacity_quote.RUNG_EXPLICIT, use_slab=True, slab_measured=_slab(gap).measured())


def _fleet_managed(gap, *_):
    return _fleet_card(capacity_quote.RUNG_COMFY_MANAGED, measured=_wall(gap))


def _fleet_lora_change(gap, *_):
    change = 3 * GIB
    whole = capacity_fit.SlabFit(False, True, SIZE, change + FLOOR - gap, FLOOR).measured()
    block = in_place_block(whole, change, FLOOR)
    assert block is not None and block[IN_PLACE] == change
    return _fleet_card(capacity_quote.RUNG_EXPLICIT, use_slab=True, slab_measured=block)


def _fleet_stack_read(gap, *_):
    files = 2 * GIB
    return _fleet_card(capacity_quote.RUNG_STOCK_FITS,
                       measured=stack_read._measurement(SIZE, files, files + FLOOR - gap))


def _after_the_drop(gap, *_):
    credit = swap_credit.SwapCredit(bytes=20 * GIB, dropped="flux1-dev.safetensors", box="this box")
    return loader_relief.Relief(credit=credit, short_bytes=gap, box="this box").sentence(UNET)


def _beside_the_old_model(gap, *_):
    credit = swap_credit.SwapCredit(bytes=20 * GIB, dropped="flux1-dev.safetensors", box="this box")
    return loader_relief.Relief(credit=credit, beside_short_bytes=gap, box="this box").sentence(UNET)


def _rank_reason(gap, *_):
    return capacity_quote._shortfall(SIZE + FLOOR, SIZE + FLOOR - gap)


def _managed_load(gap, monkeypatch, tmp_path):
    path = tmp_path / UNET
    with path.open("wb") as handle:
        handle.truncate(SIZE)  # sparse
    required = capacity_fit.managed_required_bytes(SIZE, False)
    monkeypatch.setattr(mesh_safety, "gpu_is_integrated", lambda: True)
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: required - gap)
    with pytest.raises(mesh_safety.StockLoadCapacityError) as raised:
        store_residency.preload_capacity_check(
            store_residency.ResidencyDecision(False, store_residency.RUNG_COMFY_MANAGED, "reason", False),
            str(path), UNET, {}, preflight=lambda *_args: None, pinned_staging=False)
    return str(raised.value)


def _pair_backup(gap, *_):
    mine = backup_agreement.Vote(rank=0, room=9 * GIB - gap, need=9 * GIB)
    margin, rank = backup_agreement._read_margin(backup_agreement._margin(mine.room, mine.need, mine.rank))
    lines: list[str] = []
    with pytest.MonkeyPatch.context() as patch, pytest.raises(backup_agreement.PairBackupRoomError) as raised:
        patch.setattr(backup_agreement.log, "warning", lambda text, *args: lines.append(text % args))
        backup_agreement._refuse_room(margin, rank, mine, "kept")
    assert len(lines) == 1
    return f"{lines[0]} {raised.value}"


def _slab_card(gap, *_):
    return store_slab_admit.card(_slab(gap), UNET)


def _slab_rescue(gap, *_):
    return ". ".join(store_slab_admit.rescue_blocker(_slab(gap)))


def _slab_bake(gap, monkeypatch, _tmp_path):
    monkeypatch.setattr(store_slab_admit, "_patched_live_bytes", lambda _active: 2 * GIB)
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: 2 * GIB + FLOOR - gap)
    with pytest.raises(mesh_safety.StockLoadCapacityError) as raised:
        store_slab_admit.admit_bake(object(), UNET)
    return str(raised.value)


# How often each message states the gap: as what is short, and as the memory that would clear it.
MESSAGES = {
    "fleet card, stock": (_fleet_stock, 1, 0),
    "fleet card, stock after a drop": (_fleet_after_a_drop, 1, 0),
    "fleet card, LoRA change on a stock model": (_fleet_hot_swap, 1, 0),
    "fleet card, slab": (_fleet_slab, 1, 1),
    "fleet card, comfy-managed": (_fleet_managed, 1, 0),
    "fleet card, LoRA change in place": (_fleet_lora_change, 1, 1),
    "fleet card, LoRA files read": (_fleet_stack_read, 1, 0),
    "loader, after the drop": (_after_the_drop, 1, 0),
    "loader, beside the old model": (_beside_the_old_model, 1, 0),
    "a rank's own reason": (_rank_reason, 1, 0),
    "comfy-managed load": (_managed_load, 1, 0),
    "pair backup, journal and refusal": (_pair_backup, 2, 0),
    "slab load": (_slab_card, 1, 0),
    "slab rescue": (_slab_rescue, 1, 1),
    "LoRA bake in a slab": (_slab_bake, 1, 0),
}


@pytest.mark.parametrize("gap, words", [
    pytest.param(1, "less than 0.1", id="1-byte"),
    pytest.param(40 << 20, "less than 0.1", id="40-MiB"),
    pytest.param(5 * GIB // 2, "2.5", id="2.5-GiB"),
])
@pytest.mark.parametrize("message", MESSAGES)
def test_a_refusal_never_states_a_gap_of_zero(message, gap, words, monkeypatch, tmp_path):
    build, short, more = MESSAGES[message]
    text = build(gap, monkeypatch, tmp_path)
    figure = r"((?:less than )?[\d.]+) GiB "
    assert re.findall(figure + "short", text) == [words] * short, text
    # The words for a load with no slab to offer say "a little more free memory" for a small gap.
    assert re.findall(figure + "more free memory", text) == [words] * max(more, text.count(" GiB more free")), text
    assert text.count(" GiB more free") >= more, text
