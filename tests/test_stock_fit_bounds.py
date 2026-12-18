"""A stock price never shows a negative need, and an in-place bake no credit.

``StockFit.required_bytes`` takes the slot's credit off the load's price, so a
credit larger than the price showed a negative figure on the consent card and
in the ledger. An in-place bake charges no file term and no credit, yet its
measured block still carried the credit and the dropped model.
"""

from __future__ import annotations

from dgx_monarch.capacity_fit import StockFit

_GIB = 1 << 30


def test_a_credit_larger_than_the_price_shows_no_negative_need():
    fit = StockFit(True, True, 10 * _GIB, 50 * _GIB, credit_bytes=200 * _GIB)
    assert fit.required_bytes == 0
    block = fit.measured()
    assert (block["required_bytes"], block["required_gib"]) == (0, 0.0)
    assert block["headroom_bytes"] == 50 * _GIB and block["headroom_gib"] == 50.0


def test_an_in_place_bake_publishes_no_credit_and_no_dropped_model():
    kept = {"credit_bytes": 12 * _GIB, "dropped": "old.safetensors"}
    in_place = StockFit(True, True, 10 * _GIB, 50 * _GIB, in_place_bytes=3 * _GIB, **kept)
    block = in_place.measured()
    assert block["bake"] == "in_place"
    assert "credit_bytes" not in block and "dropped" not in block
    classic = StockFit(True, True, 10 * _GIB, 50 * _GIB, **kept).measured()
    assert (classic["credit_bytes"], classic["dropped"]) == (12 * _GIB, "old.safetensors")
