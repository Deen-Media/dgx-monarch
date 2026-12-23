"""Matching initial decoder state does not establish independence between units."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from dgx_monarch.vae_decode_census import NoCensus, census
from vae_attention_helpers import own_digest


class _FirstWrite(torch.nn.Module):
    def decode(self, x):
        self.count = getattr(self, "count", 0) + 1
        return x + self.count


class _ClassDefault(torch.nn.Module):
    count = 0

    def decode(self, x):
        self.count += 1
        return x + self.count


class _Dictionary(torch.nn.Module):
    def decode(self, x):
        vars(self)["count"] += 1
        return x + self.count


class _Buffer(torch.nn.Module):
    def decode(self, x):
        self.count.add_(1)
        return x + self.count.item()


class _Child(torch.nn.Module):
    def decode(self, x):
        if hasattr(self, "once"):
            delattr(self, "once")
            return x + 1
        return x + 2


def _fresh(cls):
    model = cls()
    if cls is _Dictionary:
        model.count = 0
    elif cls is _Buffer:
        model.register_buffer("count", torch.zeros((), dtype=torch.int32, device="cpu"), persistent=False)
    elif cls is _Child:
        model.once = torch.nn.Identity()
    return model


@pytest.mark.parametrize("cls", [_FirstWrite, _ClassDefault, _Dictionary, _Buffer, _Child])
def test_two_first_calls_do_not_reproduce_consecutive_units(cls):
    local, front, back = (_fresh(cls) for _ in range(3))
    assert [local.decode(10), local.decode(20)] == [11, 22]
    assert [front.decode(10), back.decode(20)] == [11, 21]

    # Ask about a pristine model. No observation of a previous call can
    # help the driver decide whether to send the second unit.
    with pytest.raises(NoCensus):
        census(SimpleNamespace(first_stage_model=_fresh(cls)))


class _InitializerLookup(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.count = 0

    def decode(self, x):
        getattr(self, "__init__")()  # noqa: B009 - the indirect reference is the subject of the test
        return x


def test_a_literal_initializer_lookup_is_not_an_inactive_definition():
    model = _InitializerLookup()
    model.count = 7
    with pytest.raises(NoCensus):
        census(SimpleNamespace(first_stage_model=model))
    assert model.count == 7


class _Operation:
    count = 0

    @classmethod
    def apply(cls, x):
        cls.count += 1
        return x + cls.count


def _attention(x):
    def run():
        return _Operation.apply(x)

    return run()


def test_a_nested_class_callback_cannot_advance_attention_state():
    assert own_digest(_attention) is None
    assert _Operation.count == 0


class _Counts(torch.nn.Module):
    """One plain item of a settings list, at an index the code works out, as ComfyUI's MiniMax H3 encoder reads it."""

    def __init__(self, counts):
        super().__init__()
        self.counts = counts

    def decode(self, x):
        for level in range(2):
            x = x + self.counts[level]
        return x


class _Counter(_Counts):
    def decode(self, x):
        for level in range(2):
            self.counts[level] += 1
        return x + self.counts[0]


class _Handed(_Counts):
    def decode(self, x):
        return sorted(self.counts)[0] + x


def test_a_plain_item_of_a_settings_list_may_be_read_at_any_index():
    def read(counts, cls=_Counts):
        return census(SimpleNamespace(first_stage_model=cls(counts)))

    assert read([2, 3]) == read([2, 3]) != read([2, 4])
    for counts, cls in (([[2], [3]], _Counts), ([2, 3], _Counter), ([2, 3], _Handed)):
        with pytest.raises(NoCensus):
            read(counts, cls)


def test_a_price_function_may_hold_its_own_vae_and_no_other():
    def priced(held=None):
        vae = SimpleNamespace(first_stage_model=_Counts([2, 3]), ratio=16)
        owner = held or vae
        vae.memory_used_decode = lambda shape, dtype: shape[2] * owner.ratio
        return vae

    assert census(priced()) == census(priced())
    with pytest.raises(NoCensus, match="captures an input"):
        census(priced(held=priced()))
