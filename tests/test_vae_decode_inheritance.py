"""The same decoder classes can resolve different attributes in a different order."""
from __future__ import annotations

import pytest
import torch

from dgx_monarch import vae_decode_census as code
from dgx_monarch.actor import vae_decode
from test_vae_decode_worker import _held, _request, _worker
from test_vae_decode_worker import comfy_stub as comfy_stub


def _side(order, lookup="self"):
    class A:
        gain = 2

        def factor(self, x):
            return 2 * x

    class B:
        gain = 3

        def factor(self, x):
            return 3 * x

    bases = {"A": (A,), "B": (B,), "AB": (A, B), "BA": (B, A)}[order]

    class Scale(*bases, torch.nn.Module):
        def forward(self, x):
            if lookup == "method":
                return self.factor(x)
            if lookup == "super":
                return super().factor(x)
            if lookup == "type":
                return type(self).gain * x
            return self.gain * x

    class Model(torch.nn.Module):
        def decode(self, x):
            return self.scale(x)

    unit = _held()
    model = unit.vae.first_stage_model = Model()
    model.add_module("scale", Scale())
    assert model._modules["scale"] is model.scale
    assert type(model.scale).__bases__ == (*bases, torch.nn.Module)
    return unit


@pytest.mark.parametrize("left,right", [
    ("A", "A"), ("B", "B"), ("AB", "AB"), ("BA", "BA"), ("AB", "BA"), ("BA", "AB"),
])
@pytest.mark.parametrize("lookup", ["self", "type", "method", "super"])
@pytest.mark.parametrize("gate", ["driver", "actor"])
def test_resolution(left, right, lookup, gate, comfy_stub, monkeypatch):
    from vae_decode_witness import worker_example

    driver, consumer = _side(left, lookup), _side(right, lookup)
    x = torch.full((1, 4, 2, 5, 5), 3, dtype=torch.bfloat16)
    expected = driver.vae.first_stage_model.decode(x)
    observed = consumer.vae.first_stage_model.decode(x)
    assert expected.unique().item() == (6 if left.startswith("A") else 9)
    assert observed.unique().item() == (6 if right.startswith("A") else 9)
    sent, reason = code.for_driver(driver.vae, pytest.fail)
    assert sent and not reason
    if gate == "driver":
        differences = code.differences(sent, code.census(consumer.vae))
        if left != right:
            assert len(differences) == 1
            assert differences[0].startswith("bases ") and differences[0].endswith(".Scale")
        else:
            assert not differences
        return

    monkeypatch.setattr(vae_decode, "_resident", lambda worker_arg, spec: (consumer, False))
    request = _request(model=driver.vae, input=x)
    assert request["census"] == sent
    if left != right:
        monkeypatch.setattr(vae_decode, "_decode", lambda *args: pytest.fail("unexpected compute"))
    rank = _worker()
    if left == right:
        worker_example(monkeypatch, rank, consumer.vae, request)
    reply = vae_decode.run(rank, request)
    if left != right:
        assert not reply["ok"] and "code differs" in reply["reason"] and "bases " in reply["reason"]
        assert "output" not in reply and reply["census"] != code.digest(sent)
    else:
        assert reply["ok"] and reply["census"] == code.digest(sent)
        assert torch.equal(reply["output"], expected.float())


@pytest.mark.parametrize("order", ["AB", "BA"])
@pytest.mark.parametrize("change", ["order", "code", "data", "none"])
def test_repeated_child_names_need_one_definition_and_order(order, change):
    driver = _side(order).vae
    other = _side(order[::-1] if change == "order" else order).vae.first_stage_model.scale
    if change == "code":
        type(other).forward = lambda self, x: x + 1
    if change == "data":
        type(other).setting = {"gain": 4}
    driver.first_stage_model.add_module("second", other)
    if change == "none":
        assert code.census(driver)
    else:
        reason = {"order": "bases", "code": "definitions", "data": "settings"}[change]
        with pytest.raises(code.NoCensus, match="conflicting " + reason):
            code.census(driver)


def test_two_bases_with_the_same_label_are_ambiguous():
    vae = _side("AB").vae
    first, second, _ = type(vae.first_stage_model.scale).__bases__
    second.gain = first.gain
    second.factor = first.factor
    second.__qualname__ = first.__qualname__
    with pytest.raises(code.NoCensus, match="ambiguous"):
        code.census(vae)


def test_owner_metadata_is_verified_before_the_scope_uses_it():
    class Label:
        def fail(self, *args):
            pytest.fail("used unchecked class metadata")

        __str__ = __repr__ = __hash__ = __eq__ = fail

    vae = _side("A").vae
    type(vae.first_stage_model.scale).__module__ = Label()
    with pytest.raises(code.NoCensus, match="unreadable identity"):
        code.census(vae)


_SELECTED = None


@pytest.mark.parametrize("other", ["AB", "BA"])
def test_a_global_binding_and_a_registered_child_share_the_order_check(monkeypatch, other):
    class Reader(torch.nn.Module):
        def forward(self, x):
            return x * _SELECTED.gain

    vae = _side("AB").vae
    vae.first_stage_model.add_module("reader", Reader())
    second = type(_side(other).vae.first_stage_model.scale)
    monkeypatch.setitem(globals(), "_SELECTED", second)
    assert vae.first_stage_model.reader(3) == (6 if other == "AB" else 9)
    if other == "AB":
        assert code.census(vae)
    else:
        with pytest.raises(code.NoCensus, match="conflicting bases"):
            code.census(vae)


@pytest.mark.parametrize("real", [torch.nn.Linear, torch.nn.SiLU])
def test_a_decoder_base_cannot_assume_a_library_identity(real):
    vae = _side("A").vae
    parent = type(vae.first_stage_model.scale).__bases__[0]
    parent.__module__, parent.__qualname__ = real.__module__, real.__qualname__
    assert vae.first_stage_model.decode(3) == 6
    with pytest.raises(code.NoCensus, match="unverified"):
        code.census(vae)


def test_the_outer_vae_contributes_its_actual_base_order():
    class One:
        pass

    class Two:
        pass

    def entries(bases):
        class Wrapper(*bases):
            pass

        vae = Wrapper()
        vae.first_stage_model = _side("A").vae.first_stage_model
        return code.census(vae)

    assert entries((One, Two)) == entries((One, Two))
    differing = code.differences(entries((One, Two)), entries((Two, One)))
    assert len(differing) == 1 and differing[0].endswith(".Wrapper")


def test_the_order_comes_from_type_instead_of_a_metaclass_property():
    class Meta(type):
        @property
        def __mro__(cls):
            pytest.fail("read the custom metaclass property")

    class One:
        pass

    class Two:
        pass

    def entries(bases):
        class Layer(*bases, torch.nn.Module, metaclass=Meta):
            pass

        vae = _side("A").vae
        vae.first_stage_model.add_module("layer", Layer())
        return code.census(vae)

    assert entries((One, Two)) != entries((Two, One))
