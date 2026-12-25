"""Registered decoder classes may supply state through several Python lookup paths."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_census as code
from dgx_monarch.actor import vae_decode
from test_vae_decode_worker import _held, _request, _worker
from test_vae_decode_worker import comfy_stub as comfy_stub


def _side(lookup, path, gain):
    class Base(torch.nn.Module):
        def forward(self, x):
            return x * _value(__class__.gain, path)

    class Scale(Base):
        def forward(self, x):
            if lookup == "base":
                return super().forward(x)
            if lookup == "cell":
                factor = __class__.gain
            elif lookup == "self":
                factor = self.gain
            else:
                factor = type(self).gain
            return x * _value(factor, path)

    class Model(torch.nn.Module):
        def decode(self, x):
            return self.scale(x)

    owner = Base if lookup == "base" else Scale
    owner.gain = {"value": gain} if path == "mapping" else (
        SimpleNamespace(value=gain) if path == "opaque" else gain
    )
    held = _held()
    model = held.vae.first_stage_model = Model()
    model.add_module("scale", Scale())
    assert model._modules["scale"] is model.scale
    return held


def _value(factor, path):
    if path == "mapping":
        return factor["value"]
    if path == "opaque":
        return factor.value
    return factor


@pytest.mark.parametrize("lookup", ("cell", "self", "type", "base"))
@pytest.mark.parametrize("path", ("scalar", "mapping", "opaque"))
@pytest.mark.parametrize("changed", (False, True))
@pytest.mark.parametrize("gate", ("driver", "actor"))
def test_registered_owner_settings(comfy_stub, monkeypatch, lookup, path, changed, gate):
    from vae_decode_witness import worker_example

    driver = _side(lookup, path, 2)
    worker = _side(lookup, path, 3 if changed else 2)
    x = torch.full((1, 4, 2, 5, 5), 3, dtype=torch.bfloat16)
    expected = driver.vae.first_stage_model.decode(x)
    actual = worker.vae.first_stage_model.decode(x)
    assert expected.unique().item() == 6
    assert actual.unique().item() == (9 if changed else 6)
    if gate == "driver":
        sent, reason = code.for_driver(driver.vae, lambda msg: None)
        if path == "opaque":
            assert sent is None and reason
        else:
            assert sent and not reason
            assert bool(code.differences(sent, code.census(worker.vae))) == changed
        return

    # For an unreadable receiver, supply an independently readable driver's
    # census so the Worker must still reject the opaque state itself.
    if path == "opaque" and code.for_driver(driver.vae, lambda msg: None)[0] is None:
        driver = _side(lookup, "scalar", 2)
    if path == "opaque" or changed:
        monkeypatch.setattr(vae_decode, "_decode", lambda *args: pytest.fail("unexpected compute"))
    monkeypatch.setattr(vae_decode, "_resident", lambda worker_arg, spec: (worker, False))
    request = _request(model=driver.vae, input=x)
    rank = _worker()
    if not changed and path != "opaque":
        worker_example(monkeypatch, rank, worker.vae, request)
    reply = vae_decode.run(rank, request)
    if path == "opaque" or changed:
        assert "output" not in reply
    if path == "opaque":
        assert reply["census"] == ""
        assert not reply["ok"] and "cannot be held" in reply["reason"]
    elif changed:
        assert reply["census"] != code.digest(request["census"])
        assert not reply["ok"] and "code differs" in reply["reason"]
    else:
        assert reply["ok"] and reply["census"] == code.digest(request["census"])
        assert torch.equal(reply["output"], expected.float())


@pytest.mark.parametrize("left,right", [(2, 3), (3, 2)])
@pytest.mark.parametrize("conflict", ("same-name", "shared"))
def test_registered_owner_conflicts_and_aliases_decline(conflict, left, right):
    driver = _side("cell", "mapping", left).vae
    other = _side("cell", "mapping", right).vae
    first = driver.first_stage_model.scale
    second = other.first_stage_model.scale
    if conflict == "shared":
        type(first).alias = type(first).gain
    else:
        driver.first_stage_model.add_module("second", second)
    expected = "shared or cyclic" if conflict == "shared" else "conflicting settings"
    with pytest.raises(code.NoCensus, match=expected):
        code.census(driver)


def test_repeated_owner_and_distinct_matching_owners_agree():
    a, b = (_side("cell", "mapping", 2).vae for _ in range(2))
    a.first_stage_model.add_module("second", type(a.first_stage_model.scale)())
    b.first_stage_model.add_module("second", _side("cell", "mapping", 2).vae.first_stage_model.scale)
    assert not code.differences(code.census(a), code.census(b))
