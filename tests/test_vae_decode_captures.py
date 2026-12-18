"""The same attention registry key can carry different state on two hosts."""
from __future__ import annotations

import functools
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_census as code
from dgx_monarch import vae_decode_env as env
from dgx_monarch import vae_decode_remote as remote
from dgx_monarch.actor import vae_decode as actor
from test_vae_decode_split_comfy import comfy as comfy
from vae_decode_wire_helpers import destination, environment, evidence


class _Decoder(torch.nn.Module):
    def decode(self, x):
        return self.optimized_attention(x, x, x)


def _gain(state):
    return state[0] if type(state) is tuple else state.gain


class _Scale:
    def __init__(self, state):
        self.config = {"scale": [state]}

    def apply(self, x):
        return x * _gain(self.config["scale"][0])


def _apply(state, x):
    return x * _gain(state)


def _operation(path, state):
    def closed(q, k, v):
        return v * _gain(state)

    def default(q, k, v, cfg=state):
        return v * _gain(cfg)

    def keyword(q, k, v, *, cfg=state):
        return v * _gain(cfg)

    call = _Scale(state).apply if path == "bound" else functools.partial(_apply, state)

    def wrapped(q, k, v):
        return call(v)

    return {"closure": closed, "default": default, "keyword": keyword}.get(path, wrapped)


_PATHS = ["closure", "default", "keyword", "bound", "partial"]


@pytest.mark.parametrize("path", _PATHS)
def test_ordinary_arguments_and_closures_compare_by_value(path):
    first = _operation(path, (2,))
    same = _operation(path, (2,))
    other = _operation(path, (3,))
    assert first(0, 0, 3) == same(0, 0, 3) == 6 and other(0, 0, 3) == 9
    proof = code.attention_digest(first)
    assert proof and proof == code.attention_digest(same) != code.attention_digest(other)


@pytest.mark.parametrize("path", _PATHS)
def test_opaque_state_cannot_compare_equal_by_type(path):
    first = _operation(path, SimpleNamespace(gain=2))
    other = _operation(path, SimpleNamespace(gain=3))
    assert first(0, 0, 3) == 6 and other(0, 0, 3) == 9
    assert code.attention_digest(first) is None
    assert code.attention_digest(other) is None


def test_proving_a_bound_method_cannot_invoke_its_owners_descriptor():
    class Owner:
        @property
        def __dict__(self):
            pytest.fail("proof ran __dict__")

        def scale(self, v):
            return v * 2

    scale = Owner().scale

    def attention(q, k, v):
        return scale(v)

    assert code.attention_digest(attention) is None


def test_opaque_closures_cannot_run_protocol_methods():
    class Dynamic:
        def __getattribute__(self, name):
            pytest.fail(f"proof read {name}")

        def __repr__(self):
            pytest.fail("proof formatted the object")

    assert code.attention_digest(_operation("closure", Dynamic())) is None


def test_an_h3_frame_slice_is_part_of_the_proof():
    def select(frames):
        def clipped(x, index=frames):
            return x[index]

        return clipped

    full = code.attention_digest(select(slice(None)))
    assert full and full == code.attention_digest(select(slice(None)))
    assert full != code.attention_digest(select(slice(1, None)))


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("opaque", [False, True])
@pytest.mark.parametrize("same", [False, True])
def test_a_registered_operation_must_prove_its_captures(comfy, monkeypatch, path, opaque, same):
    from comfy.ldm.modules import attention

    from vae_decode_witness import worker_example

    def side(gain):
        monkeypatch.setattr(attention, "REGISTERED_ATTENTION_FUNCTIONS", {})
        fn = _operation(path, SimpleNamespace(gain=gain) if opaque else (gain,))
        attention.register_attention_function("scaled", fn)
        model = _Decoder()
        model.optimized_attention = attention.get_attention_function("scaled")
        return SimpleNamespace(first_stage_model=model, device=torch.device("cpu"), vae_dtype=torch.float32,
                               memory_used_decode=lambda *_: 1)

    driver = side(2)
    sent = environment(attention=env.attention_bindings(driver.first_stage_model))
    binding, = sent["attention"].values()
    assert binding["registry"] == "scaled"
    base = remote.request_base("multidim", evidence()["vae"], sent, torch.float32)
    base["census"] = code.census(driver)
    other = side(2 if same else 3)
    latent = torch.tensor([3.0])
    expected = driver.first_stage_model.decode(latent)
    assert expected.item() == 6
    assert other.first_stage_model.decode(latent).item() == (6 if same else 9)
    assert base["census"] == code.census(other)
    held = SimpleNamespace(vae=other, env=environment(), load_s=0)
    monkeypatch.setattr(actor, "_resident", lambda *_: (held, False))
    monkeypatch.setattr(actor, "_available_bytes", lambda: 1 << 40)
    monkeypatch.setattr(actor, "_host", lambda: "test")
    worker = SimpleNamespace(rank=1, world=2, _setup_key=("ready",))
    request = {**base, **destination(), "unit": 0, "input": latent}
    if same and not opaque:
        worker_example(monkeypatch, worker, other, request)
    reply = actor.run(worker, request)
    accept = remote.acceptor(torch.float32, lambda _: (1,), census=code.digest(base["census"]), **destination())
    if same and not opaque:
        assert accept(reply, 0) is None, reply
        assert torch.equal(reply["output"], expected)
    else:
        assert accept(reply, 0) is not None, reply
        assert reply["ok"] is False and "attention" in reply["reason"]
        if opaque:
            assert binding["code"] is None
