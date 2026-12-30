"""Imports by name need not identify the namespace a live decoder reads."""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_census as code
from dgx_monarch import vae_decode_env as env
from dgx_monarch import vae_decode_remote as remote
from dgx_monarch.actor import vae_decode as actor
from dgx_monarch.vae_decode_protocol import with_input
from vae_decode_wire_helpers import destination, environment, evidence


def _load():
    module = ModuleType("frames.layer")
    module.Module = torch.nn.Module
    exec(compile("""
def stock(x):
    return x * 2

def selected(x):
    return x * 3

def alternate(x):
    return x * 4

optimized_attention = stock

def apply(x):
    return optimized_attention(x)

class Model(Module):
    def decode(self, x):
        return apply(x)
""", "layer.py", "exec"), vars(module))  # noqa: S102 - fixed test source
    return module


def _side(retained, choice, *, qualified=False):
    published = _load()
    live = _load() if retained else published
    live.optimized_attention = vars(live)[choice]
    if qualified:
        published.source = live
        exec("def apply(x): return source.optimized_attention(x)", vars(published))  # noqa: S102 - fixed test source
    if retained == "helper":
        published.apply = live.apply
    owner = live if retained == "class" else published
    vae = SimpleNamespace(first_stage_model=owner.Model(), device=torch.device("cpu"), vae_dtype=torch.float32,
                          memory_used_decode=lambda *_: 1)
    return SimpleNamespace(vae=vae, published=published, live=live)


def _activate(monkeypatch, side):
    monkeypatch.setitem(sys.modules, side.published.__name__, side.published)


@pytest.mark.parametrize("retained", ["class", "helper", "module"])
def test_the_driver_must_describe_the_choice_its_method_reads(monkeypatch, retained):
    monkeypatch.setattr(env, "_registry", dict)
    driver = _side(retained, "selected", qualified=retained == "module")
    _activate(monkeypatch, driver)
    model = driver.vae.first_stage_model
    assert model.decode(3) == 9 and driver.published.optimized_attention(3) == 6
    try:
        code.census(driver.vae)
        bindings = env.attention_bindings(model)
    except (code.NoCensus, env.Decline):
        return
    actual = code.attention_digest(driver.live.optimized_attention)
    assert actual and any(item["code"] == actual for item in bindings.values())


@pytest.mark.parametrize("retained", ["class", "helper", "module"])
@pytest.mark.parametrize("stale", ["neither", "driver", "worker", "both"])
def test_a_worker_uses_the_real_driver_binding_or_declines(monkeypatch, retained, stale):
    from vae_decode_witness import worker_example

    monkeypatch.setattr(env, "_registry", dict)
    comfy = ModuleType("comfy")
    comfy.model_management = ModuleType("comfy.model_management")
    comfy.model_management.raise_non_oom = lambda _exc: None  # the unit replaces it while it decodes
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", comfy.model_management)
    driver = _side(retained if stale in ("driver", "both") else None, "stock" if stale == "worker" else "selected",
                   qualified=retained == "module")
    worker = _side(retained if stale in ("worker", "both") else None, "alternate" if stale in ("worker", "both")
                   else "stock", qualified=retained == "module")
    latent = torch.tensor([3.0])
    _activate(monkeypatch, driver)
    expected = driver.vae.first_stage_model.decode(latent)
    try:
        census = code.census(driver.vae)
        bindings = env.attention_bindings(driver.vae.first_stage_model)
    except (code.NoCensus, env.Decline):
        assert stale in ("driver", "both")
        return
    sent = environment(comfy="a" * 12, attention=bindings)
    request = with_input({**remote.request_base("multidim", evidence()["vae"], sent, torch.float32),
                          **destination(), "census": census, "unit": 0}, latent)
    _activate(monkeypatch, worker)
    before = worker.vae.first_stage_model.decode(latent)
    assert not torch.equal(before, expected)
    original = worker.live.optimized_attention
    published = worker.published.optimized_attention
    held = SimpleNamespace(vae=worker.vae, env=environment(comfy="a" * 12), load_s=0)
    seen = []
    run = actor._run_unit

    def observe(model, spec, x):
        seen.append(worker.live.optimized_attention)
        return run(model, spec, x)

    monkeypatch.setattr(actor, "_run_unit", observe)
    monkeypatch.setattr(actor, "_resident", lambda *_: (held, False))
    monkeypatch.setattr(actor, "_available_bytes", lambda: 1 << 40)
    monkeypatch.setattr(actor, "_host", lambda: "test")
    rank = SimpleNamespace(rank=1, world=2, _setup_key=("ready",))
    worker_example(monkeypatch, rank, worker.vae, request)
    reply = actor.run(rank, request)
    accept = remote.acceptor(torch.float32, lambda _: (1,), census=code.digest(census), **destination())
    assert worker.live.optimized_attention is original and worker.published.optimized_attention is published
    if accept(reply, 0):
        assert stale != "neither" and reply["ok"] is False and not seen, reply
    else:
        assert torch.equal(reply["output"], expected), reply
        assert len(seen) == 1 and torch.equal(seen[0](latent), expected)


@pytest.mark.parametrize("retained", ["class", "helper", "module"])
def test_a_shared_function_is_not_a_shared_binding(monkeypatch, retained):
    worker = _side(retained, "stock", qualified=retained == "module")
    _activate(monkeypatch, worker)
    worker.live.optimized_attention = worker.published.optimized_attention
    model = worker.vae.first_stage_model
    assert model.decode(3) == 6
    with pytest.raises(code.NoCensus, match="attention"):
        code.census(worker.vae)
    # Updating the published name would leave this method on its previous choice.
    worker.published.optimized_attention = worker.published.alternate
    assert worker.published.optimized_attention(3) == 12 and model.decode(3) == 6
