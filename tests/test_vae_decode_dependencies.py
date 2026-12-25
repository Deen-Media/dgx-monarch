"""The math a decoder or its selected attention imports from another module."""
from __future__ import annotations

import argparse
import sys
import types

import pytest
import torch

from dgx_monarch import vae_decode_census as code
from dgx_monarch import vae_decode_env as env
from vae_attention_helpers import own_digest
from vae_decode_witness import stand_ins as stand_ins


def _module(name, source, **bindings):
    """Give each model a separate namespace, even when the module name agrees."""
    module = types.ModuleType("video." + name)
    vars(module).update(bindings)
    exec(compile(source, name + ".py", "exec"), vars(module))  # noqa: S102 - fixed test code
    return module


_PATHS = {
    "direct": "return times(x)",
    "qualified": "return x * helper.factor",
    "chained": "return alias(x)",
    "table": "return choices['scale'][0](x)",
    "mutable": "return helper.config['scale'][0] * x",
    "local": "return sum(times(i) for i in (x,))",
}


def _model(monkeypatch, path, attention, factor):
    helper = _module("math", "def times(x): return factor * x", factor=factor, config={"scale": [factor]})
    bridge = _module("bridge", "def adjust(x): return math.times(x)", math=helper)
    body = _PATHS[path]
    layer = _module("decoder", f"""
def choice(x):
    {body}

class Decoder(Module):
    def decode(self, x):
        {"return self.optimized_attention(x)" if attention else body}
""", Module=torch.nn.Module, times=helper.times, alias=bridge.adjust, helper=helper, choices={"scale": [helper.times]})
    model = layer.Decoder()
    if attention:
        model.optimized_attention = layer.choice
    for module in (layer, bridge, helper):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return types.SimpleNamespace(first_stage_model=model, helper=helper, layer=layer)


def _proof(vae, attention):
    if attention:
        return own_digest(vae.first_stage_model.optimized_attention)
    return code.digest(code.census(vae))


@pytest.mark.parametrize("attention", [True, False])
@pytest.mark.parametrize("path", _PATHS)
def test_helper_data_is_read_in_the_function_that_uses_it(monkeypatch, attention, path):
    monkeypatch.setattr(env, "_registry", dict)
    driver = _model(monkeypatch, path, attention, 2)
    same = _model(monkeypatch, path, attention, 2)
    worker = _model(monkeypatch, path, attention, 3)
    # All three bindings have the same names. Only the last helper remains in sys.modules.
    expected = _proof(driver, attention)
    assert expected and _proof(same, attention) == expected
    assert driver.first_stage_model.decode(3) == same.first_stage_model.decode(3) == 6
    assert worker.first_stage_model.decode(3) == 9
    if attention:
        with pytest.raises(env.Decline, match="attention"):
            with env.adopted(worker.first_stage_model, {"attention": env.attention_bindings(driver.first_stage_model)}):
                pytest.fail("a different helper was accepted")
    assert _proof(worker, attention) != expected


@pytest.mark.parametrize("attention", [True, False])
def test_removing_a_helper_value_invalidates_the_proof(monkeypatch, attention):
    vae = _model(monkeypatch, "chained", attention, 2)
    before = _proof(vae, attention)
    del vae.helper.factor
    with pytest.raises(NameError):
        vae.first_stage_model.decode(1)
    assert before and _proof(vae, attention) != before


@pytest.mark.parametrize("attention", [True, False])
@pytest.mark.parametrize("kind", ["object", "callable", "table"])
def test_unreadable_math_cannot_compare_equal_by_type(monkeypatch, attention, kind):
    class Scale:
        def __init__(self, gain):
            self.gain = gain

        def __call__(self, x):
            return self.gain * x

        def __mul__(self, x):
            return self(x)

    def build(gain):
        scale = Scale(gain)
        vae = _model(monkeypatch, "table" if kind == "table" else "direct", attention, scale)
        if kind == "callable":
            vae.layer.times = scale
        if kind == "table":
            vae.layer.choices["scale"][0] = scale
        return vae

    driver, worker = build(2), build(3)
    assert driver.first_stage_model.decode(3) != worker.first_stage_model.decode(3)
    if attention:
        assert _proof(driver, True) is None
    else:
        with pytest.raises(code.NoCensus):
            _proof(driver, False)


@pytest.mark.parametrize("attention", [True, False])
def test_two_helpers_of_the_same_name_cannot_hide_a_difference(monkeypatch, attention):
    vae = _model(monkeypatch, "chained", attention, 2)
    other = _module("math", "def times(x): return factor * x", factor=2)
    bridge = _module("bridge", "def both(x): return first(x) - second(x)", first=vae.helper.times, second=other.times)
    vae.layer.alias = bridge.both
    before = _proof(vae, attention)
    assert before and vae.first_stage_model.decode(3) == 0
    other.factor = 3
    assert vae.first_stage_model.decode(3) == -3
    try:
        after = _proof(vae, attention)
    except code.NoCensus:
        return
    assert before != after


@pytest.mark.parametrize(("module", "consumer", "attribute"), [
    ("comfy.model_management", "processing_interrupted", "interrupt_processing_mutex"),
    ("comfy.model_management", "reset_cast_buffers", "current_loaded_models"),
    ("comfy.system_memory", "_cgroup_directories", "_cgroup_dirs"),
    ("comfy.system_memory", "_own_cgroup_dirs", "PROC_SELF_CGROUP"),
    ("comfy.system_memory", "_own_cgroup_dirs", "CGROUP_V1_MEMORY_ROOT"),
    ("comfy.system_memory", "_own_cgroup_dirs", "CGROUP_V2_ROOT"),
])
def test_bookkeeping_exceptions_apply_only_to_the_named_reads(stand_ins, module, consumer, attribute):
    def digest(owner, function, field, factor):
        helper = types.ModuleType(owner)
        vars(helper)[field] = factor
        exec(f"def {function}(x): return x * {field}", vars(helper))  # noqa: S102 - fixed parameters above
        fn = vars(helper)[function]
        return own_digest(fn), fn(3)

    # Even the exact name must be compared when it becomes a numeric setting.
    for owner, name, field in ((module, consumer, attribute), (module, consumer, attribute + "_gain"),
                               (module, "scale", attribute),
                               ("video.math", consumer, attribute)):
        first, a = digest(owner, name, field, 2)
        second, b = digest(owner, name, field, 3)
        assert a != b and first and second and first != second


def test_only_options_a_decoder_reads_contribute_to_the_proof():
    options = argparse.Namespace(dont_upcast_attention=False, unrelated="first")
    module = _module("math", "def scale(x): return x if args.dont_upcast_attention else 2 * x", args=options)
    expected = own_digest(module.scale)
    assert expected and module.scale(3) == 6
    options.unrelated = "second"
    assert own_digest(module.scale) == expected
    options.dont_upcast_attention = True
    assert module.scale(3) == 3 and own_digest(module.scale) != expected
