"""CPU-only checks for the code and values used to decode one unit."""

from __future__ import annotations

import functools
import sys
import types

import pytest
import torch

from dgx_monarch import vae_decode_census as code
from dgx_monarch import vae_decode_env as env

# Each process has its own namespace. Only the active one is importable.
_SOURCE = """
import torch

GAIN = 2
def helper(x):
    return x * GAIN

def attend(x):
    return helper(x)

def alternate(x):
    return x * 3

def activate(x):
    return x + 1

class Operation:
    @staticmethod
    def apply(x):
        return x + 1

TABLE = {"choices": [("first", activate, Operation)], "gain": 2, "offsets": {1, 2}}

class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = 1.0
        self.scale = [2, (3, 4)]

    def forward(self, x):
        if hasattr(self, "optimized_attention"):
            return self.optimized_attention(x)
        return optimized_attention(x)

class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([Block(), Block()])
        self.activation = torch.nn.SiLU()

    def decode(self, x):
        for block in self.blocks:
            x = block(x)
        return x

    def table(self, x):
        _, fn, cls = TABLE["choices"][0]
        return cls.apply(fn(x)) * TABLE["gain"] + sum(TABLE["offsets"])

    def data(self, x):
        block = self.blocks[0]
        return x * block.scale[1][0] + block.eps

    def external(self, x):
        return self.activation(torch.cat([x.permute(0)]))

class Vae:
    def __init__(self):
        self.first_stage_model = Decoder()
"""


def _side(held=True):
    module = types.ModuleType("unit_decoder")
    exec(compile(_SOURCE, "unit_decoder.py", "exec"), vars(module))  # noqa: S102
    module.vae = module.Vae()
    module.model = module.vae.first_stage_model
    if held:
        for block in module.model.blocks:
            block.optimized_attention = module.attend
    else:
        module.optimized_attention = module.attend
    return module


def _wrap(fn):
    @functools.wraps(fn)
    def changed(x):
        return fn(x) + 1
    # As the decoder's own module would define it: one of another package ends the comparison.
    own = types.FunctionType(changed.__code__, fn.__globals__, fn.__name__, None, changed.__closure__)
    return functools.update_wrapper(own, fn)


@pytest.fixture
def activate(monkeypatch):
    registry = {}
    monkeypatch.setattr(env, "_registry", lambda: dict(registry))

    def activate(side):
        monkeypatch.setitem(sys.modules, side.__name__, side)
        registry.clear()
        registry.update(alternate=side.alternate)
        return {"attention": env.attention_bindings(side.model)}

    return activate


def _output(side):
    return side.model.decode(torch.tensor([1.0])).numpy().tobytes()


@pytest.mark.parametrize("change", ["global", "shared", "first", "helper", "gain", "body", "site"])
def test_changed_attention_cannot_supply_a_unit(activate, change):
    driver, worker = _side(change != "global"), _side(change != "global")
    if change == "global":
        driver.optimized_attention = _wrap(driver.attend)
    elif change == "shared":
        shared = _wrap(driver.attend)
        for block in driver.model.blocks:
            block.optimized_attention = shared
    elif change == "first":
        driver.model.blocks[0].optimized_attention = _wrap(driver.attend)
    elif change == "helper":
        driver.helper = _wrap(driver.helper)
    elif change == "gain":
        driver.GAIN = 3
    elif change == "body":
        driver.attend.__code__ = driver.alternate.__code__
    else:
        del worker.model.blocks[0].optimized_attention
        worker.optimized_attention = worker.alternate
    sent = activate(driver)
    expected = _output(driver)
    activate(worker)
    assert expected != _output(worker)
    with pytest.raises(env.Decline, match="attention"):
        with env.adopted(worker.model, sent):
            assert _output(worker) == expected, "the Worker supplied different bytes"


@pytest.mark.parametrize("held", [False, True])
def test_the_drivers_registered_choice_runs_then_the_worker_restores_its_own(activate, held):
    driver, worker = _side(held), _side(held)
    if held:
        for block in driver.model.blocks:
            block.optimized_attention = driver.alternate
    else:
        driver.optimized_attention = driver.alternate
    sent = activate(driver)
    expected = _output(driver)
    activate(worker)
    original = _output(worker)
    assert original != expected
    with env.adopted(worker.model, sent):
        assert _output(worker) == expected
    assert _output(worker) == original


def test_separate_wrappers_with_the_same_code_can_supply_a_unit(activate):
    driver, worker = _side(), _side()
    for side in (driver, worker):
        stock = side.attend
        side.attend = _wrap(stock)
        for block in side.model.blocks:
            block.optimized_attention = _wrap(stock)
    sent = activate(driver)
    expected = _output(driver)
    activate(worker)
    with env.adopted(worker.model, sent):
        assert _output(worker) == expected


def test_a_name_without_an_attention_proof_is_insufficient(activate):
    worker = _side(False)
    activate(worker)
    old = {"global:unit_decoder": {"name": "unit_decoder.attend", "registry": None}}
    with pytest.raises(env.Decline, match="attention"):
        with env.adopted(worker.model, {"attention": old}):
            pass


def test_a_callable_with_hidden_state_is_not_proved_by_its_type(activate):
    class Kernel:
        def __init__(self, gain):
            self.gain = gain

        def __call__(self, x):
            return x * self.gain

    driver, worker = _side(False), _side(False)
    for side, gain in ((driver, 2), (worker, 3)):
        side.alternate = side.optimized_attention = Kernel(gain)
    sent = activate(driver)
    activate(worker)
    assert _output(driver) != _output(worker)
    with pytest.raises(env.Decline, match="attention"):
        with env.adopted(worker.model, sent):
            pass


@pytest.mark.parametrize("change", ["entry", "function", "class", "gain", "offsets"])
def test_a_nested_table_that_changes_a_unit_changes_the_census(change):
    driver, worker = _side(), _side()
    if change == "entry":
        driver.TABLE["choices"][0] = ("first", _wrap(driver.activate), driver.Operation)
    elif change == "function":
        driver.activate.__code__ = driver.alternate.__code__
    elif change == "class":
        driver.Operation.apply = staticmethod(driver.alternate)
    elif change == "gain":
        driver.TABLE["gain"] += 1
    else:
        driver.TABLE["offsets"].add(4)
    assert driver.model.table(1) != worker.model.table(1)
    assert code.differences(code.census(driver.vae), code.census(worker.vae))


@pytest.mark.parametrize("cycle", [True, False])
def test_unbounded_tables_decline_without_recursing_forever(cycle):
    side = _side()
    tail = side.TABLE
    for _ in range(1 if cycle else 100):
        tail["next"] = {}
        tail = tail["next"]
    if cycle:
        tail["again"] = side.TABLE
    with pytest.raises(code.NoCensus):
        code.census(side.vae)


@pytest.mark.parametrize("change", ["eps", "scale"])
def test_decoder_data_that_changes_a_unit_changes_the_census(change):
    driver, worker = _side(), _side()
    block = driver.model.blocks[0]
    if change == "eps":
        block.eps += 1
    else:
        block.scale[1] = (4, 4)
    assert driver.model.data(1) != worker.model.data(1)
    assert code.differences(code.census(driver.vae), code.census(worker.vae))


@pytest.mark.parametrize(("owner", "name"), [
    (torch, "cat"), (torch.Tensor, "permute"), (torch.nn.SiLU, "forward"), (torch.nn.functional, "silu"),
])
def test_a_python_wrapper_on_a_torch_binding_ends_the_comparison(monkeypatch, owner, name):
    side = _side()
    x = torch.tensor([1.0])
    assert code.census(side.vae)
    expected = side.model.external(x)
    original = getattr(owner, name)

    @functools.wraps(original)
    def changed(*args, **kwargs):
        return original(*args, **kwargs) + 1

    with monkeypatch.context() as patch:
        patch.setattr(owner, name, changed)
        actual = side.model.external(x)
        with pytest.raises(code.NoCensus, match="a function from outside ComfyUI and torch"):
            code.census(side.vae)
    assert not torch.equal(actual, expected)


@pytest.mark.parametrize("source", ["closure", "default", "class", "receiver"])
def test_data_reached_indirectly_can_change_the_decoded_result(source):
    class Adjustment:
        def __init__(self):
            self.bias = 1

        def apply(self, x):
            return x + self.bias

    settings = {"offset": [1]}
    adjustment = Adjustment()
    defaults = {"gain": 2}

    class Decoder(torch.nn.Module):
        gain = 2

        def decode(self, x, options=defaults):
            return self.gain * x + settings["offset"][0] + options["gain"] + self.operation(x)

    model = Decoder()
    model.operation = adjustment.apply
    vae = types.SimpleNamespace(first_stage_model=model)
    before = code.census(vae)
    expected = model.decode(1)
    if source == "closure":
        settings["offset"][0] += 1
    elif source == "default":
        Decoder.decode.__defaults__[0]["gain"] += 1
    elif source == "class":
        Decoder.gain += 1
    else:
        adjustment.bias += 1
    assert model.decode(1) == expected + 1
    assert code.differences(before, code.census(vae))


def test_einops_versions_must_match():
    assert env.mismatches({"comfy": "a" * 12, "einops": "1.0"}, {"comfy": "a" * 12, "einops": "2.0"}) == [
        "einops '2.0' differs from the driver's '1.0'"]
