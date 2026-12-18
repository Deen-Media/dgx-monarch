"""Distinctions in Python arguments visible to a numerical operation."""
from __future__ import annotations

import struct
import types

import pytest
import torch

from dgx_monarch import vae_decode_env as env
from dgx_monarch.vae_decode_census import attention_digest
from test_vae_decode_split_comfy import comfy as comfy


def _proof(*values):
    def operation():
        return values

    return attention_digest(operation)


@pytest.mark.parametrize(("left", "right"), [
    (0.0, -0.0), (complex(0.0, -0.0), complex(-0.0, 0.0)),
    (float("nan"), -float("nan")),
    (struct.unpack(">d", bytes.fromhex("7ff8000000000001"))[0],
     struct.unpack(">d", bytes.fromhex("7ff8000000000002"))[0]),
    ({1: "one"}, {True: "one"}), ({"x": 1, "y": 2}, {"y": 2, "x": 1}),
    ([1, 2], (1, 2)), (["a,b", "c"], ["a", "b,c"]), ([["x"]], ["x"]),
])
def test_inert_values_keep_their_representation(left, right):
    assert _proof(left) and _proof(right) and _proof(left) != _proof(right)


def test_shared_and_recursive_arguments_are_unverifiable():
    x = [1]
    assert _proof(x, [1])
    assert _proof(x, x) is None
    x.append(x)
    assert _proof(x) is None


def test_unordered_or_oversize_arguments_stay_local():
    for value in ({1}, frozenset({1}), "x" * (2 ** 20 + 1), [0] * 65537, 1 << 4097):
        assert _proof(value) is None


def test_only_the_unbound_tensor_descriptor_can_identify_the_operation():
    descriptor = torch.Tensor.permute
    assert type(descriptor) is types.MethodDescriptorType
    assert descriptor.__objclass__ is torch.Tensor.__base__
    assert vars(descriptor.__objclass__)["permute"] is descriptor
    assert _proof(descriptor)
    assert _proof(torch.ones(1).permute) is None
    assert _proof(list.append) is None


def test_subclasses_do_not_run_code_during_a_comparison():
    class Trap:
        def fail(self, *args):
            pytest.fail("a protocol method ran")

        __repr__ = __iter__ = items = __eq__ = __hash__ = fail

    class Number(Trap, int):
        pass

    class List(Trap, list):
        pass

    class Mapping(Trap, dict):
        pass

    for item in (Number(1), List([2]), Mapping(a=3)):
        assert _proof(item) is None


@pytest.mark.parametrize("wrapped", [False, True])
def test_a_class_method_carries_its_class_settings(comfy, monkeypatch, wrapped):
    from comfy.ldm.modules import attention

    def install(scale):
        class Choice:
            gain = scale

            @classmethod
            def apply(cls, x):
                return cls.gain * x

        call = Choice.apply

        def forward(x):
            return call(x)

        monkeypatch.setattr(attention, "REGISTERED_ATTENTION_FUNCTIONS", {})
        attention.register_attention_function("test", forward if wrapped else call)
        model = torch.nn.Module()
        model.optimized_attention = attention.get_attention_function("test")
        return model

    driver = install(2)
    sent = env.attention_bindings(driver)
    assert next(iter(sent.values()))["registry"] == "test"
    worker = install(3)
    assert driver.optimized_attention(3) == 6 and worker.optimized_attention(3) == 9
    with pytest.raises(env.Decline, match="attention"):
        with env.adopted(worker, {"attention": sent}):
            assert worker.optimized_attention(3) == driver.optimized_attention(3)
