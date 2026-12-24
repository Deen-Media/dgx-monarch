"""The actual class used by a decoder or registered Python operation matters."""
from __future__ import annotations

from types import ModuleType, SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_census as code
from dgx_monarch import vae_decode_env as env
from test_vae_decode_split_comfy import comfy as comfy
from vae_attention_helpers import own_digest
from vae_decode_witness import stand_ins as stand_ins


def _namespace(name, source, **bindings):
    module = ModuleType(name)
    vars(module).update(bindings)
    exec(compile(source, "operation.py", "exec"), vars(module))  # noqa: S102 - fixed test sources
    return module


def _choice(gain, *, owner="video", opaque=False, changed=False):
    module = _namespace(owner + ".scale", f"""
class Choice:
    @classmethod
    def apply(cls, x):
        return x * cls.gain{".value" if opaque else ""}{" + 1" if changed else ""}
""")
    module.Choice.gain = SimpleNamespace(value=gain) if opaque else gain
    return module.Choice


def _capture(cls):
    def scale(x):
        return cls.gain * x

    return scale


def _receiver(gain):
    class Receiver:
        def helper(self, x):
            return x * gain

        def apply(self, x):
            return self.helper(x)

    call = Receiver().apply

    def wrapped(x):
        return call(x)

    return wrapped


def _operation(path, gain, module="video.math"):
    owner = "other" if path == "external" else module.partition(".")[0]
    second = _choice(gain, owner=owner, opaque=path == "opaque")
    if path == "capture":
        return _capture(second)
    if path == "receiver":
        return _receiver(gain)
    if path == "implementation":
        second = _choice(2, owner=owner, changed=gain != 2)
    first = _choice(2, owner=owner)
    expressions = {
        "default": "def apply(x, cls=second): return cls.gain * x",
        "global": "def apply(x): return second.apply(x)",
        "table": "def apply(x): return table[1].apply(x)",
        "pair": "def apply(x): return first.apply(x) - second.apply(x)",
        "pair_table": "def apply(x): return table[0].apply(x) - table[1].apply(x)",
    }
    source = expressions.get(path, expressions["pair"] if path == "implementation" else expressions["global"])
    return _namespace(module, source, first=first, second=second,
                      table=[first if path == "pair_table" else None, second]).apply


_PATHS = ["capture", "default", "global", "table", "pair", "pair_table", "implementation", "external",
          "opaque", "receiver"]


@pytest.mark.parametrize("path", _PATHS)
def test_class_contributions_cannot_hide_a_changed_result(path):
    def side(gain):
        layer = _namespace("video.decoder", """
class Decoder(Module):
    def decode(self, x):
        return apply(x)
""", Module=torch.nn.Module, apply=_operation(path, gain))
        return SimpleNamespace(first_stage_model=layer.Decoder())

    def proof(vae):
        try:
            return code.digest(code.census(vae))
        except code.NoCensus:
            return None

    driver, same, other = side(2), side(2), side(3)
    expected = driver.first_stage_model.decode(3)
    assert same.first_stage_model.decode(3) == expected != other.first_stage_model.decode(3)
    before = proof(driver)
    assert proof(same) == before
    if path in ("global", "table"):
        assert before
    if path in ("capture", "default", "opaque", "external"):
        assert before is None
    if before:
        assert proof(other) != before


@pytest.mark.usefixtures("stand_ins")
@pytest.mark.parametrize("module", ["comfy.ldm.modules.scaled", "video.math"])
@pytest.mark.parametrize("path", _PATHS)
def test_registered_attention_uses_the_class_behind_the_key(comfy, monkeypatch, path, module):
    from comfy.ldm.modules import attention

    def install(gain):
        monkeypatch.setattr(attention, "REGISTERED_ATTENTION_FUNCTIONS", {})
        attention.register_attention_function("scale", _operation(path, gain, module))
        model = torch.nn.Module()
        model.optimized_attention = attention.get_attention_function("scale")
        return model

    driver = install(2)
    sent = env.attention_bindings(driver)
    binding, = sent.values()
    assert binding["registry"] == "scale"
    same = install(2)
    assert same.optimized_attention(3) == driver.optimized_attention(3)
    # Only ComfyUI's and this package's attention is compared. Another package's function can read a
    # setting no comparison sees, so equal code there proves nothing and the driver sends no digest.
    if module.startswith("video."):
        assert binding["code"] is None
    elif path in ("global", "table"):
        with env.adopted(same, {"attention": sent}):
            assert same.optimized_attention(3) == driver.optimized_attention(3)
    other = install(3)
    assert other.optimized_attention(3) != driver.optimized_attention(3)
    with pytest.raises(env.Decline, match="attention"):
        with env.adopted(other, {"attention": sent}):
            assert other.optimized_attention(3) == driver.optimized_attention(3)


@pytest.mark.parametrize("path", ["capture", "global", "table"])
def test_class_inspection_cannot_call_a_metaclass_or_descriptor(path):
    class Meta(type):
        def fail(cls, *args):
            pytest.fail("the proof invoked a metaclass hook")

        __getattribute__ = __eq__ = __hash__ = fail

    class Descriptor:
        def __get__(self, instance, owner=None):
            pytest.fail("the proof read a descriptor")

    class Choice(metaclass=Meta):
        gain = Descriptor()

    if path == "capture":
        fn = _capture(Choice)
    else:
        target = "classes[0]" if path == "table" else "choice"
        fn = _namespace("video.math", f"def apply(x): return {target}.gain * x", choice=Choice, classes=[Choice]).apply
    assert own_digest(fn) is None


@pytest.mark.parametrize("path", ["capture", "global"])
def test_unreadable_class_metadata_never_gets_formatted(path):
    class Tag:
        def fail(self, *args):
            pytest.fail("the proof formatted or compared class metadata")

        __str__ = __format__ = __repr__ = __hash__ = __eq__ = fail

    class Choice:
        gain = 2

    Choice.__module__ = Tag()
    fn = _capture(Choice) if path == "capture" else _namespace(
        "video.math", "def apply(x): return choice.gain * x", choice=Choice).apply
    assert own_digest(fn) is None


@pytest.mark.parametrize("kind", ["descriptor", "oversize", "recursive"])
def test_ordinary_classes_cannot_hide_an_unreadable_setting(kind):
    class Setting:
        def __get__(self, instance, owner=None):
            pytest.fail("a class descriptor ran while checking its value")

    choice = _choice(2)
    if kind == "descriptor":
        choice.gain = Setting()
    elif kind == "oversize":
        choice.gain = [1] * 65537
    else:
        choice.gain = []
        choice.gain.append(choice.gain)
    fn = _namespace("video.math", "def apply(x): return choice.gain * x", choice=choice).apply
    assert own_digest(fn) is None


@pytest.mark.parametrize("owner", ["vae", "model"])
def test_an_unverified_constructor_class_capture_stays_local(owner):
    class Block(torch.nn.Module):
        gain = 2

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = Block()

    class Leaf(torch.nn.Module):
        gain = 2

    class Vae:
        def __init__(self):
            self.first_stage_model = Leaf()

    if owner == "vae":
        vae = Vae()
        assert vae.first_stage_model.gain == 2
    else:
        vae = SimpleNamespace(first_stage_model=Model())
        assert vae.first_stage_model.layer.gain == 2
    with pytest.raises(code.NoCensus, match="captures"):
        code.census(vae)


def test_an_ordinary_method_can_use_its_own_class():
    module = _namespace("video.math", """
class Block(Module):
    gain = 2
    def decode(self, x):
        return __class__.gain * x
""", Module=torch.nn.Module)
    vae = SimpleNamespace(first_stage_model=module.Block())
    before = code.census(vae)
    assert vae.first_stage_model.decode(3) == 6
    module.Block.gain = 3
    assert vae.first_stage_model.decode(3) == 9
    assert code.differences(before, code.census(vae))


@pytest.mark.parametrize("real", [dict, tuple, map, zip, torch.Tensor])
def test_an_impostor_cannot_borrow_a_supported_class_name(real):
    def select(cls):
        def choose():
            return cls
        return choose

    assert own_digest(select(real))
    impostor = type(real.__name__, (), {"__module__": real.__module__, "__qualname__": real.__qualname__})
    assert own_digest(select(impostor)) is None


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("path", ["global", "table"])
@pytest.mark.parametrize("change", ["gain", "method", "opaque"])
def test_conflicts_decline_in_either_order(reverse, path, change):
    def build(first, second):
        left, right = (second, first) if reverse else (first, second)
        expression = "left.apply(x) - right.apply(x)" if path == "global" else "pair[0].apply(x) - pair[1].apply(x)"
        return _namespace("video.math", f"def apply(x): return {expression}",
                          left=left, right=right, pair=(left, right)).apply

    a, b = _choice(2), _choice(2)
    operation = build(a, b)
    assert operation(3) == 0 and own_digest(operation)
    if change == "gain":
        b.gain = 3
    elif change == "method":
        b = _choice(2, changed=True)
    else:
        b = _choice(3, opaque=True)
    conflict = build(a, b)
    assert conflict(3) != 0
    assert own_digest(conflict) is None


@pytest.mark.parametrize("owner", ["other.scale", "torch.nn.modules.module"])
def test_an_impostor_base_cannot_hide_an_inherited_setting(owner):
    parent = type("Module", (), {"__module__": owner, "gain": 3})
    child = type("Choice", (parent,), {"__module__": "video.scale"})
    fn = _namespace("video.math", "def apply(x): return child.gain * x", child=child).apply
    assert fn(3) == 9
    assert own_digest(fn) is None


@pytest.mark.parametrize("nested", [True, False])
def test_private_class_settings_are_not_interpreter_metadata(nested):
    cls = _choice(2)
    source = "def apply(x): return x * choice.__gain__" + ("[0]" if nested else "")
    fn = _namespace("video.math", source, choice=cls).apply
    cls.__gain__ = (2,) if nested else 2
    before = own_digest(fn)
    assert before and fn(3) == 6
    cls.__gain__ = (3,) if nested else 3
    assert fn(3) == 9 and own_digest(fn) != before


def test_the_order_of_inherited_settings_matters():
    left = type("Left", (), {"__module__": "video.scale", "gain": 2})
    right = type("Right", (), {"__module__": "video.scale", "gain": 3})

    def operation(bases):
        child = type("Choice", bases, {"__module__": "video.scale"})
        return _namespace("video.math", "def apply(x): return child.gain * x", child=child).apply

    first, second = operation((left, right)), operation((right, left))
    assert first(3) != second(3)
    before, after = own_digest(first), own_digest(second)
    assert before and after and before != after


def test_torch_module_ctor_call_accepts_python311_load_method_and_rejects_mid_chain():
    from types import SimpleNamespace

    import torch

    from dgx_monarch.vae_decode_classes import _ctor_local_instance_store, _is_torch_module_call

    def _ctor(self, left):
        self.left_parent = torch.nn.Module()
        self.left_parent.pick = left

    def _ins(opname, arg, argval, offset):
        return SimpleNamespace(opname=opname, arg=arg, argval=argval, offset=offset, is_jump_target=False)

    py311_ops = [
        _ins("LOAD_GLOBAL", 0, "torch", 0),
        _ins("LOAD_ATTR", 0, "nn", 2),
        _ins("LOAD_METHOD", 1, "Module", 4),
        _ins("PRECALL", 0, 0, 6),
        _ins("CALL", 0, 0, 8),
        _ins("LOAD_FAST", 0, "self", 10),
        _ins("STORE_ATTR", 2, "left_parent", 12),
        _ins("LOAD_FAST", 1, "left", 14),
        _ins("LOAD_FAST", 0, "self", 16),
        _ins("LOAD_ATTR", 2, "left_parent", 18),
        _ins("STORE_ATTR", 3, "pick", 20),
    ]
    assert _is_torch_module_call(_ctor, _ctor.__code__, py311_ops, 4) is True
    assert _ctor_local_instance_store(_ctor, _ctor.__code__, py311_ops, 10, "self", set(), set()) is True

    bad_mid = [
        _ins("LOAD_GLOBAL", 0, "torch", 0),
        _ins("LOAD_METHOD", 0, "nn", 2),
        _ins("LOAD_ATTR", 1, "Module", 4),
        _ins("PRECALL", 0, 0, 6),
        _ins("CALL", 0, 0, 8),
    ]
    assert _is_torch_module_call(_ctor, _ctor.__code__, bad_mid, 4) is False

    non_module = [
        _ins("LOAD_GLOBAL", 0, "torch", 0),
        _ins("LOAD_ATTR", 0, "nn", 2),
        _ins("LOAD_METHOD", 1, "Identity", 4),
        _ins("PRECALL", 0, 0, 6),
        _ins("CALL", 0, 0, 8),
    ]
    assert _is_torch_module_call(_ctor, _ctor.__code__, non_module, 4) is False
