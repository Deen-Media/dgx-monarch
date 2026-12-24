"""Proof of the installed child links and ordinary decoder options."""
from __future__ import annotations

import struct
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_census as code
from dgx_monarch import vae_decode_env as env


class _Multiply(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return x * self.scale


class _Decoder(torch.nn.Module):
    def __init__(self, path, left, right, later):
        super().__init__()
        self.path = path
        self.left, self.right = left, right
        chosen = right if later else left
        if path == "child":
            self.pick = chosen
        elif path == "shared":
            self.left_parent = torch.nn.Module()
            self.right_parent = torch.nn.Module()
            self.left_parent.pick = left
            self.right_parent.pick = chosen
        elif path == "mapping":
            self.config = {"scale": chosen.scale}
        elif path == "nested":
            self.config = ({"ops": [{"scale": chosen.scale}]},)
        elif path == "order":
            self.add_module("first" if later else "second", right if later else left)
            self.add_module("second" if later else "first", left if later else right)
        elif path == "missing":
            if later:
                self.register_module("nothing", None)
        elif path == "scalar":
            self.scale = chosen.scale

    def decode(self, x):
        if self.path == "child":
            return self.pick(x)
        if self.path == "shared":
            return self.right_parent.pick(x)
        if self.path == "mapping":
            return x * self.config["scale"]
        if self.path == "nested":
            return x * self.config[0]["ops"][0]["scale"]
        if self.path == "order":
            return tuple(self._modules.values())[2](x)
        if self.path == "missing":
            return x * (3 if "nothing" in self._modules else 2)
        return x * self.scale


class _VAE:
    pass


def _side(path, later):
    held = SimpleNamespace(vae=_VAE())
    held.vae.first_stage_model = _Decoder(path, _Multiply(2), _Multiply(3), later)
    return held


@pytest.mark.parametrize("path", ["child", "shared", "mapping", "nested", "order", "missing", "scalar"])
@pytest.mark.parametrize("driver_later", [False, True])
@pytest.mark.parametrize("changed", [False, True])
def test_the_decoder_graph_includes_aliases_and_settings(path, driver_later, changed):
    driver = _side(path, driver_later)
    worker = _side(path, driver_later != changed)
    x = torch.full((1, 4, 2, 5, 5), 3, dtype=torch.bfloat16)
    expected = driver.vae.first_stage_model.decode(x)
    actual = worker.vae.first_stage_model.decode(x)
    assert expected.unique().item() == (9 if driver_later else 6)
    assert torch.equal(expected, actual) != changed
    entries, reason = code.for_driver(driver.vae, pytest.fail)
    assert entries and not reason
    other = code.census(worker.vae)
    assert bool(code.differences(entries, other)) == changed
    assert (code.digest(entries) != code.digest(other)) == changed


@pytest.mark.parametrize("a,b", [
    ({"a": "b,c"}, {"a,b": "c"}),
    ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
    ({1: 3}, {True: 3}),
    ({"x": 0.0}, {"x": -0.0}),
    ({"x": struct.unpack(">d", bytes.fromhex("7ff8000000000001"))[0]},
     {"x": struct.unpack(">d", bytes.fromhex("7ff8000000000002"))[0]}),
    ((1, 2), [1, 2]),
])
def test_option_boundaries_and_bit_patterns(a, b):
    def proof(options):
        side = _side("scalar", False).vae
        side.first_stage_model.extra = options
        return code.digest(code.census(side))

    assert proof(a) != proof(b)


def test_delimiters_in_edge_names_do_not_merge_records():
    a, b = (_side("scalar", False).vae for _ in range(2))
    left, right = a.first_stage_model, b.first_stage_model
    left.add_module("a:b", left.left)
    left.add_module("c", left.right)
    right.add_module("a", right.left)
    right.add_module("b:c", right.right)
    assert code.differences(code.census(a), code.census(b))


@pytest.mark.parametrize("problem", ["child-cycle", "data-cycle", "excess", "opaque", "hidden-tensor"])
def test_ambiguous_instance_state_stays_local(problem):
    vae = _side("child", False).vae
    model = vae.first_stage_model
    if problem == "child-cycle":
        model.left.loop = model
    elif problem == "data-cycle":
        model.options = {}
        model.options["loop"] = model.options
    elif problem == "excess":
        model.options = {"layers": [0] * 65537}
    elif problem == "opaque":
        model.options = SimpleNamespace(value=2)
    else:
        model.options = torch.tensor(2)
    with pytest.raises(code.NoCensus):
        code.census(vae)


def test_multiple_paths_do_not_expand_a_shared_graph():
    def proof(later):
        vae = _side("child", later).vae
        child = vae.first_stage_model
        for _ in range(12):
            parent = torch.nn.Module()
            parent.branch = parent.alias = child
            child = parent
        vae.first_stage_model = child
        return code.census(vae)

    before = proof(False)
    assert before == proof(False)
    assert code.differences(before, proof(True))


@pytest.mark.parametrize("kind", ["named", "store", "state", "keys", "identity"])
def test_proof_never_executes_foreign_graph_protocols(kind):
    def fail(*args, **kwargs):
        raise SystemExit("called an extension while reading the graph")

    class Trap(dict):
        items = keys = values = __iter__ = __getitem__ = __len__ = __eq__ = __hash__ = fail

    class Foreign(torch.nn.Module):
        __hash__ = __eq__ = fail

    class Override(torch.nn.Module):
        named_modules = fail

    vae = _side("scalar", False).vae
    model = vae.first_stage_model
    if kind == "named":
        model.bad = Override()
    elif kind == "store":
        vars(model)["_modules"] = Trap()
    elif kind == "identity":
        model.bad = Foreign()
        assert code.census(vae)
        return
    elif kind == "keys":
        vars(model)["_modules"][1] = model.left
    else:
        model.options = Trap()
    with pytest.raises(code.NoCensus):
        code.census(vae)
    if kind in {"named", "store", "keys"}:
        with pytest.raises((env.Decline, code.NoCensus)):
            env.attention_bindings(model)


def _plus_one(x):
    return x + 1


def _plus_two(x):
    return x + 2


def test_shared_attention_sites_are_adopted_once_and_restored(monkeypatch):
    class Op(torch.nn.Module):
        def forward(self, x):
            return self.optimized_attention(x)

    class Model(torch.nn.Module):
        def decode(self, x):
            return self.left.op(x) + self.right.op(x) + self.again(x)

    def make(fn):
        model = Model()
        model.left = torch.nn.Module()
        model.right = torch.nn.Module()
        op = Op()
        op.optimized_attention = fn
        model.left.op = model.right.op = model.again = op
        return model

    driver, worker = make(_plus_two), make(_plus_one)
    monkeypatch.setattr(env, "_registry", lambda: {"one": _plus_one, "two": _plus_two})
    sent = env.attention_bindings(driver)
    assert list(sent) == ["attr:optimized_attention:left.op"]
    assert worker.decode(3) == 12
    with env.adopted(worker, {"attention": sent}):
        assert worker.again.optimized_attention is _plus_two
        assert worker.decode(3) == driver.decode(3) == 15
    assert worker.left.op.optimized_attention is _plus_one
    assert worker.decode(3) == 12


def test_shared_instance_data_is_compared_by_reference():
    def snapshot(shared):
        vae = _side("scalar", False).vae
        model = vae.first_stage_model
        model.config = {"value": 1}
        model.other = model.config if shared else {"value": 1}
        return code.census(vae)

    assert snapshot(True) == snapshot(True) != snapshot(False)


@pytest.mark.parametrize("kind", ["root-hash", "root-dict", "field", "descriptor", "getter"])
def test_driver_preparation_never_calls_extension_protocols(kind):
    def fail(*args, **kwargs):
        raise SystemExit("an extension ran before eligibility was established")

    class Wrapper:
        __getattribute__ = fail

    class Dynamic(torch.nn.Module):
        pass

    module = Dynamic()
    vae = _VAE()
    vae.first_stage_model = module
    if kind == "root-hash":
        Dynamic.__hash__ = Dynamic.__eq__ = fail
        entries, why = code.for_driver(vae, pytest.fail)
        assert entries and not why
        return
    if kind == "root-dict":
        class CustomDictionary(Dynamic):
            __dict__ = property(fail)

        module.__class__ = CustomDictionary
    elif kind == "field":
        # torch's setter would inspect the value before the census gets it.
        vars(module)["optimized_attention"] = Wrapper()
        sent = env.attention_bindings(module)
        assert next(iter(sent.values()))["code"] is None
        return
    elif kind == "descriptor":
        Dynamic.optimized_attention = property(fail)
    else:
        Dynamic.__getattribute__ = fail
    assert code.for_driver(vae, lambda _: None)[0] is None
    with pytest.raises((code.NoCensus, env.Decline)):
        env.attention_bindings(module)


@pytest.mark.parametrize("path", ["direct", "through", "parent", "write", "alias"])
def test_a_registered_setting_cannot_count_units(path):
    def update(opts):
        opts["calls"][0] += 1

    class Model(torch.nn.Module):
        pass

    def direct(self, x):
        self.config["calls"][0] += 1
        return x + self.config["calls"][0]

    def through(self, x):
        update(self.config)
        return x + self.config["calls"][0]

    def parent(self, x):
        update(self.child.config)
        return x + self.child.config["calls"][0]

    def write(self, x):
        self.config = {"calls": [self.config["calls"][0] + 1]}
        return x + self.config["calls"][0]

    def alias(self, x):
        log = self.config["calls"]
        log.append(log[-1] + 1)
        return x + log[-1]

    Model.decode = {"direct": direct, "through": through, "parent": parent, "write": write, "alias": alias}[path]

    def side():
        vae = _VAE()
        model = vae.first_stage_model = Model()
        model.child = torch.nn.Module()
        target = model.child if path == "parent" else model
        target.config = {"calls": [0]}
        return vae

    local, worker = side(), side()
    result, _ = code.for_driver(local, lambda _: None)
    decode = local.first_stage_model.decode
    assert [decode(3), decode(3)] == [4, 5] and worker.first_stage_model.decode(3) == 4
    assert result is None


@pytest.mark.parametrize("kind", ["literal", "parent", "helper", "dynamic"])
def test_loader_placement_names_are_not_ignored_when_used_as_settings(kind):
    def read(x):
        return x._prefetch["gain"]

    class Model(torch.nn.Module):
        pass

    Model.decode = {
        "literal": lambda self, x: x + getattr(self.child, "_prefetch")["gain"],  # noqa: B009
        "parent": lambda self, x: x + self.child._prefetch["gain"],
        "helper": lambda self, x: x + read(self.child),
        "dynamic": lambda self, x: x + getattr(self.child, self.choice)["gain"],
    }[kind]
    vae = _VAE()
    model = vae.first_stage_model = Model()
    model.child = torch.nn.Module()
    model.child._prefetch = {"gain": 2}
    model.choice = "_prefetch"
    assert model.decode(3) == 5
    with pytest.raises(code.NoCensus):
        code.census(vae)
