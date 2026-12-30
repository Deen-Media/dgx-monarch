"""A repeatable operation must not derive its answer from local call history or capacity."""
from __future__ import annotations

from types import ModuleType, SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_census as code
from dgx_monarch import vae_decode_env as env
from test_vae_decode_split_comfy import comfy as comfy
from vae_attention_helpers import own_digest


def _counter(kind):
    items = [0]
    total = 0

    def listed(change):
        items[0] += change
        return items[0]

    def cell(change):
        nonlocal total
        total += change
        return total

    def method(change):
        items.append(items[-1] + change)
        return items[-1]

    def default(change, log=items):
        log[0] += change
        return log[0]

    def recursive(change):
        if change == 2:
            return recursive(1)
        items[0] += change
        return items[0]

    def frozen(change):
        return 2 + change

    return {"list": listed, "cell": cell, "method": method, "default": default,
            "recursive": recursive, "immutable": frozen}[kind]


class _Model(torch.nn.Module):
    """A decoder of this file's own package, whose attention functions are compared."""


def _operation(kind, shared, route="closure"):
    left = _counter(kind)
    right = left if shared else _counter(kind)
    pair = (left, right)

    def closure(q, k, v):
        left(2 if kind == "recursive" else 1)
        value = right(0)
        left(-1)
        return q + value

    def table(q, k, v, operations=pair):
        operations[0](2 if kind == "recursive" else 1)
        value = operations[1](0)
        operations[0](-1)
        return q + value

    def advance(q, k, v):
        return q + left(1)

    return {"closure": closure, "table": table, "advance": advance}[route]


@pytest.mark.parametrize("kind", ["list", "cell", "method", "default", "recursive", "immutable"])
@pytest.mark.parametrize("route", ["closure", "table"])
@pytest.mark.parametrize("shared", [False, True])
def test_function_sharing_is_checked_before_computing(comfy, monkeypatch, kind, route, shared):
    from comfy.ldm.modules import attention

    def install(common):
        monkeypatch.setattr(attention, "REGISTERED_ATTENTION_FUNCTIONS", {})
        attention.register_attention_function("offset", _operation(kind, common, route))
        model = _Model()
        model.optimized_attention = attention.get_attention_function("offset")
        return model

    driver = install(shared)
    proposal = env.attention_bindings(driver)
    binding, = proposal.values()
    assert binding["registry"] == "offset"
    worker = install(not shared)
    a = driver.optimized_attention(1, 0, 0)
    b = worker.optimized_attention(1, 0, 0)
    if kind == "immutable":
        assert a == b == 3
        with env.adopted(worker, {"attention": proposal}):
            assert worker.optimized_attention(1, 0, 0) == 3
    else:
        assert (a, b) == ((2, 1) if shared else (1, 2))
        with pytest.raises(env.Decline, match="attention"):
            with env.adopted(worker, {"attention": proposal}):
                pytest.fail("the decoder accepted hidden mutable state")


@pytest.mark.parametrize("kind", ["list", "cell", "method", "default", "recursive"])
def test_matching_initial_state_does_not_prove_independent_progress(kind):
    local = _operation(kind, True, "advance")
    driver = _operation(kind, True, "advance")
    worker = _operation(kind, True, "advance")
    proof = own_digest(driver)
    assert proof == own_digest(worker)
    assert [local(1, 0, 0), local(1, 0, 0)] == [2, 3]
    assert [driver(1, 0, 0), worker(1, 0, 0)] == [2, 2]
    assert proof is None


def test_distinct_helpers_sharing_one_cell_are_not_an_inert_configuration():
    def pair():
        total = 0

        def change():
            nonlocal total
            total += 1

        def read():
            return total

        return change, read

    def operation(common):
        update, read = pair()
        if not common:
            _, read = pair()

        def invoke(x):
            update()
            return x + read()

        return invoke

    single, independent = operation(True), operation(False)
    first, second = own_digest(single), own_digest(independent)
    assert single(3) == 4 and independent(3) == 3
    assert first is None and second is None


def _arithmetic(module, route):
    helper = module._cgroup_directories

    def captured(q, k, v):
        return q + len(helper())

    def default(q, k, v, read=helper):
        return q + len(read())

    if route == "captured":
        return captured
    if route == "default":
        return default

    expression = {
        "direct": "read()",
        "module": "memory._cgroup_directories()",
        "table": "options['read']()",
        "import": "read()",
        "local": "forward()",
        "alias": "alias._cgroup_directories()",
    }[route]
    namespace = ModuleType("extension.kernel")
    vars(namespace).update(read=helper, memory=module, options={"read": helper})
    prefix = "    from comfy.system_memory import _cgroup_directories as read\n" if route == "import" else ""
    if route == "alias":
        prefix = "    alias = memory\n"
    source = ("def forward(): return read()\n"
              "def shift(q, k, v):\n" + prefix + f"    return q + len({expression})\n")
    exec(compile(source, "extension.py", "exec"), vars(namespace))  # noqa: S102 - fixed expressions above
    return namespace.shift


@pytest.mark.parametrize("route", ["captured", "default", "direct", "module", "table", "import", "local", "alias"])
def test_a_directory_count_is_not_a_capacity_check(comfy, monkeypatch, route):
    from comfy import system_memory
    from comfy.ldm.modules import attention

    original = system_memory._cgroup_directories

    def side(values):
        monkeypatch.setattr(system_memory, "_cgroup_dirs", values)
        monkeypatch.setattr(attention, "REGISTERED_ATTENTION_FUNCTIONS", {})
        attention.register_attention_function("offset", _arithmetic(system_memory, route))
        operation = attention.get_attention_function("offset")
        return operation(2, 0, 0), own_digest(operation)

    a, first = side(["a"])
    b, second = side(["a", "b"])
    assert system_memory._cgroup_directories is original
    assert a == 3 and b == 4
    assert first is None and second is None


def test_unchanged_stock_capacity_route_is_eligible_with_local_cache_differences(comfy, monkeypatch):
    from comfy import system_memory

    from test_vae_decode_coverage import _generated

    with torch.inference_mode():
        vae, _, _ = _generated(comfy, "wan21")
        monkeypatch.setattr(system_memory, "_cgroup_dirs", ["a"])
        first = code.census(vae)
        monkeypatch.setattr(system_memory, "_cgroup_dirs", ["a", "b"])
        assert first == code.census(vae)


def _mutate_and_read(log):
    log[0] += 1
    return log[0]


def _use(callback, log):
    return callback(log)


def _state_route(route):
    log = [0]
    calls = {"first": [{"call": _mutate_and_read}]}

    def nested(x):
        def update():
            local = log
            local[0] += 1
            return local[0]

        return x + update()

    def method(x):
        local = log
        local.extend([local[-1] + 1])
        return x + local[-1]

    def escape(x):
        return x + _use(_mutate_and_read, log)

    def chained(x):
        return x + calls["first"][0]["call"](log)

    def bind(x):
        nonlocal log
        log = [log[0] + 1]
        return x + log[0]

    def through_alias(x):
        def take():
            return log
        return x + _mutate_and_read(take())

    return {"nested": nested, "method": method, "escape": escape, "chained": chained,
            "bind": bind, "alias": through_alias}[route]


@pytest.mark.parametrize("route", ["nested", "method", "escape", "chained", "bind", "alias"])
def test_an_unverified_mutable_reference_stays_local(route):
    local, worker = _state_route(route), _state_route(route)
    proof = own_digest(local)
    assert [local(2), local(2)] == [3, 4] and worker(2) == 3
    assert proof is None


def test_read_only_nested_options_and_repeated_pure_helpers_stay_eligible():
    def make(scale):
        options = {"gains": [scale]}

        def scale_by(x):
            return x * options["gains"][0]

        other = scale_by

        def invoke(x):
            return scale_by(x) + other(x)

        return invoke

    a, b, c = make(2), make(2), make(3)
    assert a(3) == b(3) == 12 and c(3) == 18
    first = own_digest(a)
    assert first and first == own_digest(b) != own_digest(c)


@pytest.mark.parametrize("field", ["virtual_memory_total", "virtual_memory_available", "get_total_memory", "get_free_memory"])
def test_a_scalar_capacity_used_for_arithmetic_is_not_bookkeeping(comfy, monkeypatch, field):
    from comfy import model_management, system_memory

    monkeypatch.setattr(system_memory, "_cgroup_dirs", [])
    external = field.startswith("get_")
    read = getattr(model_management if external else system_memory, field)

    def operation(x):
        return x + (read(torch.device("cpu")) if external else read())

    def side(size):
        monkeypatch.setattr(system_memory.psutil, "virtual_memory", lambda: SimpleNamespace(total=size, available=size))
        return operation(3), own_digest(operation)

    a, before = side(2)
    b, after = side(4)
    assert a == 5 and b == 7
    assert before is None and after is None


@pytest.mark.parametrize("route", ["through", "table", "direct", "mixed", "foreign"])
def test_a_reached_helper_cannot_reuse_a_stock_approval(comfy, monkeypatch, route):
    from comfy import system_memory

    helper = ModuleType("independent.helpers")
    vars(helper).update(read=system_memory._cgroup_directories, memory=system_memory)
    exec("def count(): return len(read())", vars(helper))  # noqa: S102 - fixed test text
    layer = ModuleType("video.kernel")
    vars(layer).update(read=system_memory._cgroup_directories, helper=helper.count,
                       options=[system_memory._cgroup_directories], limited=system_memory._limited)
    body = {"through": "len(read())", "table": "len(options[0]())", "direct": "len(read())",
            "mixed": "len(read()) if x else len(limited(0))", "foreign": "helper()"}[route]
    exec("def shift(x): return x + (" + body + ")", vars(layer))  # noqa: S102 - fixed expressions
    op = layer.shift

    def wrapped(x):
        return op(x)

    fn = wrapped if route == "through" else op
    monkeypatch.setattr(system_memory, "_cgroup_dirs", ["a"])
    assert fn(3) == 4
    monkeypatch.setattr(system_memory, "_cgroup_dirs", ["a", "b"])
    assert fn(3) == 5
    assert own_digest(fn) is None


@pytest.mark.parametrize("expression", [
    "log[0] += 1", "local = log; local[0] += 1", "log.append(log[-1] + 1)",
    "update(log)", "table[0](log)", "log[0] = log[0] + 1",
])
def test_a_mutable_global_must_not_advance_per_call(expression):
    layer = ModuleType("video.kernel")
    vars(layer).update(log=[0], update=_mutate_and_read, table=[_mutate_and_read])
    source = f"def advance(x):\n    {expression}\n    return x + log[-1]"
    exec(compile(source, "kernel.py", "exec"), vars(layer))  # noqa: S102 - fixed expressions
    proof = own_digest(layer.advance)
    assert [layer.advance(3), layer.advance(3)] == [4, 5]
    assert proof is None


def _delegate(receiver):
    apply = receiver.apply

    def invoke(x):
        return apply(x)

    return invoke


@pytest.mark.parametrize("body", [
    "self.log[0] += 1", "self.log.append(self.log[-1] + 1)", "self.log = [self.log[0] + 1]",
])
def test_receiver_method_delegation_cannot_hide_mutable_state(body):
    def delegate(body):
        module = ModuleType("video.kernel")
        source = f"""
class Receiver:
    def __init__(self):
        self.log = [0]
    def step(self, x):
        {body}
        return x + self.log[-1]
    def apply(self, x):
        return self.step(x)

def delegate(receiver):
    apply = receiver.apply
    def invoke(x):
        return apply(x)
    return invoke
"""
        exec(compile(source, "kernel.py", "exec"), vars(module))  # noqa: S102 - fixed test sources
        return module.delegate(module.Receiver())

    assert own_digest(delegate("pass")), "only the write may cost the delegate its digest"
    op = delegate(body)
    proof = own_digest(op)
    assert [op(3), op(3)] == [4, 5]
    assert proof is None


def test_a_pure_delegated_method_can_select_an_inert_setting():
    class Receiver:
        def __init__(self, gain):
            self.log = [gain]

        def step(self, x):
            return x + self.log[0]

        def apply(self, x):
            return self.step(x)

    first, same, other = (_delegate(Receiver(x)) for x in (1, 1, 2))
    assert first(3) == same(3) == 4 and other(3) == 5
    proof = own_digest(first)
    assert proof and proof == own_digest(same) != own_digest(other)


@pytest.mark.parametrize("expression", [
    "global total\n    total += 1\n    return x + total",
    "seen.add(len(seen))\n    return x + len(seen)",
])
def test_global_rebinding_and_set_updates_are_not_pure(expression):
    layer = ModuleType("video.kernel")
    vars(layer).update(total=0, seen=set())
    source = f"def advance(x):\n    {expression}"
    exec(compile(source, "kernel.py", "exec"), vars(layer))  # noqa: S102 - fixed test sources
    proof = own_digest(layer.advance)
    assert [layer.advance(3), layer.advance(3)] == [4, 5]
    assert proof is None
