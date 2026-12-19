"""Only substitute the importable Euler wrapper when both bindings are intact."""
from __future__ import annotations

import builtins
from pathlib import PurePosixPath
from types import FunctionType, ModuleType, SimpleNamespace

import pytest

from dgx_monarch.nodes import sampler_wire, samplers


class _Path(PurePosixPath):
    def resolve(self, *, strict):
        assert not strict and self.is_absolute()
        return self


class KSAMPLER:
    def __init__(self, function):
        self.sampler_function = function
        self.extra_options = {"scale": 2}
        self.inpaint_options = {"random": True}


class _NoGrad:
    def clone(self):
        raise AssertionError("selection must not enter the wrapper")


def _body(value, disable=False):
    raise AssertionError("selection must not run the sampler")


def _other(value, disable=False):
    raise AssertionError("selection must not run a replacement")


def _wrap(ctx_factory, func):
    def sample_euler_pp(*args, **kwargs):
        with ctx_factory():
            return func(*args, **kwargs)

    sample_euler_pp.__module__ = func.__module__
    sample_euler_pp.__wrapped__ = func
    return sample_euler_pp


def _function(module, template):
    return FunctionType(template.__code__, vars(module), "sample_euler_pp", template.__defaults__)


def _module(name, path):
    module = ModuleType(name)
    module.__file__ = str(path)
    module.__spec__ = SimpleNamespace(name=name, origin=str(path))
    module.sample_euler_pp = _wrap(_NoGrad().clone, _function(module, _body))
    return module


def _selector(source, stock):
    # Keep the production instructions and module aliases. Only these private
    # globals can see the inert paths, module table and three import targets.
    modules = {
        "torch": SimpleNamespace(no_grad=_NoGrad),
        "comfy.samplers": SimpleNamespace(KSAMPLER=KSAMPLER),
        "comfy_extras": SimpleNamespace(nodes_advanced_samplers=stock),
    }

    def local_import(name, _globals, _locals, _fromlist, level):
        assert level == 0
        return modules[name]

    namespace = dict(vars(sampler_wire))
    namespace.update(
        __builtins__=dict(vars(builtins), __import__=local_import),
        Path=_Path,
        sys=SimpleNamespace(modules={m.__name__: m for m in (source, stock)}),
    )
    select = sampler_wire.custom_sampler_for_wire
    assert samplers.custom_sampler_for_wire is select
    for original in (sampler_wire._module_source_path, sampler_wire._same_euler_wrapper, select):
        assert namespace[original.__name__] is original
        isolated = FunctionType(original.__code__, namespace, original.__name__, original.__defaults__)
        isolated.__kwdefaults__ = original.__kwdefaults__
        assert isolated.__code__ is original.__code__
        namespace[original.__name__] = isolated
    return namespace[select.__name__]


@pytest.fixture
def pair():
    path = _Path("/synthetic/comfy_extras/nodes_advanced_samplers.py")
    source = _module(str(path.with_suffix("")), path)
    stock = _module("comfy_extras.nodes_advanced_samplers", path)
    return source, stock, _selector(source, stock)


def _cells(wrapper):
    return dict(zip(wrapper.__code__.co_freevars, wrapper.__closure__, strict=True))


def _select_without_mutation(select, function):
    sampler = KSAMPLER(function)
    extra, inpaint = sampler.extra_options, sampler.inpaint_options
    result = select(sampler)
    assert sampler.sampler_function is function
    assert sampler.extra_options is extra and extra == {"scale": 2}
    assert sampler.inpaint_options is inpaint and inpaint == {"random": True}
    assert result.extra_options is extra and result.inpaint_options is inpaint
    return sampler, result


@pytest.mark.parametrize("origin", ["path", "canonical"])
def test_intact_alternative_uses_the_importable_function(pair, origin):
    source, stock, select = pair
    local = source.sample_euler_pp
    canonical = stock.sample_euler_pp
    assert local is not canonical and local.__wrapped__ is not canonical.__wrapped__
    for wrapper in (local, canonical):
        assert _cells(wrapper)["func"].cell_contents is wrapper.__wrapped__
    sampler, result = _select_without_mutation(select, local if origin == "path" else canonical)
    assert (result is sampler) is (origin == "canonical")
    assert result.sampler_function is canonical


@pytest.mark.parametrize("side", ["source", "canonical"])
@pytest.mark.parametrize("change", ["func", "marker", "context", "body"])
def test_inconsistent_alternative_stays_local(pair, side, change):
    source, stock, select = pair
    module = source if side == "source" else stock
    wrapper = module.sample_euler_pp
    body = wrapper.__wrapped__
    cells = _cells(wrapper)
    target = cells["func"]
    factory = cells["ctx_factory"].cell_contents
    assert target.cell_contents is body
    assert source.sample_euler_pp.__wrapped__.__code__ == stock.sample_euler_pp.__wrapped__.__code__
    if change == "func":
        # Keep the advertised body but change what the wrapper would execute.
        target.cell_contents = _function(module, _other)
    elif change == "marker":
        # Equal code, defaults, globals and builtins cannot prove cell identity.
        wrapper.__wrapped__ = _function(module, _body)
        assert wrapper.__wrapped__.__code__ is body.__code__
    elif change == "context":
        factory.__self__.changed = True
    else:
        # A consistent wrapper around a different implementation is also unsafe.
        wrapper.__wrapped__ = target.cell_contents = _function(module, _other)

    advertised, actual = wrapper.__wrapped__, target.cell_contents
    assert (advertised is body) is (change in ("func", "context"))
    assert (actual is body) is (change in ("marker", "context"))
    sampler, result = _select_without_mutation(select, source.sample_euler_pp)
    assert wrapper.__wrapped__ is advertised and target.cell_contents is actual
    assert cells["ctx_factory"].cell_contents is factory
    assert vars(factory.__self__) == ({"changed": True} if change == "context" else {})
    if result is not sampler:
        assert result.sampler_function is stock.sample_euler_pp
    assert result is sampler
