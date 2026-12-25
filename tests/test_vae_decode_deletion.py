"""Inspect deletion targets without running the operation."""
from __future__ import annotations

import builtins
from types import ModuleType

import pytest

from dgx_monarch.vae_decode_code import NoCensus
from test_vae_decode_history import _proof


def _operation(body, **values):
    # In the package of the class _proof puts it on: a function of another package ends the comparison.
    module = ModuleType(f"{_proof.__module__}.operation")
    vars(module).update(values)
    source = "def decode(self, x):\n    " + body.replace("\n", "\n    ") + "\n    return x"
    exec(compile(source, "operation.py", "exec"), vars(module))  # noqa: S102 - fixed expressions only
    return module.decode


@pytest.mark.parametrize("source", [
    'keys = ["weight", "counter"]\nif x: delattr(self, "scratch")',
    'if x: delattr(self, "first")\nelse: delattr(self, "second")\nkey = "counter"',
    'def clear(obj):\n    label = "counter"\n    delattr(obj, "scratch")\nclear(self)',
    'fields = ["weight", "counter"]\nfor field in fields: x = field\ndelattr(self, "scratch")',
])
def test_the_other_strings_are_not_deletion_targets(source):
    fn = _operation(source)
    before = _proof("counter", 1, fn)
    assert before and before == _proof("counter", 1, fn) != _proof("counter", 2, fn)


@pytest.mark.parametrize("source", [
    'delattr(self, "counter")',
    'if x: delattr(self, "scratch")\nelse: delattr(self, "counter")',
    'delattr(self, "counter" if x else "scratch")',
    'delattr(self if x else self.child, "scratch")',
    'delattr(self, x)',
    'delattr(self, x + "_field")',
    'delattr(self, self.field)',
    'delattr(self.child(), "scratch")',
    'call = delattr\ncall(self, "scratch")',
    'delattr(self, "scratch")\ncall = delattr\ncall(self, "counter")',
    'def clear(obj):\n    delattr(obj, "counter")\nclear(self)',
    'delattr(self, "scratch")\nsetattr(self, "counter", 1)',
    'delattr(self, "scratch")\nself.counter = 1',
    'def delattr(obj, field):\n    return None\ndelattr(self, "scratch")',
    'global delattr\ndelattr = x\ndelattr(self, "scratch")',
    'global delattr\ndelattr(self, "scratch")\ndel delattr',
])
def test_an_unresolved_or_relevant_deletion_stays_local(source):
    with pytest.raises(NoCensus):
        _proof("counter", 1, _operation(source))


def _replacement(obj, name):
    pytest.fail("the comparison invoked a replacement")


@pytest.mark.parametrize("name,value", [
    ("delattr", _replacement), ("delattr", builtins.delattr), ("remove", builtins.delattr),
])
def test_shadowed_and_aliased_builtins_are_not_direct_calls(name, value):
    fn = _operation(f'{name}(self, "scratch")', **{name: value})
    with pytest.raises(NoCensus):
        _proof("counter", 1, fn)


def test_a_different_builtins_mapping_is_not_the_unshadowed_builtin():
    fn = _operation('delattr(self, "scratch")', __builtins__={"delattr": _replacement})
    with pytest.raises(NoCensus):
        _proof("counter", 1, fn)


def test_a_captured_alias_is_not_a_direct_call():
    remove = builtins.delattr

    def decode(self, x):
        remove(self, "scratch")
        return x

    with pytest.raises(NoCensus):
        _proof("counter", 1, decode)
