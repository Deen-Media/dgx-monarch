"""In-memory settings and inert references. Never invoke parameter initializers."""
from __future__ import annotations

from types import ModuleType

import pytest
import torch

from dgx_monarch import vae_decode_census as code
from test_vae_decode_split_comfy import comfy as comfy
from vae_attention_helpers import own_digest


class _Envelope:
    pass


def _proof(field, value, operation):
    class Options(torch.nn.Module):
        pass

    Options.decode = operation
    root = Options()
    vars(root)[field] = value
    vae = _Envelope()
    vae.first_stage_model = root
    return code.census(vae)


@pytest.mark.parametrize("change", ["owner", "alias", "nested", "literal"])
def test_scalar_history_is_not_an_inert_option(change):
    def owner(self, x):
        self.counter += 1
        return x + self.counter

    def alias(self, x):
        other = self
        other.counter = other.counter + 1
        return x + self.counter

    def nested(self, x):
        def step():
            self.counter += 1

        step()
        return x + self.counter

    def literal(self, x):
        setattr(self, "counter", self.counter + 1)  # noqa: B010
        return x + self.counter

    with pytest.raises(code.NoCensus):
        _proof("counter", 1, {"owner": owner, "alias": alias, "nested": nested, "literal": literal}[change])


def test_an_ordinary_scalar_is_eligible():
    def read(self, x):
        return x + self.counter

    first = _proof("counter", 1, read)
    assert first == _proof("counter", 1, read) != _proof("counter", 2, read)


@pytest.mark.parametrize("config", [{}, {"count": 1}])
def test_an_unverified_cache_is_not_a_stock_cleanup_scope(config):
    def update(self, x):
        self.temporal_cache_state["count"] = self.temporal_cache_state.get("count", 0) + 1
        return x + self.temporal_cache_state["count"]

    with pytest.raises(code.NoCensus):
        _proof("temporal_cache_state", config, update)


def _reference(route, function):
    def default(x, step=function):
        return step(x)

    def nested(x):
        def apply():
            return function(x)

        return apply()

    if route == "default":
        return default
    if route == "nested":
        return nested
    module = ModuleType(__name__ + ".operation")  # the package of _identity
    vars(module).update(step=function, steps=[function])
    source = "def apply(x): return " + ("steps[0](x)" if route == "table" else "step(x)")
    exec(compile(source, "operation.py", "exec"), vars(module))  # noqa: S102 - fixed test expressions
    return module.apply


def _identity(x):
    return x


@pytest.mark.parametrize("route", ["global", "table", "nested", "default"])
def test_an_initializer_cannot_travel_as_a_callback(comfy, route):
    from comfy.ops import disable_weight_init as ops

    assert own_digest(_reference(route, _identity))
    for ref in (ops.RMSNorm.reset_parameters, ops.Embedding.reset_parameters,
                ops._lazy_load_from_state_dict, ops.Linear._load_from_state_dict,
                ops.Embedding._load_from_state_dict):
        assert own_digest(_reference(route, ref)) is None


@pytest.mark.parametrize("name", ["reset_parameters", "_lazy_load_from_state_dict", "_load_from_state_dict"])
def test_an_initializer_lookup_in_a_decoder_stays_local(name):
    def forward(called):
        module = ModuleType(__name__ + ".operation")  # the decoder's own package, whose functions are read
        source = f"def forward(self, x): return self.child.{called}(x)"
        exec(compile(source, "operation.py", "exec"), vars(module))  # noqa: S102 - fixed test names
        return module.forward

    assert _proof("bias", None, forward("harmless"))
    with pytest.raises(code.NoCensus) as refused:
        _proof("bias", None, forward(name))
    # The reason shown names this test's function; the one it came from names the check.
    assert "may call a parameter initializer" in str(refused.value.__context__)
