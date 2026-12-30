"""Static placement checks, using ordinary objects with no loader or model."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from dgx_monarch.vae_decode_census import _follow
from dgx_monarch.vae_decode_code import NoCensus, _Reader


class _Object:
    pass


def _linked():
    vae, model, patcher = _Object(), _Object(), _Object()
    vae.first_stage_model = patcher.model = model
    model.current_patcher = vae.patcher = patcher
    return vae, model, patcher


def test_both_directions_of_the_live_placement_are_required():
    from dgx_monarch.vae_decode_loader import check_links

    vae, model, patcher = _linked()
    assert check_links(vae, model) is patcher
    for obj, key in ((vae, "first_stage_model"), (vae, "patcher"), (model, "current_patcher"), (patcher, "model")):
        original = vars(obj)[key]
        vars(obj)[key] = _Object()
        with pytest.raises(NoCensus):
            check_links(vae, model)
        del vars(obj)[key]
        with pytest.raises(NoCensus):
            check_links(vae, model)
        vars(obj)[key] = original
        assert check_links(vae, model) is patcher


@pytest.mark.parametrize("name", ["first_stage_model", "patcher", "current_patcher", "model"])
def test_a_descriptor_cannot_stand_in_front_of_a_placement_link(monkeypatch, name):
    from dgx_monarch.vae_decode_loader import check_links

    vae, model, _ = _linked()

    def trap(_):
        pytest.fail("a placement property ran")

    monkeypatch.setattr(_Object, name, property(trap), raising=False)
    with pytest.raises(NoCensus):
        check_links(vae, model)


def _scalar(value):
    return value.scale


def _read(value):
    return value.current_patcher.gain


def _caller(value):
    return _read(value)


def _consumer(value):
    return _scalar(value)


def test_unfinished_traversal_cannot_be_mistaken_for_diagnostic_only_code():
    reader = _Reader()
    reader.following = True
    reader.function(_caller)
    assert reader.pending and _read not in reader.references
    with pytest.raises(NoCensus, match="placement"):
        reader.check_placement({"current_patcher"})


def test_a_matching_outer_name_does_not_make_a_diagnostic_safe():
    """A class named comfy.sd.VAE that is not ComfyUI's gets no exemption: the read in its decode refuses,
    and the same class without that read passes."""
    from dgx_monarch.vae_decode_graph import Graph

    def reads(self):
        return self.first_stage_model.current_patcher.gain

    def harmless(self):
        return self.first_stage_model.gain

    def check(decode):
        VAE = type("VAE", (), {"decode": decode})
        VAE.__module__ = decode.__module__ = "comfy.sd"
        decode.__qualname__ = "VAE.decode"
        decode.__code__ = decode.__code__.replace(co_qualname="VAE.decode")
        vae, model, patcher = VAE(), torch.nn.Identity(), _Object()
        vae.first_stage_model = patcher.model = model
        model.current_patcher = vae.patcher = patcher
        reader = _Reader()
        reader.of_class(VAE)
        _traverse(reader, _consumer)
        assert decode not in reader.references
        reader.check_placement({"current_patcher"}, vae, Graph(model))

    check(harmless)
    with pytest.raises(NoCensus, match="reads unchecked placement state current_patcher"):
        check(reads)


def _traverse(reader, fn):
    reader.following = True
    reader.function(fn)
    _follow(reader, {}, frozenset({__name__.partition(".")[0]}), frozenset({__name__}))


def test_the_actual_consumer_is_followed_even_if_a_diagnostic_already_hashed_it():
    reader = _Reader()
    reader.function(_scalar)
    _traverse(reader, _consumer)
    assert any(fn is _scalar for fn in reader.references)
    reader.check_placement({"current_patcher"})
    assert _consumer(SimpleNamespace(scale=7)) == 7


@pytest.mark.parametrize("edge", ["closure", "default", "nested", "class"])
@pytest.mark.parametrize("helper, leaf", [(_caller, _read), (_consumer, _scalar)])
def test_cached_root_keeps_the_globals_of_its_captured_helper(edge, helper, leaf):
    reader = _Reader()

    class Root:
        def apply(self, value):
            return helper(value)

    def closure(value):
        return helper(value)

    def by_default(value, callback=helper):
        return callback(value)

    def nested(value):
        return closure(value)

    reader.function(helper)
    if edge == "class":
        reader.of_class(Root)
        reader.following = True
        reader.of_class(Root)
        _follow(reader, {}, frozenset({__name__.partition(".")[0]}), frozenset({__name__}))
    else:
        root = {"closure": closure, "default": by_default, "nested": nested}[edge]
        reader.function(root)
        _traverse(reader, root)
    assert helper in reader.references and leaf in reader.references
    if leaf is _read:
        with pytest.raises(NoCensus, match="placement"):
            reader.check_placement({"current_patcher"})
    else:
        reader.check_placement({"current_patcher"})
        assert Root().apply(SimpleNamespace(scale=7)) == 7


@pytest.mark.parametrize("edge", ["global", "closure", "default", "nested", "dynamic", "diagnostic"])
def test_a_diagnostic_hash_cannot_hide_a_live_placement_read(edge):
    reader = _Reader()
    alias = _read
    reader.function(alias)
    if edge == "diagnostic":
        _traverse(reader, _consumer)
        assert alias not in reader.references
    else:
        fn = {
            "global": _caller,
            "closure": lambda model: alias(model),
            "default": lambda model, helper=alias: helper(model),
            "nested": lambda model: (lambda: model.current_patcher.gain)(),
            "dynamic": lambda model: getattr(model, model.field).gain,
        }[edge]
        _traverse(reader, fn)
        if edge in ("global", "closure", "default"):
            assert any(item is alias for item in reader.references)
    with pytest.raises(NoCensus, match="placement"):
        reader.check_placement({"current_patcher"})


@pytest.mark.parametrize("field", [
    "callbacks", "wrappers", "injections", "object_patches", "weight_wrapper_patches",
    "hook_patches", "cached_hook_patches", "patches",
])
def test_pending_hooks_and_transforms_are_not_inert_placement(field):
    from dgx_monarch.vae_decode_loader import check_patcher

    patcher = _Object()
    for key in ("callbacks", "wrappers", "injections", "object_patches", "weight_wrapper_patches",
                "hook_patches", "cached_hook_patches", "patches", "hook_backup", "backup", "backup_buffers",
                "object_patches_backup"):
        vars(patcher)[key] = {}
    patcher.is_injected = patcher.force_cast_weights = False
    patcher.current_hooks = patcher.forced_hooks = patcher.hook_patches_backup = None
    check_patcher(patcher)
    vars(patcher)[field] = {"hidden": [pytest.fail]}
    with pytest.raises(NoCensus):
        check_patcher(patcher)


@pytest.mark.parametrize("field", ["_v", "_prefetch", "_v_signature", "_pin_state", "dynamic_vbars",
                                    "weight_lowvram_function", "bias_lowvram_function"])
def test_unverified_lazy_or_asynchronous_state_is_never_a_plain_cast(field):
    from dgx_monarch.vae_decode_loader import check_transfers

    class Trap:
        def __bool__(self):
            pytest.fail("interrogated transfer state")

    layer = _Object()
    check_transfers(layer)
    vars(layer)[field] = Trap()
    with pytest.raises(NoCensus):
        check_transfers(layer)


def test_verified_torch_functional_interpolate_passes_placement_and_monkeypatch_fails(monkeypatch):
    import functools

    import torch.nn.functional as F

    from dgx_monarch.vae_decode_placement import reviewed_placement_consumer

    orig = F.interpolate
    assert reviewed_placement_consumer(orig) is True

    @functools.wraps(orig)
    def wrapped_interpolate(input, *args, **kwargs):
        return orig(input, *args, **kwargs)

    def rogue_interpolate(input, *args, **kwargs):
        return input.device

    assert reviewed_placement_consumer(wrapped_interpolate) is False
    assert reviewed_placement_consumer(rogue_interpolate) is False
    monkeypatch.setattr(F, "interpolate", wrapped_interpolate)
    assert reviewed_placement_consumer(F.interpolate) is False
    monkeypatch.setattr(F, "interpolate", rogue_interpolate)
    assert reviewed_placement_consumer(F.interpolate) is False


def test_only_pythons_own_enum_lookup_may_read_an_attribute_under_a_name_it_makes_up(monkeypatch):
    """``Enum.__new__`` does so from Python 3.13, on the class of the enum, where no state of the loader is."""
    import enum
    import types

    from dgx_monarch.vae_decode_placement import reviewed_placement_consumer

    own = vars(enum.Enum)["__new__"]
    assert reviewed_placement_consumer(own.__func__) is True

    def __new__(cls, value):
        return getattr(cls, str(value))

    other = types.FunctionType(__new__.__code__.replace(co_filename=enum.__file__, co_qualname="Enum.__new__"), vars(enum), "__new__")
    other.__module__, other.__qualname__ = "enum", "Enum.__new__"
    assert reviewed_placement_consumer(other) is False
    monkeypatch.setattr(own.__func__, "__code__", other.__code__)
    assert reviewed_placement_consumer(own.__func__) is False
