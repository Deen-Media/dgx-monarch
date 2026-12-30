"""The code census of a Worker-assisted VAE decode (no ComfyUI needed).

A Worker decodes its units with the code its own process holds, so a change
another extension made to the VAE's code on the driver alone would mix two
decoders in one image. The driver and each Worker take the same census of the
VAE's code and a split runs only where they agree. A change no Worker can hold
(an attribute in front of a method, a forward hook, an object patch) keeps the
decode on the driver before any rank is asked; a class another extension
patched on one side declines on the Worker, once, and the driver then keeps
that VAE's decodes. Every such decode is the driver's own decode, byte for
byte, and says why. The census follows the helpers, classes and plain values
the decoder's code reads by name, so a helper rebound on one side declines
too. Two tests in tests/test_vae_decode_driver_side.py hold that ComfyUI's
real VAEs still split with the census on both sides (a Wan VAE file through
the installed wrapper, and the MiniMax H3 class), and two more there hold that
this package's own shims leave a real VAE's census as it was and that a real
helper rebound on the driver alone keeps every unit on the driver.

Driver and Worker are one process here, so each side's VAE comes from its own
call of ``_family``: two sets of classes with the same names, as two processes
hold them.
"""
from __future__ import annotations

import functools
import itertools
import logging
import re
import sys
import threading
import time
import types
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_census, vae_decode_env, vae_decode_remote, vae_decode_route
from dgx_monarch.actor import vae_decode
from dgx_monarch.vae_decode_census import NoCensus, census, differences, digest
from dgx_monarch.vae_decode_families import DECODE, DECODE_TILED, H3_CHUNK, MULTIDIM, Family
from dgx_monarch.vae_decode_protocol import with_input
from vae_decode_wire_helpers import destination


def _family():
    """A small VAE as one process holds it: its classes, and a VAE object built from them."""

    class Block(torch.nn.Module):
        def __init__(self, gain):
            super().__init__()
            self.gain = gain

        def forward(self, x):
            # Multiplies and adds only: each is rounded the same way in any vector width or memory layout.
            return x * self.gain + 0.125

    class Model(torch.nn.Module):
        tokens_chunk_size, token_overlap, vae_ratio, vae_ratio_t = 5, 2, 1, 1

        def __init__(self, blocks, decoder):
            super().__init__()
            self.blocks = torch.nn.ModuleList(blocks)
            self.decoder = decoder

        def _pixels(self, z):
            for block in self.blocks:
                z = block(z)
            return z[:, :3]

        def decode(self, x):
            return self._pixels(x).to(torch.float32)

        def _decode_temporal_chunks(self, tokens):
            return (-tokens) % self.tokens_chunk_size, -(-tokens // self.tokens_chunk_size)

        def _adaptive_decode(self, z, frames=slice(None)):
            return self._pixels(z)

        def decode_temporal(self, z, output_buffer=None):
            pad, chunks = self._decode_temporal_chunks(z.shape[2])
            if pad:
                z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
            step, span = self.tokens_chunk_size, self.tokens_chunk_size + self.token_overlap
            return torch.cat([self._adaptive_decode(z[:, :, index * step:index * step + span])[:, :, :step]
                              for index in range(chunks)], dim=2)

    class Vae:
        def __init__(self, model):
            self.first_stage_model = model
            self.patcher = SimpleNamespace(object_patches={})
            self.vae_dtype = torch.float32
            self.device = None
            self.process_output = lambda image: image  # ComfyUI's VAE holds functions of its own like this one
            self.memory_used_decode = lambda shape, dtype: 0

        def vae_output_dtype(self):
            return torch.float32

        def spacial_compression_decode(self):
            return 8

        def decode(self, samples_in):
            return self.first_stage_model.decode_temporal(samples_in)

    decoder = torch.nn.Module()
    decoder.out_channels = 3
    model = Model([Block(0.5), Block(0.25)], decoder)
    return SimpleNamespace(Block=Block, Model=Model, Vae=Vae, vae=Vae(model))


def _same_bytes(left, right):
    return (left.dtype == right.dtype and left.shape == right.shape
            and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def test_two_processes_with_the_same_code_take_the_same_census_and_one_takes_it_the_same_twice():
    driver, worker = _family(), _family()
    assert driver.Block is not worker.Block
    first = census(driver.vae)
    assert first == census(driver.vae) == census(worker.vae)
    assert differences(first, census(worker.vae)) == []
    names = set(first)
    assert {"tree", "python", "held the VAE object.process_output", "held the VAE object.memory_used_decode"} <= names
    assert any(name.endswith(".Block") for name in names) and any(name.endswith(".Model") for name in names)
    assert any(name.endswith(".Vae") for name in names)
    assert not any(name.startswith("class torch.") or name.startswith("class builtins.") for name in names)
    assert len(digest(first)) == 32 and digest(first) == digest(dict(reversed(list(first.items()))))


def test_only_a_registered_decoder_supplies_the_channel_count():
    left, right = _family(), _family()
    model = left.vae.first_stage_model
    assert dict(model.named_modules())["decoder"] is model.decoder
    assert "decoder" not in vars(left.Model)
    assert left.Model.__init__.__code__.co_freevars == ("__class__",)
    assert census(left.vae) == census(right.vae)
    model.decoder.out_channels = 4
    assert differences(census(left.vae), census(right.vae)) == ["tree"]
    del model.decoder
    left.Model.decoder = SimpleNamespace(out_channels=3)
    with pytest.raises(NoCensus, match="cannot be compared"):
        census(left.vae)


def _patched_forward(self, x):
    return x * self.gain - 0.5


@pytest.mark.parametrize("change,entry", [
    (lambda f: setattr(f.Block, "forward", _patched_forward), ".Block"),
    (lambda f: setattr(f.Model, "_pixels", lambda self, z: z[:, :3] * 2.0), ".Model"),
    (lambda f: setattr(f.Model, "decode", staticmethod(lambda x: x[:, :3])), ".Model"),
    (lambda f: setattr(f.Model, "added", property(lambda self: 1)), ".Model"),
    (lambda f: setattr(f.Vae, "vae_output_dtype", lambda self: torch.float16), ".Vae"),
    (lambda f: setattr(f.vae, "process_output", lambda image: image * 2.0), "held the VAE object.process_output"),
    (lambda f: setattr(f.vae.first_stage_model.blocks[1], "extra", lambda x: x),
     "held first_stage_model.blocks.1.extra"),
    (lambda f: f.vae.first_stage_model.blocks.append(f.Block(1.0)), "tree"),
], ids=["a class's method", "a method below decode", "a static method", "a property", "the VAE object's class",
        "a function the VAE object holds", "a function a module holds", "another module"])
def test_a_change_to_the_code_on_one_side_shows_in_the_entry_it_belongs_to(change, entry):
    driver, worker = _family(), _family()
    change(driver)
    differing = differences(census(driver.vae), census(worker.vae))
    # Replacing decode also removes the model's only call to Tensor.to.
    if "method torch.Tensor.to" in differing:
        assert isinstance(vars(driver.Model)["decode"], staticmethod)
        differing.remove("method torch.Tensor.to")
    assert len(differing) == 1 and differing[0].endswith(entry), differing
    change(worker)  # the same change on both sides agrees again
    assert differences(census(driver.vae), census(worker.vae)) == []


def test_a_function_differs_by_its_code_defaults_and_what_it_closes_over_and_not_by_where_it_sits():
    reader = vae_decode_census._Reader()

    def make(gain, default=1.0):
        def decode(x, scale=default):
            return x * gain * scale if x in {"a", "b", "c"} else None
        return decode

    same = reader.function(make(0.5))
    assert same == reader.function(make(0.5))
    assert same != reader.function(make(0.25))            # a closed-over constant
    assert same != reader.function(make(0.5, default=2.0))  # a default
    here = make(0.5)
    elsewhere = types.FunctionType(
        here.__code__.replace(co_filename="/another/host/path.py", co_firstlineno=900), here.__globals__,
        here.__name__, here.__defaults__, here.__closure__)
    assert reader.function(elsewhere) == same  # other file name, other line numbers
    # A set constant's order follows the hash seed; its text here does not.
    assert reader.value(frozenset({"b", "a", "c"})) == "set[str:'a',str:'b',str:'c']"


def _hook(module, args):
    return None


@pytest.mark.parametrize("change,expected", [
    (lambda f: setattr(f.vae.first_stage_model, "decode", lambda x: x[:, :3]),
     "first_stage_model holds a decode of its own in front of"),
    (lambda f: setattr(f.vae.first_stage_model, "_pixels", lambda z: z[:, :3]),
     "first_stage_model holds a _pixels of its own in front of"),
    (lambda f: setattr(f.vae.first_stage_model.blocks[0], "forward", lambda x: x),
     "first_stage_model.blocks.0 holds a forward of its own in front of"),
    (lambda f: setattr(f.vae.first_stage_model, "decode", None),
     "first_stage_model holds a decode of its own in front of"),
    (lambda f: setattr(f.vae.first_stage_model, "_pixels", torch.nn.Identity()),
     "first_stage_model holds a _pixels of its own in front of"),
    (lambda f: setattr(f.vae, "vae_output_dtype", lambda: torch.float16),
     "the VAE object holds a vae_output_dtype of its own in front of"),
    (lambda f: f.vae.first_stage_model.blocks[1].register_forward_hook(lambda m, a, out: out * 2.0),
     "a forward hook is set on first_stage_model.blocks.1 (_forward_hooks)"),
    (lambda f: f.vae.first_stage_model.register_forward_pre_hook(_hook),
     "a forward hook is set on first_stage_model (_forward_pre_hooks)"),
    (lambda f: f.vae.patcher.object_patches.update({"decoder.conv_out": object()}),
     "a node patched decoder.conv_out on this VAE's patcher"),
    (lambda f: setattr(f.Block, "forward", _Callable()),
     "its code cannot be read"),
    (lambda f: setattr(f.vae, "first_stage_model", object()),
     "the VAE has no decoder model whose modules can be listed"),
], ids=["decode on the model", "a method below decode", "forward on an inner block", "a method set to None",
        "a child module under a method's name", "a method on the VAE object", "a forward hook on an inner block", "a forward pre-hook", "an object patch",
        "a callable object as a class's method", "no model"])
def test_what_no_worker_can_hold_or_nobody_can_read_has_no_census(change, expected):
    family = _family()
    census(family.vae)
    change(family)
    with pytest.raises(NoCensus, match=expected.replace("(", r"\(").replace(")", r"\)")):
        census(family.vae)


class _Callable:
    def __call__(self, x):
        return x


def test_empty_loader_state_on_the_driver_agrees_with_a_bare_worker():
    """ComfyUI's loaders set state on a driver's modules that a Worker's load does not: a cast flag in
    front of the class's own flag, empty lists of weight functions, and what the dynamic loader keeps for
    its memory. A census that read any of it as a change would keep every decode on a real driver
    here. tests/test_vae_decode_driver_side.py holds the same against ComfyUI's own loaders."""
    driver, worker = _family(), _family()
    for family in (driver, worker):
        family.Block.comfy_cast_weights = False  # class data, as comfy.ops defines it
        family.Block.weight_function = []
        family.Block.bias_function = []
    bare = census(worker.vae)
    for index, block in enumerate(driver.vae.first_stage_model.blocks):
        block.comfy_cast_weights = True
        block.prev_comfy_cast_weights = False
        block.comfy_patched_weights = True
        block.comfy_force_cast_weights = False
        block.weight_function = []
        block.bias_function = []
        block.weight_lowvram_function = None
        block.bias_lowvram_function = None
        block.seed_key = f"blocks.{index}"
        block._pin_state = object()
        block._v = (object(), 4096, 512)
        block._v_signature = None
        block._prefetch = {"signature": 1}
    driver.vae.first_stage_model.current_patcher = object()
    driver.vae.first_stage_model.dynamic_vbars = {}
    driver.vae.patcher = SimpleNamespace(object_patches={}, is_dynamic=lambda: True)
    assert census(driver.vae) == bare
    assert differences(census(driver.vae), bare) == []


@pytest.mark.parametrize("key", ["weight_function", "bias_function", "weight_lowvram_function", "bias_lowvram_function"])
@pytest.mark.parametrize("shape", ["instance", "class", "inherited", "property", "cycle", "truth", "registered"])
def test_layer_transforms_are_not_loader_bookkeeping(key, shape):
    class Unexpected:
        def __bool__(self):
            pytest.fail("the census asked a transform for its truth value")

        def __call__(self, value):
            return value + 1

    class Base:
        pass

    family = _family()
    block = family.vae.first_stage_model.blocks[0]
    value = _Callable() if "lowvram" in key else [lambda weight: weight * 2.0]
    if shape == "class":
        setattr(type(block), key, value)
    elif shape == "inherited":
        setattr(Base, key, value)
        family.vae.first_stage_model.blocks[0] = type("Derived", (family.Block, Base), {})(1)
    elif shape == "property":
        setattr(type(block), key, property(lambda self: pytest.fail("read a descriptor")))
    elif shape == "registered":
        callback = torch.nn.ReLU()
        setattr(block, key, callback if "lowvram" in key else torch.nn.ModuleList([callback]))
        assert key in block._modules and key not in vars(block)
    elif shape == "cycle":
        cycle = []
        cycle.append(cycle)
        setattr(block, key, cycle)
    else:
        setattr(block, key, Unexpected() if shape == "truth" else value)
    with pytest.raises(NoCensus, match=key):
        census(family.vae)


@pytest.mark.parametrize("state", ["descriptor", "truth", "cycle", "unreadable"])
def test_the_pending_transform_registry_is_checked_without_executing_it(state):
    class Patcher:
        def __bool__(self):
            pytest.fail("the census invoked a truth method")

    family = _family()
    patcher = family.vae.patcher = Patcher()
    if state == "descriptor":
        Patcher.weight_wrapper_patches = property(lambda _: pytest.fail("the census invoked a descriptor"))
    elif state == "truth":
        patcher.weight_wrapper_patches = patcher
    elif state == "cycle":
        patcher.weight_wrapper_patches = {}
        patcher.weight_wrapper_patches["weight"] = patcher.weight_wrapper_patches
    else:
        patcher.weight_wrapper_patches = None
    with pytest.raises(NoCensus, match="transform"):
        census(family.vae)


def test_even_a_shared_weight_callback_cannot_certify_the_workers_cast():
    def scale(weight):
        return weight * 2

    for side in (_family(), _family()):
        side.vae.first_stage_model.blocks[0].weight_function = [scale]
        with pytest.raises(NoCensus, match="weight_function"):
            census(side.vae)


def test_a_forward_hook_set_for_every_module_has_no_census():
    family = _family()
    handle = torch.nn.modules.module.register_module_forward_hook(lambda module, args, out: None)
    try:
        with pytest.raises(NoCensus, match="a forward hook is set for every torch module in this process"):
            census(family.vae)
    finally:
        handle.remove()
    census(family.vae)


def test_the_attention_function_a_module_holds_is_left_to_the_decode_environment():
    """vae_decode_env compares that name and binds the driver's choice on the Worker; a census that
    read it too would keep every decode with a non-default attention on the driver."""
    driver, worker = _family(), _family()
    assert vae_decode_census.LEFT_TO_ENVIRONMENT == (vae_decode_env._ATTENTION_NAME,)
    setattr(driver.vae.first_stage_model.blocks[0], vae_decode_env._ATTENTION_NAME, lambda q, k, v: q)
    assert differences(census(driver.vae), census(worker.vae)) == []


def test_this_packages_own_wrapper_on_a_class_is_read_through_and_any_other_is_not():
    """The driver's process wraps comfy.sd.VAE's decode and encode; a Worker process may not."""
    driver, worker = _family(), _family()
    stock = driver.Vae.decode

    @functools.wraps(stock)
    def wrapped(self, samples_in):
        return stock(self, samples_in)

    driver.Vae.decode = wrapped
    assert differences(census(driver.vae), census(worker.vae)) != []
    wrapped._dgxm_vae_decode_route = True
    assert differences(census(driver.vae), census(worker.vae))
    driver.Vae.decode = vae_decode_route._entry_wrapper(stock, DECODE)
    assert differences(census(driver.vae), census(worker.vae)) == []
    from dgx_monarch.vae_decode_relief import with_relief

    driver.Vae.decode = with_relief(driver.Vae.decode)
    assert differences(census(driver.vae), census(worker.vae)) == []


def test_a_foreign_wrapper_copying_the_packages_marks_changes_the_census(monkeypatch):
    monkeypatch.setattr(vae_decode_route, "_ARMED", None)
    driver, worker = _family(), _family()
    shim = vae_decode_route._entry_wrapper(driver.Vae.decode, DECODE)

    @functools.wraps(shim)
    def wrapper(self, samples):
        return shim(self, samples) + 1

    driver.Vae.decode = wrapper
    latent = torch.ones(1, 3, 5, 2, 2)
    assert not _same_bytes(driver.vae.decode(latent), worker.vae.decode(latent))
    assert differences(census(driver.vae), census(worker.vae))


# --- the names the decoder's code reads ----------------------------------------------------------

# A package of two modules, as ComfyUI's VAE code is: the decoder's classes in one, helpers in the
# other. Each _process() runs the same text into new module objects, as two processes hold it.
_HELPERS = '''
SETTING = 1.0


def __getattr__(name):
    raise AssertionError(f"the census asked the module for {name}")


def inner(x):
    return x * SETTING


def shift(x):
    return inner(x) + 0.125


def scale(x):
    return x * 2.0


def tail(x):
    return x - 1.0


def cached(n):
    return n + 1
'''

_DECODER = '''
import functools

import torch

def optimized_attention(x):
    return x


def alternative(x):
    return x + 1


GAIN = 0.5
patcher_class = object
scale = helpers.scale
cached = functools.lru_cache(maxsize=None)(helpers.cached)
floor = round


class Padder:
    @staticmethod
    def apply(x):
        return x


def pad(x):
    return Padder.apply(helpers.shift(x))


def fold(x):
    return scale(x) * GAIN


class Block(torch.nn.Module):
    def forward(self, x):
        return optimized_attention(fold(pad(x)))


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([Block(), Block()])

    def decode(self, z):
        for block in self.blocks:
            z = block(z)
        return z

    def late(self, z):
        from censusfix.helpers import tail
        return tail(z) + floor(cached(1)) + helpers.absent


class Vae:
    def __init__(self):
        self.first_stage_model = Model()

    def decode(self, samples):
        return patcher_class, self.first_stage_model.decode(samples)
'''


def _process():
    """``censusfix.vae`` and ``censusfix.helpers`` as one process holds them, and a VAE object built from them."""
    package = types.ModuleType("censusfix")
    package.__path__ = []
    helpers = types.ModuleType("censusfix.helpers")
    exec(compile(_HELPERS, "censusfix/helpers.py", "exec"), vars(helpers))  # noqa: S102 - fixed test text
    decoder = types.ModuleType("censusfix.vae")
    vars(decoder).update(helpers=helpers, __package__="censusfix")
    exec(compile(_DECODER, "censusfix/vae.py", "exec"), vars(decoder))  # noqa: S102 - fixed test text
    package.helpers, package.vae = helpers, decoder
    return SimpleNamespace(package=package, helpers=helpers, decoder=decoder, vae=decoder.Vae())


@pytest.fixture
def take(monkeypatch):
    """The census of one process's VAE, with that process's modules where an import inside a function finds them."""
    def take(side):
        for name, module in (("censusfix", side.package), ("censusfix.helpers", side.helpers),
                             ("censusfix.vae", side.decoder)):
            monkeypatch.setitem(sys.modules, name, module)
        return census(side.vae)
    return take


def _other(x):
    return x * 3.0


def _cached_other(n):
    return n + 2


def _own(module, fn):
    """``fn`` as ``module`` would define it: a function of another package ends the comparison."""
    return types.FunctionType(fn.__code__, vars(module), fn.__name__)


OUTSIDE = "a function from outside ComfyUI and torch"


def _again(module, name, body):
    """``name`` in ``module`` made again with another body that reads the same names."""
    exec(compile(f"def {name}(x):\n    {body}\n", f"{module.__name__} again", "exec"), vars(module))  # noqa: S102


def test_an_attention_read_without_an_adoptable_site_stays_local(take):
    side = _process()
    side.decoder.optimized_attention = None
    with pytest.raises(NoCensus, match=r"^the decoder reads an unverified attention binding in censusfix\.vae$"):
        take(side)


def test_a_global_attention_choice_is_adopted_and_restored(take, monkeypatch):
    monkeypatch.setattr(vae_decode_env, "_registry", dict)
    driver, worker = _process(), _process()
    driver.decoder.optimized_attention = driver.decoder.alternative
    expected = take(driver)
    sent = vae_decode_env.attention_bindings(driver.vae.first_stage_model)
    assert set(sent) == {"global:censusfix.vae"} and sent["global:censusfix.vae"]["code"]
    assert expected == take(worker)
    model = worker.vae.first_stage_model
    original = worker.decoder.optimized_attention
    before = model.decode(2.0)
    after = driver.vae.first_stage_model.decode(2.0)
    assert before != after
    with vae_decode_env.adopted(model, {"attention": sent}):
        assert worker.decoder.optimized_attention is worker.decoder.alternative
        assert model.decode(2.0) == after
    assert worker.decoder.optimized_attention is original
    assert model.decode(2.0) == before


def test_the_census_follows_every_name_the_decoders_code_reads_within_its_package(take):
    driver, worker = _process(), _process()
    assert driver.decoder.Block is not worker.decoder.Block
    first = take(driver)
    assert first == take(worker)
    names = set(first)
    assert {
        "global censusfix.vae.pad", "global censusfix.vae.fold", "global censusfix.vae.scale",
        "global censusfix.helpers.shift",  # read through the helpers module
        "global censusfix.helpers.inner",  # read only by another helper
        "global censusfix.helpers.tail",  # imported inside a method
        "global censusfix.vae.floor", "global censusfix.vae.cached", "global censusfix.vae.Block",
        "global censusfix.vae.Padder", "class censusfix.vae.Padder", "data censusfix.vae.GAIN",
    } <= names, sorted(names)
    assert first["data censusfix.vae.GAIN"] == "float:3fe0000000000000"
    assert first["global censusfix.vae.floor"] == "builtin:round"
    assert first["global censusfix.vae.cached"].startswith("wrapper functools._lru_cache_wrapper:")
    assert first["data censusfix.helpers.SETTING"] == "float:3ff0000000000000"
    assert not names & {"global censusfix.vae.optimized_attention", "global censusfix.vae.patcher_class"}
    assert not any(name.startswith(("global functools", "data torch")) for name in names)
    assert "global torch.nn.ModuleList" in names


@pytest.mark.parametrize("change,entry", [
    (lambda p: _again(p.decoder, "fold", "return scale(x) * GAIN * 2.0"), "global censusfix.vae.fold"),
    (lambda p: _again(p.helpers, "shift", "return inner(x) + 0.25"), "global censusfix.helpers.shift"),
    (lambda p: setattr(p.helpers, "inner", _own(p.helpers, _other)), "global censusfix.helpers.inner"),
    (lambda p: setattr(p.helpers, "tail", _own(p.helpers, _other)), "global censusfix.helpers.tail"),
    (lambda p: setattr(p.decoder, "scale", functools.wraps(p.decoder.scale)(
        _own(p.decoder, lambda x: x * 2.0 + 1.0))), "global censusfix.vae.scale"),
    (lambda p: setattr(p.decoder, "floor", abs), "global censusfix.vae.floor"),
    (lambda p: setattr(p.decoder, "cached", functools.lru_cache(maxsize=None)(_own(p.decoder, _cached_other))),
     "global censusfix.vae.cached"),
    (lambda p: setattr(p.decoder.Padder, "apply", staticmethod(_own(p.decoder, _other))), "class censusfix.vae.Padder"),
    (lambda p: setattr(p.decoder, "GAIN", 0.25), "data censusfix.vae.GAIN"),
    (lambda p: setattr(p.helpers, "SETTING", 2.0), "data censusfix.helpers.SETTING"),
], ids=["a helper of the decoder's module", "a helper read through another module", "a helper another helper calls",
        "a helper imported inside a method", "a wrapper that copies the helper's name", "a builtin swapped for another",
        "a cached helper", "a class the code calls by name", "a plain value of the decoder's module",
        "a plain value of a helper module"])
def test_a_helper_rebound_in_one_process_shows_in_its_own_entry(take, change, entry):
    driver, worker = _process(), _process()
    change(driver)
    # Replacing inner with _other also removes the sole read of SETTING.
    dropped = ["data censusfix.helpers.SETTING"] if entry == "global censusfix.helpers.inner" else []
    assert differences(take(driver), take(worker)) == [entry, *dropped]
    change(worker)
    assert differences(take(driver), take(worker)) == []


def _outside_package(step):
    """A module of another top package whose ``entry`` calls its own helper ``deep``."""
    other = types.ModuleType("censusother")
    exec(compile(f"def deep(x):\n    return x + {step}\n\n\ndef entry(x):\n    return deep(x) * 2.0\n",  # noqa: S102
                 "censusother.py", "exec"), vars(other))
    return other


def test_a_function_of_another_package_ends_the_comparison(take):
    """Both processes hold one function of another package under the same name, with the same code, and
    what it reads in its own package differs. Neither side has a census, so neither can agree."""
    driver, worker = _process(), _process()
    driver.decoder.scale, worker.decoder.scale = _outside_package(1.0).entry, _outside_package(2.0).entry
    assert driver.vae.first_stage_model.decode(1.0) != worker.vae.first_stage_model.decode(1.0)
    for side in (driver, worker):
        with pytest.raises(NoCensus, match=f"the decoder can run censusother.entry, {OUTSIDE}"):
            take(side)


def test_a_helper_replaced_by_another_function_names_itself_first(take):
    """The stock helper read names the replacement does not; those entries follow the helper's own."""
    driver, worker = _process(), _process()
    driver.decoder.fold = _own(driver.decoder, _other)
    assert differences(take(driver), take(worker)) == [
        "global censusfix.vae.fold", "data censusfix.vae.GAIN", "global censusfix.vae.scale"]


def _marked(stock, mark, original):
    def wrapper(x):
        return stock(x)

    setattr(wrapper, mark, True)
    if original is not None:
        setattr(wrapper, original, stock)
    return wrapper


@pytest.mark.parametrize("change", [
    lambda p: setattr(p.decoder, "optimized_attention", lambda q: q),
    lambda p: setattr(p.decoder, "patcher_class", dict),
], ids=["adopted attention", "a name only the VAE class reads"])
def test_what_a_driver_or_a_worker_sets_for_itself_is_no_difference(take, change):
    driver, worker = _process(), _process()
    change(driver)
    assert differences(take(driver), take(worker)) == []


@pytest.mark.parametrize(("mark", "original"), [
    ("_dgxm_uma", "__wrapped__"), ("_dgxm_local_shards", "_dgxm_orig"), ("_dgxm_cast_time", "_dgxm_stock"),
])
def test_copied_marks_do_not_make_a_function_a_package_shim(take, mark, original):
    driver = _process()
    driver.helpers.shift = _marked(driver.helpers.shift, mark, original)
    with pytest.raises(NoCensus, match=OUTSIDE):
        take(driver)


def test_a_marked_wrapper_that_keeps_no_original_is_a_function_from_outside(take):
    driver = _process()
    driver.helpers.shift = _marked(driver.helpers.shift, "_dgxm_uma", None)
    with pytest.raises(NoCensus, match=OUTSIDE):
        take(driver)


def test_the_names_a_function_reads_come_from_its_code_alone():
    from dgx_monarch.vae_decode_reads import global_reads

    def sample(x):
        import os.path
        from json import dumps

        from . import sibling  # noqa: F401 - never run
        local = x.a.b.c  # attributes of a local name: no global read
        rows = [helper_one(v) for v in x]  # noqa: F821 - never run
        return (helper_two.inner.leaf(x), rows, (lambda q: helper_three(q))(x), dumps, os.path, local,  # noqa: F821
                len(x))

    assert global_reads(sample.__code__) == {
        ("helper_one",), ("helper_two", "inner", "leaf"), ("helper_three",), ("len",),
        ("<import>", 0, "json", "dumps"), ("<import>", 1, "", "sibling"),
    }
    assert global_reads(sample.__code__) is global_reads(sample.__code__)  # once per code object


# --- the Worker's side ---------------------------------------------------------------------------


def test_a_worker_echoes_the_census_it_took_and_declines_other_code_by_name():
    driver, worker = _family(), _family()
    sent = census(driver.vae)
    reply: dict = {}
    vae_decode._same_code({"census": sent}, worker.vae, reply)
    assert reply == {"census": digest(sent)}
    reply = {}
    with pytest.raises(vae_decode_env.Decline, match="no decoder census"):
        vae_decode._same_code({}, worker.vae, reply)
    assert reply == {}

    worker.Block.forward = _patched_forward
    reply = {}
    with pytest.raises(vae_decode_env.Decline, match=r"differs from the driver's in class .*\.Block: a custom node"):
        vae_decode._same_code({"census": sent}, worker.vae, reply)
    assert reply["census"] not in ("", digest(sent))
    # Another patch release by itself is no difference: both compile the same code, and it splits. A Worker
    # on another minor version declines before it takes a census (tests/test_vae_decode_pythons.py).
    release = f"{sys.version_info[0]}.{sys.version_info[1]}.99"
    elsewhere = {**sent, "python": release}
    assert digest(elsewhere) == digest(sent) and differences(elsewhere, sent) == []
    reply = {}
    vae_decode._same_code({"census": elsewhere}, _family().vae, reply)
    assert reply == {"census": digest(sent)}
    # Where the code does differ too, the reason names both Pythons beside the entries.
    with pytest.raises(vae_decode_env.Decline, match=r"in global torch\.cat, global torch\.nn\.ModuleList, "
                                                     r"held the VAE object\.memory_used_decode and \d+ more "
                                                     rf"\(this host runs Python 3\.\d+\.\d+, the driver {re.escape(release)}\): "):
        vae_decode._same_code({"census": {**dict.fromkeys(sent, "other"), "python": release}}, _family().vae, {})

    other = _family()
    other.vae.first_stage_model.register_forward_hook(lambda m, a, out: out)
    reply = {}
    with pytest.raises(vae_decode_env.Decline, match="cannot be held to the driver's code: a forward hook is set"):
        vae_decode._same_code({"census": sent}, other.vae, reply)
    assert reply == {"census": ""}
    with pytest.raises(vae_decode_env.Decline, match="the driver sent no readable census"):
        vae_decode._same_code({"census": "text"}, _family().vae, {})


def test_a_reply_counts_only_with_the_census_the_driver_sent():
    told: list[str] = []
    accept = vae_decode_remote.acceptor(torch.float32, lambda unit: (1, 3, 8), census="abc", differs=told.append,
                                        **destination())
    good = {"schema": 4, **destination(), "ok": True, "unit": 0, "host": "sibling", "census": "abc",
            "output": torch.zeros(1, 3, 8)}
    assert accept(good, 0) is None
    without = {key: value for key, value in good.items() if key != "census"}
    assert "answered without the code census this driver sent; update the driver and the Workers" in accept(without, 0)
    assert "declined: no room" in accept({**without, "ok": False, "reason": "no room"}, 0)
    assert told == []
    other = accept({**good, "census": "xyz"}, 0)
    assert "rank 1 on sibling cannot decode with this driver's VAE code" in other and told == [other]
    declined = accept({**good, "ok": False, "census": "", "reason": "a forward hook is set on first_stage_model"}, 0)
    assert "a forward hook is set on first_stage_model" in declined and told == [other, declined]
    assert accept({**good, "schema": 2}, 0) is not None


# --- the driver's decode -------------------------------------------------------------------------


class _Handle:
    def __init__(self):
        self.lock = threading.RLock()
        self.setup_key, self.worker_args_key, self.setup_generation = ("topology",), ("policy",), 1
        self.setup_cleanup_state, self.defunct, self.teardown_complete = None, False, False
        self.world, self.gpus_per_host = 2, 1
        self.config = SimpleNamespace(worker_args={"worker_vae_decode": "auto"}, source="c.toml", hosts=())


class _WorkerRank:
    """One Worker rank: it holds its own process's VAE and answers as ``actor.vae_decode.run`` does."""

    def __init__(self, vae):
        self.vae = vae
        self.asked: list[int] = []

    def sender(self, handle, token, base, inputs):
        def send(rank, unit):
            self.asked.append(unit)
            request = with_input({**base, "unit": unit}, inputs[unit])
            reply = {"schema": 4, "unit": unit, "host": "sibling",
                     **vae_decode_remote.address(handle, rank, base["context"])}
            try:
                vae_decode._same_code(request, self.vae, reply)
                fsm = self.vae.first_stage_model
                run = fsm.decode if base["kind"] == MULTIDIM else fsm._adaptive_decode
                reply.update(ok=True, output=run(request["input"]))
            except vae_decode_env.Decline as decline:
                reply.update(ok=False, reason=str(decline))
            return reply
        return send

    @staticmethod
    def waiter(handle):
        return lambda reply, _timeout_s: reply


@pytest.fixture
def driver_side(monkeypatch, caplog):
    """The driver's ``_open`` with a live mesh of one remote rank; the census itself is the real one."""
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    handle = _Handle()
    monkeypatch.setattr(vae_decode_route, "_ARMED", object())
    monkeypatch.setattr(vae_decode_route, "armed_handle", lambda: handle)
    monkeypatch.setattr(vae_decode_route, "_interrupt", lambda: None)
    monkeypatch.setattr(vae_decode_remote, "remote_ranks", lambda _handle: [1])
    source = {"folder": "vae", "name": "x.safetensors", "signature": "s", "metadata": None, "dtype": "torch.float32"}
    monkeypatch.setattr(vae_decode_remote, "vae_source", lambda _vae, **_kwargs: dict(source))
    # These VAEs are stand-ins with no file: tests/test_vae_weight_fingerprint.py holds the digest.
    monkeypatch.setattr(vae_decode_remote, "weighed_source", lambda _vae: {**source, "weight_fingerprint": "w"})
    monkeypatch.setattr("dgx_monarch.vae_decode_env.describe", lambda _vae: {"vae_class": "x"})

    def install(kind, rank=None):
        family = Family("test", kind, frozenset({DECODE, DECODE_TILED}))
        monkeypatch.setattr(vae_decode_route, "classify", lambda _vae: (family, ""))
        if rank is None:
            monkeypatch.setattr(vae_decode_remote, "sender", lambda *_args: pytest.fail("a unit left this driver"))
        else:
            monkeypatch.setattr(vae_decode_remote, "sender", rank.sender)
            monkeypatch.setattr(vae_decode_remote, "waiter", rank.waiter)

    return install


def _lines(caplog, level):
    return [record.getMessage() for record in caplog.records
            if record.name == "dgx_monarch.vae_decode" and record.levelno == level]


def _row_loop(samples, function, tile, overlap, upscale_amount, out_channels, output_device, downscale=False,
              index_formulas=None, pbar=None):
    """A tile loop in one dimension, with the stock loop's arguments: each tile is a view of ``samples``."""
    return torch.cat([function(samples[..., start:start + tile[0]])
                      for start in range(0, samples.shape[-1], tile[0])], dim=-1)


def _tile_arguments(samples, function):
    return {"samples": samples, "function": function, "tile": (8,), "overlap": 0, "upscale_amount": 1,
            "out_channels": 3, "output_device": "cpu", "downscale": False, "index_formulas": None, "pbar": None}


def _slow_once(function, rank, asked, before=0, delay_s=0.3, limit_s=20.0):
    """Hold the driver on its first unit until ``rank`` was asked ``asked`` times, the test piece being
    the first, and then a moment longer, so a slow machine does not leave every unit to the driver.
    ``before`` counts the calls ahead of that unit."""
    calls = itertools.count()

    def held(x):
        if next(calls) == before:
            until = time.monotonic() + limit_s
            while len(rank.asked) < asked and time.monotonic() < until:
                time.sleep(0.005)
            time.sleep(delay_s)
        return function(x)
    return held


@pytest.mark.parametrize("change,expected,method", [
    (lambda f: setattr(f.vae.first_stage_model, "decode", lambda x: x[:, :3].to(torch.float32) * 3.0),
     "first_stage_model holds a decode of its own in front of", "decode"),
    (lambda f: f.vae.first_stage_model.blocks[1].register_forward_hook(lambda m, a, out: out * 2.0),
     "a forward hook is set on first_stage_model.blocks.1 (_forward_hooks)", "decode_temporal"),
    (lambda f: setattr(f.vae.first_stage_model, "_pixels", lambda z: z[:, :3] * 3.0),
     "first_stage_model holds a _pixels of its own in front of", "decode_temporal"),
], ids=["decode replaced on the model", "a forward hook on an inner block", "a method below the H3 chunk decode"])
def test_a_vae_changed_as_no_worker_can_hold_decodes_here_and_is_told_once(driver_side, caplog, change, expected,
                                                                            method):
    stock, driver = _family(), _family()
    change(driver)
    torch.manual_seed(5)
    z = torch.randn(1, 6, 23, 4, 4)
    expected_image = getattr(driver.vae.first_stage_model, method)(z)
    assert not _same_bytes(expected_image, getattr(stock.vae.first_stage_model, method)(z))  # the change shows

    def decode(self, samples_in):
        return getattr(self.first_stage_model, method)(samples_in)

    driver_side(H3_CHUNK if method == "decode_temporal" else MULTIDIM)
    routed = vae_decode_route._entry_wrapper(decode, DECODE_TILED)
    for _ in range(3):
        assert _same_bytes(routed(driver.vae, z), expected_image)
    warnings, infos = _lines(caplog, logging.WARNING), _lines(caplog, logging.INFO)
    assert len(warnings) == 1 and expected in warnings[0] and "decoded here with this driver's code" in warnings[0]
    assert len(infos) == 3 and all(line.startswith("VAE decode not split (") and expected in line for line in infos)


def test_a_class_patched_on_the_driver_alone_is_declined_by_the_worker_once_and_decodes_here(driver_side, caplog, monkeypatch):
    from vae_decode_witness import driver_example

    driver, worker = _family(), _family()
    stock_forward = driver.Block.forward
    driver.Block.forward = _patched_forward
    torch.manual_seed(6)
    samples = torch.randn(1, 6, 64)
    fsm = driver.vae.first_stage_model
    expected_image = _row_loop(**_tile_arguments(samples, fsm.decode))
    assert not _same_bytes(expected_image, _row_loop(**_tile_arguments(samples, worker.vae.first_stage_model.decode)))
    rank = _WorkerRank(worker.vae)
    driver_side(MULTIDIM, rank)

    route = vae_decode_route._open(driver.vae, samples, DECODE_TILED)
    assert route is not None and route.census == census(driver.vae)
    operation = _slow_once(fsm.decode, rank, 1)
    driver_example(monkeypatch, driver.vae, rank, _row_loop, operation)
    split = route.split_multidim(_row_loop, _tile_arguments(samples, operation))
    assert _same_bytes(split, expected_image)
    asked = len(rank.asked)  # the units in flight when the first answer came: a rank keeps two at most
    assert 1 <= asked <= 2 and not route.record.remote and route.record.local == route.record.units == 8
    assert len(route.record.failures) == 1 and ".Block: a custom node changed it on one host only" in route.record.failures[0]
    assert "rank 1 on sibling cannot decode with this driver's VAE code" in route.record.failures[0]

    # From here that VAE's decodes stay on the driver, and no rank is asked again.
    for _ in range(2):
        assert vae_decode_route._open(driver.vae, samples, DECODE_TILED) is None
    assert len(rank.asked) == asked
    warnings = _lines(caplog, logging.WARNING)
    assert len(warnings) == 1 and "cannot decode with this driver's VAE code" in warnings[0]
    # One log line finds a decline, a false one too: it names the class whose code differs, and no code.
    assert "differs from the driver's in class " in warnings[0] and ".Block:" in warnings[0]
    assert all(".Block" in line for line in _lines(caplog, logging.INFO)) and len(_lines(caplog, logging.INFO)) == 2

    # With the patch gone the driver's census is another one: the Workers are asked again, and it splits.
    driver.Block.forward = stock_forward
    route = vae_decode_route._open(driver.vae, samples, DECODE_TILED)
    assert route is not None
    stock_image = _row_loop(**_tile_arguments(samples, fsm.decode))
    operation = _slow_once(fsm.decode, rank, asked + 2)
    driver_example(monkeypatch, driver.vae, rank, _row_loop, operation)
    assert _same_bytes(route.split_multidim(_row_loop, _tile_arguments(samples, operation)), stock_image)
    assert sum(route.record.remote.values()) >= 1 and not route.record.failures


def test_a_patch_below_the_h3_chunk_decode_on_the_driver_alone_decodes_here(driver_side, monkeypatch):
    from vae_decode_witness import h3_example

    driver, worker = _family(), _family()
    driver.Model._pixels = lambda self, z: z[:, :3] * 3.0 + 0.5
    torch.manual_seed(7)
    z = torch.randn(1, 6, 23, 4, 4)
    fsm = driver.vae.first_stage_model
    expected_image = fsm.decode_temporal(z)
    assert not _same_bytes(expected_image, worker.vae.first_stage_model.decode_temporal(z))
    rank = _WorkerRank(worker.vae)
    driver_side(H3_CHUNK, rank)
    route = vae_decode_route._open(driver.vae, z, DECODE)
    assert route is not None
    # The driver decodes the test piece with this method too, before any rank is asked.
    slow = _slow_once(functools.partial(driver.Model._adaptive_decode, fsm), rank, 1, before=1)
    monkeypatch.setattr(driver.Model, "_adaptive_decode", lambda self, z, frames=slice(None): slow(z))
    h3_example(monkeypatch, driver.vae, rank)
    assert _same_bytes(route.split_h3(fsm, z), expected_image)
    assert 1 <= len(rank.asked) <= 2 and not route.record.remote and len(route.record.failures) == 1
    assert ".Model: a custom node changed it on one host only" in route.record.failures[0]


def test_an_old_workers_reply_is_refused_for_its_schema_whatever_census_it_echoes(driver_side, monkeypatch):
    """It decodes with another attention than the driver and echoes the census of its own VAE: the schema
    of its reply is read first, so neither is looked at and no unit of it counts."""
    from vae_decode_witness import driver_example

    def stock(x):
        return x * 2

    @functools.wraps(stock)
    def changed(x):
        return stock(x) + 1

    def forward(self, x):
        return self.optimized_attention(x)

    driver, worker = _family(), _family()
    for side, fn in ((driver, changed), (worker, stock)):
        side.Block.forward = forward
        for block in side.vae.first_stage_model.blocks:
            block.optimized_attention = fn
    fsm = driver.vae.first_stage_model
    samples = torch.ones(1, 6, 64)
    expected = _row_loop(**_tile_arguments(samples, fsm.decode))
    assert not _same_bytes(expected, worker.vae.first_stage_model.decode(samples))

    class OldRank(_WorkerRank):
        def sender(self, handle, token, base, inputs):
            def send(rank, unit):
                self.asked.append(unit)
                return {"schema": 1, "rank": rank, "unit": unit, "ok": True,
                        "census": digest(census(self.vae)), "output": self.vae.first_stage_model.decode(inputs[unit])}
            return send

    rank = OldRank(worker.vae)
    driver_side(MULTIDIM, rank)
    monkeypatch.setattr(vae_decode_env, "_registry", lambda: {})
    monkeypatch.setattr(vae_decode_env, "describe", lambda vae: {
        "vae_class": "x", "attention": vae_decode_env.attention_bindings(vae.first_stage_model),
    })

    route = vae_decode_route._open(driver.vae, samples, DECODE_TILED)
    assert route is not None
    operation = _slow_once(fsm.decode, rank, 1)
    driver_example(monkeypatch, driver.vae, rank, _row_loop, operation)
    result = route.split_multidim(_row_loop, _tile_arguments(samples, operation))
    assert rank.asked and _same_bytes(result, expected)
    assert not route.record.remote and route.record.local == route.record.units == 8
    assert len(route.record.failures) == 1 and "without the current decode proof" in route.record.failures[0]


def test_patched_h3_chunk_stays_on_its_driver_under_the_real_policy(driver_side):
    driver = _family()
    samples = torch.arange(6 * 23, dtype=torch.float32).reshape(1, 6, 23, 1, 1)
    model = driver.vae.first_stage_model
    before = model.decode_temporal(samples)
    driver.Model._pixels = lambda self, z: z[:, :3] * 3.0 + 0.5
    expected = model.decode_temporal(samples)
    assert not _same_bytes(before, expected)
    driver_side(H3_CHUNK)
    route = vae_decode_route._open(driver.vae, samples, DECODE)
    assert route is not None
    assert _same_bytes(route.split_h3(model, samples), expected)
    assert not route.record.remote and not route.record.failures
    assert len(route._notes) == 1 and "unreviewed" in route._notes[0]


def test_matching_unreviewed_block_stays_local_with_its_own_result(driver_side):
    driver, worker = _family(), _family()
    samples = torch.arange(6 * 64, dtype=torch.float32).reshape(1, 6, 64)
    fsm = driver.vae.first_stage_model
    arguments = _tile_arguments(samples, fsm.decode)
    stock = _row_loop(**arguments)
    for family in (driver, worker):
        family.Block.forward = _patched_forward
    assert census(driver.vae) == census(worker.vae)
    expected = _row_loop(**arguments)
    assert not _same_bytes(expected, stock)
    driver_side(MULTIDIM)  # constructing a sender fails this test
    route = vae_decode_route._open(driver.vae, samples, DECODE_TILED)
    assert route is not None
    result = route.run(lambda: route.split_multidim(_row_loop, arguments))
    assert _same_bytes(result, expected)
    assert not route.record.remote and not route.record.failures
    assert "unreviewed" in route.record.reason and "driver" in route.record.reason


@pytest.fixture
def reviewed_row_loop(monkeypatch):
    """Only this pair's protocol test supplies a definition of its synthetic unit."""
    def install(driver, worker, operation):
        def review(vae, kind, loop, function, *, route=None):
            assert vae is driver.vae and kind == MULTIDIM
            assert loop is _row_loop and function is operation
            assert driver.Block.forward is worker.Block.forward is _patched_forward
            assert census(driver.vae) == census(worker.vae)

        monkeypatch.setattr(vae_decode_route, "review_driver", review)
    return install


def test_the_same_code_on_both_sides_splits_and_every_unit_carries_the_census(driver_side, reviewed_row_loop):
    driver, worker = _family(), _family()
    for family in (driver, worker):  # an extension loaded on both hosts patched both the same way
        family.Block.forward = _patched_forward
    torch.manual_seed(8)
    samples = torch.randn(1, 6, 64)
    fsm = driver.vae.first_stage_model
    expected_image = _row_loop(**_tile_arguments(samples, fsm.decode))
    rank = _WorkerRank(worker.vae)
    driver_side(MULTIDIM, rank)
    operation = _slow_once(fsm.decode, rank, 2)
    reviewed_row_loop(driver, worker, operation)
    route = vae_decode_route._open(driver.vae, samples, DECODE_TILED)
    split = route.split_multidim(_row_loop, _tile_arguments(samples, operation))
    assert _same_bytes(split, expected_image)
    # The first request is the test piece.
    assert sum(route.record.remote.values()) == len(rank.asked) - 1 >= 1 and not route.record.failures


def test_a_worker_from_before_the_census_takes_no_unit(driver_side, monkeypatch):
    """It would decode unchecked: its reply carries an older schema, which the driver reads first, so the
    driver keeps the unit. A reply of today's schema without a census is held above."""
    from vae_decode_witness import driver_example

    driver = _family()

    class _OldRank(_WorkerRank):
        def sender(self, handle, token, base, inputs):
            def send(rank, unit):
                self.asked.append(unit)
                return {"schema": 1, "ok": True, "unit": unit, "rank": rank, "host": "sibling",
                        "output": self.vae.first_stage_model.decode(inputs[unit])}
            return send

    torch.manual_seed(9)
    samples = torch.randn(1, 6, 64)
    fsm = driver.vae.first_stage_model
    rank = _OldRank(_family().vae)
    driver_side(MULTIDIM, rank)
    route = vae_decode_route._open(driver.vae, samples, DECODE_TILED)
    operation = _slow_once(fsm.decode, rank, 1)
    driver_example(monkeypatch, driver.vae, rank, _row_loop, operation)
    split = route.split_multidim(_row_loop, _tile_arguments(samples, operation))
    assert _same_bytes(split, _row_loop(**_tile_arguments(samples, fsm.decode)))
    assert not route.record.remote and "without the current decode proof" in route.record.failures[0]
    assert vae_decode_route._open(driver.vae, samples, DECODE_TILED) is not None  # not a code difference: asked again
