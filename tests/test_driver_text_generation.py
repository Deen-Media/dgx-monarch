"""driver_text_generation.py: text generation where ComfyUI builds no queue for the text model's cache.

The first half needs no ComfyUI: what the hook answers at node import, and what
it does around a stand-in for ComfyUI's method. The second half runs real
ComfyUI on the CPU, a small Qwen3.5 text model with random weights over a cache
that ComfyUI's dynamic loader holds. Only comfy_aimdo's native memory and its
file calls are stand-ins there (vae_dynamic_loader_helpers.py). Those cases skip
where ComfyUI is not importable, and the comfy-canary job runs them.

No test runs the loop that drafts several tokens and verifies them in one step
(MTP, ``_generate_mtp`` in comfy/text_encoders/qwen35.py). Only a GPU run can show
the real address range, pinned memory, a linear layer's step of one token
(comfy-kitchen's kernels for it need a GPU) and Generate Text from the prompt to
the answer.
"""
from __future__ import annotations

import contextlib
import ctypes
import logging
import re
import sys
import warnings
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from comfy_version_helpers import skip_or_fail
from dgx_monarch import driver_text_generation as text
from real_comfy_helpers import real_comfy
from vae_dynamic_loader_helpers import DEVICE, Vbar, dynamic_patcher, native

REPO = Path(__file__).resolve().parents[1]
MOVING_CACHE_RELEASE = (0, 48, 0)  # the first ComfyUI whose text cache moves (FixedKV.cast)
ERROR = "Writable weights require prefetch"
LLAMA, PREFETCH = "comfy.text_encoders.llama", "comfy.model_prefetch"
ROOM, PROMPT, STEPS = 12, 5, 4


# The hook without ComfyUI


class _Weight(torch.nn.Module):
    """One weight that ComfyUI moves, as far as ``WritableWeight.access`` looks at it."""

    comfy_cast_weights = True

    def __init__(self):
        super().__init__()
        self._v = object()


def _stand_ins(monkeypatch):
    """ComfyUI's two modules, each call noted; ``cast`` raises where ComfyUI's does."""
    calls: list[tuple] = []

    class FixedKV:
        def __init__(self, storage=None):
            self.storage = storage

        @contextlib.contextmanager
        def cast(self, device, *, note=None):
            for weight in () if self.storage is None else self.storage.values():
                assert not weight.comfy_cast_weights or hasattr(weight, "_prefetch"), ERROR
            calls.append(("open", device, note))
            try:
                yield "opened"
            finally:
                calls.append(("close",))

    def pin_modules(weights, device):
        calls.append(("ready", list(weights), device))
        for weight in weights:
            weight._prefetch = {}

    def cleanup_prefetched_modules(module, weights):
        calls.append(("release", module, list(weights)))
        for weight in weights:
            if hasattr(weight, "_prefetch"):
                del weight._prefetch

    llama, prefetch = ModuleType(LLAMA), ModuleType(PREFETCH)
    llama.FixedKV = FixedKV
    prefetch.pin_modules, prefetch.cleanup_prefetched_modules = pin_modules, cleanup_prefetched_modules
    monkeypatch.setitem(sys.modules, LLAMA, llama)
    monkeypatch.setitem(sys.modules, PREFETCH, prefetch)
    return SimpleNamespace(FixedKV=FixedKV, llama=llama, prefetch=prefetch, calls=calls)


def _storage():
    return torch.nn.ModuleDict({"key": _Weight(), "value": _Weight()})


def test_a_cache_that_no_queue_made_ready_is_made_ready_and_released(monkeypatch):
    fake = _stand_ins(monkeypatch)
    cache = fake.FixedKV(_storage())
    weights = list(cache.storage.values())
    with pytest.raises(AssertionError, match=ERROR), cache.cast("gpu"):
        pass
    assert text.install_driver() == text.INSTALLED
    with cache.cast("gpu", note="kept") as value:
        assert value == "opened"
    assert fake.calls == [("ready", weights, "gpu"), ("open", "gpu", "kept"), ("close",), ("release", None, weights)]


@pytest.mark.parametrize("case", ["in GPU memory", "no loader", "ready"])
def test_a_cache_that_comfyui_opens_itself_is_left_to_it(monkeypatch, case):
    fake = _stand_ins(monkeypatch)
    cache = fake.FixedKV(None if case == "in GPU memory" else _storage())
    for weight in () if cache.storage is None else cache.storage.values():
        if case == "no loader":
            weight.comfy_cast_weights = False
        else:
            weight._prefetch = {}
    assert text.install_driver() == text.INSTALLED
    with cache.cast("gpu"):
        pass
    assert fake.calls == [("open", "gpu", None), ("close",)]
    assert case != "ready" or all(hasattr(weight, "_prefetch") for weight in cache.storage.values())


def test_only_the_weights_that_are_not_ready_are_made_ready(monkeypatch):
    fake = _stand_ins(monkeypatch)
    cache = fake.FixedKV(_storage())
    cache.storage["key"]._prefetch = {}
    text.install_driver()
    with cache.cast("gpu"):
        pass
    assert fake.calls[0] == ("ready", [cache.storage["value"]], "gpu")
    assert hasattr(cache.storage["key"], "_prefetch"), "who made it ready releases it"


def test_the_log_says_once_that_it_acted(monkeypatch, caplog):
    fake = _stand_ins(monkeypatch)
    text.install_driver()
    with caplog.at_level(logging.INFO, logger=text.log.name):
        with fake.FixedKV().cast("gpu"):
            pass
        assert not caplog.records
        for _layer in range(3):
            with fake.FixedKV(_storage()).cast("gpu"):
                pass
    [record] = caplog.records
    entry = (REPO / "docs/TROUBLESHOOTING.md").read_text(encoding="utf-8").split("\n## 164. ")[1].split("\n## ")[0]
    assert f"`{record.getMessage()}`" in " ".join(entry.split()) and ERROR in entry.splitlines()[0]


def test_a_second_install_does_not_wrap_again(monkeypatch):
    fake = _stand_ins(monkeypatch)
    assert text.install_driver() == text.INSTALLED
    first = fake.FixedKV.cast
    assert text.install_driver() == text.INSTALLED and fake.FixedKV.cast is first


def test_a_comfyui_whose_text_cache_does_not_move_is_left_alone(monkeypatch, caplog):
    fake = _stand_ins(monkeypatch)
    del fake.FixedKV.cast
    assert text.install_driver() == text.NOT_NEEDED and not hasattr(fake.FixedKV, "cast")
    del fake.llama.FixedKV
    assert text.install_driver() == text.NOT_NEEDED
    monkeypatch.delitem(sys.modules, LLAMA)
    assert text.install_driver() == text.NO_COMFY and LLAMA not in sys.modules
    assert not caplog.records


@pytest.mark.parametrize("gone", ["pin_modules", "cleanup_prefetched_modules", "the module"])
def test_a_comfyui_without_the_two_calls_gets_one_warning(monkeypatch, caplog, gone):
    fake = _stand_ins(monkeypatch)
    stock = fake.FixedKV.cast
    if gone == "the module":
        monkeypatch.delitem(sys.modules, PREFETCH)
    else:
        delattr(fake.prefetch, gone)
    assert text.install_driver() == text.UNKNOWN and fake.FixedKV.cast is stock
    [record] = caplog.records
    assert record.levelno == logging.WARNING and ERROR in record.getMessage()


def test_installing_never_raises(monkeypatch, caplog):
    class Broken(ModuleType):
        def __getattr__(self, name):
            raise (RuntimeError if name == "FixedKV" else AttributeError)(f"no {name} here")

    monkeypatch.setitem(sys.modules, LLAMA, Broken(LLAMA))
    assert text.install_driver() == text.UNKNOWN
    assert "no FixedKV here" in caplog.text


def test_the_entrypoint_installs_it():
    source = (REPO / "__init__.py").read_text(encoding="utf-8")
    assert source.index("driver_text_generation.install_driver()") > source.index("from dgx_monarch.nodes import")


# Real ComfyUI


@pytest.fixture(scope="module")
def comfy():
    names = {"options": "comfy.options", "utils": "comfy.utils", "memory": "comfy.memory_management",
             "management": "comfy.model_management", "prefetch": PREFETCH, "llama": LLAMA,
             "qwen35": "comfy.text_encoders.qwen35"}
    with real_comfy("driver-text-generation", *names.values()) as (ops, *modules):
        yield SimpleNamespace(ops=ops, **dict(zip(names, modules, strict=True)))


class _Vbar(Vbar):
    """``Vbar`` for a model that writes: what goes is written back first, and there may be no room at all."""

    def __init__(self, size, device, pageout_callback=None):
        super().__init__(size, device)
        self.write_back, self.no_room, self.fails_at = pageout_callback, False, None

    def fault(self, address, size):
        if address == self.fails_at:
            raise RuntimeError("the address range failed")
        return None if self.no_room else super().fault(address, size)

    def evict(self):
        assert not self.pinned
        for address, (_generation, copy) in self.copies.items():
            if copy is not None:
                self.write_back(address - self.base_addr, copy.numel())
                copy.fill_(0xA5)  # who still reads the old copy reads garbage
        super().evict()


@pytest.fixture
def moving(comfy, monkeypatch):
    """Caches that ComfyUI's dynamic loader holds, as under ``--disable-async-offload``."""
    if not hasattr(comfy.llama.FixedKV, "cast"):
        skip_or_fail(comfy.options, "FixedKV.cast", MOVING_CACHE_RELEASE)
    import comfy_aimdo.host_buffer
    import comfy_aimdo.model_vbar

    stock_read, kept = comfy.memory.read_tensor_file_slice_into, []

    def read(tensor, destination, stream=None, destination2=None):
        """The native read goes to a GPU address; a CPU one takes ComfyUI's own read into host memory."""
        if destination is None:
            destination, destination2 = destination2, None
        return stock_read(tensor, destination, stream=stream, destination2=destination2)

    def write(file, offset, size, address):
        file.seek(offset)
        assert file.write(ctypes.string_at(address, size)) == size

    native(monkeypatch)
    monkeypatch.setattr(comfy_aimdo.model_vbar, "ModelVBAR", _Vbar)
    monkeypatch.setattr(comfy_aimdo.host_buffer, "write_host_to_file", write)
    monkeypatch.setattr(comfy.memory, "read_tensor_file_slice_into", read)
    monkeypatch.setattr(comfy.management, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(comfy.management, "DISABLE_PINNED_MEMORY", True)
    monkeypatch.setattr(comfy.management, "NUM_STREAMS", 0)
    monkeypatch.setattr(comfy.llama.FixedKV, "cast", comfy.llama.FixedKV.cast)  # ComfyUI's own again after the test

    def build(holder):
        """The caches and the address range that holds them. The loader is kept until the test ends."""
        caches = holder.caches
        state, file = comfy.utils.create_safetensors(holder.state_dict())
        holder.load_state_dict(state, assign=True)
        patcher = dynamic_patcher(holder, DEVICE, torch.device("cpu"))
        kept.append((patcher, file))
        patcher.load(DEVICE)
        assert all(hasattr(weight, "_v") for cache in caches for weight in cache.storage.values())
        return SimpleNamespace(caches=caches, vbar=holder.dynamic_vbars[DEVICE])

    yield build
    comfy.prefetch.cleanup_prefetch_queues()
    for _patcher, file in kept:
        file.close()


def _model(comfy, *layer_types):
    """Layers of Qwen3.5 with random weights.

    ``method`` is set, with no function behind it, so that a step of one token takes ComfyUI's
    general attention: the kernel it takes otherwise needs a GPU.
    """
    config = comfy.qwen35.Qwen35Config(
        vocab_size=8, hidden_size=32, intermediate_size=64, num_hidden_layers=len(layer_types),
        num_attention_heads=2, num_key_value_heads=2, head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8, layer_types=list(layer_types))
    built = comfy.qwen35.Qwen35Transformer(config, dtype=torch.float32, ops=comfy.ops.disable_weight_init)
    generator = torch.Generator().manual_seed(11)
    for parameter in built.parameters():
        parameter.data = torch.randn(parameter.shape, generator=generator) * 0.2
    for layer in built.layers:
        if layer.layer_type == "full_attention":
            layer.self_attn.comfy_attention.method = "general"
    return built


@pytest.fixture
def model(comfy):
    return _model(comfy, "full_attention", "full_attention")


def _caches(comfy, model):
    """The caches that ComfyUI builds for the model's layers, not yet held by a loader."""
    kind = comfy.qwen35.Qwen35
    parts = SimpleNamespace(model=model, init_layer_caches=getattr(kind, "init_layer_caches", None))
    return kind.init_kv_cache(parts, 1, ROOM, torch.device("cpu"), torch.float32)


def _in_memory(holder):
    """The same caches as plain tensors, which nothing moves."""
    for cache in holder.caches:
        cache.storage = None
        for owner, name in cache.state_tensors().values():
            setattr(owner, name, torch.zeros_like(getattr(owner, name), device="cpu"))
    return holder.caches


@torch.inference_mode()
def _written(model, caches, after_each_step=lambda: None, steps=STEPS):
    """What the model answers to a prompt and to each token after it, through ComfyUI's own forward."""
    tokens = torch.randn(1, PROMPT + steps, 32, generator=torch.Generator().manual_seed(12))
    answers = []
    for start, stop in [(0, PROMPT)] + [(PROMPT + step, PROMPT + step + 1) for step in range(steps)]:
        answers.append(model.forward(None, embeds=tokens[:, start:stop].clone(), past_key_values=caches)[0].clone())
        after_each_step()
    return answers


def _same(left, right):
    return len(left) == len(right) and all(torch.equal(a, b) for a, b in zip(left, right, strict=True))


def _nothing_held(held):
    return not held.vbar.pinned and not any(
        hasattr(weight, "_prefetch") for cache in held.caches for weight in cache.storage.values())


def test_comfyui_alone_raises_the_known_error_or_writes_the_right_text(comfy, moving, model):
    """The known error is why the correction is there. A ComfyUI that writes the right text without it
    has mended this: that passes too, with a warning that the correction can go."""
    expected = _written(model, _in_memory(_caches(comfy, model)))
    held = moving(_caches(comfy, model))
    try:
        answers = _written(model, held.caches)
    except AssertionError as error:
        assert str(error) == ERROR
        return
    assert _same(answers, expected)
    warnings.warn("ComfyUI opens the cache of a text model without asynchronous offloading on its own now: "
                  "src/dgx_monarch/driver_text_generation.py can go", stacklevel=1)


@pytest.mark.parametrize("memory", ["stays", "is evicted", "has no room"])
def test_the_text_is_the_one_of_a_cache_in_memory(comfy, moving, model, memory):
    expected = _written(model, _in_memory(_caches(comfy, model)))
    assert not _same(expected[1:2], expected[2:3])
    held = moving(_caches(comfy, model))
    held.vbar.no_room = memory == "has no room"
    assert text.install_driver() == text.INSTALLED
    answers = _written(model, held.caches, held.vbar.evict if memory == "is evicted" else lambda: None)
    assert _same(answers, expected)
    assert _nothing_held(held) and all(cache.key.is_meta and cache.value.is_meta for cache in held.caches)


@pytest.mark.parametrize("no_room", [False, True])
def test_a_prompt_through_a_linear_layer_leaves_the_same_state(comfy, moving, no_room):
    """Qwen3.5 mixes linear and attention layers. The prompt only: the next step of a linear layer needs a GPU."""
    mixed = _model(comfy, "linear_attention", "full_attention")
    plain = _in_memory(_caches(comfy, mixed))
    expected = _written(mixed, plain, steps=0)
    held = moving(_caches(comfy, mixed))
    held.vbar.no_room = no_room
    text.install_driver()
    assert _same(_written(mixed, held.caches, held.vbar.evict, steps=0), expected)
    for cache, other in zip(held.caches, plain, strict=True):
        assert bool(other.key.any()) and bool(other.value.any())
        with cache.cast(DEVICE):
            assert _same([getattr(*field) for field in cache.state_tensors().values()],
                         [getattr(*field) for field in other.state_tensors().values()])
    assert _nothing_held(held)


def test_the_queue_comfyui_builds_with_streams_is_not_touched(comfy, moving, model, monkeypatch):
    monkeypatch.setattr(comfy.management, "NUM_STREAMS", 2)
    stock_pin, made = comfy.prefetch.pin_modules, []

    def pin_modules(weights, *args, **kwargs):
        made.append((len(weights), len(args), sorted(kwargs)))
        return stock_pin(weights, *args, **kwargs)

    monkeypatch.setattr(comfy.prefetch, "pin_modules", pin_modules)
    expected = _written(model, moving(_caches(comfy, model)).caches)
    stock, made[:] = list(made), []
    assert stock, "ComfyUI made its cache ready in its queue"
    assert text.install_driver() == text.INSTALLED
    assert _same(_written(model, moving(_caches(comfy, model)).caches), expected) and made == stock


@pytest.mark.parametrize("no_room", [False, True])
def test_every_kind_of_cache_keeps_what_was_written(comfy, moving, no_room):
    """Qwen3.5's linear layers and the INT8 cache hold more tensors than key and value.

    Their kernels need a GPU, so this writes each tensor itself. The second time all caches are
    open at once, as after a verify step of the draft head.
    """
    linear = comfy.qwen35.LinearKV(torch.zeros(1, 6, 3, device="meta"), torch.zeros(1, 2, 4, 4, device="meta"), 0, None, None)
    for name in ("qkv_buf", "proj_buf", "gates_buf", "sumsq_buf"):
        setattr(linear, name, torch.zeros(1, 5, device="meta"))
    kind = comfy.llama.Int8FixedKVCache
    packed = kind.zeros(1, 2, 512, 256, "meta", torch.bfloat16, kind.shared(1, "cpu"))
    held = moving(comfy.llama.KVCacheModel([linear, packed]))
    held.vbar.no_room = no_room
    text.install_driver()
    for cache in held.caches:
        assert len(cache.state_tensors()) > 2
        with cache.cast(DEVICE):
            for number, (owner, name) in enumerate(cache.state_tensors().values(), 1):
                getattr(owner, name).fill_(number)
    held.vbar.evict()
    with contextlib.ExitStack() as opened:
        for cache in held.caches:
            opened.enter_context(cache.cast(DEVICE))
        for cache in held.caches:
            for number, (owner, name) in enumerate(cache.state_tensors().values(), 1):
                assert bool((getattr(owner, name) == number).all()), name
    assert _nothing_held(held)


@pytest.mark.parametrize("where", ["the layer", "the second weight"])
def test_an_error_is_passed_on_and_nothing_stays_held(comfy, moving, model, where):
    held = moving(_caches(comfy, model))
    cache = held.caches[0]
    text.install_driver()
    if where == "the second weight":
        held.vbar.fails_at = cache.storage["value"]._v[1]
    with pytest.raises(RuntimeError, match="the layer failed" if where == "the layer" else "the address range failed"):
        with cache.cast(DEVICE):
            assert not cache.key.is_meta
            raise RuntimeError("the layer failed")
    assert _nothing_held(held) and cache.key.is_meta


def test_the_hook_on_this_comfyui(comfy, monkeypatch):
    """A ComfyUI before 0.48.0 has no cache that moves, and nothing is added to it."""
    before = vars(comfy.llama.FixedKV).get("cast")
    if before is None:
        assert text.install_driver() == text.NOT_NEEDED and not hasattr(comfy.llama.FixedKV, "cast")
        return
    monkeypatch.setattr(comfy.llama.FixedKV, "cast", before)
    assert text.install_driver() == text.INSTALLED and comfy.llama.FixedKV.cast.__wrapped__ is before


def test_every_place_of_comfyui_that_opens_such_a_weight_is_known(comfy):
    """The text cache goes through the corrected method, and Qwen-Image 2.1's makes its weights ready itself.

    A new place, or a text cache with a ``cast`` of its own, may need the correction too.
    """
    root = Path(comfy.ops.__file__).resolve().parent
    opens, casts = set(), set()
    for path in sorted(root.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        name = path.relative_to(root).as_posix()
        opens |= {name} if re.search(r"(?<!\bos)\.access\(", source) else set()
        casts |= {name} if re.search(r"^    def cast\(self, device", source, re.MULTILINE) else set()
    known = {"ldm/qwen_image21/model.py"}
    text_cache = {"text_encoders/llama.py"} if hasattr(comfy.llama.FixedKV, "cast") else set()
    assert opens == known | text_cache and casts == text_cache
    assert "prefetch.pin_modules(" in (root / "ldm/qwen_image21/model.py").read_text(encoding="utf-8")
