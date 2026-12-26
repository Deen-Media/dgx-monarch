"""The check of a decoder's code runs again at every unit: it must see each change, and not do the same work twice.

A Worker takes the census of its VAE at every unit. A census may keep what follows from a code object or a file alone,
such as the instruction list of a code object and the compiled text of a function in ComfyUI's file. That may not hide a
change that someone makes between two units, so the first tests here change one thing at a time. The next ones count the work,
not the seconds, so a check that starts to do the same work at every unit again is found on any machine. The last ones
hold how the checks read a weight or a buffer that is on the GPU: a copy into memory that the CPU has not written yet
runs at about 0.1 GB/s on a DGX Spark.
"""
from __future__ import annotations

import dis
import sys
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import (
    vae_decode_env,
    vae_decode_host_memory,
    vae_decode_instructions,
    vae_decode_reads,
    vae_decode_remote,
)
from dgx_monarch.actor import vae_decode
from dgx_monarch.vae_decode_buffers import _read
from dgx_monarch.vae_decode_census import NoCensus, census
from dgx_monarch.vae_decode_declarations import DECLARATIONS, TILED
from dgx_monarch.vae_decode_piece import DecoderState, _hosted
from dgx_monarch.vae_decode_pythons import PROVEN
from test_vae_decode_split_comfy import comfy as comfy  # the fixture a test asks for by name
from test_vae_weight_fingerprint import _file, _wan_file
from vae_decode_small_decoders import module, vae
from vae_decode_wire_helpers import destination
from vae_decode_witness import stand_ins as stand_ins

pytestmark = pytest.mark.skipif(sys.version_info[:2] not in PROVEN, reason="no decode splits on this Python")

HELPERS = """
FACTOR = 2.0

def shift(x, by=1.0):
    return x * FACTOR + by

def other(x, by=1.0):
    return x * FACTOR - by

def _adds(step):
    def add(x):
        return x + step
    return add

add = _adds(1.0)
"""
BODY = "return add(shift(x * self.gain * self.rate)) + self.table[0]"
CHANGES = {
    "a function": lambda made, block: setattr(made, "shift", made.other),
    "the code of a function": lambda made, block: setattr(made.shift, "__code__", made.other.__code__),
    "a global": lambda made, block: setattr(made, "FACTOR", 3.0),
    "a default": lambda made, block: setattr(made.shift, "__defaults__", (2.0,)),
    "a closure cell": lambda made, block: setattr(made.add.__closure__[0], "cell_contents", 2.0),
    "a class attribute": lambda made, block: setattr(made.Base, "rate", 2.0),
    "a hook": lambda made, block: block.register_forward_hook(lambda module, args, out: out + 1),
    "an instance attribute": lambda made, block: setattr(block, "gain", 0.25),
    "the values of a buffer": lambda made, block: block.table.add_(1),
}


@pytest.fixture
def made(monkeypatch, stand_ins):
    """A module with one small decoder that reads something of each kind above."""
    return module(monkeypatch, {"Unit": BODY}, HELPERS, "rate = 1.0")


def _decoder(made):
    built = vae(made, "Unit")
    built.first_stage_model.child.gain = 0.5
    built.first_stage_model.child.register_buffer("table", torch.tensor([1.0, 2.0]), persistent=False)
    return built


@pytest.fixture
def listed(monkeypatch):
    """Every code object whose instructions Python lists during the test, from an empty start."""
    stock, seen = dis.get_instructions, []

    def get_instructions(code, *args, **kwargs):
        seen.append(code)
        return stock(code, *args, **kwargs)

    monkeypatch.setattr(dis, "get_instructions", get_instructions)
    vae_decode_instructions.instructions_of.cache_clear()
    return seen


def _most(seen):
    """How often the instructions of one code object were listed at most; ``seen`` holds them, so no id is used twice."""
    return max(Counter(map(id, seen)).values())


@pytest.mark.parametrize("change", CHANGES.values(), ids=CHANGES)
def test_a_change_between_two_units_is_seen_at_the_next_unit(made, change):
    built, latent = _decoder(made), torch.ones(2)
    sent = {"census": census(_decoder(made))}
    before = built.first_stage_model.decode(latent)
    for _unit in range(3):
        vae_decode._same_code(sent, built, {})
    change(made, built.first_stage_model.child)
    assert not torch.equal(built.first_stage_model.decode(latent), before)
    with pytest.raises(vae_decode.Decline, match=r"this host's VAE (code differs|cannot be held to the driver's code)"):
        vae_decode._same_code(sent, built, {})


def test_code_that_takes_the_place_of_checked_code_is_checked_itself(made):
    """The new code has the name, the file and the first line of the old one, and it counts its calls."""
    built = _decoder(made)
    census(built)
    old = made.shift.__code__
    held = {}
    source = "\n" * (old.co_firstlineno - 1) + "def shift(x, by=1.0):\n    CALLS.append(1)\n    return x * len(CALLS)\n"
    exec(compile(source, old.co_filename, "exec", dont_inherit=True), held)  # noqa: S102 - fixed test text
    made.CALLS, new = [], held["shift"].__code__
    assert (new.co_name, new.co_filename, new.co_firstlineno) == (old.co_name, old.co_filename, old.co_firstlineno)
    made.shift.__code__ = new
    with pytest.raises(NoCensus):
        census(built)
    made.shift.__code__ = old
    census(built)


def test_a_new_code_object_never_gets_the_list_of_an_old_one():
    """Python gives the id of an object that is gone to a new one, so a list must not be found by the id alone."""
    for number in range(1000, 1200):
        code = compile(f"value = {number}", "made", "exec")
        instructions = vae_decode_instructions.instructions_of(code)
        assert instructions == tuple(dis.get_instructions(code))
        assert vae_decode_instructions.instructions_of(code) is instructions
        del code, instructions


def test_the_instructions_of_a_code_object_are_listed_once_for_all_units(made, listed):
    built = _decoder(made)
    sent = {"census": census(built)}
    assert listed and _most(listed) == 1
    first = len(listed)
    for _unit in range(4):
        vae_decode._same_code(sent, built, {})
    assert len(listed) == first


def test_every_declared_function_of_comfyui_keeps_its_compiled_text():
    """With less room than functions, one census after the other would compile all of them again."""
    assert vae_decode_reads._reviewed.cache_parameters()["maxsize"] >= len(DECLARATIONS) + len(TILED)


def test_a_worker_analyses_a_real_decoder_once_for_several_units(comfy, tmp_path, monkeypatch, listed):
    """ComfyUI's own Wan VAE through the Worker's whole endpoint: the second to the fourth unit list and compile nothing."""
    import folder_paths

    path = _wan_file(comfy, tmp_path)
    _paths, extensions = folder_paths.folder_names_and_paths["vae"]
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "vae", ([str(tmp_path)], extensions))
    monkeypatch.setattr(vae_decode, "_available_bytes", lambda: 64 << 30)  # no host reading in a test
    driver = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(path)), dtype=torch.bfloat16)
    driver.patcher.cached_patcher_init = (comfy.sd.load_vae_patcher, (str(path), None, None))
    source = vae_decode_remote.vae_source(driver)
    assert isinstance(source, dict), source
    base = {**vae_decode_remote.request_base("multidim", source, vae_decode_env.describe(driver), torch.float32),
            **destination(), "census": census(driver)}
    worker = SimpleNamespace(rank=base["rank"], world=base["world"], _setup_key=("topology",), _active_worker_args={},
                             uma_reserve_gb=0.0)
    vae_decode_reads._reviewed.cache_clear()
    listed.clear()
    work = []
    try:
        for unit in range(4):
            reply = vae_decode.run(worker, {**base, "unit": unit, "input": torch.zeros(1, 16, 1, 2, 2, dtype=torch.bfloat16)})
            assert reply["ok"], reply["reason"]
            work.append((len(listed), vae_decode_reads._reviewed.cache_info().misses))
    finally:
        vae_decode.drop_resident(worker)
    assert work[0][1] and work[1:] == work[:1] * 3


class _OnGpu(torch.Tensor):
    """A tensor that says it is on a GPU. Its values are in host memory, so a test can have one on any machine."""

    @property
    def device(self):
        return torch.device("cuda")


@pytest.fixture
def copied(monkeypatch):
    """The size and the type of each tensor that is copied into pages the CPU has written before."""
    stock, seen = vae_decode_host_memory.pretouched_cpu, []

    def pretouched_cpu(tensor):
        seen.append((tensor.numel(), tensor.dtype))
        return stock(tensor)

    monkeypatch.setattr(vae_decode_host_memory, "pretouched_cpu", pretouched_cpu)
    return seen


def test_the_digest_of_weights_on_the_gpu_is_that_of_the_same_weights_in_host_memory(tmp_path, monkeypatch, copied):
    model = torch.nn.Linear(4, 3)
    with torch.no_grad():
        model.weight.copy_(torch.arange(12.0).reshape(3, 4) / 7)
        model.bias.copy_(torch.tensor([1.0, -2.0, 0.1]))
    path = _file(tmp_path, model)
    known = "4f3df439fe5744ba6b4e566643bfcd4f"
    vae = SimpleNamespace(first_stage_model=model, vae_dtype=torch.bfloat16)
    assert vae_decode_env.weight_fingerprint(vae, path).digest == known
    assert copied == []
    placed = {name: value.as_subclass(_OnGpu) for name, value in model.state_dict().items()}
    monkeypatch.setattr(model, "state_dict", lambda: placed)
    monkeypatch.setattr(vae_decode_env, "FINGERPRINT_CHUNK_ELEMENTS", 5)
    assert vae_decode_env.weight_fingerprint(vae, path).digest == known
    # The bias, then the first chunk of the weight, which is longer. The two chunks after it use the same buffer again.
    assert copied == [(3 * 2, torch.uint8), (5 * 2, torch.uint8)]


def test_a_buffer_or_a_moved_weight_on_the_gpu_is_read_through_pages_the_cpu_has_written(copied):
    values = torch.tensor([1.0, 2.0, 3.0])
    held = values.as_subclass(_OnGpu)
    assert _read(held, 12) == values.numpy().tobytes() and len(copied) == 1
    assert torch.equal(_hosted(held), values) and len(copied) == 2
    model = torch.nn.Module()
    model.register_buffer("table", held)
    DecoderState(model)
    assert len(copied) == 4  # the copy it keeps, and one look whether the buffer can be compared with that copy
    assert _read(values, 12) == values.numpy().tobytes() and torch.equal(_hosted(values), values) and len(copied) == 4
