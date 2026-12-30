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
from dgx_monarch.vae_decode_protocol import with_input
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


# The start of the SHA-256 of each reviewed function whose text changed between ComfyUI 0.45.0 and
# 0.50.0, by the release that brought it. A function that is not named here has one text in all six.
RELEASES = {
    "MiniMaxH3VideoVAE._decode_tile_row": {"0.45.0": "fb1d3e5609cba012", "0.50.0": "5d9e0ecbaabf15be"},
    "VAE.decode": {"0.45.0": "c3c5a70ec025694c", "0.49.0": "df35c58d99d89f2c"},
    "comfy.model_management.device_supports_non_blocking": {"0.45.0": "65931db9791a69dc", "0.46.0": "c188748e9619a12b"},
    "comfy.ops.cast_bias_weight": {"0.45.0": "929cf1670c506848", "0.46.0": "0413a30e8ecb8cf8", "0.47.0": "c660a8b1717073fe"},
    "comfy.ops.cast_modules_with_vbar": {"0.45.0": "a14dc4606cd12fb2", "0.47.0": "36152eb081fe2e67"},
    "comfy.ops.disable_weight_init.Conv3d._conv_forward": {"0.45.0": "555686d5f98a8f4b", "0.50.0": "757b6f6adf68be13"},
    "comfy.ops.resolve_cast_module_with_vbar": {"0.45.0": "e2bf158c9b473238", "0.47.0": "0ddd3f91ab8caa02"},
    "comfy.ops.uncast_bias_weight": {"0.45.0": "31fed5cc6ff1675b", "0.47.0": "e9873f120bbc9f05"},
    "comfy.sd.VAE.decode_tiled": {"0.45.0": "2f44247ca90c7953", "0.49.0": "4b82860cff23fa3a"},
    "get_free_memory": {"0.45.0": "6920b77a2db7bcd8", "0.46.0": "8430b89ae74776ed"},
    "get_total_memory": {"0.45.0": "c41312b1cb06c613", "0.46.0": "87c3c96fa54bde47"},
    "models_for_pin_eviction": {"0.45.0": "b73fb543cc25ec9b", "0.48.0": "ff0d1e9bb138bf65"},
    "reset_cast_buffers": {"0.45.0": "1e3ab7e0e66433e7", "0.48.0": "3e8b0d88933617df"},
}


@pytest.mark.parametrize("role", RELEASES)
def test_the_reviewed_list_holds_the_text_of_every_supported_release(role):
    """One text left out turns the split off on that release alone, with the right picture and no error."""
    known = {text[:16] for text in DECLARATIONS[role]}
    missing = {release for release, text in RELEASES[role].items() if text not in known}
    assert not missing, f"{role} of ComfyUI {', '.join(sorted(missing))} is not in the reviewed list"


def test_every_reviewed_function_of_this_comfyui_has_a_reviewed_text(comfy):
    """The next release that changes one is named here, before a user's decode stops splitting."""
    import ast
    from pathlib import Path

    root = Path(comfy.sd.__file__).parent.parent
    unknown, seen = [], set()
    for role in sorted({*DECLARATIONS, *TILED}):
        parts = role.split(".")
        path = next((path for end in range(len(parts) - 1, 1, -1)
                     if (path := root.joinpath(*parts[:end]).with_suffix(".py")).is_file()), None)
        if not role.startswith("comfy.") or path is None:
            continue  # a name that several modules share, or comfy-aimdo's
        name = ".".join(parts[len(path.relative_to(root).parts):])
        node = ast.parse(path.read_text(encoding="utf-8"))
        for part in name.split("."):
            node = next((item for item in ast.walk(node) if getattr(item, "name", None) == part), None)
            if node is None:
                break  # this release has no such function
        else:
            seen.add(role)
            stamp = (path.stat().st_ino, path.stat().st_mtime_ns)
            first = min([node.lineno, *(item.lineno for item in node.decorator_list)])  # as a code object counts
            if vae_decode_reads._reviewed(path, name, first, 0, stamp, role) is None:
                unknown.append(role)
    assert not unknown and len(seen) > 40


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
            reply = vae_decode.run(worker, with_input({**base, "unit": unit}, torch.zeros(1, 16, 1, 2, 2, dtype=torch.bfloat16)))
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
