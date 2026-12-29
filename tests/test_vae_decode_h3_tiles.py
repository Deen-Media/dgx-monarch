"""A split MiniMax H3 decode keeps the driver's picture when the two machines have different amounts of memory free.

ComfyUI puts more tiles of a row into one call of the decoder when more memory
is free, and in half precision the result can depend on it. The driver and the
Worker here are one process on the CPU, each with a free memory of its own.
Real are ComfyUI's VAE class with its loops, the requests, the Worker's whole
endpoint and every check of the decoder on both sides. The decoder is a small
stand-in whose result depends on the size of the call, since the CPU rounds
each size alike. The driver's free memory shrinks as its picture is written,
its weights are loaded, its replies wait and ComfyUI's loop holds a canvas.
Skipped where ComfyUI is not importable.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import math
import sys
import threading
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from dgx_monarch import (
    driver_uma_memory,
    mesh_session,
    mesh_setup,
    vae_decode_env,
    vae_decode_h3_tiles,
    vae_decode_remote,
    vae_decode_route,
)
from dgx_monarch.actor import vae_decode
from dgx_monarch.vae_decode_census import census
from dgx_monarch.vae_decode_families import DECODE, DECODE_TILED, H3_CHUNK, MULTIDIM, Family
from dgx_monarch.vae_decode_h3_tiles import tiles_per_call
from dgx_monarch.vae_decode_plan import h3_canvas_shape, instance_attribute
from dgx_monarch.vae_decode_protocol import unit_price
from dgx_monarch.vae_decode_schedule import UnitBoard
from dgx_monarch.vae_decode_telemetry import DecodeRecord
from test_vae_decode_split_comfy import _handle, _route, same_bytes
from test_vae_decode_split_comfy import comfy as comfy
from test_vae_decode_stock_guards import _real_h3_vae
from test_vae_decode_worker import _request, _worker
from vae_decode_wire_helpers import evidence
from vae_decode_witness import comfys_own

ROOM, SOME, LITTLE = 1 << 40, 300 << 20, 0  # free bytes: for the most tiles ComfyUI takes at once, for two, for one
LATENT, TILES = (1, 24, 16, 40, 144), 2 * 5  # two rows of five tiles of 128 pixels
CHUNKS, CANVAS = 5, (1, 3, 10, 160, 576)  # what one chunk of it decodes to
REPLY = 4 * math.prod(CANVAS)  # in fp32, as the CPU decodes
MIB, GIB = 1 << 20, 1 << 30
NEARLY = 520 * MIB  # for the most tiles in the first row of a chunk and for three in the next, where the loop holds PRICE
PRICE = 4 * 3 * 10 * 576 * (160 + 96)  # of one call of the decoder: here just the canvas and the 96 lines two rows share
_OF_THIS_BOX = 32 << 30
_DECODER = """
class RoundsByCall(torch.nn.Module):
    out_channels = 3

    def forward(self, z):
        mixed = torch.stack([z[:, c] * 0.75 + z[:, c + 3] * 0.25 for c in range(3)], dim=1)
        pixels = mixed.repeat_interleave(2, dim=2).repeat_interleave(4, dim=3).repeat_interleave(4, dim=4)
        return pixels * (1 + z.shape[0] * 2 ** -8)
"""


def _held_by_the_loop(more=0):
    """The bytes that ComfyUI's ``tiled_decode`` holds at this moment beside its latent, with ``more`` for each tensor. 0
    while it does not run."""
    frame = sys._getframe()
    while frame is not None and frame.f_code.co_name != "tiled_decode":
        frame = frame.f_back
    held = {} if frame is None else dict(frame.f_locals)
    return sum(value.nbytes + more for name, value in held.items() if name != "z" and isinstance(value, torch.Tensor))


class _Machines:
    """``decode`` splits over both, and each side has a free memory of its own."""

    def __init__(self, comfy, monkeypatch, tmp_path):
        self.comfy, self.patch = comfy, monkeypatch
        self.free, self.picture = ROOM, None  # the driver's, before the decode takes any
        self.fall = None  # (chunk, free): another program leaves the driver only that much from this chunk on
        self.loads, self.begun, self.taken = 0, False, 0  # its weights to load, whether it has, replies in the picture
        self.workers, self.rows = {1: [[ROOM]]}, [ROOM]  # by rank, for one chunk after another, for one row after another
        self.wanted, self.asked, self.answered = 1, [], threading.Event()
        self.pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="worker")
        self.decoder = comfys_own(monkeypatch, comfy.minimax, _DECODER)["RoundsByCall"]
        self.price = comfys_own(monkeypatch, comfy.sd, f"def price(shape, dtype):\n    return {PRICE}\n")["price"]
        self.worker_vae = self.vae()
        fsm = self.worker_vae.first_stage_model
        self.weights = sum(tensor.nbytes for tensor in fsm.state_dict().values())
        self.picture_bytes = 4 * math.prod(fsm.decode_output_shape(LATENT))
        self.step = fsm.tokens_chunk_size * fsm.vae_ratio_t - fsm.frame_pre_padding  # the frames that a chunk adds
        self._memory(tmp_path)
        self._mesh()

    def vae(self):
        vae = _real_h3_vae(self.comfy)
        vae.first_stage_model.decoder, vae.memory_used_decode = self.decoder(), self.price
        vae.first_stage_model.tile_size = 128  # so that the test piece is one tile, as with the real VAE
        return vae

    def takes(self, loaded=True, batch=1):
        """By hand, what a split of LATENT takes on the driver. The weights count until they are loaded."""
        return batch * (PRICE + GIB + self.picture_bytes + CHUNKS * REPLY) + (0 if loaded else self.weights)

    def _left(self):
        """The driver's free memory now. A picture takes its own only when it is written, and starts as NaN here."""
        written = chunk = 0
        if self.picture is not None:
            written = 4 * int((~self.picture.isnan()).sum())
            chunk = int(self.picture.nan_to_num().movedim(2, 0).flatten(1).any(1).sum()) // self.step
        if self.fall is not None and chunk >= self.fall[0]:
            return self.fall[1] - _held_by_the_loop()
        waiting = sum(reply["ok"] for rank in self.workers for reply in self.units(rank)) - self.taken
        return self.free - written - waiting * REPLY - (self.loads if self.begun or chunk else 0) - _held_by_the_loop()

    def _memory(self, tmp_path):
        """This package's own reading for a Spark, which the checks know, over a host reading of nothing."""
        from comfy import model_management, system_memory

        for name in ("memory.max", "memory.current"):
            (tmp_path / name).write_text(str(1 << 30))
        self.patch.setattr(system_memory, "_cgroup_dirs", [str(tmp_path)])
        assert system_memory.virtual_memory_available() == 0

        def available():
            if threading.current_thread().name.startswith("worker"):
                left = self.rows.pop(0) if len(self.rows) > 1 else self.rows[0]
            else:
                left = self._left()
            return driver_uma_memory.floor_bytes(_OF_THIS_BOX) + left

        self.patch.setattr(model_management, "get_free_memory", driver_uma_memory.corrected_reading(
            model_management.get_free_memory, lambda _device: _OF_THIS_BOX, model_management.get_torch_device, available))

    def _mesh(self):
        patch, take = self.patch, UnitBoard.take

        def after_the_answers(board, unit, **options):
            assert not self.wanted or self.answered.wait(timeout=60), "a Worker was not asked"
            self.begun = True  # the test piece was the first that this driver decoded
            remote, value = take(board, unit, **options)
            self.taken += remote
            return remote, value

        def call_one(rank):
            return SimpleNamespace(vae_decode=SimpleNamespace(call_one=functools.partial(self._answer, rank)))

        patch.setattr(UnitBoard, "take", after_the_answers)
        patch.setattr(vae_decode_env, "_LOADED_COMFY", ["a" * 12])
        patch.setattr(mesh_session, "mutation_render_session", lambda *_a, **_k: contextlib.nullcontext())
        patch.setattr(mesh_setup, "current_setup_token", lambda _handle: "token")
        patch.setattr(mesh_setup, "dispatch_endpoint", lambda _handle, _name, call, **_k: self.pool.submit(call))
        patch.setattr(vae_decode_remote, "_worker", lambda _handle, rank: call_one(rank))
        patch.setattr(vae_decode_remote, "waiter", lambda _handle: lambda future, timeout_s: future.result(timeout_s))
        patch.setattr(vae_decode_remote, "weighed_source", lambda _vae: dict(evidence()["vae"]))
        patch.setattr(vae_decode_route, "_interrupt", lambda: None)
        held = vae_decode.ResidentVae(key=(), vae=self.worker_vae, label="vae/test.safetensors", bytes=0, dtype="torch.float32",
                                      env=vae_decode_env.describe(self.worker_vae), load_s=0.0)
        patch.setattr(vae_decode, "_resident", lambda _worker, _spec: (held, False))
        patch.setattr(vae_decode, "_available_bytes", lambda: 1 << 40)

    def units(self, rank):
        """This Worker's answers for chunks, without the one for the test piece."""
        return [reply for asked, request, reply in self.asked if asked == rank and not request.get("piece")]

    def _answer(self, rank, request):
        free = self.workers[rank]
        self.rows = list(free[min(len(self.units(rank)), len(free) - 1)])
        reply = vae_decode.run(_worker(rank=rank, world=request["world"]), request)
        self.asked.append((rank, request, reply))
        if all(len(self.units(one)) >= self.wanted for one in self.workers):
            self.answered.set()
        return reply

    def ask(self, request):
        return self.pool.submit(self._answer, 1, request).result(60)

    def decode(self, *workers, free=ROOM, loaded=True, wanted=1, batch=1, made=True):
        """The picture of the driver alone, the picture of the split, and its record.

        The loop goes on once each Worker has answered for ``wanted`` chunks, so that it finds what they decoded. Where
        no picture is ``made`` for the decode, ComfyUI's loop makes it, as in VAE Decode (Tiled).
        """
        self.workers, self.free, self.wanted = dict(enumerate(workers, 1)), free, wanted
        self.asked, self.answered = [], threading.Event()
        vae, latent = self.vae(), torch.randn((batch, *LATENT[1:]), generator=torch.Generator().manual_seed(4))
        fsm, self.loads = vae.first_stage_model, 0 if loaded else self.weights
        fsm.model_loaded_weight_memory = self.weights if loaded else 0
        route = vae_decode_route._Route(
            _handle(len(workers) + 1), Family("minimax_h3", H3_CHUNK, frozenset({DECODE, DECODE_TILED})), vae,
            list(self.workers), dict(evidence()["vae"]), vae_decode_env.describe(vae),
            DecodeRecord(family="minimax_h3", entry=DECODE), census(vae))

        def decoded():
            self.picture = torch.full(fsm.decode_output_shape(latent.shape), float("nan")) if made else None
            self.begun, self.taken = False, 0
            return fsm.decode(latent, output_buffer=self.picture)

        with torch.inference_mode():
            alone, image = decoded(), route.run(decoded)
        self.pool.submit(int).result(60)  # a Worker that declined may have had one more chunk to answer
        return alone, image, route.record


@pytest.fixture
def machines(comfy, monkeypatch, tmp_path):
    made = _Machines(comfy, monkeypatch, tmp_path)
    yield made
    made.pool.shutdown(wait=True)


@pytest.mark.parametrize("rows", [[LITTLE], [SOME], [ROOM, LITTLE]],
                         ids=["much less free", "a little less free", "less free from the second row on"])
def test_a_worker_that_decodes_other_numbers_of_tiles_at_a_time_adds_no_chunk(machines, rows):
    alone, image, record = machines.decode([rows])
    assert same_bytes(image, alone), record
    assert not any(record.remote.values()) and record.local == record.units == CHUNKS, record
    (_, piece, passed), *_ = machines.asked
    units = machines.units(1)
    assert piece["piece"] and passed["ok"] and units  # the test piece is one tile, so it cannot show the difference
    for reply in units:
        assert not reply["ok"] and "output" not in reply
        assert "at a time, because another amount of memory is free here" in reply["reason"]
    assert len(record.failures) == 1 and units[0]["reason"] in record.failures[0], record
    assert "_decode_pixels" not in vars(machines.worker_vae.first_stage_model)


def test_a_chunk_from_before_a_decline_stays_in_the_picture(machines):
    alone, image, record = machines.decode([[ROOM], [LITTLE]], wanted=2)
    assert [reply["ok"] for reply in machines.units(1)][:2] == [True, False]
    assert same_bytes(image, alone), record
    assert sum(record.remote.values()) == 1 and record.local == CHUNKS - 1 and len(record.failures) == 1, record


def test_one_worker_declines_and_the_other_goes_on(machines):
    alone, image, record = machines.decode([[LITTLE]], [[ROOM]])
    assert same_bytes(image, alone), record
    assert not record.remote.get(1) and record.remote[2] >= 1, record
    assert len(record.failures) == 1 and record.failures[0].startswith("rank 1: "), record
    assert not any(reply["ok"] for reply in machines.units(1)) and all(reply["ok"] for reply in machines.units(2))


def test_a_driver_whose_groups_a_split_would_make_smaller_decodes_alone(machines):
    """Alone it writes its picture bit by bit and keeps the largest groups to the last chunk. A split writes the whole
    picture first, and one byte is missing then for the second row of tiles. The Worker has as little there, so both would
    agree on the smaller groups."""
    free = machines.picture_bytes + PRICE + 512 * MIB - 1
    alone, image, record = machines.decode([[ROOM, 512 * MIB - 1]], free=free)
    assert same_bytes(image, alone), record
    assert same_bytes(alone, machines.decode([[ROOM]])[0])
    assert not record.split and not record.failures and not record.remote, record
    assert record.reason == (f"a split of this MiniMax H3 decode needs {machines.takes() / GIB:.2f} GiB free on this driver, "
                             f"and {free / GIB:.2f} GiB is free")


@pytest.mark.parametrize("case", [{}, {"loaded": False}, {"batch": 2}, {"made": False}],
                         ids=["weights loaded", "weights not loaded yet", "two latents", "no picture made for the decode"])
def test_a_driver_splits_with_room_for_everything_and_not_with_a_byte_less(machines, case):
    need = machines.takes(case.get("loaded", True), case.get("batch", 1))
    alone, image, record = machines.decode([[ROOM]], free=need, **case)
    assert same_bytes(image, alone) and record.split and any(record.remote.values()) and not record.failures, record
    alone, image, record = machines.decode([[ROOM]], free=need - 1, **case)
    assert same_bytes(image, alone) and not record.split and not machines.asked and not record.failures, record
    assert "GiB free on this driver" in record.reason


@pytest.mark.parametrize("part", ["weights", "one call", "picture", "reply"])
def test_without_room_for_one_part_a_split_would_change_the_picture(machines, monkeypatch, part):
    """Each part decides alone. No more is left beside them than ComfyUI's largest group asks for, and one reply waits
    at a time. So a byte that is missing when all of them are taken makes the driver's groups smaller."""
    monkeypatch.setattr(vae_decode_h3_tiles, "SPARE_BYTES", 512 * MIB)
    monkeypatch.setattr(vae_decode_h3_tiles, "MARGIN_BYTES", 0)
    monkeypatch.setattr(vae_decode_remote, "REPLY_BUDGET_BYTES", 1)
    parts = {"weights": machines.weights, "one call": PRICE, "picture": machines.picture_bytes, "reply": REPLY}
    need = 512 * MIB + sum(parts.values())
    alone, image, record = machines.decode([[ROOM]], free=need, loaded=False)
    assert same_bytes(image, alone) and any(record.remote.values()) and not record.failures, record
    alone, image, record = machines.decode([[ROOM]], free=need - parts[part], loaded=False)
    assert same_bytes(image, alone) and not record.split and not machines.asked, record
    monkeypatch.setattr(vae_decode_h3_tiles, "room", lambda *_args: (0, 0))
    alone, image, record = machines.decode([[ROOM]], free=need - parts[part], loaded=False)
    assert parts[part] > 0 and not same_bytes(image, alone), record


@pytest.mark.parametrize("left", [NEARLY, SOME, LITTLE],
                         ids=["too little for the second row", "a little less free", "much less free"])
def test_where_the_drivers_memory_falls_the_split_ends(machines, left):
    """The Worker has decoded chunks 1 to 4 in the largest groups by then. ComfyUI alone decodes 2 to 4 in smaller ones."""
    whole = machines.decode([[ROOM]])[0]
    machines.fall = (2, left)
    alone, image, record = machines.decode([[ROOM]], wanted=CHUNKS - 1)
    assert same_bytes(image, alone) and not same_bytes(alone, whole), record
    assert [reply["ok"] for reply in machines.units(1)] == [True] * (CHUNKS - 1)
    assert sum(record.remote.values()) == 1 and record.local == CHUNKS - 1 and record.units == CHUNKS, record
    (failure,) = record.failures
    assert failure == ("less memory is free on this driver than when the split began, and ComfyUI could now decode fewer of "
                       "MiniMax H3's tiles at a time; this driver decoded the rest")


@pytest.mark.parametrize("left, remote", [(700 * MIB, 1), (1536 * MIB, CHUNKS - 1)], ids=["700 MiB", "1.5 GiB"])
def test_a_split_ends_early_within_the_margin_and_goes_on_above_it(machines, left, remote):
    """With either amount ComfyUI alone takes the largest groups to the last chunk, so the picture is the same."""
    whole = machines.decode([[ROOM]])[0]
    machines.fall = (2, left)
    alone, image, record = machines.decode([[ROOM]], wanted=CHUNKS - 1)
    assert same_bytes(image, alone) and same_bytes(alone, whole), record
    assert sum(record.remote.values()) == remote and len(record.failures) == (1 if remote == 1 else 0), record


def test_an_error_in_the_count_before_a_chunk_ends_the_split_there(machines, monkeypatch):
    stock, calls = tiles_per_call, []

    def broken(*args):
        calls.append(args)
        if len(calls) == 2 + 3:  # for the chunks, the test piece, and before chunks 0, 1 and 2
            raise RuntimeError("no reading")
        return stock(*args)

    monkeypatch.setattr(vae_decode_h3_tiles, "tiles_per_call", broken)
    alone, image, record = machines.decode([[ROOM]], wanted=CHUNKS - 1)
    assert same_bytes(image, alone) and len(calls) == 5, record
    assert sum(record.remote.values()) == 1 and record.local == CHUNKS - 1, record
    assert len(record.failures) == 1 and "no reading" in record.failures[0], record


class _OnAGpu:
    """``room`` for a decode on a GPU, by hand. Only its reading is a stand-in, and nothing here touches a GPU."""

    def __init__(self, machines, monkeypatch, shared):
        from comfy import model_management

        self.patch, self.management, self.vae = monkeypatch, model_management, machines.vae()
        self.vae.first_stage_model.model_loaded_weight_memory = machines.weights
        self.picture, self.reply = machines.picture_bytes, 2 * math.prod(CANVAS)  # the picture in fp32, a reply in fp16
        self.latent = SimpleNamespace(shape=LATENT, device=torch.device("cuda", 0), element_size=lambda: 2)
        monkeypatch.setattr(driver_uma_memory, "integrated_total_bytes", lambda *_args: _OF_THIS_BOX if shared else None)
        self.reads(ROOM, 0)

    def reads(self, free, idle):
        """ComfyUI's two numbers: all that is free, and the part of it that torch keeps on the GPU."""
        self.patch.setattr(self.management, "get_free_memory", lambda _device, both=False: (free, idle) if both else free)

    def room(self, picture=None, makes_it_on="cpu"):
        self.patch.setattr(self.management, "intermediate_device", lambda: torch.device(makes_it_on))
        window = SimpleNamespace(shape=(1, 24, 5, *LATENT[3:]))
        return vae_decode_h3_tiles.room(self.vae, [window] * CHUNKS, self.latent, picture)

    def fits(self, **picture):
        need, free = self.room(**picture)
        return free >= need


def _held_on(device, size):
    return SimpleNamespace(device=torch.device(device), numel=lambda: size // 4, element_size=lambda: 4)


@pytest.mark.parametrize("shared", [True, False], ids=["one memory for all", "a GPU with memory of its own"])
def test_what_counts_on_a_gpu(machines, monkeypatch, shared):
    """A picture that ComfyUI's loop still has to make on the GPU counts on every GPU. One in host memory, and the
    replies, count where the GPU shares that memory."""
    gpu = _OnAGpu(machines, monkeypatch, shared)
    call, replies = PRICE + GIB, CHUNKS * gpu.reply if shared else 0
    in_host_memory = gpu.picture if shared else 0
    assert gpu.room() == (call + replies + in_host_memory, ROOM)
    assert gpu.room(_held_on("cpu", gpu.picture)) == (call + replies + in_host_memory, ROOM)
    assert gpu.room(makes_it_on="cuda") == (call + replies + gpu.picture, ROOM)
    assert gpu.room(_held_on("cuda", gpu.picture), makes_it_on="cuda") == (call + replies, ROOM)


def test_the_driver_counts_a_call_for_every_latent_as_a_worker_does(machines, monkeypatch):
    gpu = _OnAGpu(machines, monkeypatch, shared=False)
    gpu.latent.shape = (4, *LATENT[1:])
    assert gpu.room(_held_on("cuda", 0), makes_it_on="cuda")[0] == 4 * (PRICE + GIB)
    assert unit_price(gpu.vae, gpu.latent.shape) == 4 * PRICE


@pytest.mark.parametrize("budget, waiting", [(CHUNKS * 2, CHUNKS), (2, 2), (0, 1)], ids=["all", "two", "never less than one"])
def test_no_more_replies_count_than_may_wait(machines, monkeypatch, budget, waiting):
    gpu = _OnAGpu(machines, monkeypatch, shared=True)
    monkeypatch.setattr(vae_decode_remote, "REPLY_BUDGET_BYTES", budget * gpu.reply)
    assert gpu.room(_held_on("cuda", gpu.picture))[0] == PRICE + GIB + waiting * gpu.reply


def test_what_torch_keeps_idle_counts_only_for_what_lies_on_the_gpu(machines, monkeypatch):
    gpu = _OnAGpu(machines, monkeypatch, shared=True)
    on_the_gpu, need = PRICE + GIB, gpu.room()[0]
    for idle, fits in ((0, True), (on_the_gpu, True), (on_the_gpu + 1, False), (need, False)):
        gpu.reads(need, idle)
        assert gpu.fits() is fits, idle
    gpu.reads(need, on_the_gpu + gpu.picture)  # a picture on the GPU can lie there
    assert gpu.fits(makes_it_on="cuda") and not gpu.fits()
    gpu.reads(need - 1, on_the_gpu)
    assert not gpu.fits()
    own = _OnAGpu(machines, monkeypatch, shared=False)
    own.reads(on_the_gpu, on_the_gpu)
    assert own.fits()
    own.reads(on_the_gpu - 1, 0)
    assert not own.fits()


def test_weights_count_until_comfyui_has_loaded_them(machines, monkeypatch):
    """With DynamicVRAM a part of them is loaded, in the type the decoder computes in, and the rest is not."""
    from comfy.model_patcher import ModelPatcherDynamic

    gpu, held = _OnAGpu(machines, monkeypatch, shared=False), SimpleNamespace(loaded_size=lambda: 0)
    model = gpu.vae.first_stage_model
    model.model_loaded_weight_memory = 0
    gpu.vae.patcher = SimpleNamespace(_vbar_get=lambda: held, model=model,
                                      loaded_size=lambda: ModelPatcherDynamic.loaded_size(gpu.vae.patcher))
    whole = machines.weights
    for stored, computed in ((torch.float32, torch.float32), (torch.float16, torch.float32), (torch.float32, torch.float16)):
        model.to(stored)
        gpu.vae.vae_dtype = computed  # the wider of the two counts, here fp32 each time
        for loaded in (0, 8, whole, whole + 4096):
            held.loaded_size = lambda size=loaded: size
            assert gpu.room()[0] == PRICE + GIB + max(0, whole - loaded), (stored, computed, loaded)


@pytest.mark.parametrize("name, call", [("room", 1), ("tiles_per_call", 1), ("tiles_per_call", 2)],
                         ids=["the room", "the tiles of a chunk", "the tiles of the test piece"])
def test_an_error_in_the_count_leaves_the_decode_to_the_driver(machines, monkeypatch, name, call):
    stock, calls = getattr(vae_decode_h3_tiles, name), []

    def broken(*args):
        calls.append(args)
        if len(calls) == call:
            raise RuntimeError("no reading")
        return stock(*args)

    monkeypatch.setattr(vae_decode_h3_tiles, name, broken)
    alone, image, record = machines.decode([[ROOM]], wanted=0)
    assert same_bytes(image, alone) and not machines.asked
    assert len(calls) == (call if call == 1 else call + CHUNKS)  # without a test piece it still counts before each chunk
    assert not record.split and "no reading" in record.reason and not record.failures, record


def test_two_machines_with_room_split_and_the_driver_counts_on_its_own_thread(machines, monkeypatch):
    """A control: it also passes without the Worker's comparison."""
    stock, threads = tiles_per_call, []

    def noted(*args):
        threads.append(threading.current_thread())
        return stock(*args)

    monkeypatch.setattr(vae_decode_h3_tiles, "tiles_per_call", noted)
    alone, image, record = machines.decode([[ROOM]])
    assert same_bytes(image, alone), record
    assert sum(record.remote.values()) >= 1 and not record.failures, record
    assert threads == [threading.current_thread()] * (2 + CHUNKS)  # for all chunks, for the test piece, before each chunk
    (_, piece, _), *units = machines.asked
    assert piece["piece"] and piece["tiles_per_call"] == [1] and all(reply["ok"] for *_, reply in machines.asked)
    assert units and all(request["tiles_per_call"] == [4, 1, 4, 1] for _, request, _ in units)
    assert "_decode_pixels" not in vars(machines.worker_vae.first_stage_model)


def test_the_picture_here_depends_on_the_free_memory(machines):
    """A control: without it the cases above would show nothing. No Worker takes part."""
    fsm, latent = machines.vae().first_stage_model, torch.ones(LATENT)
    pictures = []
    for free in (ROOM, SOME, LITTLE):
        machines.free = free
        with torch.inference_mode():
            pictures.append(fsm.decode(latent))
    assert not any(same_bytes(pictures[a], pictures[b]) for a, b in ((0, 1), (0, 2), (1, 2)))


def test_each_call_counts_for_the_test_piece_and_for_a_chunk(machines):
    machines.decode([[ROOM]])
    (_, piece, _), (_, chunk, _), *_ = machines.asked
    sizes = chunk["tiles_per_call"]
    for request, right, wrong in ((piece, [1], ([2], [1, 1])), (chunk, sizes, (sizes[:-1], [*sizes, 1], sizes[::-1]))):
        assert machines.ask({**request, "tiles_per_call": right})["ok"]
        for other in wrong:
            reply = machines.ask({**request, "tiles_per_call": other})
            assert not reply["ok"] and "at a time where the driver decodes them" in reply["reason"], other


def test_a_function_that_takes_the_place_of_the_count_is_met_before_the_next_chunk(machines, monkeypatch):
    """A control: it is the check before each unit that finds it, with or without the Worker's comparison."""
    machines.decode([[ROOM]])
    request, run = machines.asked[-1][1], vae_decode._run_unit

    def and_leave_a_change(fsm, spec, latent):
        out = run(fsm, spec, latent)
        vars(fsm)["_decode_pixels"] = lambda part: part
        return out

    with monkeypatch.context() as patch:
        patch.setattr(vae_decode, "_run_unit", and_leave_a_change)
        assert machines.ask(request)["ok"]
    reply = machines.ask(request)
    assert not reply["ok"] and "holds a _decode_pixels of its own" in reply["reason"], reply["reason"]


@pytest.mark.parametrize("free", [ROOM, NEARLY, SOME, LITTLE])
@pytest.mark.parametrize("shape", [(1, 24, 5, 8, 8), (1, 24, 5, 40, 144), (2, 24, 5, 36, 80), (1, 24, 1, 40, 144)], ids=str)
def test_the_driver_counts_what_comfyuis_own_decode_does(machines, free, shape):
    """Of the driver's count alone. No Worker takes part."""
    machines.free = free
    vae, calls = machines.vae(), []
    fsm = vae.first_stage_model
    decode, latent = fsm._decode_pixels, torch.zeros(shape)

    def noted(part):
        calls.append(part.shape[0])
        return decode(part)

    with instance_attribute(fsm, "_decode_pixels", noted), torch.inference_mode():
        counted = tiles_per_call(fsm, latent, vae.device)
        assert not calls  # nothing was decoded for it
        fsm._adaptive_decode(latent)
    assert counted == calls and calls


def _a_chunk_at_1344x768(comfy):
    """The VAE with its real sizes, a chunk in fp16 without memory, and what sizes ComfyUI's own ``tiled_decode`` calls
    the decoder with for it."""
    fsm = comfy.minimax.MiniMaxH3VideoVAE(encoder=False, decoder=False)
    chunk = torch.empty((1, 24, 7, 48, 84), dtype=torch.float16, device="meta")

    def comfyuis():
        calls = []

        def decoded(part):
            calls.append(part.shape[0])
            return torch.empty((part.shape[0], 3, 28, 256, 256), dtype=part.dtype, device="meta")

        with instance_attribute(fsm, "_decode_pixels", decoded):
            assert fsm.tiled_decode(chunk).shape == h3_canvas_shape(fsm, chunk) == (1, 3, 28, 768, 1344)
        return calls

    return fsm, chunk, comfyuis


@pytest.mark.parametrize("free, rows", [
    (720, [[4, 3]] * 4),
    (695, [[4, 3], [3, 3, 1], [4, 3], [4, 3]]),  # the first strip is 96 lines high, the others are 80
    (690, [[4, 3]] + [[3, 3, 1]] * 3),
    (600, [[4, 3]] + [[3, 3, 1]] * 3),
    (530, [[4, 3]] + [[2, 2, 2, 1]] * 3),
], ids=["720 MiB", "695 MiB", "690 MiB", "600 MiB", "530 MiB"])
def test_each_row_counts_with_what_comfyuis_loop_holds_by_then(comfy, monkeypatch, free, rows):
    """The canvas and the strip take up to 186 MiB from the second row on. 720 MiB is a control."""
    from comfy import model_management

    fsm, chunk, comfyuis = _a_chunk_at_1344x768(comfy)
    monkeypatch.setattr(model_management, "get_free_memory", lambda _device: free * MIB - _held_by_the_loop())
    assert tiles_per_call(fsm, chunk, chunk.device) == comfyuis() == [size for row in rows for size in row]


@pytest.mark.parametrize("more", [0, 2 * MIB], ids=["as asked", "2 MiB more for each tensor"])
def test_the_count_before_a_chunk_never_takes_larger_groups_than_comfyui(comfy, monkeypatch, more):
    """At every reading from 480 to 1,000 MiB, also when torch hands out larger blocks than ComfyUI's loop asks for."""
    from comfy import model_management

    fsm, chunk, comfyuis = _a_chunk_at_1344x768(comfy)
    largest, went_on = [4, 3] * 4, []
    for free in range(480, 1001, 10):
        monkeypatch.setattr(model_management, "get_free_memory",
                            lambda _device, free=free: free * MIB - _held_by_the_loop(more))
        own = comfyuis()
        if vae_decode_h3_tiles.changed(fsm, chunk, largest) is None:
            assert own == largest, free
            went_on.append(free)
        counted = tiles_per_call(fsm, chunk, chunk.device, vae_decode_h3_tiles.MARGIN_BYTES)
        by_tile = [[size for size in calls for _ in range(size)] for calls in (counted, own)]
        assert all(here <= there for here, there in zip(*by_tile, strict=True)), free
    assert went_on == list(range(960, 1001, 10))  # 512 MiB for four tiles, 186 for the canvas and the strip, 256 of margin


def test_a_loop_that_reads_the_free_memory_elsewhere_is_not_counted(machines, monkeypatch):
    """Then the count would not take off what the loop holds, so the driver has no answer and decodes alone."""
    fsm = machines.vae().first_stage_model
    stock = type(fsm)._decode_tile_row
    monkeypatch.setattr(type(fsm), "_decode_tile_row", lambda *args: stock(*args))
    with pytest.raises(RuntimeError, match="did not read the free memory once for each row of tiles"):
        tiles_per_call(fsm, torch.zeros(LATENT), torch.device("cpu"))


def test_the_count_makes_nothing_and_changes_nothing_in_the_vae(machines):
    """Of the driver's count alone. No Worker takes part."""
    vae, seen = machines.vae(), []
    fsm, latent = vae.first_stage_model, torch.zeros(LATENT)
    fsm.post_quant_conv = torch.nn.Conv3d(24, 24, 1)  # weights, where the real VAE has some

    class Watched(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            made = func(*args, **(kwargs or {}))
            seen.extend(made if isinstance(made, (list, tuple)) else [made])
            return made

    def held():
        owners = {"vae": vae, **dict(fsm.named_modules(prefix="model"))}
        return ({(name, key): value for name, owner in owners.items() for key, value in vars(owner).items()},
                {**dict(fsm.named_parameters()), **dict(fsm.named_buffers())})

    attributes, tensors = held()
    values = {name: (tensor._version, tensor.detach().clone()) for name, tensor in tensors.items()}
    with Watched():
        assert sum(tiles_per_call(fsm, latent, vae.device)) == TILES
    assert len(seen) > TILES and not any(tensor.numel() for tensor in seen)
    for before, after in zip((attributes, tensors), held(), strict=True):
        assert after.keys() == before.keys() and all(after[name] is before[name] for name in before)
    assert values and all(tensors[name]._version == version and same_bytes(tensors[name].detach(), value)
                          for name, (version, value) in values.items())


@pytest.mark.parametrize("sizes", [None, [], [0], [4, -1], [True], [4.0], ["4"], (4, 1), "4", 4, {4: 1}], ids=repr)
def test_a_chunk_without_a_readable_count_is_declined_before_a_vae_is_loaded(monkeypatch, sizes):
    """Of the request's own check, before any comparison."""
    monkeypatch.setattr(vae_decode, "_resident", lambda *_: pytest.fail("a VAE was asked for"))
    field = {} if sizes is None else {"tiles_per_call": sizes}
    reply = vae_decode.run(_worker(), _request(kind="h3_chunk", output_dtype=None, **field))
    assert not reply["ok"] and "no readable list of the MiniMax H3 tiles the driver decodes in each call" in reply["reason"]


def test_a_unit_of_another_family_carries_no_count_and_needs_none(monkeypatch):
    """A control: the Worker's comparison has no part in it."""
    sent, asked = [], threading.Event()

    def keep(request):
        sent.append(request)
        asked.set()

    monkeypatch.setattr(mesh_setup, "dispatch_endpoint", lambda _handle, _name, call, **_k: call())
    monkeypatch.setattr(vae_decode_remote, "_worker",
                        lambda _handle, _rank: SimpleNamespace(vae_decode=SimpleNamespace(call_one=keep)))
    monkeypatch.setattr(vae_decode_remote, "waiter", lambda _handle: lambda reply, _timeout_s: reply)
    monkeypatch.setattr(vae_decode_route, "_interrupt", lambda: None)
    vae = SimpleNamespace(first_stage_model=SimpleNamespace(decode=lambda x: x[:, :3]), device=torch.device("cpu"))
    route, shape = _route(vae, MULTIDIM, [1]), (1, 3, 8, 8)
    with route._pumps(route._board([shape] * 2, torch.float32), MULTIDIM, [torch.zeros(1, 4, 8, 8)] * 2, torch.float32,
                      lambda _unit: shape, torch.float32, evidence()["vae"]):
        assert asked.wait(timeout=60)
    assert set(sent[0]) == {"schema", "kind", "vae", "env", "context", "output_dtype", "census", "piece", "rank", "world",
                            "unit", "input", "strides"}
    assert vae_decode._validated(_request()).tiles is None
    assert vae_decode._validated(_request(tiles_per_call="not read")).tiles is None
