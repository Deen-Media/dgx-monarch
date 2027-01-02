"""The streamed banks of a published 4-bit set: the numbers of the plain reader, whole clips, and what is refused."""
from __future__ import annotations

import os
import shutil
import threading
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from dgx_monarch.engine.formats.refusals import FormatRefusalError
from dgx_monarch.engine.kernels.bank_views import weights_of
from dgx_monarch.engine.link import NoLink
from dgx_monarch.engine.loop import Cancelled, run_steps
from dgx_monarch.engine.models.magi2 import source as source_module
from dgx_monarch.engine.models.magi2.published import PublishedWeights
from dgx_monarch.engine.models.magi2.source import AskedBanks, StreamedBanks
from dgx_monarch.engine.weights.reader import DirectFile, ReadError
from dgx_monarch.engine.weights.slots import SlotError
from dgx_monarch.safetensors_header import read_safetensors_header
from engine_fill_helpers import LateGpu
from engine_rank_helpers import run_ranks
from engine_source_helpers import JOB, LAYERS, ROWS, SHEET, clip_on, fills_of, make_files, plan_for, save
from test_engine_magi2_published import Raw

BANK = "block.layers.{}.mlp.moe_mlp.{}"
WHOLE = [range(0, 8), range(8, 16)]  # the fills of one machine


@pytest.fixture(scope="module", name="folder")
def small_set(tmp_path_factory: pytest.TempPathFactory) -> Path:
    made = save(tmp_path_factory.mktemp("set"), make_files())
    try:
        DirectFile(made / "layer-1.safetensors").close()
    except ReadError:
        pytest.skip("this file system has no direct reads")
    return made


@pytest.fixture(name="opened")
def opener(folder: Path) -> Iterator[Any]:
    """Opens streamed banks with a plan, and closes all of them at the end of the test."""
    made: list[StreamedBanks] = []

    def make(place: Path = folder, **plan: Any) -> StreamedBanks:
        made.append(StreamedBanks(place, SHEET, "cpu", plan_for(**plan)))
        return made[-1]

    yield make
    for each in made:
        each.close()
    assert not [thread.name for thread in threading.enumerate() if thread.name.startswith("engine-")]


def read_step(source: StreamedBanks, fills: list[range]) -> dict[tuple[int, int], tuple[torch.Tensor, ...]]:
    """Take every bank of a step in order and decode all heads, by layer and head of the layer."""
    found = {}
    for layer in LAYERS:
        for heads in fills:
            with source.bank(layer, heads) as bank:
                assert (bank.layer, bank.heads, bank.form) == (layer, heads, "nvfp4_tiled")
                found |= {(layer, head): bank.plain(at) for at, head in enumerate(heads)}
    return found


@pytest.mark.parametrize(("first", "heads", "each", "slots"), [
    (0, 16, 8, 3), (0, 16, None, 2), (0, 16, 5, 4),  # one machine
    (0, 8, 8, 3), (8, 8, 8, 3),  # two alike
    (0, 7, 8, 3), (7, 9, 8, 3), (0, 9, None, 2), (9, 7, 4, 1),  # two that are not
])
def test_a_head_from_the_slot_is_the_one_of_the_plain_reader(
        folder: Path, opened: Any, first: int, heads: int, each: int | None, slots: int) -> None:
    plan = {"first": first, "heads": heads, "each": each, "slots": slots}
    source = opened(**plan)
    source.start(1)
    found = read_step(source, fills_of(plan_for(**plan)))
    assert set(found) == {(layer, head) for layer in LAYERS for head in range(first, first + heads)}
    with PublishedWeights(folder, SHEET) as plain:
        for (layer, head), bank in found.items():
            wanted = plain.fused_expert_head(layer, head)
            assert all(part.dtype == torch.bfloat16 for part in bank)
            assert all(map(torch.equal, bank, wanted)), (layer, head)
            plain.give_back(wanted)


def test_the_planes_are_the_bytes_of_the_file_at_their_odd_starts_and_the_kernels_take_them(folder: Path, opened: Any) -> None:
    source, asked = opened(first=7, heads=9), AskedBanks(folder, SHEET)
    source.start(1)
    starts = set()
    for layer in LAYERS:
        for heads in (range(7, 15), range(15, 16)):
            with source.bank(layer, heads) as bank, asked.bank(layer, heads) as plain:
                assert list(bank.planes) == list(plain.planes) == ["gate_up", "gate_up_scale", "down", "down_scale"]
                for name, plane in bank.planes.items():
                    assert torch.equal(plane, plain.planes[name]), name
                    starts.add(plane.data_ptr() % 4)
                for name, factor in bank.factors.items():
                    assert factor.shape == (len(heads), SHEET.experts) and factor.dtype == torch.float32
                    assert torch.equal(factor, plain.factors[name])
                for head in range(len(heads)):
                    own = weights_of(bank.form, bank.planes, bank.factors, head)
                    assert own.gate_up.data_ptr() == bank.planes["gate_up"][head * SHEET.experts].data_ptr()
    assert len(starts) > 1
    assert source.given_bytes == asked.given_bytes > 0
    asked.close()


def test_a_name_gives_the_class_blocks_of_a_matrix_and_stays(folder: Path, opened: Any) -> None:
    source = opened()
    before = source.held_bytes
    with PublishedWeights(folder, SHEET) as plain:
        for name, shape in {
            "block.layers.0.attention.linear_qkv.weight": (3, 640, 128), "block.layers.1.attention.linear_g.weight": (1, 16, 128),
            "block.layers.0.mhc_mlp.proj.weight": (3, 24, 512), "block.layers.2.mlp.modality_down_proj.weight": (3, 128, 64),
            "block.layers.0.attention.q_norm.weight": (3, 32), "block.layers.3.mlp.pre_norm.weight": (3, 128),
            "block.layers.3.attention.k_norm.weight": (1, 32), "block.layers.2.mlp.shared_down_proj.weight": (1, 128, 64), "block.layers.3.mlp.merge_linear.weight": (1, 128, 2048),
            # Everything else as it is in the file.
            "block.layers.1.mlp.moe_mlp.router.weight": (320, 128), "block.layers.0.mhc_mlp.bias": (24,),
            "block.layers.0.attention.sinks": (16,), "pre_adapter.video_embedder.weight": (512, 10),
        }.items():
            found = source[name]
            assert found.shape == shape and source[name] is found, name
            assert torch.equal(found.reshape(plain[name].shape), plain[name]), name
            before += found.nbytes
    assert source.held_bytes == before
    with pytest.raises(KeyError, match="is an expert bank"):
        source[BANK.format(1, "W_down")]


@pytest.fixture(scope="module", name="plain_steps")
def steps_of_the_plain_source(folder: Path, tmp_path_factory: pytest.TempPathFactory) -> list[Any]:
    with PublishedWeights(folder, SHEET) as plain:
        return run(plain, tmp_path_factory.mktemp("plain"))


def run(weights: Any, steps: Path, each: int | None = 8, **how: Any) -> list[Any]:
    return run_steps(clip_on(weights), NoLink(), rows=(ROWS,), heads=(16,), folder=steps, heads_per_fill=each or 16, **how)


@pytest.mark.parametrize("plan", [{}, {"kept": (2,), "slots": 2}, {"kept": LAYERS, "slots": 0}, {"each": None, "slots": 1}])
def test_a_clip_on_streamed_banks_equals_one_on_the_plain_source_in_every_step(
        opened: Any, plain_steps: list[Any], tmp_path: Path, plan: dict[str, Any]) -> None:
    source = opened(**plan)
    source.start(JOB.steps)
    assert run(source, tmp_path, plan.get("each", 8)) == plain_steps
    reads = len(fills_of(plan_for(**plan)))
    kept = len(plan.get("kept", ())) * reads
    assert source.counts.fills_read == JOB.steps * (3 * reads - kept) + kept


def test_a_clip_on_banks_that_are_asked_for_equals_it_too(folder: Path, plain_steps: list[Any], tmp_path: Path) -> None:
    asked = AskedBanks(folder, SHEET)
    assert run(asked, tmp_path) == plain_steps
    asked.close()


def test_two_machines_with_unequal_heads_give_the_same_steps(folder: Path, plain_steps: list[Any], tmp_path: Path) -> None:
    job = {"kind": "clip", "streamed": str(folder), "rows": [128, ROWS - 128], "steps": JOB.steps, "each": 8, "fill": 8}
    given = run_ranks(tmp_path / "ranks", 2, [
        {**job, "folder": str(tmp_path / "a"), "heads": [7, 9], "kept": [2]},
        {**job, "folder": str(tmp_path / "b"), "heads": [9, 7], "kept": []}])
    wanted = [[step.step, step.sha256, step.routed_rows] for step in plain_steps]
    for rank in given:
        for found in rank:
            assert [list(step.values()) if isinstance(step, dict) else list(step) for step in found["steps"]] == wanted


def test_a_clip_that_was_cancelled_goes_on_and_a_second_one_reads_no_kept_fill_again(
        opened: Any, plain_steps: list[Any], tmp_path: Path) -> None:
    source = opened(kept=(2,), slots=2)
    asked = iter(range(100))

    def cancelled() -> bool:
        return next(asked) == SHEET.layers + 2  # in step 2, before its third layer, when fills are read ahead

    source.start(JOB.steps)
    with pytest.raises(Cancelled):
        run(source, tmp_path / "a", cancelled=cancelled)
    source.start(JOB.steps - 1)
    assert run(source, tmp_path / "a", continue_from=1) == plain_steps
    assert source.counts.fills_read == (JOB.steps - 1) * 4
    source.start(JOB.steps)
    assert run(source, tmp_path / "b") == plain_steps
    assert source.counts.fills_read == JOB.steps * 4


def test_the_next_clip_may_come_with_another_plan(folder: Path, opened: Any) -> None:
    source = opened(first=0, heads=8, kept=(2,), slots=2)
    source.start(1)
    read_step(source, [range(0, 8)])
    for plan in ({"first": 9, "heads": 7, "slots": 2, "kept": (1,)}, {"first": 0, "heads": 8, "kept": (1,), "slots": 2}):
        wanted = plan_for(**plan)
        source.start(1, wanted)
        found = read_step(source, fills_of(wanted))
        with PublishedWeights(folder, SHEET) as plain:
            for (layer, head), bank in found.items():
                assert all(map(torch.equal, bank, plain.fused_expert_head(layer, head)))
    with pytest.raises(ValueError, match=r"needs a slot of .* Open the weights with this plan"):
        source.start(1, plan_for(heads=16, each=None, slots=3))
    with pytest.raises(ValueError, match="4 fills stay and 2 take turns, which needs 5 slots or more, and there are 3"):
        source.start(1, plan_for(heads=16, kept=(1, 2), slots=1))


def test_a_plan_that_counted_its_slots_too_small_is_refused_before_any_slot_is_made(folder: Path, opened: Any) -> None:
    source = opened()
    largest = max(fill.slot_bytes for fill in source._fills.values())
    exact, short = (replace(plan_for(), slot_bytes=size) for size in (largest, largest - 1))
    source.start(1, exact)
    wanted = rf"needs a slot of {largest} bytes, and the plan counted {largest - 1} for each.* Make the plan again"
    with pytest.raises(ValueError, match=wanted):
        source.start(1, short)
    StreamedBanks(folder, SHEET, "cpu", exact).close()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(source_module, "HostBuffer", None)  # so a slot that is made all the same is a fault of its own
        with pytest.raises(ValueError, match=wanted):
            StreamedBanks(folder, SHEET, "cpu", short)
    source.start(1)
    assert len(read_step(source, WHOLE)) == 48  # the plan before still holds


def test_no_slot_is_filled_while_a_late_gpu_still_reads_it(opened: Any, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gpu = LateGpu(3)
    monkeypatch.setattr(source_module, "_done_already", lambda stream: gpu.event("maths"))
    source, asked = opened(slots=2), AskedBanks(folder, SHEET)
    wanted = {}
    for layer in LAYERS:
        for heads in WHOLE:
            with asked.bank(layer, heads) as bank:
                wanted[layer, heads.start] = {name: plane.clone() for name, plane in bank.planes.items()}
    source.start(8)
    for _ in range(8):
        for layer in LAYERS:
            for heads in WHOLE:
                with source.bank(layer, heads) as bank:
                    planes = bank.planes

                    def look(planes: Any = planes, key: tuple[int, int] = (layer, heads.start)) -> None:
                        assert all(torch.equal(plane, wanted[key][name]) for name, plane in planes.items()), key

                    with gpu._lock:
                        gpu._streams["maths"].append(look)
    gpu.finish()
    assert gpu.looked == 48 and not gpu.wrong
    asked.close()


def test_an_error_inside_the_block_gives_the_bank_back_once_and_the_next_clip_runs(opened: Any) -> None:
    source = opened(kept=(1,), slots=2)
    for layer in (1, 2):  # one that stays and one that does not
        source.start(1)
        for before in range(1, layer):
            for heads in WHOLE:
                with source.bank(before, heads):
                    pass
        with pytest.raises(RuntimeError, match="the kernel failed"), source.bank(layer, WHOLE[0]):
            raise RuntimeError("the kernel failed")
    source.start(1)
    assert len(read_step(source, WHOLE)) == 48


def test_an_error_before_the_bank_is_lent_gives_its_slot_back_too(opened: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    source = opened(slots=1)
    source.start(1)
    with monkeypatch.context() as broken, pytest.raises(RuntimeError, match="no view"):
        broken.setattr(source, "_bank_in", lambda *given: (_ for _ in ()).throw(RuntimeError("no view")))
        with source.bank(1, WHOLE[0]):
            pass
    source.start(1)
    assert len(read_step(source, WHOLE)) == 48


def test_banks_in_another_order_twice_or_never_end_that_clip_alone(opened: Any) -> None:
    source = opened()

    def ask(layer: int, part: int) -> None:
        with source.bank(layer, WHOLE[part]):
            pass

    for asked, says in {
        ((1, 1),): "layer 1 part 1 was asked for, but layer 1 part 0 is next",
        ((1, 0), (1, 0)): "layer 1 part 0 was asked for, but layer 1 part 1 is next",
        ((1, 0), (1, 1), (3, 0)): "layer 3 part 0 was asked for, but layer 2 part 0 is next",
    }.items():
        source.start(2)
        for key in asked[:-1]:
            ask(*key)
        for key in (asked[-1], (1, 0)):  # afterwards the right one comes no more either
            with pytest.raises(SlotError, match=says):
                ask(*key)
    source.start(2)
    with source.bank(1, WHOLE[0]), pytest.raises(SlotError, match="layer 1 part 1 is next"):
        ask(1, 0)
    source.start(2)  # and nobody asks
    source.start(1)
    assert len(read_step(source, WHOLE)) == 48
    with pytest.raises(SlotError, match="after the last of 6 fills"):
        ask(1, 0)


def test_after_an_error_the_slot_waits_for_the_whole_gpu_and_so_does_the_end(
        opened: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """No GPU is there: what the source asks of one is written down."""
    source, said = opened(), []
    source.start(1)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: said.append("wait for the GPU"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: "the caller's stream")
    monkeypatch.setattr(source._stream._pool, "_event_source", lambda stream: said.append(stream) or source_module._Passed())
    monkeypatch.setattr(source, "_device", torch.device("cuda"))
    with source.bank(1, WHOLE[0]):
        assert said == []
    assert said == ["the caller's stream"]
    with pytest.raises(RuntimeError, match="the kernel failed"), source.bank(1, WHOLE[1]):
        raise RuntimeError("the kernel failed")
    assert said[1:] == ["wait for the GPU", "the caller's stream"]
    for buffer in source._buffers:
        monkeypatch.setattr(buffer, "free", lambda free=buffer.free: (said.append("free"), free()))
    source.close()
    assert said[3:] == ["wait for the GPU", "free", "free", "free"]


def test_a_bank_gives_nothing_after_its_block_and_nothing_closes_under_it(opened: Any) -> None:
    source = opened()
    with pytest.raises(SlotError, match="call start first"), source.bank(1, WHOLE[0]):
        pass
    source.start(1)
    with source.bank(1, WHOLE[0]) as bank:
        for act in (source.close, lambda: source.start(1)):
            with pytest.raises(ValueError, match="leave its with block"):
                act()
        with pytest.raises(IndexError, match="head 8 is not among the 8"):
            bank.plain(8)
    for late in (lambda: bank.planes, lambda: bank.factors, lambda: bank.plain(0)):
        with pytest.raises(ValueError, match="layer 1 were given back"):
            late()
    with pytest.raises(SlotError, match="is next in the order"), source.bank(3, WHOLE[0]):
        pass
    with pytest.raises(ValueError, match=r"heads 0 to 6 are no fill of this plan. Its fills have the heads 0 to 7, 8 to 15"), \
            source.bank(1, range(7)):
        pass
    with pytest.raises(ValueError, match=r"layer 0 has no experts; the layers with experts are \[1, 2, 3\]"), \
            source.bank(0, WHOLE[0]):
        pass
    source.close()
    source.close()
    for late in (lambda: source.start(1), lambda: source["block.layers.0.attention.sinks"], lambda: source.counts):
        with pytest.raises(ValueError, match="these weights are closed"):
            late()
    assert source.held_bytes == 0


# What is refused before a clip begins

@pytest.mark.parametrize(("change", "says"), [
    ({"layers": (1, 2)}, r"reads the layers \[1, 2\], and the layers with experts are \[1, 2, 3\]"),
    ({"first": 9, "heads": 8}, "the heads 9 to 16, and a layer has 16"),
    ({"slots": 7}, "6 fills cannot take turns in 7 slots"),
    ({"slots": 0}, "needs 1 slots or more"),
])
def test_a_plan_that_cannot_work_is_refused_at_the_opening(folder: Path, change: dict[str, Any], says: str) -> None:
    with pytest.raises(ValueError, match=says):
        StreamedBanks(folder, SHEET, "cpu", plan_for(**change))


def test_a_set_that_cannot_be_streamed_is_refused_by_name_and_the_plain_way_still_reads_it(tmp_path: Path) -> None:
    files = make_files()
    down = BANK.format(2, "W_down")
    files["layer-2"] = {name: raw for name, raw in files["layer-2"].items() if not name.startswith(down)}
    files["layer-2"][down] = Raw("BF16", torch.randn(320, 128, 64).to(torch.bfloat16))
    save(tmp_path, files)
    with pytest.raises(ValueError, match=rf"cannot be streamed: layer 2 stores .*{down} as bf16.* are nvfp4_tiled, nvfp4_plain"):
        StreamedBanks(tmp_path, SHEET, "cpu", plan_for())
    asked = AskedBanks(tmp_path, SHEET)
    with asked.bank(2, range(3, 5)) as bank:
        assert torch.equal(bank.plain(1).down, files["layer-2"][down].values[80:100])
        assert (bank.form, bank.planes, bank.factors) == ("unpacked", {}, {})  # what a kernel would refuse
    with pytest.raises(ValueError, match="no neighbouring heads"), asked.bank(2, range(15, 17)):
        pass
    asked.close()


def test_a_factor_that_is_no_number_is_refused_at_the_opening(tmp_path: Path) -> None:
    files = make_files()
    files["layer-3"][f"{BANK.format(3, 'W_gate_up')}.weight_scale_2"].values[317] = torch.inf
    with pytest.raises(ValueError, match=r"layer-3.safetensors holds a number that is not finite"):
        StreamedBanks(save(tmp_path, files), SHEET, "cpu", plan_for())


@pytest.mark.parametrize(("byte", "expert", "part"), [(0x7F, 3, 0), (0xFF, 319, 1)])
def test_a_scale_that_is_no_number_ends_the_clip_with_its_place(
        tmp_path: Path, opened: Any, byte: int, expert: int, part: int) -> None:
    files = make_files()
    files["layer-2"][f"{BANK.format(2, 'W_down')}.weight_scale"].values[expert, 127, 3] = byte
    source = opened(save(tmp_path, files))
    source.start(2)
    with pytest.raises(ReadError, match=rf"layer 2 part {part} .* of layer-2.safetensors is a block scale and holds {byte:02X}"):
        read_step(source, WHOLE)
    with AskedBanks(tmp_path, SHEET).bank(2, WHOLE[part]) as bank, pytest.raises(FormatRefusalError, match="7F or FF"):
        bank.plain(expert // SHEET.experts - WHOLE[part].start)


def poke(path: Path, place: int, byte: int) -> int:
    """Write one byte into a file, set the time of the last writing back, and return the byte that was there."""
    before = path.stat()
    with path.open("r+b") as file:
        file.seek(place)
        was = file.read(1)[0]
        file.seek(place)
        file.write(bytes([byte]))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    return was


@pytest.mark.parametrize("matrix", ["W_gate_up", "W_down"])
def test_the_look_covers_every_scale_of_a_fill_to_its_ends_and_no_code(
        folder: Path, tmp_path: Path, opened: Any, matrix: str) -> None:
    here = shutil.copytree(folder, tmp_path / "set")
    path = here / "layer-2.safetensors"
    tensors = read_safetensors_header(path).tensors
    scales, codes = (tensors[f"{BANK.format(2, matrix)}.{part}"] for part in ("weight_scale", "weight"))
    half = scales.nbytes // 2  # the heads 0 to 7 end here
    for place, part in {0: 0, half // 2 + 1: 0, half - 1: 0, half: 1, half + half // 2: 1, 2 * half - 1: 1}.items():
        for byte in (0x7F, 0xFF):
            was = poke(path, scales.start + place, byte)
            source = opened(here)
            source.start(1)
            says = rf"layer 2 part {part} cannot .* byte {scales.start + place} of layer-2.* holds {byte:02X}"
            with pytest.raises(ReadError, match=says):
                read_step(source, WHOLE)
            source.close()
            poke(path, scales.start + place, was)
    for place in (0, codes.nbytes // 2 - 1, codes.nbytes // 2, codes.nbytes - 1):
        poke(path, codes.start + place, 0x7F if place % 2 else 0xFF)
    source = opened(here)
    source.start(1)
    assert len(read_step(source, WHOLE)) == 48


def test_a_file_that_was_written_to_and_dated_back_is_noticed_everywhere(folder: Path, tmp_path: Path, opened: Any) -> None:
    here = shutil.copytree(folder, tmp_path / "set")
    path = here / "layer-3.safetensors"
    place = read_safetensors_header(path).tensors[f"{BANK.format(3, 'W_down')}.weight"].start
    source, asked, plain = opened(here), AskedBanks(here, SHEET), PublishedWeights(here, SHEET)
    norm, other = "block.layers.3.attention.q_norm.weight", "block.layers.3.attention.k_norm.weight"
    source.start(1)
    plain.fused_expert_head(3, 0)
    for weights in (source, asked, plain):
        assert weights[norm].isfinite().all()
    poke(path, place, poke(path, place, 0) ^ 1)
    for weights in (source, asked, plain):  # the file is open already, and a tensor of it was read
        with pytest.raises(FormatRefusalError, match="changed since"):
            weights[other]
    with pytest.raises(FormatRefusalError, match="changed since"):
        plain.fused_expert_head(3, 0)
    with asked.bank(3, range(1)) as bank, pytest.raises(ValueError, match=r"layer-3.safetensors has changed"):
        assert bank.planes
    with pytest.raises(ValueError, match=r"layer-3.safetensors has changed"):
        source.start(1)
    asked.close()
    plain.close()


def test_a_file_that_changed_since_the_opening_ends_the_use_of_the_weights(tmp_path: Path, opened: Any) -> None:
    source = opened(save(tmp_path, make_files()))
    path = tmp_path / "layer-3.safetensors"
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1))
    with pytest.raises(ValueError, match=r"layer-3.safetensors has changed since these weights were opened. Open them again"):
        source.start(1)
    with pytest.raises(ValueError, match="closed"):
        source.start(1)


def test_every_way_to_read_a_set_gives_it_the_same_identity(folder: Path, opened: Any) -> None:
    """So the saved steps of one can be continued with another, and a comparison of both has one key."""
    asked = AskedBanks(folder, SHEET)
    with PublishedWeights(folder, SHEET) as plain:
        assert opened().identity == asked.identity == plain.identity
        assert opened().forms == plain.forms
    asked.close()


def test_the_identity_sees_no_single_byte_of_a_weight(folder: Path, tmp_path: Path) -> None:
    """It is made of the headers and sizes. Only a hash of the whole files tells two such sets apart."""
    here = shutil.copytree(folder, tmp_path / "set")
    path = here / "layer-3.safetensors"
    place = read_safetensors_header(path).tensors[f"{BANK.format(3, 'W_down')}.weight"].start
    poke(path, place, poke(path, place, 0) ^ 1)
    found = []
    for each in (folder, here):
        asked = AskedBanks(each, SHEET)
        with asked.bank(3, range(1)) as bank:
            found.append((asked.identity, bank.planes["down"]))
        asked.close()
    (first, mine), (second, theirs) = found
    assert first == second and int((mine != theirs).sum()) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_gpu_reads_the_same_numbers_from_registered_slots(folder: Path) -> None:
    source, asked = StreamedBanks(folder, SHEET, "cuda", plan_for(slots=2)), AskedBanks(folder, replace(SHEET))
    source.start(2)
    for _ in range(2):
        for (layer, head), bank in read_step(source, WHOLE).items():
            with asked.bank(layer, range(head, head + 1)) as plain:
                assert all(torch.equal(mine.cpu(), other) for mine, other in zip(bank, plain.plain(0), strict=True))
    source.close()
    asked.close()
