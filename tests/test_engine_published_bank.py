"""What A14 does with a published file, on a small one: reads with odd starts, aligned copies, and the copy of a group."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")
from benchmark.engine import a14_published_form as a14
from benchmark.engine import kernel_cases as cases
from benchmark.engine import published_bank
from benchmark.engine.expert_layer import LayerCase
from benchmark.engine.kernel_bench import same_bytes
from benchmark.engine.published_bank import Bank, aligned, find_bank, read_bank

from dgx_monarch.engine.kernels.bank_views import CARD_GROUPS_IN_PLACE, CARD_INSIDE_IN_PLACE, CARD_PASS_IN_PLACE
from dgx_monarch.engine.kernels.card import card_table
from dgx_monarch.engine.kernels.expert_groups import Grouping
from dgx_monarch.engine.kernels.expert_layout import ExpertShape
from dgx_monarch.engine.weights.buffers import BufferMemoryError, HostBuffer
from dgx_monarch.engine.weights.reader import DirectFile, ReadError, make_backend
from dgx_monarch.safetensors_header import read_safetensors_header
from engine_interpreter_helpers import interpreted  # noqa: F401 (every test here runs in it)

SHAPE = ExpertShape(width=256, hidden=256, experts_per_head=4, chosen=1, heads=2)
ALL_HEADS = 3


def write_file(path: Path, after: int = 8192, start: int = 7) -> dict[str, torch.Tensor]:
    """A file with one bank of three heads whose planes begin ``start`` bytes after a multiple of 16."""
    experts = ALL_HEADS * SHAPE.experts_per_head
    gate_up, down = cases.dense_experts(SHAPE, experts, 3, "cpu")
    parts: dict[str, torch.Tensor] = {}
    for name, dense in (("W_gate_up", gate_up), ("W_down", down)):
        codes, scales = cases.to_published(*cases.pack_fp4(dense))
        parts |= {f"layer.{name}.weight": codes, f"layer.{name}.weight_scale": scales,
                  f"layer.{name}.weight_scale_2": torch.linspace(0.5, 2.0, experts)}
    parts["rest"] = torch.zeros(after, dtype=torch.uint8)
    header, at = {}, 0
    for name, tensor in parts.items():
        size = tensor.numel() * tensor.element_size()
        kind = "F32" if tensor.dtype == torch.float32 else "F8_E4M3" if name.endswith("_scale") else "U8"
        header[name] = {"dtype": kind, "shape": list(tensor.shape), "data_offsets": [at, at + size]}
        at += size
    text = json.dumps(header).encode()
    text += b" " * ((start - 8 - len(text)) % 16)
    with open(path, "wb") as file:
        file.write(struct.pack("<Q", len(text)) + text)
        for tensor in parts.values():
            file.write(tensor.numpy().tobytes())
    try:
        DirectFile(path).close()
    except ReadError:
        pytest.skip("this file system has no direct reads")
    return parts


def read(path: Path, first_head: int = 1, heads: int = 2) -> Bank:
    backend = make_backend("threads-1")
    try:
        return read_bank(path, first_head, heads, SHAPE.experts_per_head, backend, "system", "cpu")
    finally:
        backend.close()


def test_a_bank_keeps_the_bytes_and_the_starts_of_the_file(tmp_path: Path) -> None:
    parts = write_file(tmp_path / "one.safetensors")
    bank = read(tmp_path / "one.safetensors")
    try:
        assert set(bank.starts().values()) == {7}
        seen = bank.on_cpu()
        for name, whole in (("gate_up", "W_gate_up"), ("down", "W_down")):
            for part in ("", "_scale"):
                wanted = parts[f"layer.{whole}.weight{part}"][4:]
                assert torch.equal(bank.planes[name + part], wanted) and torch.equal(seen[name + part], wanted)
            assert torch.equal(bank.factors[name].flatten(), parts[f"layer.{whole}.weight_scale_2"][4:])
    finally:
        assert bank.buffer is not None
        bank.buffer.free()


def test_a_file_that_does_not_fit_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "short.safetensors"
    write_file(path, after=0)
    with pytest.raises(ValueError, match="take other heads"):
        read(path)
    tensors = dict(read_safetensors_header(path).tensors)
    for change in ({"layer.W_down.weight": None}, {"other.W_down.weight": tensors["layer.W_down.weight"]},
                   {"layer.W_down.weight": tensors["layer.W_down.weight_scale"]}):
        given = {name: one for name, one in {**tensors, **change}.items() if one is not None}
        with pytest.raises(ValueError, match="needs one tensor"):
            find_bank(given)


def test_every_way_of_a14_gives_the_same_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The interpreter has one order of sums, so here the made-up order has to agree as well."""
    path = tmp_path / "one.safetensors"
    write_file(path)
    bank = read(path)
    monkeypatch.setattr(cases, "EXPERTS", SHAPE)
    case = LayerCase("nvfp4-pass", 40, 1, "even", 0, shape=SHAPE, groups=Grouping(1, 3, 2))
    layer = a14.BankLayer(case, "cpu")
    banks = {"in-place": bank, "copied": bank, "inside": bank, "aligned": aligned(bank, bank.form, "system", "cpu"),
             "usual": aligned(bank, "fp4", "system", "cpu"), "usual-gpu": aligned(bank, "fp4", None, "cpu")}
    found = {}
    try:
        for way, one in banks.items():
            layer.bank, layer.way = one, way
            layer.out.fill_(float("nan"))
            found[way] = layer().clone()
            assert way in ("in-place", "copied", "inside") or set(one.starts().values()) == {0}
    finally:
        for one in {id(one): one for one in banks.values()}.values():
            if one.buffer is not None:
                one.buffer.free()
    assert found["in-place"].isfinite().all() and found["in-place"].count_nonzero()
    for way, out in found.items():
        assert same_bytes(out, found["in-place"]), way


@pytest.mark.parametrize("step", ("tensor", "copy", "second copy"))
def test_a_copy_that_cannot_be_made_leaves_no_slot(tmp_path: Path, step: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The caller never gets such a bank, so nobody else could free its slot or those of the copies before it."""
    write_file(tmp_path / "one.safetensors")
    bank, made, copied = read(tmp_path / "one.safetensors"), [], published_bank._copied

    def slot(nbytes: int, kind: str) -> HostBuffer:
        made.append(HostBuffer(nbytes, "system"))
        return made[-1]

    def nothing(*given: object) -> None:
        raise torch.OutOfMemoryError("no more")

    monkeypatch.setattr(published_bank, "HostBuffer", slot)
    if step == "tensor":
        monkeypatch.setattr(HostBuffer, "tensor", nothing)
    else:
        monkeypatch.setattr(published_bank, "_copied", lambda *given: (
            copied(*given) if step == "second copy" and len(made) == 1 else nothing()))
    try:
        with pytest.raises(torch.OutOfMemoryError, match="no more"):
            a14.banks_for(SimpleNamespace(device="cpu"), bank, ("in-place", "usual", "aligned"))  # type: ignore[arg-type]
        assert len(made) == (2 if step == "second copy" else 1) and not any(one.address for one in made)
        assert bank.buffer is not None and bank.buffer.address
    finally:
        bank.buffer.free()  # type: ignore[union-attr]


def test_factors_that_cannot_be_read_leave_no_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, made = tmp_path / "one.safetensors", []
    write_file(path)
    monkeypatch.setattr(published_bank, "HostBuffer", lambda nbytes, kind: made.append(HostBuffer(nbytes, kind)) or made[-1])
    monkeypatch.setattr(torch, "frombuffer", lambda *given, **more: torch.zeros(3))
    with pytest.raises(RuntimeError, match="invalid for input of size"):
        read(path)
    assert len(made) == 1 and made[0].address == 0


def test_the_cards_of_files_read_in_place_say_so_and_wait_for_a_record() -> None:
    every = (CARD_GROUPS_IN_PLACE, CARD_PASS_IN_PLACE, CARD_INSIDE_IN_PLACE)
    assert all(not card.proven and card.turn == "none" for card in every)
    assert [card.rereads_weights for card in every] == [False, False, True]
    assert len(card_table(every)) == 3
    with pytest.raises(BufferMemoryError, match="pinned"):
        CARD_INSIDE_IN_PLACE.check_slots("pinned")


def test_a_layer_without_a_bank_is_refused() -> None:
    layer = a14.BankLayer(LayerCase("nvfp4-pass", 40, 1, "even", 0, shape=SHAPE, groups=Grouping(1, 3, 2)), "cpu")
    with pytest.raises(ValueError, match="choose a bank"):
        layer()
