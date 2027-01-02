"""A published weight set as a weight source, on small files that the test writes itself."""
from __future__ import annotations

import json
import struct
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import torch

from dgx_monarch.engine.formats import registry
from dgx_monarch.engine.formats.reader import Stored
from dgx_monarch.engine.formats.refusals import FormatRefusalError
from dgx_monarch.engine.formats.shapes import part_shapes, wrong_part
from dgx_monarch.engine.models.counted import CountedWeights
from dgx_monarch.engine.models.magi2 import Magi2Sheet, opening, tensor_table
from dgx_monarch.engine.models.magi2.published import PublishedWeights
from dgx_monarch.engine.models.magi2.tensors import BANK

# Every matrix has whole tiles of 128 x 64, and 20 experts need two rounds of unpacking.
SHEET = Magi2Sheet(
    layers=2, dense_layers=(0,), width=128, picture_channels=10, sound_channels=14, text_channels=20,
    query_heads=16, key_heads=2, head_width=32, turned_pairs=12, dense_hidden=64, expert_heads=3,
    experts=20, expert_width=256, expert_hidden=256, shared_hidden=64, class_hidden=64)
TABLE = tensor_table(SHEET)
BANKS = [name for name, facts in TABLE.items() if facts.part == BANK]
MATRICES = [name for name, facts in TABLE.items() if facts.stored == "BF16"]
GATE_UP, DOWN = BANKS
QKV = "block.layers.1.attention.linear_qkv"


class Raw(NamedTuple):
    dtype: str
    values: torch.Tensor  # its shape is that of the file, except for FP8 and the like, which are bytes


class Entry(NamedTuple):
    dtype: str
    shape: tuple[int, ...]


Files = dict[str, dict[str, Raw]]


def write(path: Path, tensors: dict[str, Raw], **text: str) -> None:
    header, data = {"__metadata__": text}, b""
    for name, raw in tensors.items():
        found = raw.values.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() if raw.values.numel() else b""
        header[name] = {"dtype": raw.dtype, "shape": list(raw.values.shape),  # type: ignore[dict-item]
                        "data_offsets": [len(data), len(data) + len(found)]}
        data += found
    said = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(said)) + said + data)


def marker(**said: object) -> Raw:
    return Raw("U8", torch.tensor(list(json.dumps(said).encode()), dtype=torch.uint8))


def packed(name: str, seed: int, kind: str) -> dict[str, Raw]:
    """One matrix or bank in a format, from random bytes."""
    generator = torch.Generator().manual_seed(seed)
    *bank, outputs, inputs = TABLE[name].shape
    base = name.removesuffix(".weight")
    count = {"num_experts": bank[0]} if bank else {}

    def noise(*shape: int, high: int = 256) -> torch.Tensor:
        return torch.randint(0, high, shape, generator=generator, dtype=torch.uint8)

    factor = torch.rand([*bank], generator=generator) + 0.5
    if kind == "nvfp4":
        return {f"{base}.comfy_quant": marker(format="nvfp4", **count),  # first, so that the rest is out of step
                f"{base}.weight": Raw("U8", noise(*bank, outputs, inputs // 2)),
                f"{base}.weight_scale": Raw("F8_E4M3", noise(*bank, outputs, inputs // 16, high=127)),
                f"{base}.weight_scale_2": Raw("F32", factor)}
    if kind == "w4a8":  # its table belongs to the whole bank
        return {f"{base}.weight": Raw("I8", noise(*bank, outputs, inputs // 2).view(torch.int8)),
                f"{base}.weight_s_rel": Raw("F8_E4M3", noise(*bank, outputs, inputs // 16, high=100)),
                f"{base}.weight_s_channel": Raw("F32", torch.rand(*bank, outputs, generator=generator)),
                f"{base}.weight_codebook": Raw("F32", torch.linspace(-1, 1, 16)),
                f"{base}.comfy_quant": marker(format="asym_w4a8_int8", group_size=16, convrot=True,
                                              convrot_groupsize=256, **count)}
    return {name: Raw("BF16", torch.randn(*bank, outputs, inputs, generator=generator).to(torch.bfloat16))}


def make(kind: str) -> Files:
    """A whole set: the adapters, one file a layer, and the sound statistics."""
    files: Files = {name: {} for name in ("a", "b", "c")}
    for seed, (name, facts) in enumerate(TABLE.items()):
        file = files["a" if "adapter" in name else "b" if ".0." in name else "c"]
        file |= (packed(name, seed, kind) if facts.stored == "BF16" else
                 {name: Raw("F32", torch.randn(facts.shape, generator=torch.Generator().manual_seed(seed)))})
    files["sound"] = {name: Raw("F32", torch.ones(14)) for name in ("mean", "std")}
    return files


def save(folder: Path, files: Files) -> Path:
    for name, tensors in files.items():
        write(folder / f"{name}.safetensors", tensors, format="pt")
    return folder


@pytest.fixture(params=["bf16", "nvfp4"])
def kind(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def opened(tmp_path: Path, kind: str) -> Iterator[tuple[Files, PublishedWeights]]:
    files = make(kind)
    with PublishedWeights(save(tmp_path, files), SHEET) as weights:
        yield files, weights


def alone(files: Files, name: str) -> torch.Tensor:
    """A tensor as its plain reader gives it from the values in memory, one expert after the other."""
    parts = {full: raw for file in files.values() for full, raw in file.items()}
    if name in parts and parts[name].dtype in ("F32", "BF16"):
        return parts[name].values
    base, bank = name.removesuffix(".weight"), len(TABLE[name].shape) == 3
    said = bytes(parts[f"{base}.comfy_quant"].values.tolist())
    near = {part: parts[f"{base}.{part}"] for part in ("weight", "weight_scale", "weight_scale_2")}
    reader = registry.identify(Stored.collect(
        base, {f"{base}.{part}": Entry(raw.dtype, tuple(raw.values.shape)) for part, raw in near.items()}, marker=json.loads(said)))
    planes = {part: raw.values if bank else raw.values[None] for part, raw in near.items()}
    found = torch.cat([reader.slow(planes, [at]).bf16() for at in range(len(planes["weight"]))])
    return found if bank else found[0]


def test_every_tensor_is_the_one_in_the_file(opened: tuple[Files, PublishedWeights], kind: str) -> None:
    files, weights = opened
    for name, facts in TABLE.items():
        if facts.part == BANK:
            with pytest.raises(KeyError, match="some heads"):
                weights[name]
            continue
        found = weights[name]
        assert found.dtype == (torch.bfloat16 if facts.stored == "BF16" else torch.float32)
        assert found.shape == facts.asked and torch.equal(found.reshape(facts.shape), alone(files, name)), name
    assert {weights.forms[name] for name in MATRICES} == {{"bf16": "bf16 1", "nvfp4": "nvfp4_tiled 1"}[kind]}


def test_every_expert_head_is_the_one_in_the_file(opened: tuple[Files, PublishedWeights]) -> None:
    files, weights = opened
    gate_up, down = alone(files, GATE_UP), alone(files, DOWN)
    for head in range(3):
        bank = weights.fused_expert_head(1, head)
        mine = slice(20 * head, 20 * head + 20)
        assert torch.equal(bank.gate_up, gate_up[mine]) and torch.equal(bank.down, down[mine])
    with pytest.raises(IndexError):
        weights.fused_expert_head(1, 3)


def test_memory_is_used_again_only_when_it_is_given_back(opened: tuple[Files, PublishedWeights]) -> None:
    _, weights = opened
    first, second = weights.fused_expert_head(1, 0), weights.fused_expert_head(1, 1)
    kept = second.down.clone()
    before = weights.kept_bytes
    weights.give_back(first)
    assert weights.kept_bytes == before + first.gate_up.nbytes + first.down.nbytes
    with pytest.raises(ValueError, match="already"):
        weights.give_back(first)
    third = weights.fused_expert_head(1, 2)
    assert weights.kept_bytes == before
    assert third.gate_up is first.gate_up and torch.equal(second.down, kept)
    assert weights.fused_expert_head(1, 2).gate_up is not third.gate_up


def test_a_tensor_outlives_the_next_read_and_the_end(tmp_path: Path) -> None:
    files = make("nvfp4")
    name = "pre_adapter.text_embedder.weight"
    with PublishedWeights(save(tmp_path, files), SHEET) as weights:
        found = weights[name]
        weights[f"{QKV}.weight"]
    assert torch.equal(found, files["a"][name].values)
    with pytest.raises(ValueError, match="closed"):
        weights[name]


def test_another_reader_fits_in_without_a_change(tmp_path: Path) -> None:
    """A turned format with a table for the whole bank, as the banks of a BF16 set."""
    files = make("bf16")
    turned = make("w4a8")["c"]
    for name in (GATE_UP, DOWN):
        del files["c"][name]
        files["c"] |= {full: raw for full, raw in turned.items() if full.startswith(name)}
    with PublishedWeights(save(tmp_path, files), SHEET) as weights:
        assert weights.forms[GATE_UP].startswith("w4a8")
        found = weights.fused_expert_head(1, 2).down
    planes = {part: turned[f"{DOWN}.{part}"].values
              for part in ("weight", "weight_s_rel", "weight_s_channel", "weight_codebook")}
    planes["weight_s_rel"] = planes["weight_s_rel"].view(torch.uint8)
    wanted = registry.readers()["w4a8"].slow(planes, range(40, 60)).bf16()
    assert torch.equal(found, wanted)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_gpu_unpacks_the_same_numbers(tmp_path: Path) -> None:
    folder = save(tmp_path, make("nvfp4"))
    with PublishedWeights(folder, SHEET) as host, PublishedWeights(folder, SHEET, "cuda") as gpu:
        for name, facts in TABLE.items():
            if facts.part != BANK:
                assert gpu[name].is_cuda and torch.equal(gpu[name].cpu(), host[name]), name
        for one, other in zip(gpu.fused_expert_head(1, 2), host.fused_expert_head(1, 2), strict=True):
            assert torch.equal(one.cpu(), other)


# What is refused, before any weight is given out

def drop(files: Files) -> None:
    del files["c"][f"{QKV}.weight_scale_2"]


def drop_all(files: Files) -> None:
    files["c"] = {name: raw for name, raw in files["c"].items() if not name.startswith(QKV)}


def double(files: Files) -> None:
    files["a"]["block.layers.1.attention.sinks"] = files["c"]["block.layers.1.attention.sinks"]


def leave_over(files: Files) -> None:
    files["a"]["post_adapter.extra"] = Raw("F32", torch.ones(3))


def extra_part(files: Files) -> None:
    files["c"][f"{QKV}.correction"] = Raw("F32", torch.ones(3))


def reshape(files: Files) -> None:
    files["c"]["block.layers.1.attention.sinks"] = Raw("F32", torch.ones(17))


def shrink(files: Files) -> None:
    """Every part agrees with the others, but the matrix is not that of the model."""
    for part in ("weight", "weight_scale"):
        raw = files["c"][f"{QKV}.{part}"]
        files["c"][f"{QKV}.{part}"] = Raw(raw.dtype, raw.values[:128])


def halve_vector(files: Files) -> None:
    files["c"]["block.layers.1.attention.sinks"] = Raw("BF16", torch.ones(16, dtype=torch.bfloat16))


def break_marker(files: Files) -> None:
    files["c"][f"{QKV}.comfy_quant"] = Raw("U8", torch.tensor([123, 123], dtype=torch.uint8))


def empty(files: Files) -> None:
    files.clear()


@pytest.mark.parametrize(("harm", "says"), [
    (drop, "weight_scale_2"), (drop_all, "in one of the files"), (double, "the other in"), (leave_over, "extra"),
    (extra_part, "correction"), (reshape, r"\[17\]"), (shrink, r"\[640, 64\]"), (halve_vector, "BF16"),
    (break_marker, "JSON"), (empty, "safetensors files")])
def test_a_set_that_is_not_whole_is_refused(tmp_path: Path, harm: Callable[[Files], None], says: str) -> None:
    files = make("nvfp4")
    harm(files)
    with pytest.raises(FormatRefusalError, match=says) as caught:
        PublishedWeights(save(tmp_path, files), SHEET)
    assert caught.value.code == "damaged_weight_file"


def test_an_unknown_format_is_refused(tmp_path: Path) -> None:
    files = make("nvfp4")
    files["c"][f"{QKV}.comfy_quant"] = marker(format="made_up")
    with pytest.raises(FormatRefusalError) as caught:
        PublishedWeights(save(tmp_path, files), SHEET)
    assert caught.value.code == "unknown_weight_format"


def test_a_cut_file_and_a_changed_file_are_refused(tmp_path: Path) -> None:
    folder = save(tmp_path, make("bf16"))
    with PublishedWeights(folder, SHEET) as weights:
        path = folder / "a.safetensors"
        whole = path.read_bytes()
        path.write_bytes(whole + b"\0")
        with pytest.raises(FormatRefusalError, match="changed since"):
            weights["pre_adapter.video_embedder.bias"]
    path.write_bytes(whole[:-1])
    with pytest.raises(FormatRefusalError, match="whole safetensors file"):
        PublishedWeights(folder, SHEET)


def test_a_file_that_changes_behind_the_first_read_or_during_one_is_refused(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = save(tmp_path, make("bf16"))
    path, names = folder / "a.safetensors", ("pre_adapter.video_embedder.weight", "pre_adapter.video_embedder.bias")
    whole = path.read_bytes()
    with PublishedWeights(folder, SHEET) as weights:
        assert weights[names[0]].isfinite().all()
        path.write_bytes(whole[:10])
        with pytest.raises(FormatRefusalError, match="changed since"):  # and not a word about a read that failed
            weights[names[1]]
    path.write_bytes(whole)
    with PublishedWeights(folder, SHEET) as weights:
        read = weights._read

        def late(*given: Any) -> None:
            read(*given)
            path.touch()

        monkeypatch.setattr(weights, "_read", late)
        with pytest.raises(FormatRefusalError, match="changed since"):
            weights[names[0]]


def test_a_job_opens_only_files_of_its_own_level(tmp_path: Path, kind: str) -> None:
    """The one place where a job gets its weights. Each refusal comes at the opening and says what to do."""
    folder = save(tmp_path, make(kind))
    right, wrong = ("bf16", "nvfp4") if kind == "bf16" else ("nvfp4", "bf16")
    with opening.published_weights(folder, SHEET, torch.device("cpu"), right) as weights:
        assert weights.identity.startswith("published weights ")
    with pytest.raises(ValueError, match=rf"level {wrong} of this job .* Ask for the level {right}.* the folder of other"):
        opening.published_weights(folder, SHEET, torch.device("cpu"), wrong)
    path = folder / "c.safetensors"
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match=r"do not fit: .*whole safetensors file"):
        opening.published_weights(folder, SHEET, torch.device("cpu"), right)
    path.unlink()
    with pytest.raises(ValueError, match=r"do not fit: .*block\.layers\.1\."):
        opening.published_weights(folder, SHEET, torch.device("cpu"), right)


def test_a_job_reads_each_named_tensor_once_and_has_one_bank_out(opened: tuple[Files, PublishedWeights]) -> None:
    _, source = opened
    weights = CountedWeights(source, source.identity, lambda: source.kept_bytes)
    assert all(weights[name] is weights[name] for name in MATRICES if name not in BANKS)
    given = weights.given_bytes
    with weights.bank(1, range(1, 3)) as bank:
        assert (bank.layer, bank.heads, bank.form, len(bank.planes)) == (1, range(1, 3), "unpacked", 0)
        first = bank.plain(0)
        kept = [part.clone() for part in first]
        second = bank.plain(1)
        assert second.gate_up is first.gate_up and not torch.equal(second.gate_up, kept[0])
        again = bank.plain(0)
        assert all(map(torch.equal, again, kept))
        with pytest.raises(IndexError, match="head 2 is not one of the 2"):
            bank.plain(2)
        assert weights.given_bytes == given + 3 * sum(part.nbytes for part in kept)
    with weights.bank(1, range(0, 1)) as bank:
        assert bank.plain(0).gate_up is first.gate_up  # the memory of the last head came back with the loan
    named = sum(weights[name].nbytes for name in MATRICES if name not in BANKS)
    assert weights.held_bytes == named + sum(part.nbytes for part in kept)  # with the one bank that the source keeps
    weights.close()
    assert weights.held_bytes == 0
    other = CountedWeights(object(), "a source that never lets go", lambda: 5)
    assert other.held_bytes == 5
    other.close()
    assert other.held_bytes == 0  # a closed source is forgotten, and nothing asks it any more
    with pytest.raises(ValueError, match="closed"):
        source.fused_expert_head(1, 0)
    with pytest.raises(ValueError, match="closed"), weights.bank(1, range(1)):
        pass


def test_a_number_that_is_not_finite_is_refused_when_it_is_read(tmp_path: Path) -> None:
    files = make("bf16")
    files["c"]["block.layers.1.attention.sinks"].values[3] = torch.nan
    files["c"][f"{QKV}.weight"].values[3, 3] = torch.inf
    with PublishedWeights(save(tmp_path, files), SHEET) as weights:
        for name in ("block.layers.1.attention.sinks", f"{QKV}.weight"):
            with pytest.raises(FormatRefusalError, match="not finite"):
                weights[name]


def test_the_identity_follows_the_headers_and_not_the_file_names(tmp_path: Path) -> None:
    def identity(name: str, files: Files) -> str:
        (tmp_path / name).mkdir()
        with PublishedWeights(save(tmp_path / name, files), SHEET) as weights:
            return weights.identity

    files = make("nvfp4")
    first = identity("first", files)
    assert first == identity("names", {f"new {name}": tensors for name, tensors in files.items()})
    del files["sound"]
    assert len({first, identity("less", files), identity("other", make("bf16"))}) == 3


# The shapes on the cards

def test_the_words_of_a_card_give_the_shapes() -> None:
    assert part_shapes("[.., OUT, 3 x IN / 16]", (4,), 8, 32) == {(4, 8, 6)}
    assert part_shapes("[.., OUT] or [.., OUT, 1]", (), 8, 32) == {(8,), (8, 1)}
    assert part_shapes("[..]", (), 8, 32) == {()} and part_shapes("[512, OUT x IN / 16]", (), 8, 32) == {(512, 16)}
    assert part_shapes("[.., OUT, IN / 64]", (), 8, 32) == {(8, -1)}
    for unclear in ("[8], one for the matrix or bank", "[experts, 16 K]", "gate [3]", ""):
        assert part_shapes(unclear, (4,), 8, 32) is None


def test_every_card_that_a_matrix_can_use_alone_says_its_size() -> None:
    """Else a set with a wrong shape would be found only when that matrix is read."""
    silent = [name for name, reader in registry.readers().items()
              if all(part_shapes(plane.shape, (4,), 512, 512) is None or "IN" not in plane.shape
                     for plane in reader.card.planes.values())]
    assert silent == ["entropack", "fitq", "nested_trellis", "sn_lm", "sn_qtip",
                      "swiglu_535"]
    card = registry.readers()["bf16"].card
    assert wrong_part(card, {"weight": (4, 8)}, (), 4, 8) is None
    assert wrong_part(card, {"weight": (4, 8)}, (), 8, 4) == ("weight", "[8, 4]")
