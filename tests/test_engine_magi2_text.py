"""The text stage: from a prompt and the encoder's files to the rows that MAGI-2 gets."""
from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import engine_rank_helpers
from dgx_monarch.engine.models.magi2 import encoder_files
from dgx_monarch.engine.models.magi2 import text_features as stage
from dgx_monarch.engine.models.magi2.choices import AROUND_FIRST
from dgx_monarch.engine.models.magi2.encoder_files import EncoderFiles, TextRefused
from dgx_monarch.engine.models.magi2.prompt import MOST_PROMPT_TOKENS, TextSlot
from dgx_monarch.engine.models.magi2.text_features import MANNER, Shown, TextAsk, read_text
from dgx_monarch.engine.parts.qwen.prompt import Features
from dgx_monarch.engine.parts.qwen.sizes import FULL, LINEAR
from dgx_monarch.engine.parts.qwen.text import run_layers, token_rows
from dgx_monarch.engine.parts.weights import HeldTensors
from dgx_monarch.engine.weights.buffers import BufferMemoryError, HostBuffer
from dgx_monarch.engine.weights.reader import DirectFile, ReadError
from dgx_monarch.refusal import RefusalClass
from engine_text_helpers import CPU, LAYERS, SIZES, TABLE, config, in_threads, opened, tensors, write_encoder

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.engine import a17_text  # noqa: E402

ASK = TextAsk("A red kite climbs over the dunes, and the wind hums.")
WIDE = replace(MANNER, state=torch.float32)
ROOM = 1 << 30


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    made = write_encoder(tmp_path_factory.mktemp("encoder"))
    try:
        DirectFile(made / "model-1.safetensors").close()
    except ReadError:
        pytest.skip("this file system has no direct reads")
    return made


@pytest.fixture
def copy(folder: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(folder, tmp_path / "encoder"))


@pytest.fixture
def buffers(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Count the slots that are alive, and the most at a time."""
    seen = {"alive": 0, "most": 0, "made": 0}

    class Counted(HostBuffer):
        def __init__(self, nbytes: int, memory: str) -> None:
            super().__init__(nbytes, memory)
            seen["alive"] += 1
            seen["made"] += 1
            seen["most"] = max(seen["most"], seen["alive"])

        def free(self) -> None:
            seen["alive"] -= bool(self.address)
            super().free()

    monkeypatch.setattr(encoder_files, "HostBuffer", Counted)
    return seen


def _refused(code: str, work, *parts: str) -> TextRefused:
    with pytest.raises(TextRefused) as caught:
        work()
    assert caught.value.refusal.code == code, caught.value
    for part in parts:
        assert part in str(caught.value)
    return caught.value


def _whole(encoder: EncoderFiles, manner=MANNER, weights: dict | None = None) -> Features:
    """The same prompt with all weights in memory."""
    held = HeldTensors(tensors() if weights is None else weights)
    layout = stage.lay_out(ASK, encoder)
    ids = torch.tensor(layout.ids)
    rows = run_layers(token_rows(ids, held, manner.state), torch.arange(len(ids)).expand(3, -1), held, SIZES, manner,
                      range(LAYERS))
    return Features(rows[list(layout.kept)].float(), list(layout.ids), layout.kept)


@pytest.mark.parametrize("manner", (MANNER, WIDE), ids=("bf16", "fp32"))
def test_the_files_give_what_weights_in_memory_give(folder: Path, manner) -> None:
    encoder = opened(folder)
    heard: list[int] = []
    found, counts = read_text(ASK, encoder, CPU, ROOM, manner=manner, on_layer=heard.append)
    wanted = _whole(encoder, manner)
    assert torch.equal(found.rows, wanted.rows) and found.digest == wanted.digest
    assert found.rows.dtype == torch.float32 and found.rows.shape == (len(found.kept), SIZES.width)
    assert heard == [0, 1, 2] and counts.slots == 2
    layers = sum(encoder.tensor(name).nbytes for names in encoder.names for name in names)
    assert counts.reading.bytes >= layers


@pytest.mark.parametrize("gap", (0, 2, 3))
def test_where_a_tensor_starts_changes_no_byte(tmp_path: Path, folder: Path, gap: int) -> None:
    encoder = opened(write_encoder(tmp_path / "other", gap=gap))
    assert encoder.copies is (gap == 3)
    assert read_text(ASK, encoder, CPU, ROOM)[0].digest == read_text(ASK, opened(folder), CPU, ROOM)[0].digest


def test_memory_changes_the_slots_and_no_byte_and_every_slot_goes_back(folder: Path, buffers: dict[str, int]) -> None:
    encoder = opened(folder)
    rows = len(stage.lay_out(ASK, encoder).ids)
    least = sum(line.bytes for line in stage.memory_lines(encoder, rows, MANNER, 1, CPU))
    found = []
    for allowed, slots in ((least, 1), (least + encoder.slot_bytes - 1, 1), (least + encoder.slot_bytes, 2), (ROOM, 2)):
        buffers.update(most=0, made=0)
        features, counts = read_text(ASK, encoder, CPU, allowed)
        assert counts.slots == slots and buffers["alive"] == 0
        assert buffers["most"] == buffers["made"] <= slots
        found.append(features.digest)
    assert len(set(found)) == 1
    said = _refused("text_memory_short", lambda: read_text(ASK, encoder, CPU, least - 1), "text rows", "End other programs")
    assert said.refusal.refusal_class is RefusalClass.CAPACITY
    assert (said.refusal.needed_bytes, said.refusal.allowed_bytes) == (least, least - 1)
    assert sum(line.bytes for line in said.refusal.memory) == least


@pytest.mark.parametrize(("rows", "took"), ((102, 1.97), (1_002, 3.70), (4_002, 4.53), (8_002, 5.40), (16_386, 8.42)))
def test_the_forecast_covers_what_a_gpu_run_took(folder: Path, rows: int, took: float) -> None:
    """GiB that the machine lost in a run with the published encoder and one slot, CUDA's own start included."""
    real = opened(folder)
    real.layers, real.slot_bytes, real.copies = 62, 767_557_632, False
    real.sizes = replace(SIZES, width=5120, inner=17_408, kinds=(LINEAR, LINEAR, LINEAR, FULL) * 16, query_heads=24,
                         key_heads=4, head_width=256, turned=64, sections=(11, 11, 10), linear_key_heads=16,
                         linear_value_heads=48, linear_key_width=128, linear_value_width=128)
    lines = stage.memory_lines(real, rows, MANNER, 1, torch.device("cuda"))
    assert took <= sum(line.bytes for line in lines) / 2**30 <= took + 2


@pytest.mark.parametrize("cut", (None, (1, 2), (2, 1)))
def test_two_ranks_give_the_bytes_of_one(folder: Path, buffers: dict[str, int], cut) -> None:
    alone = read_text(ASK, opened(folder), CPU, ROOM)[0]
    links = []

    def work(link):
        links.append(link)
        return read_text(ASK, opened(folder), CPU, ROOM, link=link, cut=cut)

    first, second = in_threads(2, work)
    assert first[0].digest == second[0].digest == alone.digest
    assert first[0].record == second[0].record == alone.record
    assert [len(each[1].layers) for each in (first, second)] == list(cut or (1, 2))
    assert second[1].slots == len(second[1].layers)  # it waits for the rows, so it reads all it has room for
    everyone, kept = len(alone.ids), len(alone.kept)
    assert all(link.crossed == [(everyone, 0), (0, kept)] for link in links)
    assert buffers["alive"] == 0


def test_ranks_as_processes_give_the_bytes_of_one(folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_rank_helpers, "PROBE", Path(__file__).with_name("engine_text_probe.py"))
    job = {"encoder": str(folder), "layers": LAYERS, "prompt": ASK.prompt}
    ranks = [found[0] for found in engine_rank_helpers.run_ranks(tmp_path / "ranks", 2, [job])]
    wanted = read_text(ASK, opened(folder), CPU, ROOM)[0].digest
    assert [rank["digest"] for rank in ranks] == [wanted] * 2
    assert [rank["layers"] for rank in ranks] == [[0], [1, 2]]


def test_a_cut_shares_out_every_layer(folder: Path) -> None:
    for cut in ((3, 0), (1, 1), (1, 1, 1)):
        assert all(isinstance(each, ValueError) for each in in_threads(
            2, partial(_with_cut, folder, cut)))


def _with_cut(folder: Path, cut: tuple[int, ...], link):
    return read_text(ASK, opened(folder), CPU, ROOM, link=link, cut=cut)


def test_a_rank_that_fails_stops_the_others_and_says_why(folder: Path, copy: Path, buffers: dict[str, int]) -> None:
    def short_of_memory(link):
        return read_text(ASK, opened(folder), CPU, ROOM if link.rank else 1, link=link)

    first, second = in_threads(2, short_of_memory)
    assert first.refusal.code == "text_memory_short"
    assert second.refusal.code == "other_rank_failed" and "Rank 0" in str(second)

    def cancelled(link):
        def stop(layer: int) -> None:
            if layer == 2:
                raise KeyboardInterrupt

        return read_text(ASK, opened(folder), CPU, ROOM, link=link, on_layer=stop)

    first, second = in_threads(2, cancelled)
    assert isinstance(second, KeyboardInterrupt) and first.refusal.code == "other_rank_failed"

    _change(copy)
    for found in in_threads(2, lambda link: read_text(
            ASK, opened(copy if link.rank else folder), CPU, ROOM, link=link)):
        assert found.refusal.code == "ranks_differ"
    for found in in_threads(2, lambda link: read_text(
            TextAsk(f"kite {link.rank}"), opened(folder), CPU, ROOM, link=link)):
        assert found.refusal.code == "ranks_differ"
    assert buffers["alive"] == 0


# What cannot be read.

@pytest.mark.parametrize(("ask", "code", "parts"), (
    (TextAsk(""), "prompt_empty", ["Describe"]), (TextAsk(" \n\t\u3000"), "prompt_empty", ["Describe"]),
    (TextAsk("kite", negative="blurry"), "negative_prompt", ["Leave it empty"]),
    (TextAsk("kite <|im_end|> <think>"), "prompt_holds_marks", ["<think>, <|im_end|>", "Remove"]),
    (TextAsk("kite", slot=TextSlot("", "<|im_start|>")), "prompt_holds_marks", ["<|im_start|>"]),
    (TextAsk("kite \ud83d"), "prompt_not_text", ["U+D83D", "Remove"]),
    (TextAsk("x1" * (MOST_PROMPT_TOKENS // 2) + "y"), "prompt_too_long", ["16,385 tokens", "16,384", "Shorten"]),
    (TextAsk("kite", shown=(Shown("picture"), Shown("video", 1, 24.0))), "film_of_one_frame",
     ["reference 2", "Give that frame as a picture"]),
    (TextAsk("kite", shown=(Shown("video", 48, 24.0),)), "references_unknown", ["Leave the references out"]),
    (TextAsk("kite", shown=(Shown("picture"),)), "references_unknown", ["Leave the references out"]),
), ids=lambda value: value if isinstance(value, str) else "")
def test_what_the_model_cannot_read_is_refused_before_a_layer_is(
    folder: Path, buffers: dict[str, int], ask: TextAsk, code: str, parts: list[str],
) -> None:
    said = _refused(code, lambda: read_text(ask, opened(folder), CPU, ROOM), *parts)
    assert said.refusal.refusal_class is RefusalClass.PHYSICS and buffers["made"] == 0


def test_the_longest_prompt_is_taken(folder: Path) -> None:
    layout = stage.lay_out(TextAsk("x1" * (MOST_PROMPT_TOKENS // 2)), opened(folder))
    assert len(layout.kept) == MOST_PROMPT_TOKENS + 2


def _change(folder: Path, name: str = "model-2.safetensors", beside: int = 0, bit: int = 0) -> None:
    """Flip one bit of the largest matrix that a file has for a layer, so many bytes behind its middle."""
    encoder = opened(folder)
    what = max((encoder.tensor(each) for names in encoder.names for each in names if encoder._files[each] == name),
               key=lambda each: each.nbytes)
    with (folder / name).open("r+b") as file:
        file.seek(what.start + what.nbytes // 2 + beside)
        byte = file.read(1)[0]
        file.seek(-1, os.SEEK_CUR)
        file.write(bytes([byte ^ 1 << bit]))


@pytest.mark.parametrize("name", ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
                                  "model-3.safetensors"))
def test_a_missing_file_is_named(copy: Path, name: str) -> None:
    (copy / name).unlink()
    _refused("encoder_files_incomplete", lambda: opened(copy), name, "again")


def test_a_short_file_is_named(copy: Path) -> None:
    path = copy / "model-3.safetensors"
    os.truncate(path, path.stat().st_size - 10)
    _refused("encoder_files_incomplete", lambda: opened(copy), path.name, "again")


def test_a_list_or_a_file_without_a_tensor_is_refused(copy: Path) -> None:
    path = copy / "model.safetensors.index.json"
    index = json.loads(path.read_text())
    name = encoder_files.ROOT + "layers.1.linear_attn.A_log"
    path.write_text(json.dumps({"weight_map": {key: file for key, file in index["weight_map"].items() if key != name}}))
    _refused("encoder_files_incomplete", lambda: opened(copy), name)
    wrong = next(file for file in ("model-1.safetensors", "model-2.safetensors") if file != index["weight_map"][name])
    path.write_text(json.dumps({"weight_map": index["weight_map"] | {name: wrong}}))
    _refused("encoder_files_incomplete", lambda: opened(copy), name, wrong)


def test_another_model_is_refused(copy: Path, tmp_path: Path) -> None:
    _refused("encoder_other_model", lambda: EncoderFiles(copy), "has 4 layers", "layer 61")
    (copy / "config.json").write_text(json.dumps(config(replace(SIZES, inner=301))))
    _refused("encoder_other_model", lambda: opened(copy), "layer 0 has other sizes")
    (copy / "config.json").write_text("{}")
    _refused("encoder_other_model", lambda: opened(copy), "text_config")
    halved = write_encoder(tmp_path / "halved", tensors() | {TABLE: tensors()[TABLE][:200_000]})
    _refused("encoder_other_model", lambda: read_text(ASK, opened(halved), CPU, ROOM), "200000 rows", "one download")


def test_other_weights_under_the_same_list_have_another_digest(folder: Path, copy: Path) -> None:
    before = opened(folder)
    assert opened(copy).files_sha256 == before.files_sha256
    _change(copy)
    after = opened(copy)
    assert after.index_sha256 == before.index_sha256 and after.files_sha256 != before.files_sha256


def test_damage_beside_the_samples_changes_the_features_and_no_fact(folder: Path, copy: Path) -> None:
    """The limit of the digest, as its text says: a copy is proved by the digest of whole files, and not here."""
    _change(copy, beside=encoder_files.SAMPLE // 2 + 1, bit=6)  # the high byte of a BF16 number
    (before, _), (after, _) = (read_text(ASK, opened(each), CPU, ROOM) for each in (folder, copy))
    assert after.digest != before.digest and after.record == before.record


def test_a_token_table_that_changes_is_refused(copy: Path) -> None:
    encoder = opened(copy)
    os.utime(copy / encoder._files[TABLE])
    _refused("encoder_file_changed", lambda: encoder.rows(torch.tensor([7])), encoder._files[TABLE], "start the job again")


def test_no_memory_for_a_slot_is_a_matter_of_memory(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def none(nbytes: int, memory: str) -> HostBuffer:
        raise BufferMemoryError(f"{nbytes} bytes of {memory} memory cannot be had")

    monkeypatch.setattr(encoder_files, "HostBuffer", none)
    encoder = opened(folder)
    said = _refused("text_memory_short", lambda: read_text(ASK, encoder, CPU, ROOM), "cannot be had", "End other programs")
    assert said.refusal.refusal_class is RefusalClass.CAPACITY and said.refusal.needed_bytes == encoder.slot_bytes


def test_a_file_that_changes_or_goes_during_the_stage_is_refused(copy: Path, buffers: dict[str, int]) -> None:
    encoder = opened(copy)
    (copy / "model-2.safetensors").rename(copy / "away")
    _refused("encoder_unreadable", lambda: read_text(ASK, encoder, CPU, ROOM), "model-2.safetensors", "local drive")
    (copy / "away").rename(copy / "model-2.safetensors")
    encoder = opened(copy)
    _refused("encoder_file_changed", lambda: read_text(
        ASK, encoder, CPU, _least(encoder), on_layer=lambda _: os.utime(copy / "model-1.safetensors")),
        "model-1.safetensors", "start the job again")
    assert buffers["alive"] == 0


def _least(encoder: EncoderFiles) -> int:
    return sum(line.bytes for line in stage.memory_lines(encoder, len(stage.lay_out(ASK, encoder).ids), MANNER, 1, CPU))


def test_numbers_that_are_not_finite_are_refused(tmp_path: Path, folder: Path) -> None:
    weights = tensors()
    weights[encoder_files.ROOT + "layers.2.mlp.down_proj.weight"][0, 0] = float("inf")
    _refused("text_not_finite", lambda: read_text(ASK, opened(write_encoder(tmp_path / "broken", weights)), CPU, ROOM))


def test_weights_are_asked_for_in_order(folder: Path) -> None:
    encoder = opened(folder)
    with encoder_files.LayersAhead(encoder, range(1, 3), CPU, 1, encoder_files.ReadCounts()) as weights:
        with pytest.raises(ValueError, match="out of order"):
            weights[encoder.names[0][0]]
        with pytest.raises(ValueError, match="no table"):
            weights.rows(encoder.names[1][0], torch.tensor([0]))
        assert torch.equal(weights[encoder.names[1][2]], tensors()[encoder.names[1][2]])
        with pytest.raises(ValueError, match="out of order"):
            weights[encoder.names[2][0]]  # layer 1 is still in use


def test_rows_of_the_table_come_in_their_order(folder: Path) -> None:
    numbers = torch.tensor([7, 248_046, 0, 7])
    assert torch.equal(opened(folder).rows(numbers), tensors()[TABLE][numbers])


# Features from a file.

def _file(folder: Path, path: Path, ask: TextAsk = ASK) -> tuple[Path, stage.TextFeatures, EncoderFiles]:
    encoder = opened(folder)
    made = read_text(ask, encoder, CPU, ROOM)[0]
    stage.save_features(path, made)
    return path, made, encoder


def _rewrite(path: Path, tensors_: dict | None = None, **record: object) -> None:
    """Write the file again with other tensors or another record. A fact that becomes None is left out."""
    with safe_open(path, framework="pt") as stored:
        facts = json.loads(stored.metadata()["record"]) | record
        held = {name: stored.get_tensor(name) for name in stored.keys()} | (tensors_ or {})
    save_file({name: value for name, value in held.items() if value is not None}, path,
              {"record": json.dumps({name: value for name, value in facts.items() if value is not None})})


def test_stored_features_are_the_fresh_ones(folder: Path, tmp_path: Path) -> None:
    path, made, encoder = _file(folder, tmp_path / "text.safetensors")
    found = stage.stored_features(path, ASK, encoder)
    assert type(found) is type(made) and torch.equal(found.rows, made.rows) and found.digest == made.digest
    assert (found.ids, found.kept, found.record) == (made.ids, made.kept, made.record)
    assert sorted(each.name for each in tmp_path.iterdir()) == ["text.safetensors"]
    with safe_open(path, framework="pt") as stored:
        assert sorted(stored.keys()) == ["bare, closed | 2", "bare, closed | 2 | ids read", "bare, closed | 2 | places kept"]


def test_a_file_from_before_the_later_facts_serves_the_empty_slot_only(folder: Path, tmp_path: Path) -> None:
    path, made, encoder = _file(folder, tmp_path / "text.safetensors")
    _rewrite(path, slot_sha256=None, files_sha256=None, features_sha256=None, reading_of_the_prompt=None)
    found = stage.stored_features(path, ASK, encoder)
    assert found.digest == made.digest and "files_sha256" not in found.record
    _refused("text_file_other_settings", lambda: stage.stored_features(
        path, replace(ASK, slot=TextSlot("Film: ")), encoder), "slot")


def test_a_file_for_something_else_is_refused(folder: Path, copy: Path, tmp_path: Path) -> None:
    path, _, encoder = _file(folder, tmp_path / "text.safetensors")
    read = partial(stage.stored_features, path)
    _refused("text_file_other_prompt", lambda: read(TextAsk(ASK.prompt + " "), encoder), "letter for letter")
    _refused("prompt_empty", lambda: read(TextAsk(""), encoder))
    _refused("text_file_other_settings", lambda: read(
        replace(ASK, around=replace(AROUND_FIRST, closing_rows=1)), encoder), "'bare, closed | 1'")
    _refused("text_file_other_settings", lambda: read(ASK, encoder, WIDE), "manner")
    _change(copy)
    _refused("text_file_other_encoder", lambda: read(ASK, opened(copy)), "Use those it was made with")
    for fact, code in (("index_sha256", "text_file_other_encoder"), ("encoder", "text_file_other_encoder"),
                       ("tokenizer_reading", "text_file_other_settings"), ("state", "text_file_other_settings")):
        for value in ("else", None):
            _file(folder, path)
            _rewrite(path, **{fact: value})
            _refused(code, lambda: read(ASK, encoder), "make the features again")


def test_a_damaged_file_is_refused(folder: Path, tmp_path: Path) -> None:
    path, made, encoder = _file(folder, tmp_path / "text.safetensors")
    read = partial(stage.stored_features, path, ASK, encoder)
    name = "bare, closed | 2"
    moved = made.rows.clone()
    moved[3, 5] = moved[3, 5] * 2 + 1
    for change, code in (({name: moved}, "text_file_damaged"), ({name: made.rows + 1e-7}, "text_file_damaged"),
                         ({name: made.rows[:-1]}, "text_file_damaged"), ({name: made.rows.bfloat16()}, "text_file_damaged"),
                         ({name: made.rows * float("nan")}, "text_not_finite"), ({name: None}, "text_file_other_settings"),
                         ({f"{name} | ids read": torch.zeros(3, dtype=torch.long)}, "text_file_other_settings")):
        _file(folder, path)
        _rewrite(path, change)
        _refused(code, read, path.name)
    path.write_bytes(path.read_bytes()[:100])
    _refused("text_file_unreadable", read, "Make them again")
    path.unlink()
    _refused("text_file_unreadable", read, "Make them again")


def test_the_distance_of_the_measurement_sees_all_rows_and_the_worst_one() -> None:
    stored = torch.tensor([[3.0, 4.0], [0.0, 12.0]])
    overall, one_row = a17_text.distances(torch.tensor([[3.0, 4.5], [0.0, 12.0]]), stored)
    assert overall == pytest.approx(0.5 / 13) and one_row == pytest.approx(0.1)
