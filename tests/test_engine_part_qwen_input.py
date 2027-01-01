"""The text encoder's ways in: tokens, chat form, pictures, clips, and the rows they become."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest
import torch

from dgx_monarch.engine.parts.qwen import chat, costs, pictures, prompt, published, vision
from dgx_monarch.engine.parts.qwen.chat import Form, Frame, Picture, Video
from dgx_monarch.engine.parts.qwen.sizes import (
    FULL,
    LINEAR,
    FrameRule,
    PictureRule,
    TextSizes,
    VisionMarks,
    VisionSizes,
)
from dgx_monarch.engine.parts.qwen.text import Manner
from dgx_monarch.engine.parts.qwen.tokens import Tokenizer
from dgx_monarch.engine.parts.weights import HeldTensors

FILE_PATTERN = published.LIBRARY_PATTERN.replace(r"]?\p{L}+", r"]?[\p{L}\p{M}]+").replace(
    r"[^\s\p{L}\p{N}]+", r"[^\s\p{L}\p{M}\p{N}]+")
MARKS = ("<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "<think>",
         "</think>")
LATE_MARK = "<|audio_pad|>"  # only the second file has it
PICTURE_ID, VIDEO_ID = 1004, 1005
CPU = torch.device("cpu")


def _letters() -> list[str]:
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    spare = [byte for byte in range(256) if byte not in plain]
    return [chr(byte) if byte in plain else chr(256 + spare.index(byte)) for byte in range(256)]


def _write(folder: Path, **change: object) -> Path:
    """Write a tokenizer with one token for each byte and a few joined ones."""
    words = [*_letters(), "ab", "bc", "abc", "aa", "\u0120a", "\u00c3\u00a9"]
    marks = [{"id": 1000 + at, "content": mark, "single_word": False, "lstrip": False, "rstrip": False,
              "normalized": False, "special": True} for at, mark in enumerate((*MARKS, LATE_MARK))]
    whole = {
        "added_tokens": marks[:-1], "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": FILE_PATTERN}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "fuse_unk": False, "byte_fallback": False,
                  "vocab": {word: at for at, word in enumerate(words)},
                  "merges": ["b c", "a b", "a bc", "a a", "\u0120 a", "\u00c3 \u00a9"]}} | change
    (folder / "tokenizer.json").write_text(json.dumps(whole), encoding="utf-8")
    config = {"added_tokens_decoder": {str(mark["id"]): mark for mark in marks}}
    (folder / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    return folder


@pytest.fixture
def tokenizer(tmp_path: Path) -> Tokenizer:
    return Tokenizer.from_files(_write(tmp_path), pattern=published.LIBRARY_PATTERN)


def _said(tokenizer: Tokenizer, ids: list[int]) -> list[str]:
    """The tokens as text, one string each."""
    words = {number: word for word, number in tokenizer._ids.items()}
    marks = {number: mark for mark, number in tokenizer.marks.items()}
    letters = _letters()
    return [marks[number] if number in marks else
            bytes(letters.index(letter) for letter in words[number]).decode("utf-8", "replace") for number in ids]


def test_the_earliest_pair_of_the_list_joins_first(tokenizer: Tokenizer) -> None:
    assert _said(tokenizer, tokenizer.encode("abc")) == ["abc"]  # b and c first, then a to both
    assert _said(tokenizer, tokenizer.encode("abab")) == ["ab", "ab"]
    assert _said(tokenizer, tokenizer.encode("aaa")) == ["aa", "a"]  # the left one of two equal pairs
    assert tokenizer.encode("") == []


def test_a_long_run_of_letters_joins_as_the_list_says(tokenizer: Tokenizer) -> None:
    """Against the rule word for word: look over all pairs, join one, start again."""
    random = torch.Generator().manual_seed(8)
    for size in (2, 7, 40, 200):
        text = "".join("abc\u00e9"[at] for at in torch.randint(0, 4, (size,), generator=random))
        tokens = [_letters()[byte] for byte in text.encode()]
        while True:
            found = [(tokenizer._ranks[pair], at) for at, pair in enumerate(pairwise(tokens))
                     if pair in tokenizer._ranks]
            if not found:
                break
            at = min(found)[1]
            tokens[at : at + 2] = [tokens[at] + tokens[at + 1]]
        assert tokenizer.encode(text) == [tokenizer._ids[token] for token in tokens]


@pytest.mark.parametrize(("text", "parts"), [
    ("x's it'LL '\u017f", ["x", "'s", " it", "'LL", " '", "\u017f"]),  # the long s folds to s, but the space comes first
    ("a12", ["a", "1", "2"]), ("a  b", ["a", " ", " b"]), ("x \n\n y", ["x", " \n\n", " y"]), ("x!?\r\n\nz", ["x", "!?\r\n\n", "z"]),
    ("end  ", ["end", "  "]), ("\u00a0w\u3000", ["\u00a0w", "\u3000"]), ("\x1cw", ["\x1cw"]), ("a \x1c!", ["a", " \x1c!"]), ("a.b", ["a", ".b"]),
    ("don\u2019t", ["don", "\u2019t"])])
def test_words_are_cut_by_the_pattern(tokenizer: Tokenizer, text: str, parts: list[str]) -> None:
    assert tokenizer._pattern.findall(text) == parts


def test_combining_marks_part_the_two_readings(tmp_path: Path) -> None:
    folder = _write(tmp_path)
    hindi, latin = "\u0939\u093f\u0928", "cafe\u0301 abc"
    library = Tokenizer.from_files(folder, pattern=published.LIBRARY_PATTERN)
    of_the_file = Tokenizer.from_files(folder, pattern=None)
    assert library._pattern.findall(hindi) == ["\u0939", "\u093f\u0928"]
    assert of_the_file._pattern.findall(hindi) == [hindi]
    assert library.encode(latin) == of_the_file.encode(latin) == library.encode("caf\u00e9 abc")


def test_marks_are_found_before_anything_else(tokenizer: Tokenizer) -> None:
    assert tokenizer.encode(f"a <|im_end|>{LATE_MARK}") == [*tokenizer.encode("a "), 1001, 1008]
    assert 1001 not in tokenizer.encode("<|IM_END|>")
    assert tokenizer.marks_in(f"a{LATE_MARK}<think>{LATE_MARK}") == ["<think>", LATE_MARK]


def test_the_span_covers_every_token_that_holds_a_character_of_it(tokenizer: Tokenizer) -> None:
    read = tokenizer.read("xx abc yy", 4, 5)
    assert _said(tokenizer, read.ids[read.span.start : read.span.stop]) == ["abc"] or len(read.span) == 1
    accent = tokenizer.read("<think>xe\u0301y", 9, 11)  # the accent and y; the accent joins the letter before it
    assert [*read.span] and _said(tokenizer, [accent.ids[at] for at in accent.span]) == ["\u00e9", "y"]
    assert not tokenizer.read("abc", 1, 1).span


def test_characters_can_be_split_off_alone(tokenizer: Tokenizer) -> None:
    from dgx_monarch.engine.parts.qwen.tokens import _split_alone

    assert _split_alone("a\u732b\u5750 b", published.ALONE) == ["a", "\u732b", "\u5750", " b"]
    text = "ab \u732b\u5750 cd"
    assert tokenizer.encode(text, alone=published.ALONE) == tokenizer.encode(text)  # no joined pair stands across


@pytest.mark.parametrize("change", [
    {"normalizer": {"type": "NFKC"}}, {"model": {"type": "WordPiece"}},
    {"pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "ByteLevel"}]}}])
def test_an_unknown_tokenizer_file_is_refused(tmp_path: Path, change: dict) -> None:
    with pytest.raises(ValueError, match=r"only knows|knows one split"):
        Tokenizer.from_files(_write(tmp_path, **change), pattern=None)


def _ask(tokenizer: Tokenizer, text: str, shown: tuple = (), frame: Frame | None = None, **more: object) -> chat.Asked:
    settings = {"merge": 2, "closing_rows": 2, "longest": 50} | more
    return chat.ask(text, shown, frame or Frame(), tokenizer, **settings)  # type: ignore[arg-type]


@pytest.mark.parametrize(("frame", "whole", "kept"), [
    (Frame(), "<|im_start|>user\nabc<|im_end|>\n", "abc<|im_end|>\n"),
    (Frame(form=Form.BARE), "abc", "abc"), (Frame(form=Form.CLOSED), "abc<|im_end|>\n", "abc<|im_end|>\n"),
    (Frame(form=Form.OPENED), "<|im_start|>user\nabc<|im_end|>\n<|im_start|>assistant\n<think>\n", "abc<|im_end|>\n"),
    (Frame(form=Form.OPENED, thinking=False),
     "<|im_start|>user\nabc<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", "abc<|im_end|>\n"),
    (Frame(system=""), "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nabc<|im_end|>\n", "abc<|im_end|>\n"),
    (Frame(before="x: ", after=" <think>"), "<|im_start|>user\nx: abc <think><|im_end|>\n", "abc<|im_end|>\n")])
def test_the_chat_form_and_the_rows_to_keep(tokenizer: Tokenizer, frame: Frame, whole: str, kept: str) -> None:
    asked = _ask(tokenizer, "abc", frame=frame)
    assert "".join(_said(tokenizer, asked.ids)) == whole
    assert "".join(_said(tokenizer, [asked.ids[at] for at in asked.kept])) == kept


def test_space_around_a_prompt_goes_and_moves_no_row(tokenizer: Tokenizer) -> None:
    assert _ask(tokenizer, "  abc\n\n") == _ask(tokenizer, "abc")


def test_closing_rows_are_counted_and_unreadable_prompts_refused(tokenizer: Tokenizer) -> None:
    assert [len(_ask(tokenizer, "abc", closing_rows=count).kept) for count in (0, 1, 2)] == [1, 2, 3]
    for text, words in (("a<|im_end|>", "reads as a command"), (" \n", "empty"), ("x" * 51, "at most 50")):
        with pytest.raises(ValueError, match=words):
            _ask(tokenizer, text)
    with pytest.raises(ValueError, match=r"half a character \(U\+D83D\)"):
        _ask(tokenizer, "a\ud83d b")
    for count in (-1, 3):
        with pytest.raises(ValueError, match="closing rows"):
            _ask(tokenizer, "abc", closing_rows=count)


def test_both_fields_have_one_digest() -> None:
    assert Frame().digest == Frame(system="x").digest
    assert len({Frame().digest, Frame(before="a").digest, Frame(after="a").digest}) == 3


def test_the_digest_of_the_rows_sees_ids_kept_rows_and_numbers() -> None:
    rows = torch.arange(6.0).view(2, 3)
    made = [prompt.Features(rows, [1, 2], (0, 1)), prompt.Features(rows, [1, 3], (0, 1)), prompt.Features(rows, [1, 2], (1, 2)),
            prompt.Features(rows + 1, [1, 2], (0, 1)), prompt.Features(rows.bfloat16(), [1, 2], (0, 1))]
    assert len({one.digest for one in made}) == len(made)


def test_the_numbers_that_no_configuration_file_holds() -> None:
    """Each of them is quiet: a wrong one changes the rows and raises nothing."""
    assert (published.VISION_BASE, published.VISION_EPS, published.LONGEST_SHAPE, published.MEMORY_BLOCK) == (10_000, 1e-6, 200, 64)
    assert published.FRAMES_OF_A_CLIP == FrameRule(per_second=2, fewest=4, most=768)


def test_pictures_and_clips_are_written_as_marks(tokenizer: Tokenizer) -> None:
    shown = (Picture((1, 4, 2)), Video((2, 2, 4), (0.25, 1.35)))
    start, end, one, two = "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"
    steps = f"<0.2 seconds>{start}{two * 2}{end}<1.4 seconds>{start}{two * 2}{end}"
    text = f"{start}{one * 2}{end}"
    asked = _ask(tokenizer, "abc", shown)
    assert "".join(_said(tokenizer, asked.ids)) == f"<|im_start|>user\n{text}{start}{steps}{end}abc<|im_end|>\n"
    assert _said(tokenizer, asked.ids)[asked.kept[0]] == start
    assert len(_ask(tokenizer, "abc", shown, keep_shown=False).kept) == 3
    bare = _ask(tokenizer, "abc", shown, Frame(numbered=True), outer_pair=False)
    assert f"Picture 1: {text}Video 1: {steps}abc" in "".join(_said(tokenizer, bare.ids))


def test_positions_go_on_by_the_longer_side_of_a_picture() -> None:
    marks = VisionMarks(picture=7, video=8, start=5, end=6)
    ids = [1, 5, 7, 7, 7, 7, 7, 7, 6, 8, 8, 9]
    got = prompt.place_rows(ids, [(1, 4, 6)], [(2, 2, 2)], marks, 2)
    assert got.T.tolist() == [
        [0, 0, 0], [1, 1, 1], [2, 2, 2], [2, 2, 3], [2, 2, 4], [2, 3, 2], [2, 3, 3], [2, 3, 4], [5, 5, 5], [6, 6, 6],
        [7, 7, 7], [8, 8, 8]]
    for grids in ([(1, 4, 4)], [(1, 4, 6), (1, 2, 2)], [(1, 6, 6)]):
        with pytest.raises(ValueError, match="marks"):
            prompt.place_rows(ids, grids, [(2, 2, 2)], marks, 2)


PICTURES = PictureRule(16, 2, 2, 65_536, 16_777_216, 200, (0.5,) * 3, (0.5,) * 3)
CLIPS = replace(PICTURES, least_area=4096, most_area=25_165_824)


@pytest.mark.parametrize(("old", "new"), [
    ((720, 1280), (704, 1280)), ((1080, 1920), (1088, 1920)), ((100, 150), (224, 320)), ((4000, 6000), (3328, 4992))])
def test_pictures_get_the_published_sizes(old: tuple[int, int], new: tuple[int, int]) -> None:
    assert pictures.picture_size(*old, PICTURES) == new


def test_the_area_of_a_clip_counts_all_its_frames() -> None:
    assert pictures.clip_size(100, 720, 1280, CLIPS) == (352, 640)
    assert pictures.clip_size(16, 720, 1280, CLIPS) == (704, 1280)
    for size in ((1, 201), (0, 5)):
        with pytest.raises(ValueError, match="pixels"):
            pictures.picture_size(*size, PICTURES)


@pytest.mark.parametrize(("clip", "new"), [
    ((5, 480, 848), (480, 832)), ((3, 1000, 100), (992, 96)), ((5, 2048, 2560), (2048, 2560)),
    ((7, 2048, 2560), (1664, 2112)), ((1, 720, 1280), (64, 96))])
def test_an_odd_clip_gets_the_published_size_and_not_that_of_its_filled_up_frames(
    clip: tuple[int, int, int], new: tuple[int, int]
) -> None:
    """The first two are results of the usual library, the others follow from the written rule S-QPIC-6."""
    assert pictures.clip_size(*clip, CLIPS) == new


def test_an_odd_clip_may_pass_the_limit_and_its_cost_counts_every_cell() -> None:
    rule = replace(CLIPS, most_area=4 * 64 * 64)
    assert pictures.clip_size(5, 64, 64, rule) == (64, 64)
    cells, (time, lines, columns) = pictures.cells_of(torch.zeros(5, 3, 64, 64, dtype=torch.uint8), rule)
    assert (time, lines, columns) == (3, 4, 4) and time * rule.frames * 64 * 64 > rule.most_area
    how = costs.Reading(block=64, at_once=16, piece=None, joined=True, state_bytes=2)
    sizes = replace(SEEN, patch=16)
    steps = [lines * columns] * time
    assert costs.vision_peak(sizes, steps, how).work >= cells.numel() * costs.WIDE


def test_frames_are_spread_evenly_with_both_ends() -> None:
    rule = published.FRAMES_OF_A_CLIP
    frames = pictures.choose_frames(120, 30, rule)
    assert frames == [0, 17, 34, 51, 68, 85, 102, 119]
    assert pictures.choose_frames(1, 24, rule) == [0] and pictures.choose_frames(3, 24, rule) == [0, 1, 2]
    assert len(pictures.choose_frames(100_000, 25, rule)) == rule.most
    assert pictures.step_times([0, 1, 2], 2, 2) == [0.25, 1.0]  # the last frame counts twice


def _second_scale(line: list[float], new: int) -> list[int]:
    """One line, scaled with a loop over the written curve."""
    step = len(line) / new
    wide, out = max(step, 1.0), []
    for number in range(new):
        total = weights = 0.0
        for at, value in enumerate(line):
            u = abs(at + 0.5 - (number + 0.5) * step) / wide
            share = 1.5 * u**3 - 2.5 * u**2 + 1 if u < 1 else -0.5 * u**3 + 2.5 * u**2 - 4 * u + 2 if u < 2 else 0.0
            total, weights = total + share * value, weights + share
        out.append(min(255, max(0, math.floor(total / weights + 0.5))))
    return out


@pytest.mark.parametrize(("new_height", "new_width"), [(17, 23), (40, 64), (30, 41)])
def test_both_ways_to_scale_follow_the_curve(new_height: int, new_width: int) -> None:
    pixels = torch.randint(0, 256, (3, 30, 41), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    wanted = []
    for colour in pixels.tolist():
        lines = [_second_scale(line, new_width) for line in colour]
        columns = [_second_scale([line[at] for line in lines], new_height) for at in range(new_width)]
        wanted.append([[column[at] for column in columns] for at in range(new_height)])
    for run, limit in ((pictures.scale_plainly, 1), (pictures.scale, 2)):
        off = (run(pixels, new_height, new_width).int() - torch.tensor(wanted)).abs()
        assert off.max() <= limit and (off == 0).float().mean() > 0.95


def test_transparent_pixels_become_white() -> None:
    pixels = torch.tensor([10, 20, 30, 0], dtype=torch.uint8)[:, None, None].expand(4, 2, 2).clone()
    pixels[3, 0, 0] = 255
    laid = pictures.on_white(pixels)
    assert laid[:, 0, 0].tolist() == [10, 20, 30] and laid[:, 1, 1].tolist() == [255] * 3
    with pytest.raises(ValueError, match="8-bit"):
        pictures.on_white(torch.zeros(3, 2, 2))


def test_a_cell_holds_colours_then_frames_then_lines() -> None:
    rule = PictureRule(2, 2, 2, 1, 10_000, 200, (0.5,) * 3, (0.5,) * 3)
    frames = torch.arange(3 * 3 * 4 * 8).remainder(251).to(torch.uint8).view(3, 3, 4, 8)
    cells, grid = pictures.cells_of(frames, rule)
    assert grid == (2, 2, 4) and cells.shape == (16, 24)
    order = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]
    full = torch.cat([frames, frames[-1:]])
    for at, row in enumerate(cells):
        line, column = order[at % 8]
        wanted = [full[2 * (at // 8) + frame, colour, 2 * line + y, 2 * column + x].item() / 127.5 - 1
                  for colour in range(3) for frame in range(2) for y in range(2) for x in range(2)]
        torch.testing.assert_close(row, torch.tensor(wanted), rtol=0, atol=1e-6)


SEEN = VisionSizes(width=16, inner=24, blocks=2, heads=2, table_side=5, colours=3, patch=2, frames=2, merge=2, out=12,
                   base=100.0, eps=1e-6)


def _vision_weights(sizes: VisionSizes = SEEN) -> dict[str, torch.Tensor]:
    width, joined = sizes.width, 4 * sizes.width
    shapes: dict[str, tuple[int, ...]] = {
        "patch_embed.proj": (width, 3, 2, 2, 2), "merger.linear_fc1": (joined, joined), "merger.linear_fc2": (sizes.out, joined)}
    for block in range(sizes.blocks):
        shapes |= {f"blocks.{block}.{name}": shape for name, shape in {
            "attn.qkv": (3 * width, width), "attn.proj": (width, width), "mlp.linear_fc1": (sizes.inner, width),
            "mlp.linear_fc2": (width, sizes.inner)}.items()}
    made = {}
    random = torch.Generator().manual_seed(3)
    for name, shape in shapes.items():
        made[name + ".weight"] = torch.randn(shape, generator=random) * 0.3
        made[name + ".bias"] = torch.randn(shape[0], generator=random) * 0.3
    for name in ("merger.norm", *(f"blocks.{block}.norm{at}" for block in range(sizes.blocks) for at in (1, 2))):
        made[name + ".weight"] = torch.randn(width, generator=random)
        made[name + ".bias"] = torch.randn(width, generator=random)
    made["pos_embed.weight"] = torch.randn(sizes.table_side**2, width, generator=random)
    return {vision.ROOT + name: value for name, value in made.items()}


def _second_sight(cells: torch.Tensor, lines: int, columns: int) -> torch.Tensor:
    """One picture through the vision half, cell by cell in FP64."""
    w = {name.removeprefix(vision.ROOT): value.double() for name, value in _vision_weights().items()}
    order = [(2 * a + c, 2 * b + d) for a in range(lines // 2) for b in range(columns // 2) for c in (0, 1) for d in (0, 1)]

    def norm(row: torch.Tensor, name: str) -> torch.Tensor:
        even = (row - row.mean()) / (((row - row.mean()) ** 2).mean() + 1e-6) ** 0.5
        return even * w[name + ".weight"] + w[name + ".bias"]

    def dense(row: torch.Tensor, name: str) -> torch.Tensor:
        return w[name + ".weight"].flatten(1) @ row + w[name + ".bias"]

    def turned(head: torch.Tensor, place: tuple[int, int]) -> torch.Tensor:
        out = head.clone()
        for m in range(4):
            angle = place[m // 2] * 100.0 ** (-(m % 2) / 2)
            out[m] = head[m] * math.cos(angle) - head[m + 4] * math.sin(angle)
            out[m + 4] = head[m + 4] * math.cos(angle) + head[m] * math.sin(angle)
        return out

    rows = []
    for (line, column), cell in zip(order, cells.double(), strict=True):
        y, x = line * 4 / (lines - 1), column * 4 / (columns - 1)
        place = torch.zeros(16, dtype=torch.float64)
        for a in range(5):
            for b in range(5):  # a hat over each table place is the same as mixing the four neighbours
                place += max(0.0, 1 - abs(y - a)) * max(0.0, 1 - abs(x - b)) * w["pos_embed.weight"][5 * a + b]
        rows.append(dense(cell, "patch_embed.proj") + place)
    for block in range(2):
        parts = [dense(norm(row, f"blocks.{block}.norm1"), f"blocks.{block}.attn.qkv").view(3, 2, 8) for row in rows]
        for at, row in enumerate(list(rows)):
            heads = []
            for head in range(2):
                query = turned(parts[at][0, head], order[at])
                powers = [math.exp(float(query @ turned(part[1, head], order[n])) / 8**0.5) for n, part in enumerate(parts)]
                heads.append(torch.stack([p * part[2, head] for p, part in zip(powers, parts, strict=True)]).sum(0) / sum(powers))
            row = row + dense(torch.cat(heads), f"blocks.{block}.attn.proj")
            u = dense(norm(row, f"blocks.{block}.norm2"), f"blocks.{block}.mlp.linear_fc1")
            u = 0.5 * u * (1 + torch.tanh((2 / math.pi) ** 0.5 * (u + 0.044715 * u**3)))
            rows[at] = row + dense(u, f"blocks.{block}.mlp.linear_fc2")
    out = []
    for at in range(0, len(rows), 4):
        u = dense(torch.cat([norm(row, "merger.norm") for row in rows[at : at + 4]]), "merger.linear_fc1")
        out.append(dense(u * (1 + torch.erf(u / 2**0.5)) / 2, "merger.linear_fc2"))
    return torch.stack(out)


def _see(cells: torch.Tensor, grids: list, joined: bool = True, kind: torch.dtype = torch.float32) -> torch.Tensor:
    return vision.see(cells, grids, HeldTensors(_vision_weights()), SEEN, at_once=3, kind=kind, joined=joined)


@pytest.mark.parametrize("joined", [False, True])
def test_the_vision_half_matches_the_second_calculation(joined: bool) -> None:
    cells = torch.randn(24, 24, generator=torch.Generator().manual_seed(5))
    got, wanted = _see(cells, [(1, 4, 6)], joined), _second_sight(cells, 4, 6)
    assert float((got.double() - wanted).norm() / wanted.norm()) < 3e-6


def test_a_vision_block_rounds_where_the_published_model_rounds() -> None:
    """Norms and turning are calculated in FP32, and every step is rounded to BF16."""
    w = {name.removeprefix(vision.ROOT + "blocks.1."): value.bfloat16().float() for name, value in _vision_weights().items()}
    seen: list[torch.Tensor] = []
    cells = torch.randn(24, 24, generator=torch.Generator().manual_seed(9))
    vision.see(cells, [(1, 4, 6)], HeldTensors(_vision_weights()), SEEN, at_once=3, kind=torch.bfloat16, joined=False,
               after_block=lambda block, rows: seen.append(rows))

    def near(rows: torch.Tensor) -> torch.Tensor:
        return rows.bfloat16().float()

    def norm(rows: torch.Tensor, name: str) -> torch.Tensor:
        flat = rows - rows.mean(-1, keepdim=True)
        return near(flat / (flat.square().mean(-1, keepdim=True) + 1e-6).sqrt() * w[name + ".weight"] + w[name + ".bias"])

    def dense(rows: torch.Tensor, name: str) -> torch.Tensor:
        return near(rows @ w[name + ".weight"].T + w[name + ".bias"])

    order = torch.tensor([(2 * a + c, 2 * b + d) for a in range(2) for b in range(3) for c in (0, 1) for d in (0, 1)])
    angle = torch.stack([order[:, m // 2] * 100.0 ** (-(m % 2) / 2) for m in range(4)], dim=1)
    rows = seen[0].float()
    query, key, value = dense(norm(rows, "norm1"), "attn.qkv").split(16, dim=1)
    heads = []
    for start in (0, 8):
        ask, told = (near(torch.cat([part[:, :4] * angle.cos() - part[:, 4:] * angle.sin(),
                                     part[:, 4:] * angle.cos() + part[:, :4] * angle.sin()], dim=1))
                     for part in (query[:, start : start + 8], key[:, start : start + 8]))
        heads.append(near(near(near(near(ask @ told.T) / 8**0.5).softmax(-1)) @ value[:, start : start + 8]))
    rows = near(rows + dense(torch.cat(heads, dim=1), "attn.proj"))
    u = dense(norm(rows, "norm2"), "mlp.linear_fc1")
    u = near(0.5 * u * (1 + torch.tanh((2 / math.pi) ** 0.5 * (u + 0.044715 * u**3))))
    wanted = near(rows + dense(u, "mlp.linear_fc2"))
    assert float((seen[1].float() - wanted).norm() / wanted.norm()) < 5e-4


def test_time_steps_and_pictures_do_not_see_each_other() -> None:
    cells = torch.randn(8 + 16 + 16, 24, generator=torch.Generator().manual_seed(6))
    together = _see(cells, [(1, 2, 4), (2, 4, 4)])
    apart = [_see(part, [grid]) for part, grid in zip(cells.split([8, 16, 16]), [(1, 2, 4), (1, 4, 4), (1, 4, 4)], strict=True)]
    torch.testing.assert_close(together, torch.cat(apart), rtol=1e-5, atol=1e-5)
    assert _see(cells, [(1, 2, 4), (2, 4, 4)], kind=torch.bfloat16).dtype == torch.bfloat16
    with pytest.raises(ValueError, match="cells"):
        _see(cells, [(1, 2, 4)])


def test_the_planned_vision_peak_grows_with_the_largest_picture_only_where_scores_are_written_out() -> None:
    plain, joined = (costs.Reading(8, 32, None, way, 2) for way in (False, True))
    assert costs.vision_peak(SEEN, [64, 64], joined) == costs.vision_peak(SEEN, [128], joined)
    assert costs.vision_peak(SEEN, [64, 64], plain).work < costs.vision_peak(SEEN, [128], plain).work
    assert costs.vision_work(SEEN, [64, 64]) < costs.vision_work(SEEN, [128])
    held = _vision_weights()
    matrices = sum(value.numel() for name, value in held.items() if name.endswith("weight") and value.dim() > 1)
    assert costs.vision_numbers(SEEN) == matrices


def test_a_picture_takes_the_places_of_its_marks(tokenizer: Tokenizer) -> None:
    """The whole part once: the kept rows depend on the picture, and only behind it."""
    sizes = TextSizes(12, 16, (LINEAR, FULL), 2, 1, 8, 8, 1e4, (2, 1, 1), 1, 2, 4, 4, 4, 1e-6)
    from test_engine_part_qwen_text import _shapes

    held = {name: torch.randn(shape, generator=torch.Generator().manual_seed(at)) * 0.3
            for at, (name, shape) in enumerate(_shapes(sizes).items())}
    held["model.language_model.embed_tokens.weight"] = torch.randn(1010, 12, generator=torch.Generator().manual_seed(0))
    weights = HeldTensors(held | _vision_weights())
    marks = VisionMarks(PICTURE_ID, VIDEO_ID, 1002, 1003)
    asked = _ask(tokenizer, "abc", (Picture((1, 2, 4)), Video((1, 2, 2), (0.5,))))

    def read(change: float) -> prompt.Features:
        cells = torch.randn(12, 24, generator=torch.Generator().manual_seed(7))
        cells[9] += change
        return prompt.read_prompt(
            asked, weights, sizes, Manner(block=8, at_once=4, state=torch.float32), 2, CPU, vision=SEEN, marks=marks,
            pictures=prompt.Shown(cells[:8], [(1, 2, 4)]), videos=prompt.Shown(cells[8:], [(1, 2, 2)]))

    one, two = read(0.0), read(1.0)
    assert one.rows.shape == (len(asked.kept), 12) and one.digest == read(0.0).digest != two.digest
    first = asked.ids.index(VIDEO_ID) - asked.kept[0]
    torch.testing.assert_close(one.rows[:first], two.rows[:first], rtol=1e-4, atol=1e-5)
    assert (one.rows[first:] != two.rows[first:]).any(dim=1).all()
    with pytest.raises(ValueError, match="marks for"):
        prompt.join_rows(torch.tensor([1, 7]), torch.zeros(2, 3), [(7, torch.zeros(2, 3))])
    manner = Manner(block=8, at_once=4, state=torch.float32)
    for more in ({}, {"marks": marks}, {"vision": SEEN, "marks": marks}):
        with pytest.raises(ValueError, match="marks for 3 rows of pictures or clips, and 0 are given"):
            prompt.read_prompt(asked, weights, sizes, manner, 2, CPU, **more)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="need the sizes"):
        prompt.read_prompt(asked, weights, sizes, Manner(block=8, at_once=4), 2, CPU, pictures=prompt.Shown(torch.zeros(1), []))
