"""What MAGI-2 is given: the rows of a prompt, first picture, references and latent statistics. Chapters 16 to 19."""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from dgx_monarch.engine import ops
from dgx_monarch.engine.api import Refusal
from dgx_monarch.engine.models.magi2 import Magi2Sheet
from dgx_monarch.engine.models.magi2.choices import AROUND_FIRST, FIRST, Around, open_choices
from dgx_monarch.engine.models.magi2.given import (
    Cover,
    Fit,
    GivenItem,
    VideoFit,
    check_references,
    cover,
    fit_picture,
    fit_video,
    sound_rows,
)
from dgx_monarch.engine.models.magi2.latents import (
    SOUND_FILE_SHA256,
    picture_statistics,
    sound_statistics,
    statistics,
)
from dgx_monarch.engine.models.magi2.pixels import first_picture, reference_picture, whole_blocks
from dgx_monarch.engine.models.magi2.positions import ClipShape, Reference, reference_starts, slice_times, sound_times
from dgx_monarch.engine.models.magi2.positions import reference_clock as clock
from dgx_monarch.engine.models.magi2.prompt import (
    EMPTY,
    MOST_PROMPT_TOKENS,
    PromptRows,
    TextSlot,
    lay_out_prompt,
    most_text_rows,
    pieces,
)
from engine_rank_helpers import seeded

REAL = Magi2Sheet()
START, END, LINE = 248045, 248046, ord("\n")
WORDS = "seventeen letters"  # one token for each letter here, so as long as the published prompt


def _letters(text: str) -> list[int]:
    return [ord(letter) for letter in text]


def _rows(prompt: str = WORDS, slot: TextSlot = EMPTY, tokens: Callable = _letters, **around: object) -> PromptRows:
    found = lay_out_prompt(prompt, tokens, slot, Around(**around))  # type: ignore[arg-type]
    assert isinstance(found, PromptRows)
    return found


def test_the_table_around_the_network_is_chapter_28() -> None:
    """Every line outside the network and the decoders, with as many options as the specification counts."""
    table = open_choices(Around)
    options = {line: [len(row.options) for row in table.values() if row.line == line] for line in
               Counter(row.line for row in table.values())}
    # O44 lists rows of padding alone as dropped too. Less than one cell is filled up, so there are none.
    assert options == {"O22": [2], "O46": [2], "O31": [4], "O32": [3], "O34": [2], "O39": [3], "O44": [3], "O53": [2],
                       "O54": [2], "O57": [2, 2, 2, 2]}
    assert all(getattr(AROUND_FIRST, name) == row.options[0] for name, row in table.items())
    with pytest.raises(ValueError, match="the options are"):
        Around(picture_space="cooked")


def test_both_fields_around_the_prompt_are_empty_and_have_a_digest() -> None:
    """S-TEXT-4: the slot, and the hash for the clip record."""
    assert EMPTY == TextSlot("", "") and lay_out_prompt(WORDS, _letters) == _rows(slot=TextSlot("", ""))
    assert EMPTY.sha256 == hashlib.sha256(b'["", ""]').hexdigest()
    assert len({EMPTY.sha256, TextSlot("a", "").sha256, TextSlot("", "a").sha256}) == 3


def test_the_rows_of_every_form() -> None:
    """S-TEXT-3, S-TEXT-4 and S-TEXT-5: 17 tokens give 19 kept rows, and a full user turn is 22 tokens long."""
    words = _letters(WORDS)
    def short(text: str) -> list[int]:
        return [1] if text in ("user\n", "assistant\n") else _letters(text)

    bare = _rows()
    assert bare.ids == (*words, END, LINE) and len(bare.kept) == 19
    turn = _rows(prompt_form="user turn", tokens=lambda text: [1, 2] if text == "user\n" else _letters(text))
    assert turn.ids == (START, 1, 2, *words, END, LINE) and len(turn.ids) == 22
    opened = _rows(prompt_form="user turn, opened", tokens=short)
    assert opened.ids == (START, 1, *words, END, LINE, START, 1)
    alone = _rows(prompt_form="bare")
    assert alone == PromptRows(tuple(words), tuple(range(17)))
    for rows in (bare, turn, opened):
        assert [rows.ids[place] for place in rows.kept] == [*words, END, LINE]


def test_a_turn_has_no_white_space_at_its_ends() -> None:
    """S-QCHAT-1 for the content as a whole, both fields included. The bare forms read the prompt as it is."""
    def content(form: str, before: str = "", after: str = "") -> tuple[str, str]:
        rows = _rows("\n ab \n", TextSlot(before, after), prompt_form=form, closing_rows=0)
        text = "".join("|" if each in (START, END) else chr(each) for each in rows.ids)
        return text, "".join(chr(rows.ids[place]) for place in rows.kept)

    for form, behind in (("user turn", ""), ("user turn, opened", "|assistant\n")):
        assert content(form) == (f"|user\nab|\n{behind}", "ab")
        assert content(form, " x ", " ") == (f"|user\nx \n ab|\n{behind}", "\n ab")
        assert content(form, " ", "\tz\n") == (f"|user\nab \n\tz|\n{behind}", "ab \n")
    assert content("bare, closed") == ("\n ab \n|\n", "\n ab \n") and content("bare")[1] == "\n ab \n"


def test_the_number_of_closing_rows() -> None:
    """S-TEXT-5, O32."""
    for count, last in ((2, [END, LINE]), (1, [END]), (0, [])):
        rows = _rows("ab", closing_rows=count)
        assert [rows.ids[place] for place in rows.kept] == [97, 98, *last]
        assert rows.ids == (97, 98, END, LINE)  # the text model reads the same either way


def test_what_stands_around_the_prompt_is_read_and_its_rows_are_dropped() -> None:
    """S-TEXT-4 and S-TEXT-5. Each field becomes tokens alone, so the prompt's own do not change."""
    calls: list[str] = []

    def tokens(text: str) -> list[int]:
        calls.append(text)
        return _letters(text)

    rows = _rows("ab", TextSlot("xy", "z"), tokens, prompt_form="user turn")
    assert "".join(map(chr, rows.ids[1:-2])) == "user\nxyabz"
    assert [rows.ids[place] for place in rows.kept] == [97, 98, END, LINE]
    assert {"xy", "ab", "z"} <= set(calls)


def test_eastern_characters_stand_alone() -> None:
    """S-TEXT-6, O34, and S-TEXT-3: the text is brought into the form NFC first."""
    text = "a red \u7d05\u3044 kite \ud55c\uae00!"
    assert pieces(text) == ["a red ", "\u7d05", "\u3044", " kite ", "\ud55c", "\uae00", "!"]
    assert pieces("plain words, caf\u00e9") == ["plain words, caf\u00e9"] and pieces("") == []
    for form, wanted in (("on", ["a red ", "\u7d05", "\u3044"]), ("off", ["a red \u7d05\u3044"])):
        calls: list[str] = []
        _rows("a red \u7d05\u3044", tokens=lambda part, calls=calls: calls.append(part) or [1], split_characters=form)
        assert calls == [*wanted, "\n"] or calls == ["\n", *wanted]
    joined = unicodedata.normalize("NFD", "\ud55c\u00e9")
    assert len(joined) > 2 and _rows(joined).ids[:2] == (0xD55C, 0xE9)


def test_a_prompt_that_is_too_long_is_refused_and_not_cut() -> None:
    """S-TEXT-7."""
    assert len(_rows("x" * MOST_PROMPT_TOKENS).kept) == 16_384 + 2
    refusal = lay_out_prompt("x" * 16_385, _letters)
    assert isinstance(refusal, Refusal) and refusal.code == "prompt_too_long" and "16,385" in refusal.reason


def test_a_plan_without_a_tokenizer_never_counts_too_few_rows() -> None:
    """A token covers one byte at least."""
    for text in ("ab", "\u7d05\u3044", unicodedata.normalize("NFC", "e\u0301")):
        rows = _rows(text, tokens=lambda part: list(part.encode()))
        assert len(rows.kept) <= most_text_rows(text)


@pytest.mark.parametrize(("size", "wanted"), [
    ((1280, 720), Cover(1280, 720, 0, 0)),
    ((1000, 1000), Cover(1280, 1280, 0, 280)),
    ((4000, 1000), Cover(2880, 720, 800, 0)),
    ((640, 361), Cover(1280, 722, 0, 1)),
    ((3000, 1687), Cover(1280, 720, 0, 0)),  # 719.79 rows are 720 whole ones
    ((1283, 723), Cover(1280, 721, 0, 0)),  # the cut starts at the half rounded down
])
def test_the_first_picture_covers_the_clip_with_its_middle(size: tuple[int, int], wanted: Cover) -> None:
    """S-FIRST-1."""
    assert cover(*size, 1280, 720) == wanted


def test_a_first_picture_is_scaled_cut_and_brought_to_plus_and_minus_one() -> None:
    """S-FIRST-1 and S-FIRST-2."""
    left_to_right = torch.arange(64.0).expand(3, 32, 64) * 4
    found = first_picture(left_to_right.to(torch.uint8), 32, 32)
    assert found.shape == (3, 1, 32, 32) and found.dtype == torch.float32
    assert torch.allclose(found[0, 0, 5], (torch.arange(16.0, 48) * 4) / 127.5 - 1, atol=1e-5)
    edge = torch.cat([torch.zeros(3, 40, 20), torch.full((3, 40, 20), 255.0)], dim=2)
    results = [first_picture(edge, 64, 64, Around(picture_filter=form)) for form in ("lanczos", "bicubic", "bilinear")]
    for each in results:
        assert each.min() == -1 and each.max() == 1  # two filters overshoot, and no pixel leaves its range
    assert not any(torch.equal(results[a], results[b]) for a, b in ((0, 1), (0, 2), (1, 2)))
    with pytest.raises(ValueError, match="3 colours"):
        first_picture(torch.zeros(4, 8, 8), 32, 32)


@pytest.mark.parametrize("size", [(7, 5), (16, 40), (33, 20), (20, 20)])
def test_the_filters_match_other_programs(size: tuple[int, int]) -> None:
    """S-FIRST-1: torch has two of the three with antialiasing, and the third is written out here."""
    picture = seeded(1, 3, 20, 26)
    for mode, kernel, radius in (("bilinear", ops.linear_falloff, 1.0), ("bicubic", lambda x: ops.cubic(x, -0.5), 2.0)):
        wanted = torch.nn.functional.interpolate(picture[None], size=size, mode=mode, antialias=True)[0]
        assert torch.allclose(ops.resample(picture, *size, kernel, radius), wanted, atol=2e-5), mode
    found = ops.resample(picture, 20, size[1], lambda x: ops.lanczos(x, 3), 3.0)
    step = 26 / size[1]
    for column in range(size[1]):
        total, parts = 0.0, torch.zeros(3, 20, dtype=torch.float64)
        for old in range(26):
            x = (old + 0.5 - (column + 0.5) * step) / max(step, 1.0)
            if abs(x) < 3:
                weight = 1.0 if x == 0 else 3 * math.sin(math.pi * x) * math.sin(math.pi * x / 3) / (math.pi * x) ** 2
                total += weight
                parts += weight * picture[:, :, old]
        assert torch.allclose(found[:, :, column].double(), parts / total, atol=1e-5)


def test_a_reference_picture_fits_the_nearest_size_and_is_filled_to_whole_cells() -> None:
    """S-REF-2: less than one cell is filled up, so no row is filling alone."""
    assert fit_picture(1280, 720) == Fit(1280, 720, 1280, 720)
    assert fit_picture(4000, 3000) == Fit(1109, 832, 1120, 832)
    assert fit_picture(800, 800) == Fit(720, 720, 720, 720)
    assert fit_picture(500, 900) == Fit(498, 896, 512, 896)
    assert fit_picture(8000, 8000) == Fit(960, 960, 960, 960)
    for width in range(100, 4000, 371):
        for height in range(100, 4000, 293):
            fit = fit_picture(width, height)
            assert 0 <= fit.padded_width - fit.width < 16 and 0 <= fit.padded_height - fit.height < 16
            assert fit.padded_width % 16 == fit.padded_height % 16 == 0
            assert abs(fit.width * height - fit.height * width) <= (width + height) / 2  # half a pixel on each side


def test_the_filling_of_a_reference_picture() -> None:
    """S-REF-2, O44, and the values of S-FIRST-2."""
    pixels = torch.full((3, 400, 290), 200.0)
    made = {colour: reference_picture(pixels, Around(reference_padding=colour)) for colour in ("edge copy", "black", "grey")}
    fit = fit_picture(290, 400)
    assert fit.padded_width > fit.width
    for colour, value in (("edge copy", 200 / 127.5 - 1), ("black", -1.0), ("grey", 0.0)):
        found = made[colour]
        assert found.shape == (3, 1, fit.padded_height, fit.padded_width)
        assert torch.allclose(found[:, :, : fit.height, : fit.width], torch.tensor(200 / 127.5 - 1), atol=1e-5)
        assert torch.allclose(found[:, :, :, fit.width :], torch.tensor(value), atol=1e-5)


def test_the_size_and_length_of_a_reference_video() -> None:
    """S-REF-3: 12.5 frames per second, about the area of 896 x 512, and 4 n + 1 frames."""
    assert fit_video(REAL, 1920, 1080, 4) == VideoFit(896, 512, 49, 13)  # the example of S-REF-5
    for width, height in ((1920, 1080), (1080, 1920), (640, 480), (1000, 1000), (3000, 1000)):
        for tenths in range(20, 301):
            fit = fit_video(REAL, width, height, Fraction(tenths, 10))
            assert fit.frames == 4 * fit.slices - 3 and 0 <= math.ceil(Fraction(tenths * 5, 4)) - fit.frames < 4
            assert fit.width % 16 == fit.height % 16 == 0
            assert fit.width * fit.height == pytest.approx(896 * 512, rel=0.05)
    with pytest.raises(ValueError, match="longer than 0"):
        fit_video(REAL, 10, 10, 0)


def test_a_reference_sound_is_stereo_in_whole_blocks() -> None:
    """S-REF-4."""
    assert sound_rows(REAL, 3 * 44_100) == 130  # its last row is 129, the example of S-REF-5
    one = seeded(3, 1, 1_500)
    found = whole_blocks(REAL, one)
    assert found.shape == (2, 2_048) and torch.equal(found[0], found[1])
    assert torch.equal(found[:1, :1_500], one) and not found[:, 1_500:].any()
    two = seeded(4, 2, 2_048)
    assert torch.equal(whole_blocks(REAL, two), two)
    with pytest.raises(ValueError, match="1 or 2 channels"):
        whole_blocks(REAL, torch.zeros(3, 10))


def test_the_limits_of_references() -> None:
    """S-REF-1."""
    def code(*items: GivenItem) -> str | None:
        refusal = check_references(items)
        return refusal.code if refusal else None

    picture, video, sound = GivenItem("picture"), GivenItem("video", 6), GivenItem("sound", "6")
    assert code(*[picture] * 50, *[video] * 10, *[sound] * 10) is None
    for kind, most in ((picture, 50), (GivenItem("video", 2), 10), (GivenItem("sound", 2), 10)):
        assert code(*[kind] * (most + 1)) == "too_many_references"
    for kind in ("video", "sound"):
        assert code(GivenItem(kind, 2), GivenItem(kind, 30)) is None
        assert code(GivenItem(kind, "1.9")) == code(GivenItem(kind, 30.1)) == "reference_length"
        assert code(*[GivenItem(kind, 30)] * 2) is None
        assert code(*[GivenItem(kind, 20.1)] * 3) == "references_too_long"
    with pytest.raises(ValueError, match="a picture, a video or a sound"):
        check_references([GivenItem("smell")])


def test_the_example_of_the_reference_positions() -> None:
    """S-REF-5: three items behind a ten second clip, a slice of a video and a row of a sound."""
    shape = ClipShape(63, 45, 80, 431, 19, 25.0, 10.0, 250)
    video, sound = Reference("video", 13, 2, 2), Reference("sound", sound=sound_rows(REAL, 3 * 44_100))
    starts = reference_starts(REAL, FIRST, shape, [Reference("picture", 1, 2, 2), video, sound])
    assert [starts[0, "picture"], starts[1, "video"], starts[2, "sound"]] == [55, 60, 65]
    assert slice_times(REAL, "VT1", 13, clock(REAL, video, "video"))[12] == pytest.approx(18.09, abs=5e-3)
    assert sound_times(REAL, "middle of the row", 130, clock(REAL, sound, "sound"))[129] == pytest.approx(15.03, abs=5e-3)


def test_normalizing_and_back() -> None:
    """S-LAT-1, S-LAT-2 and S-LAT-3: channel by channel, in FP32."""
    numbers = statistics(torch.tensor([1.0, -2.0], dtype=torch.float64), torch.tensor([2.0, 0.5], dtype=torch.float64))
    for shape in ((2, 3), (2, 1, 2, 2)):
        latent = torch.full(shape, 3.0, dtype=torch.bfloat16)
        found = numbers.normalize(latent)
        assert found.dtype == torch.float32 and found[0].unique().tolist() == [1.0] and found[1].unique().tolist() == [10.0]
        assert torch.equal(numbers.undo(found), latent.float())
    with pytest.raises(ValueError, match="3 channels"):
        numbers.normalize(torch.zeros(3, 2))
    for mean, deviation in (([1.0], [0.0]), ([float("nan")], [1.0]), ([1.0, 2.0], [1.0])):
        with pytest.raises(ValueError, match="mean"):
            statistics(torch.tensor(mean), torch.tensor(deviation))


def test_the_picture_statistics_come_from_the_encoder_at_run_time(tmp_path: Path) -> None:
    """S-LAT-1: 48 of each, told by the four numbers that the specification prints."""
    means = [-0.2289, *[0.1] * 46, -0.0667]
    deviations = [0.4765, *[1.5] * 46, 0.7744]
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"latents_mean": means, "latents_std": deviations}))
    found = picture_statistics(path.read_bytes())
    assert torch.equal(found.mean, torch.tensor(means)) and torch.equal(found.deviation, torch.tensor(deviations))
    for wrong in ({"latents_mean": means}, {"latents_mean": means[:16], "latents_std": deviations[:16]},
                  {"latents_mean": deviations, "latents_std": means}):
        path.write_text(json.dumps(wrong))
        with pytest.raises(ValueError, match="picture encoder"):
            picture_statistics(path.read_bytes())


def test_only_the_models_own_sound_statistics_are_taken(tmp_path: Path) -> None:
    """S-LAT-3: the file is known by its digest."""
    assert SOUND_FILE_SHA256 == "5a8b278f115f7dc8e4ef2a3a6b3e49037e380383d6c8f2d9e715eaa44098ff2d"
    path = tmp_path / "audio_latent_stats.safetensors"
    mean, deviation = seeded(1, 64), seeded(2, 64).abs() + 0.1
    save_file({"mean": mean, "std": deviation}, path)
    with pytest.raises(ValueError, match="digest"):
        sound_statistics(path.read_bytes())
    found = sound_statistics(path.read_bytes(), hashlib.sha256(path.read_bytes()).hexdigest())
    assert torch.equal(found.mean, mean) and torch.equal(found.deviation, deviation)
