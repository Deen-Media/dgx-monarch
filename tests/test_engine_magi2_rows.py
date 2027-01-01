"""MAGI-2's rows: their order, classes and times, and the printed numbers of every position rule."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from dgx_monarch.engine import ops
from dgx_monarch.engine.models.magi2 import Magi2Sheet, network, sublayers
from dgx_monarch.engine.models.magi2.choices import FIRST, Choices, open_choices
from dgx_monarch.engine.models.magi2.positions import (
    ClipShape,
    Clock,
    Reference,
    decoded_frames,
    reference_starts,
    slice_times,
    sound_times,
)
from dgx_monarch.engine.models.magi2.rows import NO_WORD, latent_rows, lay_out

REAL = Magi2Sheet()
TEN = Clock(25.0, 249 / 25, 10.0)  # ten seconds at 25 frames per second: 63 slices, 249 decoded frames
SHAPE = ClipShape(3, 2, 4, sound=5, text=3, frames_per_second=25.0, seconds=0.4, written_frames=10)
GIVEN = (Reference("video", 2, 1, 3, sound=4), Reference("picture", 1, 3, 1), Reference("sound", sound=2),
         Reference("picture", 1, 1, 2))


def _places(shape: ClipShape = SHAPE, references: tuple[Reference, ...] = (), **choices: object) -> torch.Tensor:
    return lay_out(REAL, shape, references, Choices(**choices)).places


def test_the_order_of_the_sequence_and_of_the_cells() -> None:
    """S-IN-2, S-IN-3, S-IN-4, S-SEQ-1 and S-SEQ-3: k h w + y w + x, then sound, text, and nothing that only fills up."""
    rows = lay_out(REAL, SHAPE)
    assert len(rows.kinds) == 3 * 2 * 4 + 5 + 3
    assert rows.kinds.tolist() == rows.classes.tolist() == [0] * 24 + [1] * 5 + [2] * 3
    assert rows.heads.tolist() == rows.levels.tolist() == rows.kinds.tolist()
    k, y, x = 2, 1, 3
    times = slice_times(REAL, "VT1", 3, Clock(25.0, 9 / 25, 0.4))
    assert rows.places[k * 8 + y * 4 + x].tolist() == [times[k], 0.5, 1.5, 0.0]
    assert rows.words.tolist() == [NO_WORD] * 29 + [0, 1, 2]


def test_the_row_counts_of_the_published_clips() -> None:
    """S-IN-2 with the published totals of S-SIZE-5: 93,600 + 176 + 19 rows for four seconds."""
    shape = ClipShape(26, 45, 80, sound=176, text=19, frames_per_second=25.0, seconds=4.0, written_frames=102)
    assert shape.picture == 93_600 and decoded_frames(REAL, 26) == 101
    assert len(lay_out(REAL, shape).kinds) == 93_795


def test_the_order_and_class_of_references() -> None:
    """S-SEQ-1 and S-IN-5: after the text come sounds, pictures and videos, each in the order of the prompt."""
    rows = lay_out(REAL, SHAPE, GIVEN)
    after = slice(SHAPE.picture + SHAPE.sound + SHAPE.text, None)
    wanted = [1] * 4 + [1] * 2 + [0] * 3 + [0] * 2 + [0] * 6
    assert rows.kinds[after].tolist() == rows.classes[after].tolist() == wanted
    assert set(rows.levels[after].tolist()) == set(rows.heads[after].tolist()) == {2}
    other = lay_out(REAL, SHAPE, GIVEN, Choices(reference_class="text"))
    assert other.kinds[after].tolist() == wanted and set(other.classes[after].tolist()) == {2}
    assert torch.equal(other.classes[:32], rows.classes[:32])


def test_every_class_order() -> None:
    """S-IN-4, its variants: the kind keeps its input matrix, the block inside the layers changes."""
    for order in open_choices()["class_order"].options:
        rows = lay_out(REAL, SHAPE, GIVEN, Choices(class_order=str(order)))
        names = str(order).split()
        assert [names[its_class] for its_class in rows.classes] == [("picture", "sound", "text")[kind] for kind in rows.kinds]


def test_each_row_carries_its_own_time() -> None:
    """S-TIME-1, and S-FIRST-3 for the locked picture with its variant."""
    locked = replace(SHAPE, locked_first=True)
    for shape, choices, first in ((SHAPE, FIRST, 0.8), (locked, FIRST, 0.0), (locked, Choices(locked_time="picture"), 0.8)):
        rows = lay_out(REAL, shape, GIVEN, choices)
        times = rows.times(0.8, 0.6)
        assert times.dtype == torch.float64
        assert times.tolist() == [first] * 8 + [0.8] * 16 + [0.6] * 5 + [0.0] * (3 + 17)
        assert rows.heads[:8].tolist() == [0] * 8


def test_the_latents_go_to_the_rows_of_their_kind() -> None:
    """S-IN-2: channels in latent order, generated rows first, zeros where a row has no such channel."""
    rows = lay_out(REAL, SHAPE, GIVEN)
    picture = torch.arange(1.0, 35 * 48 + 1).reshape(35, 48)
    sound = -torch.arange(1.0, 11 * 64 + 1).reshape(11, 64)
    found = latent_rows(REAL, rows, picture, sound)
    assert torch.equal(found[:24, :48], picture[:24]) and not found[:24, 48:].any()
    assert torch.equal(found[24:29], sound[:5]) and not found[29:32].any()
    assert torch.equal(found[32:38], sound[5:]) and torch.equal(found[38:, :48], picture[24:])


def test_the_slice_times_by_the_printed_values() -> None:
    """S-ROPE-7: slice 15 of 63, in units of a fifth of a second."""
    wanted = {"VT1": 11.857, "VT2": 11.855, "VT3": 11.905, "VT4": 12.0, "VT5": 11.7, "VT6": 11.8, "VT7": 12.252, "VT8": 11.4}
    assert tuple(wanted) == open_choices()["picture_time"].options
    for form, value in wanted.items():
        assert slice_times(REAL, form, 63, TEN)[15] == pytest.approx(value, abs=5e-4), form
    first = {form: slice_times(REAL, form, 63, TEN)[0] for form in wanted}
    assert all(first[form] == 0 for form in ("VT1", "VT2", "VT3", "VT4", "VT5", "VT8"))
    assert first["VT6"] == pytest.approx(0.1)  # the middle of one frame
    short = Clock(12.5, 65 / 12.5, 5.2)
    assert slice_times(REAL, "VT1", 17, short)[-1] == pytest.approx(24.47, abs=5e-3)
    assert slice_times(REAL, "VT2", 17, short)[-1] == pytest.approx(25.0)
    assert slice_times(REAL, "VT2", 1, short) == [0.0]


def test_the_sound_times_by_the_printed_values() -> None:
    """S-ROPE-8: row 102 of the ten second clip with its 431 rows."""
    forms = open_choices()["sound_time"].options
    found = [sound_times(REAL, str(form), 431, TEN)[102] for form in forms]
    assert found[0] == pytest.approx(11.9002, abs=5e-5)
    assert found[4] == pytest.approx(11.62, abs=5e-3)
    assert found[1:4] == pytest.approx([5 * 102.5 * 10 / 431, 5 * 103 * 9.96 / 431, 5 * 102 * 1024 / 44100])


def test_sound_and_text_stand_at_the_origin_of_the_picture() -> None:
    """S-ROPE-8 and S-ROPE-9: height and width 0, time 0 for text, words counted from 0."""
    places = _places()
    assert not places[24:, 1:3].any() and not places[:29, 3].any()
    assert places[29:].tolist() == [[0, 0, 0, word] for word in range(3)]


def test_the_variants_of_the_text_positions() -> None:
    """S-ROPE-9 and S-ROPE-8: O28, O29 and O30."""
    times = {"zero": [0, 0, 0], "by word before the clip": [-3, -2, -1], "one second before": [-5] * 3,
             "by word from the start": [0, 1, 2], "end of the clip": [2.0] * 3}  # 10 frames at 25 are 0.4 s
    for form, wanted in times.items():
        assert _places(text_time=form)[29:, 0].tolist() == wanted
    for form, wanted in {"0": [0, 1, 2], "1": [1, 2, 3], "minus the length": [-3, -2, -1], "all zero": [0, 0, 0]}.items():
        assert _places(word_start=form)[29:, 3].tolist() == wanted
    assert _places(clip_word="after the text")[:, 3].tolist() == [3.0] * 29 + [0, 1, 2]


def test_the_scales_and_origins_of_height_and_width() -> None:
    """S-ROPE-6, O20 and O21, on a grid of 2 x 4 cells."""
    area = math.sqrt(32 * 32 / 8)
    wanted = {"none": (1, 1), "to 32 per axis": (31, 31 / 3), "to a fixed area": (area, area), "from -1 to 1": (2, 2 / 3)}
    for form, (down, across) in wanted.items():
        for origin, (top, left) in (("centre", (0.5, 1.5)), ("first cell", (0, 0))):
            found = _places(cell_scale=form, cell_origin=origin)[:8, 1:3]
            cells = [[(y - top) * down, (x - left) * across] for y in range(2) for x in range(4)]
            torch.testing.assert_close(found, torch.tensor(cells, dtype=torch.float64))
    one = replace(SHAPE, height=1)
    assert _places(one, cell_scale="to 32 per axis")[0, 1:3].tolist() == pytest.approx([0, -1.5 * 31 / 3])


def test_the_reference_starts_by_the_printed_values() -> None:
    """S-REF-5 and S-ROPE-10: 55, 60 and 65 for a ten second clip, and the two places inside a reference."""
    shape = ClipShape(63, 45, 80, sound=431, text=1, frames_per_second=25.0, seconds=10.0, written_frames=250)
    given = (Reference("video", 13, 2, 2, sound=130), Reference("sound", sound=130), Reference("picture", 1, 2, 2))
    assert reference_starts(REAL, FIRST, shape, given) == {
        (0, "video"): 55.0, (0, "sound"): 55.0, (1, "sound"): 60.0, (2, "picture"): 65.0}
    rows = lay_out(REAL, shape, given)
    sounds, pictures = rows.places[226_800 + 431 + 1 :][:260], rows.places[-(4 + 13 * 4) :]
    assert float(sounds[130 + 129, 0]) - 60 == pytest.approx(15.03, abs=5e-3)
    assert float(pictures[0, 0]) == 65 and pictures[0, 1:].tolist() == [-0.5, -0.5, 0.0]
    assert float(pictures[4 + 12 * 4, 0]) - 55 == pytest.approx(18.09, abs=5e-3)


@pytest.mark.parametrize("number", range(1, 33))
def test_the_32_variants_of_the_reference_positions(number: int) -> None:
    """S-REF-5: R1 to R32 counted as its table does, E fastest and A slowest, against starts worked out by item."""
    a, b, c, d, e = (bool(number - 1 >> bit & 1) for bit in (4, 3, 2, 1, 0))
    names = ("reference_clip_end", "reference_distance", "reference_count", "reference_video_sound", "reference_cells")
    choices = Choices(**{
        name: open_choices()[name].options[second] for name, second in zip(names, (a, b, c, d, e), strict=True)})
    video, one = 5 / 12.5, 1024 / 44100
    items = [("video", 0, video), ("picture", 1, 0.0), ("sound", 2, 2 * one), ("picture", 3, 0.0)]
    if d:
        items.insert(1, ("sound", 0, 4 * one))
    if c:
        items = [item for kind in ("sound", "picture", "video") for item in items if item[0] == kind]
    at, starts = (9 if a else 10) / 25 + 1, {}
    for kind, which, length in items:
        starts[which, kind] = 5 * at
        at += 1 + (length if b else 0)
    starts.setdefault((0, "sound"), starts[0, "video"])
    assert reference_starts(REAL, choices, SHAPE, GIVEN) == pytest.approx(starts)
    places = lay_out(REAL, SHAPE, GIVEN, choices).places[32:]
    # Picture 1 has 3 x 1 cells, the clip 2 x 4: stretched, its height spans that of the clip.
    assert places[6:9, 1].tolist() == ([-0.5, 0, 0.5] if e else [-1, 0, 1]) and not places[6:9, 2].any()
    assert places[11:14, 2].tolist() == ([-1.5, 0, 1.5] if e else [-1, 0, 1])
    assert float(places[6, 0]) == pytest.approx(starts[1, "picture"])
    assert float(places[14, 0]) == pytest.approx(starts[0, "video"] + 5 * video / 2)


def test_a_reference_follows_the_rule_of_the_clip_with_its_own_length() -> None:
    """S-REF-5 with O26, O27, O20 and O21: whatever form wins for the clip holds inside a reference too."""
    video, sound = 5 / 12.5, [rows * 1024 / 44100 for rows in (4, 2)]  # two slices; 4 and 2 sound rows
    starts = [7.0, 17.0]  # 0.4 s and one second later; the sound alone is item 3
    second_slice = {"VT1": 5 * video / 2, "VT2": 5 * video - 1, "VT3": 5 * video / 2, "VT4": 20 / 12.5, "VT5": 12.5 / 12.5,
                    "VT6": 15 / 12.5, "VT7": 7.5 * video / 2, "VT8": 5 / 12.5}
    for form, wanted in second_slice.items():
        places = _places(references=GIVEN, picture_time=form)[32:]
        assert float(places[14, 0]) == pytest.approx(7 + wanted), form
        assert float(places[6, 0]) == 12  # a picture has no length, so it stands at its start in every form
    for form in open_choices()["sound_time"].options:
        places = _places(references=GIVEN, sound_time=form)[32:]
        for first, rows, start, seconds in ((0, 4, starts[0], sound[0]), (4, 2, starts[1], sound[1])):
            wanted = sound_times(REAL, str(form), rows, Clock(99.0, seconds, seconds))
            assert places[first : first + rows, 0].tolist() == pytest.approx([start + time for time in wanted]), form
    area = math.sqrt(32 * 32 / 3)
    for form, own, in_clip in (("to 32 per axis", 31 / 2, 31), ("to a fixed area", area, math.sqrt(32 * 32 / 8)),
                               ("from -1 to 1", 1, 2)):
        for origin, top in (("centre", 1), ("first cell", 0)):
            places = _places(references=GIVEN, cell_scale=form, cell_origin=origin)[32:]
            assert places[6:9, 1].tolist() == pytest.approx([(y - top) * own for y in range(3)])
            stretched = _places(references=GIVEN, cell_scale=form, cell_origin=origin,
                                reference_cells="stretched to the clip")[32:]
            assert stretched[6:9, 1].tolist() == pytest.approx([(y - top) * in_clip / 2 for y in range(3)])


def test_the_two_further_points_of_references() -> None:
    """O42 and O43: words that count on after the text, and a text row at cell -1 in front of each picture."""
    assert _places(references=GIVEN, reference_word="after the text")[32:, 3].tolist() == [3] * 4 + [5] * 2 + [4] * 3 + [6] * 2 + [3] * 6
    plain, marked = lay_out(REAL, SHAPE, GIVEN), lay_out(REAL, SHAPE, GIVEN, Choices(reference_marker="one text row"))
    assert len(marked.kinds) == len(plain.kinds) + 2
    for at, height, width in ((38, 3, 1), (42, 1, 2)):
        row = [column[at].tolist() for column in marked]
        assert row == [2, 2, [float(marked.places[at + 1, 0]), -1 - (height - 1) / 2, -1 - (width - 1) / 2, 0], NO_WORD, 2, 2]


def test_a_reference_without_the_rows_of_its_kind_is_refused() -> None:
    for given in (("picture", 2, 1, 1), ("picture",), ("video", 0, 1, 1), ("sound", 1, 1, 1, 4), ("sound",), ("text", 1, 1, 1)):
        with pytest.raises(ValueError, match="no picture, video or sound"):
            Reference(*given)


def test_the_bands_of_every_form() -> None:
    """S-ROPE-2, O19: twelve forms, and the printed numbers of the first."""
    printed = [1, 0.464159, 0.215443, 0.1, 0.0464159, 0.0215443, 0.01, 0.00464159, 0.00215443, 0.001, 0.000464159, 0.000215443]
    assert network.frequencies(FIRST.frequencies, 12) == pytest.approx(printed, rel=1e-5)
    for base in (10000, 1000, 256, 100, 1000000):
        by_count, to_end = (network.frequencies(f"{base} {form}", 12) for form in ("by count", "to the end"))
        assert by_count[0] == to_end[0] == 1
        assert by_count[11] == pytest.approx(base ** (-11 / 12)) and to_end[11] == pytest.approx(1 / base)
    assert network.frequencies("scaled up to 112", 12)[3] == pytest.approx(math.pi * 2 ** (6.807 * 3 / 11), rel=1e-3)
    assert network.frequencies("scaled octaves", 12)[:3] == pytest.approx([math.pi, 2 * math.pi, 4 * math.pi])
    assert network.frequencies("10000 by count", 16)[1] == pytest.approx(10000 ** (-1 / 16))


def test_scaled_bands_get_places_from_minus_one_to_one() -> None:
    """S-ROPE-2: the two forms that ask for scaled positions. The clip and its text span the range."""
    places = _places(references=GIVEN, frequencies="scaled octaves")
    assert places[:32].amin(0).tolist() == [-1] * 4 and places[:32].amax(0).tolist() == [1] * 4
    assert float(places[32:, 0].max()) > 1  # a reference stands behind the clip


def test_the_angles_of_a_row() -> None:
    """S-ROPE-1 and S-ROPE-3: 4 x 12 angles, the axis slowest, and the variants of O16 and O18."""
    place = torch.tensor([[2.0, 3.0, 5.0, 7.0]], dtype=torch.float64)
    band = [10000 ** (-i / 12) for i in range(12)]
    angles = network.turning_angles(REAL, place, FIRST)[0]
    assert angles.dtype == torch.float32
    assert angles.tolist() == pytest.approx([p * f for p in (2, 3, 5, 7) for f in band], rel=1e-6)
    other = network.turning_angles(REAL, place, Choices(axis_order="word time height width"))[0]
    assert other.tolist() == pytest.approx([p * f for p in (7, 2, 3, 5) for f in band], rel=1e-6)
    three = network.turning_angles(REAL, place, Choices(axes="three"))[0]
    assert three.tolist() == pytest.approx([p * 10000 ** (-i / 16) for p in (2, 3, 5) for i in range(16)], rel=1e-6)
    assert torch.equal(network.turning_angles(REAL, place, Choices(turn="backward"))[0], -angles)


def test_the_channels_that_an_angle_turns() -> None:
    """S-ROPE-4 and S-ROPE-1: channels 96 to 127 are left alone in every form."""
    wanted = {"two halves": (13, 61), "neighbours": (26, 27), "inside each axis": (25, 37)}  # for angle 13: axis 1, band 1
    for form, (first, second) in wanted.items():
        one, other = sublayers.channel_pairs(REAL, Choices(pairing=form))
        assert (one[13], other[13]) == (first, second)
        assert sorted(one + other) == list(range(96))
    one, other = sublayers.channel_pairs(REAL, Choices(pairing="inside each axis", axes="three"))
    assert (one[17], other[17]) == (33, 49) and sorted(one + other) == list(range(96))


def test_the_key_head_of_a_query_head() -> None:
    """S-ATT-5 and O9."""
    assert sublayers.key_head_of_each_query(REAL, FIRST) == [head // 8 for head in range(64)]
    assert sublayers.key_head_of_each_query(REAL, Choices(query_groups="every eighth")) == [head % 8 for head in range(64)]


def test_the_parts_of_the_24_coefficients() -> None:
    """S-HC-2 and O7: where read, write and mixing lie, and entry (i, n) of the table at place 8 + 4 i + n."""
    numbers = torch.zeros(1, 24)
    numbers[0, [1, 6, 8 + 4 * 2 + 1]] = 3.0
    read, write, mix = sublayers.split_coefficients(REAL, FIRST, numbers)
    high = 1 / (1 + math.exp(-3))
    assert read[0].tolist() == pytest.approx([0.5, high, 0.5, 0.5])
    assert write[0].tolist() == pytest.approx([1, 1, 2 * high, 1])
    assert int(mix[0].argmax()) == 4 * 2 + 1
    turned = sublayers.split_coefficients(REAL, Choices(mixing_direction="column is output"), numbers)[2]
    assert torch.equal(turned, mix.transpose(1, 2))
    raw = numbers[:, 8:].view(1, 4, 4)
    forms = {"rounds": ops.balanced(raw, 20, 1e-12, False), "softmax": ops.row_shares(raw),
             "softmax-rounds": ops.evened(ops.row_shares(raw), 20, 1e-12, False)}
    for form, table in forms.items():
        assert torch.equal(sublayers.split_coefficients(REAL, Choices(mixing_form=form), numbers)[2], table), form
    assert torch.equal(mix, forms["softmax-rounds"]) and not torch.equal(mix, forms["softmax"])
    other = torch.cat([numbers[:, 8:], numbers[:, :8]], dim=1)
    again = sublayers.split_coefficients(REAL, Choices(coefficient_order="mix read write"), other)
    assert all(torch.equal(a, b) for a, b in zip(again, (read, write, mix), strict=True))
