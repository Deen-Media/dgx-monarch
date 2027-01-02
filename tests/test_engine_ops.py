"""The engine's plain operations against written-out arithmetic, and their bytes across row splits."""
from __future__ import annotations

import ast
import math
import sys
import types
from itertools import pairwise
from pathlib import Path

import pytest
import torch

from dgx_monarch.engine import ops
from dgx_monarch.engine.ops import experts as grouped
from dgx_monarch.engine.rows import spans
from engine_rank_helpers import AWKWARD, CROWDED, forced_bank, forced_rows

ENGINE = Path(ops.__file__).resolve().parents[1]


def _random(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _close(got: torch.Tensor, wanted: torch.Tensor) -> None:
    torch.testing.assert_close(got.double(), wanted.double(), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("count", [0, 1, 127, 128, 129, 300])
def test_blocks_always_have_one_shape(count: int) -> None:
    seen = []

    def double(block: torch.Tensor) -> torch.Tensor:
        seen.append(tuple(block.shape))
        return block * 2

    rows = _random(count, 5)
    assert torch.equal(ops.in_blocks(double, rows), rows * 2)
    assert set(seen) == {(128, 5)}


def test_blocks_refuse_a_function_that_drops_rows() -> None:
    with pytest.raises(ValueError, match="rows for a block"):
        ops.in_blocks(lambda block: block[:5], _random(8, 2))
    with pytest.raises(ValueError, match="unequal row counts"):
        ops.in_blocks(lambda one, two: one, _random(8, 2), _random(9, 2))


def test_attention_matches_one_query_at_a_time() -> None:
    queries, keys, values = _random(130, 6, 8, seed=1), _random(200, 3, 8, seed=2), _random(200, 3, 8, seed=3)
    sink_key, sink_value = _random(3, 8, seed=4), _random(3, 8, seed=5)
    got = ops.attention(queries, keys, values, sink_key, sink_value)
    for row in (0, 77, 129):
        for head in range(6):
            group = head // 2
            scores = torch.stack(
                [queries[row, head].double() @ key.double() for key in [sink_key[group], *keys[:, group]]]
            ) / 8**0.5
            shares = scores.exp() / scores.exp().sum()
            _close(got[row, head], shares @ torch.stack([sink_value[group], *values[:, group]]).double())


def test_attention_without_any_row_gives_the_sink() -> None:
    sink = _random(2, 4)
    got = ops.attention(_random(3, 4, 4), _random(0, 2, 4), _random(0, 2, 4), _random(2, 4, seed=1), sink)
    assert torch.equal(got, sink.repeat_interleave(2, dim=0).expand(3, 4, 4))


def test_attention_refuses_heads_that_do_not_group() -> None:
    with pytest.raises(ValueError, match="do not group"):
        ops.attention(_random(3, 4, 4), _random(5, 3, 4), _random(5, 3, 4), _random(3, 4), _random(3, 4))


def test_equal_scores_go_to_the_lower_expert() -> None:
    scores = torch.tensor([[1.0, 3.0, 3.0, 3.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0], [-0.0, 0.0, 1.0, 0.0, 1.0]])
    assert ops.top_k_experts(scores, 3).tolist() == [[1, 2, 3], [0, 1, 2], [2, 4, 0]]
    many = torch.zeros(1000, 300)
    assert torch.equal(ops.top_k_experts(many, 7), torch.arange(7).expand(1000, 7))


def test_routing_refuses_bad_scores_and_counts() -> None:
    with pytest.raises(ValueError, match="finite"):
        ops.top_k_experts(torch.tensor([[1.0, float("nan")]]), 1)
    with pytest.raises(ValueError, match="cannot choose"):
        ops.top_k_experts(torch.zeros(2, 3), 4)


def _forced_choice() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, router = forced_rows()
    return rows, *ops.route(rows, router, 1)


def test_awkward_expert_loads_match_one_row_at_a_time() -> None:
    rows, experts, shares = _forced_choice()
    gate, up, down = forced_bank()
    done = ops.grouped_experts(rows, experts, shares, gate, up, down, limit=2.0)
    assert done.loads.tolist() == [AWKWARD, CROWDED, AWKWARD[::-1], CROWDED[::-1]]
    assert max(CROWDED) == 31 * sum(CROWDED) / len(CROWDED)
    wanted = torch.zeros(rows.shape, dtype=torch.float64)
    for row in range(rows.shape[0]):
        for head in range(4):
            expert, x = experts[row, head, 0], rows[row, head].double()
            opened = gate[head, expert].double() @ x
            opened = (opened * torch.sigmoid(opened)).clamp(max=2.0)
            wanted[row, head] = down[head, expert].double() @ (opened * (up[head, expert].double() @ x))
    _close(done.rows, wanted)


def test_several_experts_per_row_match_one_row_at_a_time() -> None:
    """Scores, choice, shares and the weighted sum in FP64, with another router for every head."""
    rows, router, (gate, up, down) = _random(150, 4, 32, seed=8), _random(4, 32, 32, seed=9), forced_bank()
    experts, shares = ops.route(rows, router, 3)
    done = ops.grouped_experts(rows, experts, shares, gate, up, down, limit=2.0)
    wanted, wanted_shares = torch.zeros(rows.shape, dtype=torch.float64), torch.zeros(150, 4, 3, dtype=torch.float64)
    for row in range(150):
        for head in range(4):
            x = rows[row, head].double()
            scores = [float(each.double() @ x) for each in router[head]]
            chosen = sorted(range(32), key=lambda expert, scores=scores: -scores[expert])[:3]
            assert experts[row, head].tolist() == chosen
            powers = [math.exp(scores[expert]) for expert in chosen]
            for slot, expert in enumerate(chosen):
                wanted_shares[row, head, slot] = powers[slot] / sum(powers)
                opened = gate[head, expert].double() @ x
                opened = (opened * torch.sigmoid(opened)).clamp(max=2.0)
                answer = down[head, expert].double() @ (opened * (up[head, expert].double() @ x))
                wanted[row, head] += wanted_shares[row, head, slot] * answer
    _close(shares, wanted_shares)
    _close(done.rows, wanted)
    assert int(done.loads.sum()) == 150 * 4 * 3


def test_a_skipped_expert_is_missing_from_the_count() -> None:
    """Put the fault into a copy of the real code: whoever skips an expert may not count its rows."""
    source = Path(grouped.__file__).read_text(encoding="utf-8")
    guard = "if which.numel() == 0:"
    assert source.count(guard) == 1
    faulty = types.ModuleType("faulty")
    faulty.__package__ = grouped.__package__
    sys.modules["faulty"] = faulty
    try:
        exec(source.replace(guard, "if which.numel() == 0 or expert == 5:"), vars(faulty))  # noqa: S102
    finally:
        del sys.modules["faulty"]
    rows, experts, shares = _forced_choice()
    whole = ops.grouped_experts(rows, experts, shares, *forced_bank(), limit=2.0).loads
    short = faulty.grouped_experts(rows, experts, shares, *forced_bank(), limit=2.0).loads
    assert int(whole.sum()) == 640 * 4 and int(whole[:, 5].sum()) > 0
    assert int(short.sum()) == 640 * 4 - int(whole[:, 5].sum())


def test_expert_heads_in_pieces_give_equal_bytes() -> None:
    rows, experts, shares = _forced_choice()
    bank = forced_bank()
    whole = ops.grouped_experts(rows, experts, shares, *bank, limit=2.0).rows
    for cut in ([0, 1, 4], [0, 2, 3, 4]):
        pieces = [
            ops.grouped_experts(
                rows[:, a:b], experts[:, a:b], shares[:, a:b], *(part[a:b] for part in bank), limit=2.0
            ).rows
            for a, b in pairwise(cut)
        ]
        assert torch.equal(torch.cat(pieces, dim=1), whole)


def test_an_expert_number_outside_the_bank_is_refused() -> None:
    rows, experts, shares = _forced_choice()
    with pytest.raises(ValueError, match="lies outside"):
        ops.grouped_experts(rows, experts + 32, shares, *forced_bank(), limit=2.0)


def test_the_norm_matches_its_formula() -> None:
    rows, scale = _random(140, 24, seed=1) * 3, _random(24, seed=2)
    for eps in (1e-6, 0.5):
        _close(ops.rms_norm(rows, scale, eps), rows / (rows.square().mean(-1, keepdim=True) + eps).sqrt() * scale)
    assert torch.equal(ops.rms_norm(torch.zeros(2, 24), scale, 1e-6), torch.zeros(2, 24))


def test_rotary_turns_each_axis_in_its_own_channels() -> None:
    axes = (ops.RotaryAxis(4, 100.0), ops.RotaryAxis(2, 10.0))
    rows = _random(1, 1, 8).expand(3, 1, 8)
    places = torch.tensor([[0.0, 0.0], [2.5, 0.0], [0.0, -1.0]])
    turned = ops.rotate(rows, ops.rotary_angles(places, axes))
    _close(turned[0], rows[0])
    assert torch.equal(turned[..., 6:], rows[..., 6:])  # no axis claims the last two channels
    _close(turned[1, :, 4:], rows[1, :, 4:])
    _close(turned[2, :, :4], rows[2, :, :4])
    pair = torch.view_as_complex(rows[1, 0, 2:4].double().contiguous())
    wanted = pair * torch.polar(torch.tensor(1.0).double(), torch.tensor(2.5 / 10.0).double())
    _close(turned[1, 0, 2:4], torch.view_as_real(wanted))


def test_rotary_scores_depend_on_distance_only() -> None:
    axes = (ops.RotaryAxis(8, 50.0),)
    one, two = _random(1, 1, 8, seed=1), _random(1, 1, 8, seed=2)

    def score(first: float, second: float) -> torch.Tensor:
        angles = [ops.rotary_angles(torch.tensor([[place]]), axes) for place in (first, second)]
        return (ops.rotate(one, angles[0]) * ops.rotate(two, angles[1])).sum()

    _close(score(3.0, 7.5), score(103.0, 107.5))


def test_rotary_refuses_a_layout_that_does_not_fit() -> None:
    with pytest.raises(ValueError, match="even"):
        ops.rotary_angles(torch.zeros(2, 1), (ops.RotaryAxis(3, 10.0),))
    with pytest.raises(ValueError, match="position columns"):
        ops.rotary_angles(torch.zeros(2, 2), (ops.RotaryAxis(4, 10.0),))
    with pytest.raises(ValueError, match="channels to turn"):
        ops.rotate(torch.zeros(2, 1, 4), torch.zeros(2, 3))


def test_the_unit_norms_match_the_sums() -> None:
    values = _random(5, 3, 7, seed=1)
    for axis in (0, -1):
        mean = values.double().square().mean(axis, keepdim=True)
        _close(ops.unit_rms(values, 0.1, axis), values.double() / (mean + 0.1).sqrt())
    wide = values.double()
    spread = wide.var(-1, correction=0, keepdim=True)
    _close(ops.unit_deviation(values, 0.1), (wide - wide.mean(-1, keepdim=True)) / (spread + 0.1).sqrt())
    assert ops.unit_rms(values.bfloat16(), 0.1, 0).dtype == torch.float32


def test_a_turn_by_halves_pairs_a_number_with_the_one_half_a_width_on() -> None:
    speeds = ops.half_speeds(3, 100.0, torch.device("cpu"))
    _close(speeds, torch.tensor([1, 100 ** (-1 / 3), 100 ** (-2 / 3)]))
    rows, angles = _random(4, 2, 8, seed=1), torch.arange(4.0)[:, None] * speeds
    turned = ops.rotate_halves(rows, angles.cos()[:, None], angles.sin()[:, None])
    for row in range(4):
        for pair in range(3):
            there = torch.complex(rows[row, :, pair].double(), rows[row, :, pair + 3].double())
            there = there * torch.polar(torch.tensor(1.0).double(), angles[row, pair].double())
            _close(turned[row][:, [pair, pair + 3]], torch.view_as_real(there))
    assert torch.equal(turned[..., 6:], rows[..., 6:])
    with pytest.raises(ValueError, match="10 channels to turn"):
        ops.rotate_halves(rows, torch.ones(5), torch.ones(5))


def test_written_attention_matches_the_joined_kernel_and_hides_what_it_must() -> None:
    queries, keys, values = _random(2, 5, 6, seed=1), _random(2, 9, 6, seed=2), _random(2, 9, 4, seed=3)
    hidden = torch.arange(9) > torch.arange(4, 9)[:, None]
    for hide in (None, hidden):
        wanted = torch.nn.functional.scaled_dot_product_attention(
            queries.double(), keys.double(), values.double(), attn_mask=None if hide is None else ~hide)
        _close(ops.written_attention(queries, keys, values, hide), wanted)
    changed = values.clone()
    changed[:, 5:] += 1
    assert torch.equal(ops.written_attention(queries, keys, values, hidden)[:, 0],
                       ops.written_attention(queries, keys, changed, hidden)[:, 0])


def test_spans_cover_everything_once() -> None:
    assert list(spans(7, 3)) == [(0, 3), (3, 6), (6, 7)]
    assert list(spans(6, 3)) == [(0, 3), (3, 6)]
    assert list(spans(7, 9)) == list(spans(7, None)) == [(0, 7)]
    for count, size in ((0, 3), (0, None), (5, 0), (5, -1)):
        with pytest.raises(ValueError, match="cannot cut"):
            list(spans(count, size))


@pytest.mark.parametrize("streams", [1, 4, 5])
def test_streams_match_the_matrix_form(streams: int) -> None:
    state, answer = _random(135, streams, 9, seed=1), _random(135, 9, seed=2)
    weights, mix, write = _random(streams, seed=3), _random(streams, streams, seed=4), _random(streams, seed=5)
    _close(ops.read_streams(state, weights), torch.einsum("s,nsw->nw", weights, state))
    wanted = torch.einsum("ts,nsw->ntw", mix, state) + write[:, None] * answer[:, None]
    _close(ops.write_streams(state, answer, mix, write), wanted)
    with pytest.raises(ValueError, match="do not fit the streams"):
        ops.read_streams(torch.cat([state, state], dim=1), weights)


@pytest.mark.parametrize("edges", [(0, 128, 641), (0, 384, 512, 640, 641)])
def test_rows_cut_on_block_edges_give_equal_bytes(edges: tuple[int, ...]) -> None:
    rows, scale = _random(641, 4, 16, seed=1), _random(16, seed=2)
    keys, values, sinks = _random(641, 2, 16, seed=3), _random(641, 2, 16, seed=4), _random(2, 2, 16, seed=5)
    angles = ops.rotary_angles(_random(641, 1, seed=6) * 50, (ops.RotaryAxis(16, 100.0),))
    weights = _random(3, 24, 16, seed=7)
    functions = (
        lambda part: ops.rms_norm(rows[part, 0], scale, 1e-6),
        lambda part: ops.rotate(rows[part], angles[part]),
        lambda part: ops.write_streams(rows[part], rows[part, 1], keys[0, :1, :4].expand(4, 4), scale[:4]),
        lambda part: ops.linear(rows[part, 0], weights[0]),
        lambda part: ops.gated_dense(rows[part, 0], weights[0], weights[1], weights[2].T, 2.0),
        lambda part: ops.attention(rows[part], keys, values, sinks[0], sinks[1]),
    )
    for function in functions:
        pieces = [function(slice(a, b)) for a, b in pairwise(edges)]
        assert torch.equal(torch.cat(pieces), function(slice(0, 641)))


def _engine_imports(path: Path) -> set[str]:
    """The engine parts that a file imports, such as ``ops`` or ``loop.contract``."""
    return _imports_of(path.read_text(encoding="utf-8"), path.relative_to(ENGINE).parts[:-1])


def _imports_of(text: str, home: tuple[str, ...]) -> set[str]:
    """The same for the text of a file in the folder ``home``. A whole file taken from its folder counts as that file."""
    found = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level > len(home) + 1:  # out of the engine, into the package
            found |= {f"dgx_monarch.{node.module or alias.name}" for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = ".".join([*home[: len(home) - node.level + 1], *filter(None, [node.module])]) if node.level else ""
            names, folder = {alias.name for alias in node.names}, ENGINE.joinpath(*base.split("."))
            files = {name for name in names if base and (folder / f"{name}.py").is_file()}
            found |= {f"{base}.{name}" for name in files}
            if names - files:
                found |= {base or node.module or ""} if base or not node.level else names
    return found


def test_a_weight_source_is_seen_however_it_is_imported() -> None:
    """The rule below rests on this: a file of a model must not reach the drive by another way of writing the import."""
    home = ("models", "magi2")
    for line in ("from .published import PublishedWeights", "from . import published", "from ..magi2 import published as p"):
        assert "models.magi2.published" in _imports_of(line, home), line
    assert _imports_of("from ... import ops\nfrom .sheet import Magi2Sheet", home) == {"ops", "models.magi2.sheet"}
    assert _imports_of("from ....transport import send", home) == {"dgx_monarch.transport"}


def test_operations_and_models_know_no_rank_cable_or_disk() -> None:
    """Rule 2 of DESIGN 12.2: a forward sees its own rows, the operations and the loop's contract, and nothing else.

    A model's planning.py is no forward: it may use the records and the planner, and no operations. Nor are
    prompt.py and given.py, which may answer with a refusal. latents.py takes safetensors apart, but opens no file.
    decoding.py runs after the last step: it opens the decoders' files and runs the parts. Nor is a forward in
    source.py, where a clip's weights come from, or in text_features.py and encoder_files.py, which run the text
    encoder before it. opening.py opens a whole job around the steps, with needs.py for its costs, and the package
    itself only hands a model out by its name.
    The files of the published weights are weight sources, which a forward gets through the contracts. They open
    files, so opening.py alone may import a source, and nothing else of a model may.
    """
    allowed = {"__future__", "collections.abc", "contextlib", "dataclasses", "enum", "fractions", "functools", "hashlib", "itertools",
               "json", "math", "torch", "typing", "unicodedata"}
    refusal = "dgx_monarch.refusal"  # the class of a refusal, which the whole package shares
    apart = {"planning.py": {"api", "planner", refusal}, "prompt.py": {"api", refusal}, "given.py": {"api", refusal},
             "latents.py": {"safetensors.torch"}, "contract.py": {"api", "loop.contract", "maths.contract"}}
    around = {"decoding.py", "source.py", "text_features.py", "encoder_files.py", "opening.py", "needs.py"}
    one, files_of, banks, stored = (
        f"models.magi2.{name}" for name in ("published", "published_set", "source", "stored_banks"))
    sources = {one, files_of, banks, stored}
    may_open = {"models/magi2/opening.py": {one, banks}, "models/magi2/published.py": {files_of},
                "models/magi2/stored_banks.py": {files_of}, "models/magi2/source.py": {one, files_of, stored}}
    for_sources = {"bisect", "os", "pathlib", "threading", "types", "dgx_monarch.safetensors_header", "loop.contract", "weights.buffers",
                   "weights.reader", *(f"formats.{part}" for part in ("checks", "reader", "refusals", "shapes", "registry"))}
    for folder, more in (("ops", {"rows"}), ("models", {"ops", "loop.contract", "maths.contract"})):
        files = sorted((ENGINE / folder).rglob("*.py"))
        assert files
        for path in files:
            imports, place = _engine_imports(path), path.relative_to(ENGINE).as_posix()
            assert imports & sources <= may_open.get(place, set()), place
            if path.name in around or path == ENGINE / "models/__init__.py":
                continue  # the table of folders in test_engine_boundaries.py still holds for them
            others = {name for name in imports if not name.startswith(folder)}
            if f"models.magi2.{path.stem}" in sources and path.parent.name == "magi2":
                assert others <= allowed | for_sources, f"{path.name}: {sorted(others - allowed - for_sources)}"
                continue
            wanted = apart.get(path.name, more) if folder == "models" else more
            assert others <= allowed | wanted, f"{path.name}: {sorted(others - allowed - wanted)}"
