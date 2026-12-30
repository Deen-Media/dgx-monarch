"""tools/h3_image_row_check.py runs on CPU against a real ComfyUI and writes its record.

The hardware run that vouches for the three row-keyed calls at a rank's rows is
the maintainer's (docs/VALIDATION.md); this smoke holds the tool to ComfyUI's
calls, so the hardware run does not fail on a renamed one. It runs in a
subprocess, leaving this process's ComfyUI imports untouched.

Bits per row at a rank's row count hold on the rig's aarch64 CPU; x86 BLAS may pick
another kernel for the shorter call, so the comfy canary's x86 runner compares within
2e-5 (tests/test_ltx_comfy_exactness.py, #163). Bit identity on GB10 is the hardware run.
"""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from checkout_dir_helpers import optional_comfy_dir
from comfy_version_helpers import H3_IMAGE_RELEASE, parse_version_tuple
from dgx_monarch.adapters.int8_linear_layout import comfy_checkout_version

ROOT = Path(__file__).resolve().parents[1]
EXACT = platform.machine() == "aarch64"
REAL_CALLS = ("qkv_proj", "rms_rope_split_half_", "out_proj", "mlp")


def _equal_or_close(record):
    rows = [row for row in record["calls"] if row["call"] in REAL_CALLS]
    return all(row["equal"] for row in rows) if EXACT else all(
        row["max_abs_diff"] <= 2e-5 for row in rows)


def _tiny_run(tmp_path, *extra):
    comfy_dir = optional_comfy_dir()
    if comfy_dir is None:
        pytest.skip("no ComfyUI 0.45.0 or newer on this host (comfy-canary job covers it)")
    model = comfy_dir / "comfy" / "ldm" / "minimax" / "model.py"
    if not model.is_file() or "class MiniMaxH3ImageModel" not in model.read_text(encoding="utf-8"):
        version = parse_version_tuple(comfy_checkout_version(comfy_dir))
        if version is not None and version < H3_IMAGE_RELEASE:
            pytest.skip(f"ComfyUI {'.'.join(map(str, version))} predates MiniMax-H3-Image (0.45.0 added it)")
        seen = ".".join(map(str, version)) if version is not None else "of no readable version"
        pytest.fail(f"ComfyUI {seen} at {comfy_dir} lacks MiniMaxH3ImageModel, which 0.45.0 added")
    out = tmp_path / "record.json"
    # No CUDA_VISIBLE_DEVICES here: --tiny must keep itself on CPU.
    env = {key: value for key, value in os.environ.items() if key != "CUDA_VISIBLE_DEVICES"}
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT / "src")})
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "h3_image_row_check.py"), "--comfy", str(comfy_dir),
         "--tiny", "--latent", "8", "8", "--text-rows", "7", "--world", "2", "--out", str(out),
         *extra],
        env=env, capture_output=True, text=True, timeout=300)
    return done, out


def test_the_tiny_run_records_every_call_on_every_rank(tmp_path):
    done, out = _tiny_run(tmp_path)
    assert done.returncode in ((0,) if EXACT else (0, 1)), done.stdout[-2000:] + done.stderr[-2000:]
    record = json.loads(out.read_text())
    assert record["device"] == "cpu" and record["rows"] == 23 and record["local_rows"] == 12
    assert _equal_or_close(record)
    calls = {(row["call"], row["rank"]) for row in record["calls"]}
    assert calls == {(name, rank) for name in ("qkv_proj", "rms_rope_split_half_", "out_proj", "mlp")
                     for rank in (0, 1)}
    assert [row["real_rows"] for row in record["calls"][:2]] == [12, 11]


def test_the_negative_control_and_only_it_differs(tmp_path):
    """A row-dependent call must compare unequal, or the comparison proves nothing."""
    done, out = _tiny_run(tmp_path, "--self-check")
    assert done.returncode in ((0,) if EXACT else (0, 1)), done.stdout[-2000:] + done.stderr[-2000:]
    record = json.loads(out.read_text())
    assert record["self_check_seen"] and _equal_or_close(record)
    differs = {row["call"] for row in record["calls"] if not row["equal"]}
    assert "self_check_row_dependent" in differs
    if EXACT:
        assert differs == {"self_check_row_dependent"} and record["all_equal"]


def _tool():
    spec = importlib.util.spec_from_file_location(
        "h3_image_row_check_under_test", ROOT / "tools" / "h3_image_row_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("world", ["-1", "0", "-2"])
def test_a_world_below_one_is_refused_before_anything_is_compared(tmp_path, world, capsys):
    """A negative world gave no shard and so no comparison, and "all calls equal" with exit 0."""
    tool = _tool()
    out = tmp_path / "record.json"
    with pytest.raises(SystemExit) as stop:
        tool.main(["--comfy", str(tmp_path / "no-comfy"), "--tiny", "--world", world,
                   "--out", str(out)])
    assert stop.value.code == 2 and not out.exists()
    assert "--world" in capsys.readouterr().err


def test_the_control_is_refused_on_one_rank_before_anything_is_loaded(tmp_path, capsys):
    """One rank runs the whole stream, so the control matched and a sound comparison was called broken."""
    tool = _tool()
    out = tmp_path / "record.json"
    with pytest.raises(SystemExit) as stop:
        tool.main(["--comfy", str(tmp_path / "no-comfy"), "--tiny", "--world", "1",
                   "--self-check", "--out", str(out)])
    assert stop.value.code == 2 and not out.exists()
    error = capsys.readouterr().err
    assert "--self-check needs --world 2 or more" in error


@pytest.mark.parametrize("input_scale", [None, 1.0])
def test_a_file_whose_layers_scale_by_their_rows_gets_no_verdict(tmp_path, monkeypatch, capsys, input_scale):
    """The Workers share such a layer's scale over the ranks, so the tool would call a correct render different."""
    import torch

    tool, out = _tool(), tmp_path / "record.json"
    block = torch.nn.Module()
    block.fc1 = torch.nn.Linear(2, 2)
    block.fc1.layout_type, block.fc1.input_scale = "TensorCoreNVFP4Layout", input_scale
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([block])
    monkeypatch.setattr(tool, "_comfy", lambda _path: None)
    monkeypatch.setattr(tool, "_checkpoint_block", lambda _path, _device: (model, torch.bfloat16))
    monkeypatch.setattr(tool, "run", lambda *_args, **_kwargs: {"all_equal": True})
    code = tool.main(["--comfy", str(tmp_path), "--checkpoint", "dit.safetensors", "--out", str(out)])
    assert (code, out.exists()) == ((3, False) if input_scale is None else (0, True))
    assert ("no verdict for this file: fc1 are NVFP4" in capsys.readouterr().out) is (input_scale is None)


def _stand_in_run(monkeypatch, *, chunk=None, mlp=lambda t: t, **options):
    """``run`` over a block whose calls keep each row as it is, on rows that are all ones."""
    import torch

    comfy, quant_ops = ModuleType("comfy"), ModuleType("comfy.quant_ops")
    quant_ops.ck = SimpleNamespace(rms_rope_split_half_=lambda *_args, **_kwargs: None)
    comfy.quant_ops = quant_ops
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.quant_ops", quant_ops)
    monkeypatch.setattr(torch, "randn", lambda *shape, generator: torch.ones(shape))
    h3 = SimpleNamespace(
        PackedLayout=lambda text, *_shape: SimpleNamespace(
            seq_len=text, position_ids=torch.arange(text)),
        rope_rotation_table=lambda angles, _dtype: angles.reshape(1, -1, 1),
        **({} if chunk is None else {"MLP_CHUNK_TOKENS": chunk}))
    norm = SimpleNamespace(weight=torch.ones(4), eps=1e-6)
    attn = SimpleNamespace(heads=1, head_dim=4, q_norm=norm, k_norm=norm,
                           qkv_proj=lambda t: t.repeat(1, 3), out_proj=lambda t: t)
    model = SimpleNamespace(
        hidden_size=4, blocks=[SimpleNamespace(attn=attn, mlp=mlp)],
        parameters=lambda: iter([torch.ones(1)]), rope_freqs=lambda ids, _device: ids)
    return _tool().run(h3, model, torch.bfloat16, (2, 2), 7, **options)


@pytest.mark.parametrize("world", [2, 3])
def test_the_control_differs_when_every_rank_holds_the_largest_value(monkeypatch, world):
    """BF16 has few values near a large sample's maximum, so the ranks' own maxima are
    often equal, and a control scaled by them matched the full stream."""
    record = _stand_in_run(monkeypatch, world=world, self_check=True)
    assert record["dtype"] == "torch.bfloat16" and record["all_equal"]
    control = [row for row in record["calls"] if row["call"] == "self_check_row_dependent"]
    assert len(control) == world and not any(row["equal"] for row in control)
    assert record["self_check_seen"] is True


def test_one_rank_still_runs_without_the_control(monkeypatch):
    record = _stand_in_run(monkeypatch, world=1)
    assert record["all_equal"] and record["local_rows"] == record["rows"] == 7
    assert {row["call"] for row in record["calls"]} == set(REAL_CALLS)


@pytest.mark.parametrize(("chunk", "sizes"), [
    (None, [7, 4, 4]), (7, [7, 4, 4]), (6, [4, 3, 4, 4]), (3, [4, 3, 2, 2, 2, 2])],
    ids=["ComfyUI before 0.48.0", "at the limit", "only the stream is above it", "a rank's rows are above it too"])
def test_the_mlp_runs_in_the_pieces_that_comfyuis_block_makes(monkeypatch, chunk, sizes):
    seen = []

    def mlp(rows):
        seen.append(rows.shape[0])
        return rows

    record = _stand_in_run(monkeypatch, chunk=chunk, mlp=mlp, world=2)
    assert seen == sizes
    assert record["all_equal"] and record["mlp_chunk_rows"] == chunk


def test_a_verdict_needs_a_comparison():
    """The verdict helper itself: no compared call is never "all equal"."""
    tool = _tool()
    assert tool.all_equal([]) is False
    assert tool.all_equal([{"call": "self_check_row_dependent", "equal": False}]) is False
    assert tool.all_equal([{"call": "mlp", "equal": True},
                           {"call": "self_check_row_dependent", "equal": False}]) is True
    assert tool.all_equal([{"call": "mlp", "equal": True}, {"call": "mlp", "equal": False}]) is False
    with pytest.raises(ValueError, match="at least 1"):
        tool._shards(23, 0)
    with pytest.raises(ValueError, match="at least 1"):
        tool._shards(23, -1)
    assert tool._shards(23, 2) == [(0, 12), (12, 23)]


@pytest.mark.parametrize(("rows", "world"), [(23, 13), (3, 7), (23, 2), (8, 4), (7, 3), (1, 1)])
def test_shards_cover_real_rows_exactly_once_even_with_fully_padded_ranks(rows, world):
    shards = _tool()._shards(rows, world)
    width = (rows + world - 1) // world
    assert len(shards) == world
    assert [row for start, stop in shards for row in range(start, stop)] == list(range(rows))
    for rank, (start, stop) in enumerate(shards):
        assert 0 <= start <= stop <= rows
        assert 0 <= stop - start <= width
        if rank * width >= rows:
            assert (start, stop) == (rows, rows)
        else:
            assert start == rank * width
            assert stop == min(start + width, rows)


def _record(diff, equal):
    rows = [{"call": name, "rank": rank, "real_rows": 12, "equal": equal, "max_abs_diff": diff}
            for name in REAL_CALLS for rank in (0, 1)]
    control = {"call": "self_check_row_dependent", "rank": 0, "real_rows": 12, "equal": False,
               "max_abs_diff": 0.5}
    return {"calls": [*rows, control]}


def test_the_x86_bound_admits_rounding_and_refuses_a_real_error(monkeypatch):
    """The off-aarch64 branch, forced: float rounding passes, a 1e-3 error fails, and the
    negative control never decides the verdict."""
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "EXACT", False)
    assert _equal_or_close(_record(1e-6, False))
    assert not _equal_or_close(_record(1e-3, False))
    monkeypatch.setattr(module, "EXACT", True)
    assert _equal_or_close(_record(0.0, True))
    assert not _equal_or_close(_record(1e-6, False))
