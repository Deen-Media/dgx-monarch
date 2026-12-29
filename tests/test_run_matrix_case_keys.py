"""Every key a matrix case sets either reaches the render or stops the case.

A case's settings land in its row as the requested cell, so a LoRA stack the
runner never loaded, or an Init widget it never passed, read as if they had
run. These tests drive run_case on CPU with stand-ins for the mesh, the
loaders, the encoder and the sampler, and main up to the first render.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import cfg_pair
from dgx_monarch.nodes import common, loaders, samplers
from dgx_monarch.telemetry import render_progress

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmark"))

SPEC = importlib.util.spec_from_file_location(
    "dgxm_benchmark_matrix_case_keys", REPO / "benchmark" / "run_matrix.py")
assert SPEC and SPEC.loader
run_matrix = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_matrix)

CASE = {
    "name": "styled", "unet": "base.safetensors", "te": {"name": "te.safetensors", "type": "x"},
    "topology": "uly2", "width": 16, "height": 16, "steps": 2, "cfg": 1.0,
    "sampler": "euler", "scheduler": "simple", "seed": 1, "repeats": 1,
    "prompt": "p", "negative": "",
}


@pytest.fixture
def fakes(monkeypatch):
    seen = {"lora_calls": [], "sampled_with": None, "init_options": None}
    mesh = SimpleNamespace(world=2, attention="TORCH_FLASH", worker_args={},
                           handle=SimpleNamespace(active_worker_args={"x": 1}))

    def init_tracked_mesh(settings, handles):
        seen["init_options"] = run_matrix._init_options(settings)
        return mesh

    class Lora:
        def load_lora(self, model, lora_name, strength_model, unique_id=None):
            seen["lora_calls"].append((lora_name, strength_model))
            return (SimpleNamespace(tag=f"{model.tag}+{lora_name}"),)

    class KSampler:
        def sample(self, model, *args, **kwargs):
            seen["sampled_with"] = model.tag
            return ({"samples": torch.zeros(1, 4, 2, 2)},)

    topology = SimpleNamespace(describe=lambda: "uly2", ulysses=2, ring=1, cfg=1, dp=1,
                               fsdp=False, world=2)
    monkeypatch.setattr(run_matrix, "_init_tracked_mesh", init_tracked_mesh)
    monkeypatch.setattr(run_matrix, "encode_prompts", lambda *a, **k: ("pos", "neg"))
    monkeypatch.setattr(loaders.DGXMonarchUNETLoader, "load",
                        lambda self, mesh, unet, dtype: (SimpleNamespace(tag="base"),))
    monkeypatch.setattr(loaders, "DGXMonarchLoraLoader", Lora)
    monkeypatch.setattr(samplers, "DGXMonarchKSampler", KSampler)
    monkeypatch.setattr(common, "resolve_topology", lambda *a, **k: (topology, False, "fake"))
    monkeypatch.setattr(cfg_pair, "text_rows_differ", lambda *a: False)
    monkeypatch.setattr(render_progress, "snapshot", lambda: {})
    return seen


def test_a_declared_lora_stack_reaches_the_sampler_in_order(fakes):
    case = dict(CASE, loras=[{"name": "style.safetensors", "strength": 0.7},
                             "detail.safetensors",
                             {"name": "off.safetensors", "strength": 0}])
    row = run_matrix.run_case(case, {}, {}, [])
    assert fakes["lora_calls"] == [("style.safetensors", 0.7), ("detail.safetensors", 1.0),
                                   ("off.safetensors", 0.0)]
    assert fakes["sampled_with"] == "base+style.safetensors+detail.safetensors+off.safetensors"
    # The loader applies nothing at strength 0, so the row lists what changed the model.
    assert row["loras_applied"] == [{"name": "style.safetensors", "strength": 0.7},
                                    {"name": "detail.safetensors", "strength": 1.0}]


def test_a_case_without_loras_loads_none_and_adds_no_field(fakes):
    row = run_matrix.run_case(dict(CASE), {}, {}, [])
    assert fakes["lora_calls"] == [] and fakes["sampled_with"] == "base"
    assert "loras_applied" not in row


@pytest.mark.parametrize("loras", [
    "style.safetensors",
    [{"strength": 0.5}],
    [{"name": "", "strength": 0.5}],
    [{"name": "a.safetensors", "strength": True}],
    [{"name": "a.safetensors", "strength": math.nan}],
    [{"name": "a.safetensors", "strength": 101}],
    [{"name": "a.safetensors", "weight": 0.5}],
    [7],
])
def test_a_lora_entry_the_loader_cannot_take_is_refused(fakes, loras):
    with pytest.raises(ValueError):
        run_matrix.run_case(dict(CASE, loras=loras), {}, {}, [])
    assert fakes["lora_calls"] == [] and fakes["sampled_with"] is None


def test_every_init_widget_a_case_sets_reaches_init(fakes):
    case = dict(CASE, attention="SAGE_AUTO", comfy_managed="on", compile_dit=True,
                reserve_vram_gb=4, swap_verify=-1, family_adapter="auto")
    run_matrix.run_case(case, {}, {}, [])
    assert fakes["init_options"] == {
        "auto_gate": "first_use", "lora_low_rss": "auto", "slab_weights": "auto",
        "attention": "SAGE_AUTO", "comfy_managed": "on", "compile_dit": True,
        "reserve_vram_gb": 4.0, "swap_verify": -1, "family_adapter": "auto",
    }


@pytest.mark.parametrize(("field", "value", "message"), [
    ("attention", "NOPE", "attention must be one of: "),
    ("compile_dit", "yes", "compile_dit must be true or false"),
    ("reserve_vram_gb", -1.0, "reserve_vram_gb must be a number from 0.0 through 64.0"),
    ("reserve_vram_gb", math.inf, "reserve_vram_gb must be a number from 0.0 through 64.0"),
    ("reserve_vram_gb", True, "reserve_vram_gb must be a number from 0.0 through 64.0"),
    ("swap_verify", 1.5, "swap_verify must be an integer from -1 through 64"),
    ("gpus_per_host", 65, "gpus_per_host must be an integer from 0 through 64"),
])
def test_an_init_value_the_widget_would_not_take_is_refused(field, value, message):
    with pytest.raises(ValueError) as caught:
        run_matrix._init_options({field: value})
    assert str(caught.value).startswith(message)


def test_the_tracked_mesh_and_init_read_one_gpus_per_host():
    calls = []

    class Init:
        def init(self, **kwargs):
            calls.append(("init", kwargs))
            return (SimpleNamespace(handle=handle),)

    handle = object()
    run_matrix._init_tracked_mesh(
        {"topology": "uly2", "mode": "local", "gpus_per_host": 2}, [],
        get_mesh_fn=lambda **kwargs: calls.append(("get_mesh", kwargs)) or handle,
        init_node=Init())
    assert calls[0] == ("get_mesh", {"config_path": "", "mode": "local", "gpus_per_host": 2})
    assert calls[1][1]["gpus_per_host"] == 2


@pytest.mark.parametrize("key", ["attnetion", "lora", "config_path", "clip_skip"])
def test_a_key_run_matrix_does_not_apply_stops_the_case(fakes, key):
    with pytest.raises(ValueError) as caught:
        run_matrix.run_case(dict(CASE, **{key: "x"}), {}, {}, [])
    assert key in str(caught.value)
    assert fakes["sampled_with"] is None


def test_the_recorded_only_vae_key_does_not_stop_a_case(fakes):
    row = run_matrix.run_case(dict(CASE, vae="flux2-vae.safetensors"), {}, {}, [])
    assert row["status"] == "ok"


# What a case needs before it can render, so that a refusal below has one cause.
_CELL = ('unet = "u.safetensors"\nte = { name = "t.safetensors", type = "krea2" }\nprompt = "p"\n'
         'negative = ""\ntopology = "uly2"\nwidth = 64\nheight = 64\nsteps = 1\ncfg = 1.0\nseed = 1\n'
         'repeats = 1\nsampler = "euler"\nscheduler = "simple"\n')


def _main(monkeypatch, tmp_path, cases: str, *more: str) -> tuple[int, list]:
    matrix = tmp_path / "matrix.toml"
    matrix.write_text(cases.replace("[[case]]\n", "[[case]]\n" + _CELL))
    ran = []
    monkeypatch.setattr(run_matrix, "CLI_ARGS", ["--matrix", str(matrix),
                                                 "--out", str(tmp_path / "out.json"), *more])
    monkeypatch.setattr(sys, "argv", ["run_matrix.py"])
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(run_matrix, "run_case", lambda *a, **k: ran.append(a) or {})

    def no_tool(*_args, **_kwargs):
        raise AssertionError("main went past its case checks to the git and GPU queries")

    monkeypatch.setattr(run_matrix.subprocess, "run", no_tool)
    monkeypatch.setattr(run_matrix, "_gpu_hardware", no_tool)
    return run_matrix.main(), ran


@pytest.mark.parametrize("name", ["../../escaped", "flux/dev", "a\\\\b", "", ".", ".."])
def test_main_refuses_a_case_name_that_is_not_one_file_name_before_any_case_runs(
        monkeypatch, tmp_path, capsys, name):
    code, ran = _main(monkeypatch, tmp_path,
                      f'[[case]]\nname = "ok"\n\n[[case]]\nname = "{name}"\n')
    assert code == 2 and ran == []
    assert "name" in capsys.readouterr().err
    assert not (tmp_path / "out.json").exists()


def test_main_refuses_an_unapplied_key_before_any_case_runs(monkeypatch, tmp_path, capsys):
    code, ran = _main(monkeypatch, tmp_path,
                      '[defaults]\nattnetion = "SAGE_AUTO"\n\n[[case]]\nname = "a"\n')
    assert code == 2 and ran == []
    assert "attnetion" in capsys.readouterr().err


@pytest.mark.parametrize("second", [
    'attention = "NOPE"', "reserve_vram_gb = -3", 'loras = "style.safetensors"',
    'loras = [{ name = "a.safetensors", weight = 0.5 }]', 'sampling_path = "other"',
    "model_sampling_sd3_shift = -1", 'model_sampling_discrete = { sampling = "v_prediction" }',
    'model_sampling_discrete = { sampling = "flow", zsnr = true }',
    'model_sampling_discrete = { sampling = "v_prediction", zsnr = true }\nmodel_sampling_sd3_shift = 3.0',
    'slg_single_layers = 22', "latent_channels = 0", "latent_downscale = 1.5", "latent_t = -1",
])
def test_main_refuses_a_value_a_later_case_cannot_render_before_any_case_runs(
        monkeypatch, tmp_path, capsys, second):
    code, ran = _main(monkeypatch, tmp_path,
                      f'[[case]]\nname = "a"\n\n[[case]]\nname = "b"\n{second}\n')
    assert code == 2 and ran == []
    assert "'b'" in capsys.readouterr().err


@pytest.mark.parametrize("table, keys", [
    ("[defaults]", 'mode = "local"'), ("[defaults]", 'config = "/elsewhere/cluster.toml"'),
    ('[[case]]\nname = "b"', 'mode = "local"'),
    ('[[case]]\nname = "b"', 'config = "/elsewhere/cluster.toml"'),
])
def test_main_refuses_mode_or_config_in_the_matrix_file_before_any_case_runs(
        monkeypatch, tmp_path, capsys, table, keys):
    """--mode and --config come from the command line; a matrix file that sets either would
    have its value replaced unseen, so it stops the matrix instead."""
    code, ran = _main(monkeypatch, tmp_path, f'{table}\n{keys}\n\n[[case]]\nname = "a"\n')
    assert code == 2 and ran == []
    err = capsys.readouterr().err
    assert keys.split(" = ")[0] in err and "--mode / --config" in err
    assert not (tmp_path / "out.json").exists()


def _flux2_route(monkeypatch) -> None:
    """Stand-ins for the ComfyUI nodes and the guider the flux2 route builds its sampler from."""
    import types

    def stub(name: str, **members) -> None:
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**members))

    stub("node_helpers", conditioning_set_values=lambda conditioning, values: conditioning)
    stub("comfy_extras")
    stub("comfy_extras.nodes_custom_sampler",
         RandomNoise=types.SimpleNamespace(execute=lambda noise_seed: ("noise",)),
         KSamplerSelect=types.SimpleNamespace(execute=lambda sampler_name: ("sampler",)))
    stub("comfy_extras.nodes_flux",
         Flux2Scheduler=types.SimpleNamespace(execute=lambda steps, width, height: ("sigmas",)))
    from dgx_monarch.nodes import guiders
    monkeypatch.setattr(guiders.DGXMonarchBasicGuider, "get_guider",
                        lambda self, model, conditioning: ("guider",))
    monkeypatch.setattr(samplers.DGXMonarchSamplerCustom, "sample",
                        lambda self, *args: ({"samples": torch.zeros(1, 4, 2, 2)},
                                             {"samples": torch.zeros(1, 4, 2, 2)}))


@pytest.mark.parametrize("route, keys, unused", [
    ("flux2", {"cfg": 3.5, "scheduler": "beta", "negative": "blurry"},
     ["cfg", "negative", "scheduler"]),
    ("ksampler", {"guidance": 4.0}, ["guidance"]),
])
def test_a_key_the_route_does_not_read_is_named_beside_the_settings(fakes, monkeypatch, route,
                                                                     keys, unused):
    # A [defaults] block can serve both routes, so a route's unread keys stay
    # in the row's settings, named under settings_not_applied.
    _flux2_route(monkeypatch)
    row = run_matrix.run_case(dict(CASE, sampling_path=route, **keys), {}, {}, [])
    assert row["settings_not_applied"] == unused


def _encodes(monkeypatch) -> list[tuple]:
    """Record what run_case hands the text encoder."""
    encoded: list[tuple] = []

    def encode_prompts(te, prompt, negative, *, encode_negative=True):
        encoded.append((prompt, negative, encode_negative))
        return "pos", "neg" if encode_negative else None

    monkeypatch.setattr(run_matrix, "encode_prompts", encode_prompts)
    return encoded


@pytest.mark.parametrize("negative", [None, "blurry"])
def test_a_flux2_case_needs_no_negative_and_encodes_none(fakes, monkeypatch, negative):
    """The flux2 route has no negative pass: a case may leave the key out, and one that
    sets it has it named as not applied; neither reaches the encoder."""
    _flux2_route(monkeypatch)
    encoded = _encodes(monkeypatch)
    case = {key: value for key, value in CASE.items() if key != "negative"}
    if negative is not None:
        case["negative"] = negative
    row = run_matrix.run_case(dict(case, sampling_path="flux2"), {}, {}, [])
    assert row["status"] == "ok"
    assert encoded == [("p", "", False)]


def test_a_ksampler_case_encodes_its_negative_and_cannot_leave_it_out(fakes, monkeypatch):
    encoded = _encodes(monkeypatch)
    row = run_matrix.run_case(dict(CASE, negative="blurry"), {}, {}, [])
    assert row["status"] == "ok" and encoded == [("p", "blurry", True)]
    without = {key: value for key, value in CASE.items() if key != "negative"}
    with pytest.raises(KeyError, match="negative"):
        run_matrix.run_case(without, {}, {}, [])


def test_a_case_whose_route_reads_every_key_it_sets_adds_no_field(fakes):
    case = {key: value for key, value in CASE.items() if key != "guidance"}
    assert "settings_not_applied" not in run_matrix.run_case(case, {}, {}, [])


def test_the_sidecar_writer_refuses_a_name_outside_its_directory(tmp_path):
    keep = tmp_path / "out" / "keep"
    with pytest.raises(ValueError):
        run_matrix._save_latent_npy({"c": {"name": "../../escaped", "latent": torch.zeros(2)}},
                                    str(keep))
    assert not (tmp_path / "escaped_latent.npy").exists()


@pytest.mark.parametrize("umask, mode", [(0o022, 0o644), (0o002, 0o664), (0o077, 0o600)])
def test_the_sidecar_replaces_a_link_at_its_name_and_takes_the_umasks_mode(tmp_path, umask, mode):
    """A link at the sidecar's name is replaced, not written through; no temp file stays; and
    the file has the mode a plain open gives under the caller's umask."""
    import os

    import numpy as np

    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"original")
    keep = tmp_path / "latents"
    keep.mkdir(mode=0o755)
    (keep / "case1_latent.npy").symlink_to(outside)
    old = os.umask(umask)
    try:
        run_matrix._save_latent_npy({"case1": {"name": "case1", "latent": torch.ones(1, 2, 2)}},
                                    str(keep))
    finally:
        os.umask(old)
    sidecar = keep / "case1_latent.npy"
    assert outside.read_bytes() == b"original" and not sidecar.is_symlink()
    assert sorted(path.name for path in keep.iterdir()) == ["case1_latent.npy"]
    assert np.load(sidecar).tolist() == [[[1.0, 1.0], [1.0, 1.0]]]
    assert sidecar.stat().st_mode & 0o777 == mode


def test_the_sidecars_temp_file_is_new_each_time_and_made_exclusively(tmp_path, monkeypatch):
    import os

    opened: list[tuple[str, int]] = []
    real = os.open

    def spy(path, flags, mode=0o777, **kwargs):
        opened.append((os.path.basename(str(path)), flags))
        return real(path, flags, mode, **kwargs)

    monkeypatch.setattr(run_matrix.os, "open", spy)
    for _ in range(2):
        run_matrix._save_latent_npy({"case1": {"name": "case1", "latent": torch.zeros(2)}},
                                    str(tmp_path))
    temps = [(name, flags) for name, flags in opened if name.endswith(".tmp")]
    assert len({name for name, _flags in temps}) == 2
    assert all(flags & os.O_EXCL and flags & os.O_NOFOLLOW for _name, flags in temps)


def test_a_sidecar_write_that_fails_leaves_no_temp_file(tmp_path, monkeypatch):
    def no_rename(*_args, **_kwargs):
        raise OSError("the rename failed")

    monkeypatch.setattr(run_matrix.os, "replace", no_rename)
    with pytest.raises(OSError):
        run_matrix._save_latent_npy({"case1": {"name": "case1", "latent": torch.zeros(2)}},
                                    str(tmp_path))
    assert list(tmp_path.iterdir()) == []


MATRICES = sorted([*(REPO / "benchmark").glob("*.toml"),
                   *(REPO / "benchmark" / "reports").glob("*.toml")])


@pytest.mark.parametrize("path", MATRICES, ids=lambda path: path.name)
def test_every_committed_matrix_passes_the_case_checks(path):
    doc = tomllib.loads(path.read_text(encoding="utf-8"))
    defaults = {**doc.get("defaults", {}), "config": "", "mode": "cluster"}
    assert run_matrix._matrix_problems(doc.get("case", []), defaults) == []


@pytest.mark.parametrize(("option", "place"), [
    ("--out", "absent/out.json"),  # its folder is not there
    ("--out", "folder"),
    ("--keep-latent-npy", "plain.txt/latents"),  # a file stands where a folder must
])
def test_main_refuses_a_destination_it_cannot_write_before_any_case_runs(
        monkeypatch, tmp_path, capsys, option, place):
    # The rows and latents are held until the last render ends, so a path that
    # cannot be written used to cost every one of them.
    (tmp_path / "folder").mkdir()
    (tmp_path / "plain.txt").write_text("")
    code, ran = _main(monkeypatch, tmp_path, '[[case]]\nname = "a"\n',
                      option, str(tmp_path / place))
    assert code == 2 and ran == []
    err = capsys.readouterr().err
    assert option in err and str(tmp_path / place) in err


@pytest.mark.parametrize("latents", ["run", "run/latents"])
def test_a_report_may_go_where_the_latents_make_the_folder(monkeypatch, tmp_path, latents):
    # The report is written after the latents, so their folder may be the one,
    # or may lie in the one, that the report goes to.
    out = tmp_path / "run" / "out.json"
    code = _finish(monkeypatch, tmp_path, "--out", str(out),
                   "--keep-latent-npy", str(tmp_path / latents))
    assert code == 0
    assert json.loads(out.read_text())["results"][0]["name"] == "a"
    assert (tmp_path / latents / "a_latent.npy").is_file()


def test_the_destination_check_leaves_no_file_and_changes_none(tmp_path):
    held, new, latents = tmp_path / "held.json", tmp_path / "new.json", tmp_path / "latents"
    held.write_text("an earlier report")
    assert run_matrix._destination_problems(str(held), "") == []
    assert run_matrix._destination_problems(str(new), str(latents)) == []
    assert held.read_text() == "an earlier report" and not new.exists()
    assert list(latents.iterdir()) == []


def test_a_latent_that_cannot_be_saved_does_not_cost_the_report(monkeypatch, tmp_path, capsys):
    def full(results, keep_dir):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(run_matrix, "_save_latent_npy", full)
    code = _finish(monkeypatch, tmp_path, "--keep-latent-npy", str(tmp_path / "latents"))
    assert code == 1 and "No space left on device" in capsys.readouterr().err
    (row,) = json.loads((tmp_path / "out.json").read_text())["results"]
    assert row["name"] == "a" and row["status"] == "ok"


def _finish(monkeypatch, tmp_path, *more: str) -> int:
    """One rendered case through main to its written report, with every machine query answered here."""
    matrix = tmp_path / "matrix.toml"
    matrix.write_text(f'[[case]]\nname = "a"\n{_CELL}')
    monkeypatch.setattr(run_matrix, "CLI_ARGS", ["--matrix", str(matrix),
                                                 "--out", str(tmp_path / "out.json"), *more])
    monkeypatch.setattr(sys, "argv", ["run_matrix.py"])
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(run_matrix, "run_case", lambda *a, **k: {
        "name": "a", "status": "ok", "latent": torch.zeros(1, 4, 2, 2)})
    monkeypatch.setattr(run_matrix, "_git_provenance", lambda path: {"commit": "0" * 40})
    monkeypatch.setattr(run_matrix, "_gpu_hardware", lambda: [])
    monkeypatch.setattr(run_matrix, "_is_gitignored", lambda path: True)
    monkeypatch.setattr(run_matrix, "_case_artifact_provenance", lambda cases, defaults: {})
    return run_matrix.main()
