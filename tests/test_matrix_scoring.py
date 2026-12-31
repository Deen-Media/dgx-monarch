"""What the matrix runner scores, and in which form (pure CPU math).

The gate itself lives in benchmark/gates.py and is covered in test_gates.py.
This file covers the runner's own scorer: which cell it reads, what it does
when that cell is missing, and the order in which run_case reduces a returned
cond/uncond pair. run_case needs comfy and a live mesh, so the order is read
from the source rather than run. The sampler-return tests at the end run
run_case on CPU with stand-ins for everything but the sampler's return value.
"""
from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

from dgx_monarch.accuracy_waiver import STAMPED_RESULT_KEY
from dgx_monarch.attention_pins import RECORD_FIELDS
from dgx_monarch.nodes import common, guiders, loaders, samplers
from dgx_monarch.telemetry import render_progress

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmark"))

SPEC = importlib.util.spec_from_file_location(
    "dgxm_benchmark_matrix_scoring", REPO / "benchmark" / "run_matrix.py"
)
assert SPEC and SPEC.loader
run_matrix = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_matrix)


def _reference_row(latent: torch.Tensor) -> dict:
    return {"name": "ref", "status": "ok", "latent": latent}


def test_the_gate_reads_batch_row_zero_of_both_sides():
    torch.manual_seed(0)
    row_zero = torch.randn(1, 4, 16, 16)
    # A dp2 reference renders batch 2 and row 1 is another rank's own sample.
    reference = torch.cat([row_zero, torch.randn(1, 4, 16, 16)])
    candidate = row_zero + 1e-3 * torch.randn_like(row_zero)
    gate = run_matrix._fidelity_gate(
        candidate, {"reference": "ref", "steps": 1}, {"ref": _reference_row(reference)})
    assert gate["pass"], gate["detail"]
    assert gate["reference"] == "ref" and "nrms" in gate["detail"]


def test_the_gate_fails_a_candidate_that_missed_the_floor():
    torch.manual_seed(0)
    reference = torch.randn(1, 4, 16, 16)
    gate = run_matrix._fidelity_gate(
        torch.randn_like(reference), {"reference": "ref", "steps": 1},
        {"ref": _reference_row(reference)})
    assert not gate["pass"]


def test_the_gate_fails_a_reference_no_cell_rendered():
    gate = run_matrix._fidelity_gate(
        torch.zeros(1, 4, 8, 8), {"reference": "absent", "steps": 1}, {})
    assert not gate["pass"] and "not found" in gate["detail"]


def test_the_gate_fails_a_reference_cell_that_produced_no_latent():
    gate = run_matrix._fidelity_gate(
        torch.zeros(1, 4, 8, 8), {"reference": "ref", "steps": 1},
        {"ref": {"name": "ref", "status": "N/A"}})
    assert not gate["pass"] and "N/A" in gate["detail"]


def test_the_gate_takes_the_strict_math_bar_above_one_step():
    reference = torch.zeros(1, 4, 8, 8)
    gate = run_matrix._fidelity_gate(
        reference + 1.0, {"reference": "ref", "steps": 4},
        {"ref": _reference_row(reference)})
    assert not gate["pass"] and "max|diff|" in gate["detail"]


def _run_case_body() -> list[ast.stmt]:
    source = (REPO / "benchmark" / "run_matrix.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    return next(
        node.body for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_case"
    )


def _first_call_line(body: list[ast.stmt], name: str) -> int:
    lines = [
        node.lineno
        for statement in body
        for node in ast.walk(statement)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
    ]
    assert lines, f"run_case never calls {name}"
    return min(lines)


@pytest.mark.parametrize("reader", ("_latent_statistics", "_latent_sha256"))
def test_run_case_reduces_a_cfg_pair_before_it_attests_the_latent(reader: str):
    # Every reader of the sample latent must see one form, the form the row
    # names, so a cfg pair cannot reach the statistics or the hash unreduced.
    body = _run_case_body()
    assert _first_call_line(body, "scored_latent") < _first_call_line(body, reader)


def _prompt(rows: int = 512, **extras) -> list:
    return [[torch.zeros(1, rows, 8), extras]]


# At four Sparks auto takes uly4 for a render whose rows it can count, and 1448
# square (91 x 91 = 8281 image rows, which four ranks pad) is no different from
# 1024 square. Heads that do not split four ways keep the ring.
_FOUR_SPARKS = {"world": 4, "family": "flux", "quant": "bf16", "cfg": 1.0,
                "sampler": "euler", "pair": (_prompt(), _prompt())}
_LAYOUTS = {
    f"{route}-{side}-{heads}-heads": {**_FOUR_SPARKS, "sampling_path": route, "side": side,
                                      "heads": heads, "layout": layout}
    for route in ("ksampler", "flux2")
    for side, heads, layout in ((1448, 24, "uly4"), (1024, 24, "uly4"), (1024, 18, "uly2+ring2"))}
# At two Sparks each of the other tags decides alone between cfg2 and uly2.
_TWO_SPARKS = {**_FOUR_SPARKS, "world": 2, "sampling_path": "ksampler"}
_LAYOUTS.update({
    # Two calls at CFG 1 only because the sampler keeps the unconditional pass,
    # and a cfg2 row proven only for prompts of different text rows.
    "cfg-pp-unequal-pair": {**_TWO_SPARKS, "family": "krea2", "side": 1536,
                            "sampler": "euler_cfg_pp", "pair": (_prompt(40), _prompt(60)),
                            "layout": "cfg2"},
    "views": {**_TWO_SPARKS, "family": "longcat", "side": 1024, "cfg": 4.0,
              "pair": (_prompt(view_grid=(2, 2)), _prompt()), "layout": "uly2"},
    # Qwen-Image's sharded forward refuses a text mask, which cfg2 runs.
    "refused-split": {**_TWO_SPARKS, "family": "qwen_image", "quant": "fp8", "side": 1328,
                      "cfg": 4.0, "layout": "cfg2",
                      "pair": (_prompt(attention_mask=torch.tensor([[1] * 511 + [0]])),
                               _prompt())},
})


@pytest.mark.parametrize("scene", _LAYOUTS.values(), ids=_LAYOUTS)
def test_a_row_names_the_topology_the_sampler_node_submits(monkeypatch, tmp_path, scene):
    # The sampler node reads the sampler and the conditionings and tags the
    # latent with what auto needs of them. The row must name the layout of the
    # latent the real node submitted.
    from dgx_monarch import family_select, render_memory_price
    from dgx_monarch.adapters import stream_rows
    from dgx_monarch.nodes import auto_streams

    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"")
    monkeypatch.setitem(sys.modules, "folder_paths", types.SimpleNamespace(
        get_full_path=lambda _kind, _name: str(checkpoint)))
    monkeypatch.setattr(common, "sniff_checkpoint_for_topology", lambda _path: (
        scene["family"], scene["quant"]))
    monkeypatch.setattr(common, "file_tags", lambda *_args: {})
    monkeypatch.setattr(render_memory_price, "detect_comfy_model_config", lambda _path:
                        types.SimpleNamespace(latent_format=types.SimpleNamespace(
                            latent_channels=16, spacial_downscale_ratio=8, latent_dimensions=2,
                            temporal_downscale_ratio=1)))
    monkeypatch.setattr(stream_rows, "unet_config", lambda _path: {"patch_size": 2})
    monkeypatch.setattr(auto_streams, "header_heads", lambda _path: (scene.get("heads", 24),))
    handle = types.SimpleNamespace(world=scene["world"],
                                   active_worker_args={"attention": "TORCH_FLASH"})
    mesh = common.MeshSpec(handle=handle, topology_preset="auto", attention="TORCH_FLASH",
                           sync_ulysses=True,
                           worker_args={family_select.WORKER_ARG_KEY: scene["family"]})
    model = common.ModelSpec(mesh=mesh, unet_name="model.safetensors", options={})
    submitted: list[tuple] = []

    def run_render(model, request, latent, *, cfg_value, steps_hint):
        submitted.append((model, latent, cfg_value))
        return {"samples": _RENDERED.clone()}

    def stub(name: str, **members) -> None:
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**members))

    stub("node_helpers", conditioning_set_values=lambda conditioning, values: [
        [rows, {**extras, **values}] for rows, extras in conditioning])
    stub("comfy_extras")
    stub("comfy_extras.nodes_custom_sampler",
         RandomNoise=types.SimpleNamespace(execute=lambda noise_seed: (
             types.SimpleNamespace(seed=noise_seed),)),
         KSamplerSelect=types.SimpleNamespace(execute=lambda sampler_name: ("sampler",)))
    stub("comfy_extras.nodes_flux", Flux2Scheduler=types.SimpleNamespace(
        execute=lambda steps, width, height: (torch.linspace(1.0, 0.0, steps + 1),)))
    monkeypatch.setattr(samplers, "run_render", run_render)
    monkeypatch.setattr(samplers, "custom_sampler_for_wire", lambda sampler: sampler)
    monkeypatch.setattr(samplers, "_canonical_noise_for_wire", lambda noise: noise)
    monkeypatch.setattr(loaders.DGXMonarchUNETLoader, "load", lambda *_args: (model,))
    monkeypatch.setattr(render_progress, "snapshot", lambda: {})
    monkeypatch.setattr(run_matrix, "_init_tracked_mesh", lambda settings, handles: mesh)
    monkeypatch.setattr(run_matrix, "encode_prompts",
                        lambda te, prompt, negative, encode_negative=True: scene["pair"])
    row = run_matrix.run_case({
        "name": "cell", "topology": "auto", "sampling_path": scene["sampling_path"],
        "unet": "model.safetensors", "te": {"name": "te.safetensors", "type": "flux"},
        "prompt": "p", "seed": 1, "steps": 2, "cfg": scene["cfg"], "sampler": scene["sampler"],
        "scheduler": "simple", "width": scene["side"], "height": scene["side"], "repeats": 1,
        "negative": "",
    }, {}, {}, mesh_handles=[])
    ((sent_model, latent, cfg_value),) = submitted
    rendered, _sage, _reason = common._resolve_topology_for_latent(sent_model, latent, cfg_value)
    assert rendered.describe() == scene["layout"]
    assert row["effective_topology"]["name"] == scene["layout"]


# A plain sampler return leaves the row with exactly these fields; a render
# under an accuracy waiver adds `waiver_runs` and changes nothing else.
_ROW_FIELDS = {
    "name", "topology", "world_size", "median_s", "times_s", "latent_form",
    "latent_stats", "latent_sha256", "settings", "effective_topology",
    "effective_worker_args", *RECORD_FIELDS, "status", "latent",
}
_RENDERED = torch.arange(16, dtype=torch.float32).reshape(1, 4, 2, 2)


def _render_output(run_id: str | None) -> dict:
    output = {"samples": _RENDERED.clone()}
    if run_id is not None:
        output[STAMPED_RESULT_KEY] = [{"run_id": run_id, "guard": "sol_attn"}]
    return output


def _run_case_with_sampler(monkeypatch, sampling_path: str, run_ids: list[str | None]) -> dict:
    """Run one two-repeat case whose sampler node returns what samplers.py returns.

    Each repeat's return is built by the real ``_sampler_result``: the plain
    output tuple without a stamp, the ``{"ui": ..., "result": ...}`` dict with
    one. Everything else run_case touches is a CPU stand-in.
    """
    returns = iter(run_ids)

    def ksampler(self, model, seed, steps, cfg, sampler_name, scheduler,
                 positive, negative, latent_image, denoise=1.0):
        return samplers._sampler_result(_render_output(next(returns)))

    def sampler_custom(self, noise, guider, sampler, sigmas, latent_image):
        return samplers._sampler_result(_render_output(next(returns)), {"samples": _RENDERED.clone()})

    def stub(name: str, **members) -> None:
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**members))

    stub("node_helpers", conditioning_set_values=lambda conditioning, values: conditioning)
    stub("comfy_extras")
    stub("comfy_extras.nodes_custom_sampler",
         RandomNoise=types.SimpleNamespace(execute=lambda noise_seed: ("noise",)),
         KSamplerSelect=types.SimpleNamespace(execute=lambda sampler_name: ("sampler",)))
    stub("comfy_extras.nodes_flux",
         Flux2Scheduler=types.SimpleNamespace(execute=lambda steps, width, height: ("sigmas",)))
    monkeypatch.setattr(samplers.DGXMonarchKSampler, "sample", ksampler)
    monkeypatch.setattr(samplers.DGXMonarchSamplerCustom, "sample", sampler_custom)
    monkeypatch.setattr(guiders.DGXMonarchBasicGuider, "get_guider",
                        lambda self, model, conditioning: ("guider",))
    monkeypatch.setattr(loaders.DGXMonarchUNETLoader, "load",
                        lambda self, mesh, unet, weight_dtype: ("model",))
    topology = types.SimpleNamespace(
        describe=lambda: "single", ulysses=1, ring=1, cfg=1, dp=1, fsdp=False, world=1)
    monkeypatch.setattr(common, "resolve_topology",
                        lambda *args, **kwargs: (topology, False, "fake"))
    monkeypatch.setattr(render_progress, "snapshot", lambda: {})
    mesh = types.SimpleNamespace(
        world=1, attention="TORCH", worker_args={},
        handle=types.SimpleNamespace(active_worker_args={"attention": "TORCH"}))
    monkeypatch.setattr(run_matrix, "_init_tracked_mesh", lambda settings, handles: mesh)
    monkeypatch.setattr(run_matrix, "encode_prompts",
                        lambda te, prompt, negative, encode_negative=True: ("pos", "neg"))
    case = {
        "name": "cell", "topology": "single", "sampling_path": sampling_path,
        "unet": "model.safetensors", "te": {"name": "te.safetensors", "type": "flux"},
        "prompt": "p", "negative": "", "seed": 1, "steps": 2, "cfg": 1.0,
        "sampler": "euler", "scheduler": "simple", "width": 16, "height": 16,
        "repeats": len(run_ids),
    }
    row = run_matrix.run_case(case, {}, {}, mesh_handles=[])
    assert next(returns, None) is None, "every repeat reached the sampler"
    return row


@pytest.mark.parametrize("sampling_path", ("ksampler", "flux2"))
def test_run_case_records_a_waiver_stamped_render_and_its_latent(monkeypatch, sampling_path):
    # A render under an accuracy waiver returns the UI-bearing dict. The row
    # keeps the latent and names every repeat's dispatch id, so a waived render
    # is never read as exact output.
    row = _run_case_with_sampler(monkeypatch, sampling_path, ["run-b", "run-a"])
    assert row["status"] == "ok"
    assert torch.equal(row["latent"], _RENDERED)
    assert row["latent_sha256"] == run_matrix._latent_sha256(_RENDERED)
    assert row["waiver_runs"] == ["run-a", "run-b"]
    assert set(row) == _ROW_FIELDS | {"waiver_runs"} | _route_fields(sampling_path)


def _route_fields(sampling_path: str) -> set[str]:
    # The case sets cfg, scheduler and negative, which the flux2 route does not
    # read; the row names them beside its settings.
    return {"settings_not_applied"} if sampling_path == "flux2" else set()


@pytest.mark.parametrize("sampling_path", ("ksampler", "flux2"))
def test_run_case_keeps_the_plain_tuple_row_unchanged(monkeypatch, sampling_path):
    row = _run_case_with_sampler(monkeypatch, sampling_path, [None, None])
    assert row["status"] == "ok"
    assert torch.equal(row["latent"], _RENDERED)
    assert row["latent_sha256"] == run_matrix._latent_sha256(_RENDERED)
    assert set(row) == _ROW_FIELDS | _route_fields(sampling_path)
