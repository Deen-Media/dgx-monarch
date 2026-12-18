"""MiniMax H3 context windows: the carrier node, its wire value, both refusal sites and the deadline count.

No ComfyUI here: tests/test_h3_context_windows_comfy.py pins the widgets, the
schedule and the row count to ComfyUI's own node and handler.
"""
from __future__ import annotations

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch import h3_activation, h3_rows
from dgx_monarch import h3_context_windows as windows
from dgx_monarch.actor import context_windows_render
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.nodes import model_patch_preflight as preflight
from dgx_monarch.nodes import render_rows
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.nodes.h3_context_windows import DGXMonarchMiniMaxH3ContextWindows

SRC = Path(__file__).resolve().parents[1] / "src" / "dgx_monarch"
STOCK = {"context_length": 124, "context_overlap": 39, "fuse_method": "pyramid",
         "freenoise": True, "split_conds_to_windows": False}


def _model(**windows_value) -> ModelSpec:
    mesh = MeshSpec(handle=SimpleNamespace(world=2), topology_preset="auto",
                    attention="TORCH_FLASH", sync_ulysses=True)
    model = ModelSpec(mesh=mesh, unet_name="h3.safetensors")
    if not windows_value:
        return model
    return DGXMonarchMiniMaxH3ContextWindows().patch(model, **windows_value)[0]


# 1. The wire value


def test_the_node_schema_is_the_spec_modules_constants():
    required = DGXMonarchMiniMaxH3ContextWindows.INPUT_TYPES()["required"]
    assert list(required) == ["model", *STOCK]
    assert {name: spec[1]["default"] for name, spec in required.items() if name != "model"} == STOCK
    assert required["context_length"][1] == windows.CONTEXT_LENGTH
    assert required["context_overlap"][1] == windows.CONTEXT_OVERLAP
    assert tuple(required["fuse_method"][0]) == windows.FUSE_METHODS
    assert required["fuse_method"][1]["default"] == windows.FUSE_DEFAULT
    assert required["freenoise"][1]["default"] is windows.FREENOISE_DEFAULT
    assert required["split_conds_to_windows"][1]["default"] is windows.SPLIT_CONDS_DEFAULT


def test_a_graph_without_the_node_keeps_its_request_byte_for_byte():
    request = _model().request_dict()
    assert windows.FIELD not in request
    assert set(request) == {"unet_name", "options", "loras", "model_sampling", "skip_layer_guidance"}


def test_the_node_adds_one_validated_entry_to_the_model_request():
    request = _model(**STOCK).request_dict()
    assert request[windows.FIELD] == STOCK
    assert windows.normalize_context_windows(request[windows.FIELD]) == STOCK


@pytest.mark.parametrize("change, message", [
    ({"context_length": 21}, "context_length must be 22"),
    ({"context_length": windows.MAX_RESOLUTION + 1}, "context_length must be 22"),
    ({"context_overlap": 4}, "context_overlap must be 5 or more"),
    ({"context_length": True}, "context_length must be an integer"),
    ({"context_overlap": 39.0}, "context_overlap must be an integer"),
    ({"fuse_method": "average"}, "fuse_method must be one of"),
    ({"freenoise": 1}, "freenoise must be true or false"),
    ({"split_conds_to_windows": "no"}, "split_conds_to_windows must be true or false"),
])
def test_the_wire_value_refuses_what_comfy_validation_would(change, message):
    with pytest.raises(ValueError, match=message):
        windows.normalize_context_windows({**STOCK, **change})


@pytest.mark.parametrize("value", [{**STOCK, "extra": 1}, {k: v for k, v in STOCK.items() if k != "freenoise"},
                                   ["pyramid"]])
def test_the_wire_value_is_exact_key_and_fail_closed(value):
    with pytest.raises(ValueError):
        windows.normalize_context_windows(value)


def test_the_spec_round_trips_and_none_means_no_windows():
    spec = windows.freeze_context_windows(STOCK)
    assert spec is not None and spec.to_wire() == STOCK
    assert windows.normalize_context_windows(spec) == STOCK
    assert windows.freeze_context_windows(None) is None
    assert windows.context_windows_field(None) == {}


# 2. The schedule and the row count


def test_the_15_second_clip_runs_four_windows_of_37_latents():
    latent_t = h3_rows.latent_t_for_frames(362)
    assert windows.latent_window_settings(STOCK) == (37, 12)
    assert [(w[0], len(w)) for w in windows.latent_windows(latent_t, STOCK)] == [
        (0, 37), (25, 37), (50, 37), (70, 37)]


def test_a_clip_no_longer_than_one_window_is_one_call_over_the_whole_clip():
    assert windows.latent_windows(37, STOCK) == [list(range(37))]
    assert windows.latent_windows(2, STOCK) == [[0, 1]]


def test_the_overlap_always_leaves_a_chunk_of_new_frames():
    for length in range(22, 400, 17):
        for overlap in range(5, 600, 17):
            wire = {**STOCK, "context_length": length, "context_overlap": overlap}
            size, kept = windows.latent_window_settings(wire)
            assert size - kept >= windows.CHUNK_LATENTS


def test_every_window_covers_the_clip_and_the_audio_axis_is_split_without_gaps():
    latent_t, audio_t = 107, 603
    found = windows.latent_windows(latent_t, STOCK)
    assert set().union(*map(set, found)) == set(range(latent_t))
    assert windows.audio_span(list(range(latent_t)), latent_t, audio_t) == audio_t


def test_one_window_counts_the_whole_clips_rows():
    latent_t, frame_rows, audio_t, fixed = 37, 1008, 210, 404
    whole = latent_t * frame_rows + 2 * audio_t + fixed
    assert windows.windowed_rows(latent_t=latent_t, frame_rows=frame_rows, audio_t=audio_t,
                                 fixed_rows=fixed, wire=STOCK) == whole


def test_a_clip_with_no_frames_counts_its_fixed_rows_and_no_audio():
    """A zero-frame latent has no frame boundary to split the audio at: its one
    empty window carries the fixed rows alone, where the split divided by zero."""
    assert windows.audio_span([], 0, 210) == 0
    assert windows.windowed_rows(latent_t=0, frame_rows=1008, audio_t=210,
                                 fixed_rows=404, wire=STOCK) == 404


def test_overlapping_windows_count_more_rows_than_the_whole_clip():
    latent_t, frame_rows, audio_t, fixed = 107, 1008, 603, 404
    whole = latent_t * frame_rows + 2 * audio_t + fixed
    counted = windows.windowed_rows(latent_t=latent_t, frame_rows=frame_rows, audio_t=audio_t,
                                    fixed_rows=fixed, wire=STOCK)
    assert whole == 109_466
    assert counted == 4 * fixed + 4 * 37 * frame_rows + 2 * 827
    assert counted > whole


# 3. The deadline reads the windowed count


class _Shape:
    def __init__(self, shape):
        self.shape = shape


def _install_h3_checkpoint(monkeypatch):
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_full_path = lambda _kind, _name: "/models/h3.safetensors"
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    monkeypatch.setattr(render_rows, "sniff_checkpoint", lambda _path: ("minimax_h3", "bf16"))


def test_the_sample_deadline_counts_every_windows_rows(monkeypatch):
    _install_h3_checkpoint(monkeypatch)
    request = {"positive": [[_Shape((1, 404, 4096)), {}]]}
    latent = {"samples": _Shape((1, 24, 107, 768 // 16, 1344 // 16))}
    assert render_rows.packed_rows_for_request(_model(), request, latent) == (109_466, "minimax_h3")
    windowed = render_rows.packed_rows_for_request(_model(**STOCK), request, latent)
    assert windowed == (4 * 404 + 4 * 37 * 1008 + 2 * 827, "minimax_h3")


# 4. The refusals


def test_the_family_constant_is_the_activation_preflights():
    assert windows.FAMILY == h3_activation.H3_FAMILY


def test_only_another_readable_family_has_a_reason():
    assert windows.family_refusal_reason("minimax_h3") is None
    assert windows.family_refusal_reason(None) is None
    assert "this checkpoint reads as wan" in windows.family_refusal_reason("wan")


def test_the_driver_refuses_another_family_before_dispatch(monkeypatch):
    monkeypatch.setattr(preflight, "_sniffed_family", lambda _model: "wan")
    with pytest.raises(UnsupportedModelError) as caught:
        preflight.preflight_context_windows(_model(**STOCK), {})
    assert str(caught.value).startswith("[dgxm:P] ")
    assert "#142" in str(caught.value) and "reads as wan" in str(caught.value)


@pytest.mark.parametrize("family", ["minimax_h3", None])
def test_the_driver_passes_h3_and_an_unreadable_header(monkeypatch, family):
    monkeypatch.setattr(preflight, "_sniffed_family", lambda _model: family)
    preflight.preflight_context_windows(_model(**STOCK), {})


def test_the_driver_reads_no_header_without_the_node(monkeypatch):
    def boom(_model):
        raise AssertionError("no header read without the node")

    monkeypatch.setattr(preflight, "_sniffed_family", boom)
    preflight.preflight_context_windows(_model(), {})


def test_the_driver_refuses_windows_on_a_guiders_negative_model():
    request = {"uncond_model": _model(**STOCK).request_dict()}
    with pytest.raises(UnsupportedModelError, match="two-checkpoint guider"):
        preflight.preflight_context_windows(_model(), request)


def test_the_model_patch_preflight_runs_the_windows_check(monkeypatch):
    seen = []
    monkeypatch.setattr(preflight, "preflight_context_windows",
                        lambda model, request, topo: seen.append((model, request, topo)))
    monkeypatch.setattr(preflight, "preflight_skip_layer_guidance", lambda *args: None)
    monkeypatch.setattr(preflight, "preflight_shift_node", lambda *args: None)
    monkeypatch.setattr(preflight, "preflight_lora_quant", lambda *args: None)
    model, request, topo = _model(**STOCK), {}, SimpleNamespace(ulysses=2)
    preflight.preflight_model_patches(model, topo, request)
    assert seen == [(model, request, topo)]


def _request(**windows_value) -> dict:
    return {"model": _model(**windows_value).request_dict()}


def test_the_worker_belt_passes_without_the_node_even_on_an_old_comfy(monkeypatch):
    monkeypatch.setattr(context_windows_render, "stock_node", lambda: None)
    context_windows_render.assert_supported(_request(), "wan")


@pytest.mark.parametrize("family", ["wan", "ltx"])
def test_the_worker_belt_refuses_another_family(monkeypatch, family):
    monkeypatch.setattr(context_windows_render, "stock_node", lambda: object)
    with pytest.raises(UnsupportedModelError, match=f"reads as {family}") as caught:
        context_windows_render.assert_supported(_request(**STOCK), family)
    assert str(caught.value).startswith("[dgxm:P] ")


def test_the_worker_belt_refuses_a_comfy_without_the_stock_node(monkeypatch):
    monkeypatch.setattr(context_windows_render, "stock_node", lambda: None)
    with pytest.raises(UnsupportedModelError, match=r"ComfyUI 0\.44\.0 or newer"):
        context_windows_render.assert_supported(_request(**STOCK), "minimax_h3")


def test_the_worker_belt_refuses_windows_on_a_guiders_negative_model(monkeypatch):
    monkeypatch.setattr(context_windows_render, "stock_node", lambda: object)
    request = {"model": _model().request_dict(), "uncond_model": _model(**STOCK).request_dict()}
    with pytest.raises(UnsupportedModelError, match="two-checkpoint guider"):
        context_windows_render.assert_supported(request, "minimax_h3")


def test_apply_hands_the_widgets_to_the_stock_node(monkeypatch):
    calls = []

    class Node:
        @classmethod
        def execute(cls, *args, **kwargs):
            calls.append((args, kwargs))
            return ("windowed",)

    monkeypatch.setattr(context_windows_render, "stock_node", lambda: Node)
    render = object()
    assert context_windows_render.apply(render, _request(**STOCK)) == "windowed"
    assert calls == [((render, 124, 39, "pyramid", True), {"split_conds_to_windows": False})]
    assert context_windows_render.apply(render, _request()) is render


def test_apply_refuses_rather_than_render_the_whole_clip(monkeypatch):
    monkeypatch.setattr(context_windows_render, "stock_node", lambda: None)
    with pytest.raises(UnsupportedModelError, match="whole clip at once"):
        context_windows_render.apply(object(), _request(**STOCK))


# 5. Where run_sample calls the belt and the carrier


def _run_sample_body() -> ast.FunctionDef:
    tree = ast.parse((SRC / "actor" / "sample_protocol.py").read_text())
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_sample")


def _calls(node: ast.AST, attr: str) -> list[ast.Call]:
    return [call for call in ast.walk(node) if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute) and call.func.attr == attr
            and isinstance(call.func.value, ast.Name) and call.func.value.id == "context_windows_render"]


def test_the_worker_belt_sits_inside_the_load_guard():
    body = _run_sample_body()
    guard = next(node for node in ast.walk(body) if isinstance(node, ast.Try)
                 and any(isinstance(h.type, ast.Name) and h.type.id == "RenderCancelledError"
                         for h in node.handlers))
    assert len(_calls(guard, "assert_supported")) == 1
    assert len(_calls(body, "assert_supported")) == 1


def test_the_windows_go_on_after_the_skip_and_before_the_sampler():
    source = (SRC / "actor" / "sample_protocol.py").read_text()
    skip = source.index("guidance_render.apply_skip_layer_guidance(render_patcher")
    apply = source.index("context_windows_render.apply(render_patcher, request)")
    sampler = source.index("samples, out = run_ksampler(")
    assert skip < apply < sampler
    assert len(_calls(_run_sample_body(), "apply")) == 1


def test_the_windows_go_on_the_clone_of_whichever_model_the_rank_renders():
    """Under dual-model cfg2 the second rank loads the negative checkpoint as
    the model it renders, under the same name the render clone is made from, so
    the one ``apply`` call windows that rank's pass too. The largest-window
    price of a two-checkpoint render counts on it
    (tests/test_h3_context_windows_comfy.py runs the guiders against ComfyUI)."""
    body = _run_sample_body()
    negative_rank = next(node for node in ast.walk(body) if isinstance(node, ast.If)
                         and ast.unparse(node.test) == "dm2_slot == 'uncond'")
    loads = [ast.unparse(statement.targets[0]) for statement in negative_rank.body
             if isinstance(statement, ast.Assign) and "slot='uncond'" in ast.unparse(statement.value)]
    assert loads == ["(patcher, transition)"]
    top = [ast.unparse(statement) for statement in body.body if isinstance(statement, ast.Assign)]
    clone = top.index("render_patcher = model_sampling_render_clone(patcher, primary_sampling)")
    apply = top.index("render_patcher = context_windows_render.apply(render_patcher, request)")
    assert clone < apply, "applied at the function's top level, on every rank"


# 6. Sequential window sampling (ComfyUI after 0.47)

SEQUENTIAL = {**STOCK, "sequential_steps": 8, "carry_frames": 22}


def test_the_optional_inputs_are_stocks_sequential_widgets():
    optional = DGXMonarchMiniMaxH3ContextWindows.INPUT_TYPES()["optional"]
    assert list(optional) == list(windows.SEQUENTIAL_KEYS) == ["sequential_steps", "carry_frames"]
    assert optional["sequential_steps"] == ("INT", windows.SEQUENTIAL_STEPS)
    assert optional["carry_frames"] == ("INT", windows.CARRY_FRAMES)
    assert (windows.SEQUENTIAL_STEPS["default"], windows.CARRY_FRAMES["default"]) == (0, 5)


@pytest.mark.parametrize("carry", [5, 22])
def test_a_graph_at_zero_sequential_steps_keeps_its_five_key_request(carry):
    model = _model(**STOCK, sequential_steps=0, carry_frames=carry)
    assert model.request_dict()[windows.FIELD] == STOCK
    assert model.context_windows == _model(**STOCK).context_windows


def test_sequential_steps_above_zero_carry_both_values_on_the_wire():
    request = _model(**SEQUENTIAL).request_dict()
    assert request[windows.FIELD] == SEQUENTIAL
    assert windows.normalize_context_windows(request[windows.FIELD]) == SEQUENTIAL
    assert windows.freeze_context_windows(SEQUENTIAL).to_wire() == SEQUENTIAL
    assert windows.is_sequential(SEQUENTIAL) and not windows.is_sequential(STOCK)


@pytest.mark.parametrize("value, message", [
    ({**STOCK, "sequential_steps": 0, "carry_frames": 5}, "only when sequential_steps is above 0"),
    ({**STOCK, "sequential_steps": 8}, "must contain exactly"),
    ({**STOCK, "carry_frames": 22}, "must contain exactly"),
    ({**SEQUENTIAL, "sequential_steps": 10001}, "sequential_steps must be 0 to 10000"),
    ({**SEQUENTIAL, "sequential_steps": -1}, "sequential_steps must be 0 to 10000"),
    ({**SEQUENTIAL, "sequential_steps": True}, "sequential_steps must be an integer"),
    ({**SEQUENTIAL, "carry_frames": 4}, "carry_frames must be 5 to 16384"),
    ({**SEQUENTIAL, "carry_frames": 22.0}, "carry_frames must be an integer"),
])
def test_the_sequential_wire_has_one_spelling(value, message):
    with pytest.raises(ValueError, match=message):
        windows.normalize_context_windows(value)


def test_the_sequential_settings_leave_the_schedule_and_the_row_count_alone():
    # Stock samples each window alone for the sequential steps, then all of
    # them jointly for the rest: the same window calls in all, per render.
    latent_t = h3_rows.latent_t_for_frames(362)
    assert windows.latent_windows(latent_t, SEQUENTIAL) == windows.latent_windows(latent_t, STOCK)
    assert windows.windowed_rows(latent_t=latent_t, frame_rows=1008, audio_t=603, fixed_rows=404,
                                 wire=SEQUENTIAL) == windows.windowed_rows(
        latent_t=latent_t, frame_rows=1008, audio_t=603, fixed_rows=404, wire=STOCK)


@pytest.mark.parametrize("topo", [SimpleNamespace(ulysses=2, ring=1), SimpleNamespace(ulysses=1, ring=2),
                                  SimpleNamespace(ulysses=4)])
def test_the_driver_refuses_sequential_steps_on_a_sharded_render(topo):
    with pytest.raises(UnsupportedModelError) as caught:
        preflight.preflight_sequential_windows(_model(**SEQUENTIAL), topo)
    text = str(caught.value)
    assert text.startswith("[dgxm:P] ") and "#142" in text
    assert "sequential_steps to 0" in text and "mode=local, gpus_per_host=1" in text


@pytest.mark.parametrize("windows_value, topo", [
    (SEQUENTIAL, SimpleNamespace(ulysses=1, ring=1)),
    (SEQUENTIAL, SimpleNamespace()),
    (STOCK, SimpleNamespace(ulysses=2, ring=1)),
    ({}, SimpleNamespace(ulysses=2, ring=1)),
])
def test_the_driver_passes_one_gpu_joint_windows_and_no_windows(windows_value, topo):
    preflight.preflight_sequential_windows(_model(**windows_value), topo)


def test_the_model_patch_preflight_runs_the_sequential_check(monkeypatch):
    seen = []
    monkeypatch.setattr(preflight, "preflight_sequential_windows",
                        lambda model, topo: seen.append((model, topo)))
    monkeypatch.setattr(preflight, "preflight_skip_layer_guidance", lambda *args: None)
    monkeypatch.setattr(preflight, "preflight_shift_node", lambda *args: None)
    monkeypatch.setattr(preflight, "preflight_lora_quant", lambda *args: None)
    model, topo = _model(**SEQUENTIAL), SimpleNamespace()
    preflight.preflight_model_patches(model, topo, {})
    assert seen == [(model, topo)]


@pytest.mark.parametrize("topo", [SimpleNamespace(ulysses=2, ring=1), SimpleNamespace(ulysses=1, ring=2),
                                  SimpleNamespace(ulysses=4), SimpleNamespace(ulysses=1, ring=1),
                                  SimpleNamespace()])
@pytest.mark.parametrize("windows_value", [SEQUENTIAL, STOCK, {}], ids=["sequential", "joint", "none"])
def test_the_driver_checks_sequential_steps_on_every_layout(monkeypatch, windows_value, topo):
    monkeypatch.setattr(preflight, "preflight_skip_layer_guidance", lambda *args: None)
    monkeypatch.setattr(preflight, "preflight_shift_node", lambda *args: None)
    monkeypatch.setattr(preflight, "preflight_lora_quant", lambda *args: None)
    model = _model(**windows_value)
    sp = getattr(topo, "ulysses", 1) * getattr(topo, "ring", 1)
    if windows_value == SEQUENTIAL and sp > 1:
        with pytest.raises(UnsupportedModelError, match=f"splits each model call {sp} ways"):
            preflight.preflight_model_patches(model, topo, {})
    else:
        preflight.preflight_model_patches(model, topo, {})


class _JointStock:
    """ComfyUI 0.44 to 0.47's node: no sequential inputs."""

    @classmethod
    def execute(cls, model, context_length, context_overlap, fuse_method, freenoise,
                split_conds_to_windows=False):
        raise AssertionError("a sequential render reached a node that would drop it")


class _SequentialStock:
    """ComfyUI master's node from 2026-12-06 on."""

    calls: list = []

    @classmethod
    def execute(cls, model, context_length, context_overlap, fuse_method, freenoise,
                split_conds_to_windows=False, sequential_steps=0, carry_frames=5):
        cls.calls.append(((model, context_length, context_overlap, fuse_method, freenoise),
                          {"split_conds_to_windows": split_conds_to_windows,
                           "sequential_steps": sequential_steps, "carry_frames": carry_frames}))
        return ("windowed",)


@pytest.mark.parametrize("stock", [_SequentialStock, _JointStock, None])
@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("ulysses, ring", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_a_graph_with_sequential_steps_renders_as_stock_or_refuses(monkeypatch, stock, dual, ulysses, ring):
    """No cell renders something other than stock's sequential sampling without a refusal."""
    topology = {"ulysses": ulysses, "ring": ring}
    sp = ulysses * ring
    monkeypatch.setattr(context_windows_render, "stock_node", lambda: stock)
    monkeypatch.setattr(_SequentialStock, "calls", [])
    request, render = _request(**SEQUENTIAL), object()
    if dual:
        request["uncond_model"] = {**_model().request_dict(), "unet_name": "negative.safetensors"}
        monkeypatch.setattr(preflight, "_sniffed_family", lambda model: "minimax_h3")
        preflight.preflight_context_windows(_model(**SEQUENTIAL), request)
        if stock is not None:
            context_windows_render.assert_supported(request, "minimax_h3")
    if sp > 1 or stock is not _SequentialStock:
        with pytest.raises(UnsupportedModelError) as caught:
            context_windows_render.assert_sequential_supported(request, topology)
        text = str(caught.value)
        assert text.startswith("[dgxm:P] ") and "#142" in text and "sequential_steps to 0" in text
        if sp > 1:
            assert f"splits each model call {sp} ways" in text and "mode=local, gpus_per_host=1" in text
        else:
            assert "no sequential_steps input" in text
        if stock is not _SequentialStock:
            with pytest.raises(UnsupportedModelError):
                context_windows_render.apply(render, request)
        assert not _SequentialStock.calls
        return
    context_windows_render.assert_sequential_supported(request, topology)
    assert context_windows_render.apply(render, request) == "windowed"
    assert _SequentialStock.calls == [((render, 124, 39, "pyramid", True), {
        "split_conds_to_windows": False, "sequential_steps": 8, "carry_frames": 22})]


@pytest.mark.parametrize("stock", [_SequentialStock, _JointStock, None])
def test_the_sequential_belt_passes_joint_windows_and_no_windows_anywhere(monkeypatch, stock):
    monkeypatch.setattr(context_windows_render, "stock_node", lambda: stock)
    for request in (_request(**STOCK), _request()):
        context_windows_render.assert_sequential_supported(request, {"ulysses": 2, "ring": 1})


def test_a_joint_render_hands_the_newer_stock_node_only_the_five_widgets(monkeypatch):
    monkeypatch.setattr(context_windows_render, "stock_node", lambda: _SequentialStock)
    monkeypatch.setattr(_SequentialStock, "calls", [])
    render = object()
    context_windows_render.apply(render, _request(**STOCK))
    assert _SequentialStock.calls == [((render, 124, 39, "pyramid", True), {
        "split_conds_to_windows": False, "sequential_steps": 0, "carry_frames": 5})]


def test_the_sequential_belt_runs_in_the_load_guard_before_any_load():
    body = _run_sample_body()
    guard = next(node for node in ast.walk(body) if isinstance(node, ast.Try)
                 and any(isinstance(h.type, ast.Name) and h.type.id == "RenderCancelledError"
                         for h in node.handlers))
    check, = _calls(guard, "assert_sequential_supported")
    assert [ast.unparse(arg) for arg in check.args] == ["request", "getattr(worker, 'topology', {}) or {}"]
    assert len(_calls(body, "assert_sequential_supported")) == 1
    source = (SRC / "actor" / "sample_protocol.py").read_text()
    assert source.index("context_windows_render.assert_sequential_supported(request, ") < source.index(
        "store_fsdp.ensure(")
