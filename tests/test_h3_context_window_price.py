"""Both MiniMax H3 activation checks price the largest context window.

Under MiniMax H3 Context Windows (DGX Monarch) each window is one model call
on a shorter clip, so one step's peak is its largest window, with the text,
keyframe and reference rows carried again, not the whole clip. The render site
reads the windows from the model it dispatches; the loader site reads them
from the graph only where every DGX Monarch node that takes a model or a
guider provably runs them, and prices the whole clip anywhere else.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from benchmark.sweep.convert import convert, repo_widget_names

from dgx_monarch import h3_activation, h3_rows, mesh_safety
from dgx_monarch import h3_context_windows as windows
from dgx_monarch.nodes import loader_graph, render_preflight, residency_record
from dgx_monarch.nodes.render_validation import _MODEL_LINK_KEYS, _SAMPLER_MODEL_KEYS
from test_driver_unload import _h3_request, _Nested
from test_loader_site_preflight import REF2VA_BF16, _Mesh, _rig  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
STOCK = {"context_length": 124, "context_overlap": 39, "fuse_method": "pyramid",
         "freenoise": True, "split_conds_to_windows": False}
CANVAS = (1344, 768, 362)   # the shipped t2va template's canvas at 15 seconds


def _graph(*, sampler_model: object = ("20", 0), widgets: dict | None = None,
           second_sampler: object = None) -> dict:
    width, height, length = CANVAS
    graph = {
        "2": {"class_type": "DGXMonarchUNETLoader",
              "inputs": {"unet_name": "h3.safetensors", "weight_dtype": "default"}},
        "8": {"class_type": "EmptyMiniMaxH3LatentAV",
              "inputs": {"width": width, "height": height, "length": length}},
        "20": {"class_type": "DGXMonarchMiniMaxH3ContextWindows",
               "inputs": {"model": ["2", 0], **(STOCK if widgets is None else widgets)}},
        "30": {"class_type": "DGXMonarchKSampler",
               "inputs": {"model": list(sampler_model), "latent_image": ["8", 0]}},
        "40": {"class_type": "SaveAnimatedWEBP", "inputs": {"images": ["30", 0]}},
    }
    if second_sampler is not None:
        graph["31"] = {"class_type": "DGXMonarchKSampler",
                       "inputs": {"model": list(second_sampler), "latent_image": ["8", 0]}}
        graph["41"] = {"class_type": "SaveAnimatedWEBP", "inputs": {"images": ["31", 0]}}
    return graph


def _guided(positive: str, negative: str) -> dict:
    """A two-checkpoint guider into Sampler Custom; windows node "20" on one side."""
    graph = _graph()
    graph["3"] = {"class_type": "DGXMonarchUncondUNETLoader",
                  "inputs": {"unet_name": "h3_negative.safetensors", "weight_dtype": "default"}}
    graph["21"] = {"class_type": "DGXMonarchMiniMaxH3ContextWindows",
                   "inputs": {"model": ["3", 0], **STOCK}}
    graph["25"] = {"class_type": "DGXMonarchDualModelGuider",
                   "inputs": {"model": [positive, 0], "model_negative": [negative, 0]}}
    graph["30"] = {"class_type": "DGXMonarchSamplerCustom",
                   "inputs": {"guider": ["25", 0], "latent_image": ["8", 0]}}
    return graph


def _largest(rows: h3_rows.H3Rows) -> h3_rows.H3Rows:
    audio_t = rows.audio // 2
    video, audio = max(((len(window) * rows.frame_rows,
                         2 * windows.audio_span(window, rows.latent_t, audio_t))
                        for window in windows.latent_windows(rows.latent_t, STOCK)), key=sum)
    return h3_rows.H3Rows(video=video, audio=audio, text=rows.text, cond=rows.cond,
                          ref=rows.ref, frame_rows=rows.frame_rows,
                          latent_t=rows.latent_t, resolved=True)


def test_the_render_site_rows_are_the_largest_window():
    whole = h3_rows.rows_from_prompt_graph(_graph())
    assert len(windows.latent_windows(whole.latent_t, STOCK)) == 4
    priced = h3_activation.largest_window_rows(whole, STOCK)
    assert priced == _largest(whole)
    assert priced.total < whole.total
    assert h3_activation.largest_window_rows(whole, None) is whole
    short = h3_rows.H3Rows(video=37 * 1008, audio=210, frame_rows=1008, latent_t=37, resolved=True)
    assert h3_activation.largest_window_rows(short, STOCK) == short


def _price(graph):
    return loader_graph.graph_activation_bytes(graph, 2, family="minimax_h3")[0]


@pytest.mark.parametrize("reverse", [False, True])
def test_two_samplers_on_one_canvas_charge_the_larger_window(monkeypatch, reverse):
    monkeypatch.setattr(h3_activation, "preflight_disabled", lambda: False)
    longer = {**STOCK, "context_length": 175}
    graph = _graph(second_sampler=("21", 0))
    graph["21"] = _graph(widgets=longer)["20"]
    if reverse:
        graph = dict(reversed(graph.items()))
    expected = _price(_graph(widgets=longer))
    assert expected > _price(_graph()) > 0
    assert _price(graph) == expected


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("first", "second"), [(124, 124), (124, 90), (90, 124)])
def test_each_canvas_uses_its_own_window_before_comparing_peaks(monkeypatch, reverse, first, second):
    """The longer clip has more total rows but the wider clip costs more per window."""
    monkeypatch.setattr(h3_activation, "preflight_disabled", lambda: False)
    narrow = _graph(widgets={**STOCK, "context_length": first})
    wide = _graph(widgets={**STOCK, "context_length": second})
    wide["8"]["inputs"].update(width=1792, height=1024, length=175)
    graph = _graph(widgets={**STOCK, "context_length": first}, second_sampler=("21", 0))
    graph["9"], graph["21"] = wide["8"], wide["20"]
    graph["31"]["inputs"]["latent_image"] = ["9", 0]
    if reverse:
        graph = dict(reversed(graph.items()))
    assert h3_rows.rows_from_prompt_graph(narrow).total > h3_rows.rows_from_prompt_graph(wide).total
    assert _price(wide) > _price(narrow) > 0
    assert _price(graph) == max(_price(narrow), _price(wide))


def test_an_unknown_canvas_link_keeps_the_whole_clip(monkeypatch):
    monkeypatch.setattr(h3_activation, "preflight_disabled", lambda: False)
    graph = _graph()
    graph["30"]["inputs"]["latent_image"] = ["missing", 0]
    whole = h3_rows.rows_from_prompt_graph(graph)
    assert whole.resolved
    assert _price(graph) == h3_activation.activation_bytes_for(whole, 2)



def test_the_loader_site_prices_the_largest_window_the_graph_proves(monkeypatch):
    monkeypatch.setattr(h3_activation, "preflight_disabled", lambda: False)
    whole = h3_rows.rows_from_prompt_graph(_graph())
    charged, note = loader_graph.graph_activation_bytes(_graph(), 2, family="minimax_h3")
    assert charged == h3_activation.activation_bytes_for(_largest(whole), 2)
    assert "largest of its context windows" in note
    assert h3_activation.graph_activation_bytes(_graph(), 2, family="minimax_h3")[0] == (
        h3_activation.activation_bytes_for(whole, 2)), "no proof handed in: the whole clip"


@pytest.mark.parametrize(("graph", "why"), [
    (_graph(sampler_model=("2", 0)), "the sampler takes the loader's model, past the windows"),
    (_graph(second_sampler=("2", 0)), "a second sampler runs the whole clip"),
    (_graph(widgets={**STOCK, "context_length": ["9", 0]}), "a window length on a link"),
    (_guided("2", "21"), "windows on the negative model only, which the Workers refuse"),
])
def test_the_loader_site_prices_the_whole_clip_where_the_graph_proves_no_windows(
        monkeypatch, graph, why):
    monkeypatch.setattr(h3_activation, "preflight_disabled", lambda: False)
    whole = h3_rows.rows_from_prompt_graph(graph)
    charged, _note = loader_graph.graph_activation_bytes(graph, 2, family="minimax_h3")
    assert charged == h3_activation.activation_bytes_for(whole, 2), why


def test_a_two_checkpoint_guider_runs_both_passes_in_the_windows_of_its_positive_model(monkeypatch):
    """Stock's dual-model guider calls the negative model with the options the
    positive model's sampling got, and those carry the window handler, so the
    negative pass is windowed too and the largest window is still the peak."""
    monkeypatch.setattr(h3_activation, "preflight_disabled", lambda: False)
    graph = _guided("20", "3")
    whole = h3_rows.rows_from_prompt_graph(graph)
    charged, _note = loader_graph.graph_activation_bytes(graph, 2, family="minimax_h3")
    assert charged == h3_activation.activation_bytes_for(_largest(whole), 2)


def test_the_shipped_template_at_fifteen_seconds_is_priced_at_its_largest_window(monkeypatch):
    """The real chain: the shipped t2va template converted as the sweep converts
    it, its canvas set to 362 frames, the windows node put on its sampler's
    model at the node's defaults. At the shipped 124 frames one window is the
    whole clip and the price does not move."""
    monkeypatch.setattr(h3_activation, "preflight_disabled", lambda: False)
    ui = json.loads((ROOT / "example_workflows" / "dgx-monarch-minimax-h3-t2va.json").read_text())
    graph = convert(ui, repo_widget_names())
    by_type = {node["class_type"]: key for key, node in graph.items()}
    sampler = graph[by_type["DGXMonarchKSampler"]]["inputs"]
    graph["900"] = {"class_type": "DGXMonarchMiniMaxH3ContextWindows",
                    "inputs": {"model": sampler["model"], **STOCK}}
    sampler["model"] = ["900", 0]
    canvas = graph[by_type["EmptyMiniMaxH3LatentAV"]]["inputs"]
    assert canvas["length"] == 124
    shipped = h3_rows.rows_from_prompt_graph(graph)
    assert loader_graph.graph_activation_bytes(graph, 2, family="minimax_h3")[0] == (
        h3_activation.activation_bytes_for(shipped, 2))
    canvas["length"] = 362
    whole = h3_rows.rows_from_prompt_graph(graph)
    assert (whole.total, _largest(whole).total) == (109062, 37710)
    charged, note = loader_graph.graph_activation_bytes(graph, 2, family="minimax_h3")
    assert charged == h3_activation.activation_bytes_for(_largest(whole), 2)
    assert round(charged / 2 ** 30, 1) == 15.9 and "largest of its context windows" in note


SEQUENTIAL = {**STOCK, "sequential_steps": 4, "carry_frames": 22}


def _render_site_rows(monkeypatch, *wires) -> list:
    """The rows the render-site check prices for the 15 second canvas, per windows value."""
    seen: list = []
    estimate = h3_activation.estimate_h3_activation
    monkeypatch.setattr(h3_activation, "estimate_h3_activation",
                        lambda **kw: seen.append(kw["rows"]) or estimate(**kw))
    monkeypatch.setattr(render_preflight, "sniff_checkpoint", lambda _path: ("minimax_h3", "bf16"))
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: 2 ** 50)
    width, height, length = CANVAS
    frames = h3_rows.align_frame_count(length)
    latent = {"samples": _Nested((1, 24, h3_rows.latent_t_for_frames(frames), height // 16, width // 16),
                                 (1, 32, 2, h3_rows.audio_t_for_frames(frames)))}
    residency_record.reset()
    for wire in wires:
        model = SimpleNamespace(unet_name=REF2VA_BF16, mesh=_Mesh(), options={}, context_windows=wire)
        render_preflight.activation_footprint_preflight_for_request(model, _h3_request(), latent)
    return seen


def test_sequential_steps_are_priced_at_the_whole_clip_at_the_render_site(monkeypatch):
    """Above 0 sequential steps ComfyUI samples the first steps window by
    window under a latent mask (its master from 2026-12-06). No record holds
    that pass's peak and none has run on hardware, so the windows lower no
    price there: the whole clip is charged, as before windows were priced."""
    whole, joint, sequential = _render_site_rows(
        monkeypatch, None, windows.freeze_context_windows(STOCK),
        windows.freeze_context_windows(SEQUENTIAL))
    assert joint.total < whole.total
    assert sequential == whole


@pytest.mark.parametrize(("widgets", "whole_clip"), [
    (SEQUENTIAL, True),
    ({**STOCK, "sequential_steps": 0, "carry_frames": 5}, False),   # what the node sends at its defaults
    ({**STOCK, "sequential_steps": ["9", 0], "carry_frames": 5}, True),   # a step count on a link
    ({**STOCK, "sequential_steps": 4}, True),   # no carry widget: its default, still sequential
])
def test_sequential_steps_are_priced_at_the_whole_clip_at_the_loader_site(
        monkeypatch, widgets, whole_clip):
    monkeypatch.setattr(h3_activation, "preflight_disabled", lambda: False)
    graph = _graph(widgets=widgets)
    whole = h3_rows.rows_from_prompt_graph(graph)
    charged, note = loader_graph.graph_activation_bytes(graph, 1, family="minimax_h3")
    priced = whole if whole_clip else _largest(whole)
    assert charged == h3_activation.activation_bytes_for(priced, 1)
    assert ("largest of its context windows" in note) is (priced != whole)


def test_every_model_or_guider_input_is_one_the_windows_proof_reads():
    """The loader site's proof walks the keys the model chain tables name. A node
    that took a model through any other key would be passed over, and its
    whole clip would go unpriced, so every such input in the node sources is
    one of them."""
    keys = set(_SAMPLER_MODEL_KEYS).union(*_MODEL_LINK_KEYS.values())
    typed = re.compile(r'"(\w+)":\s*\((?:MODEL_TYPE|GUIDER_TYPE)\b')
    found = {match for path in (ROOT / "src" / "dgx_monarch" / "nodes").glob("*.py")
             for match in typed.findall(path.read_text())}
    assert found and found <= keys, sorted(found - keys)


def test_the_render_site_check_prices_the_windows_on_the_model_it_dispatches(monkeypatch):
    seen: list = []
    estimate = h3_activation.estimate_h3_activation
    monkeypatch.setattr(h3_activation, "estimate_h3_activation",
                        lambda **kw: seen.append(kw["rows"]) or estimate(**kw))
    monkeypatch.setattr(render_preflight, "sniff_checkpoint", lambda _path: ("minimax_h3", "bf16"))
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: 2 ** 50)
    width, height, length = CANVAS
    frames = h3_rows.align_frame_count(length)
    latent = {"samples": _Nested((1, 24, h3_rows.latent_t_for_frames(frames), height // 16, width // 16),
                                 (1, 32, 2, h3_rows.audio_t_for_frames(frames)))}
    residency_record.reset()
    for wire in (None, windows.freeze_context_windows(STOCK), {"bad": 1}):
        model = SimpleNamespace(unet_name=REF2VA_BF16, mesh=_Mesh(), options={}, context_windows=wire)
        render_preflight.activation_footprint_preflight_for_request(model, _h3_request(), latent)
    whole, priced, unreadable = seen
    assert priced == h3_activation.largest_window_rows(whole, STOCK) and priced.total < whole.total
    assert unreadable == whole, "a windows value that does not read prices the whole clip"
