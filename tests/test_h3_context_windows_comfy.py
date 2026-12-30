"""The Workers run ComfyUI's own MiniMax H3 context windows (real ComfyUI 0.44.0 or newer, CPU).

``actor/context_windows_render.apply`` hands the request's widgets to ComfyUI's
``MiniMaxH3ContextWindowsNode.execute`` on the per-render clone, so the
schedule, the per-window cond resizing and the blend are ComfyUI's code. This
file checks the three things dgx-monarch adds against the real thing: the
carrier node copies the stock widgets, the Worker installs the stock handler
on a clone, and the stdlib schedule and row count the sample deadline reads
(``h3_context_windows``) equal what the stock handler runs. It also drives the
stock handler over a packed H3 latent with a recording model call: each
window is one call on a shorter clip whose payload holds no layout for that
clip, so the sharded forward rebuilds the packed sequence per window
(adapters/minimax_h3.py), the contract the hardware compare then checks.

The fixture forces ``--cpu`` because comfy.cli_args parses argv on import, and
skips where ComfyUI is not importable or its version predates the node; a
ComfyUI of 0.44.0 or newer that lacks it fails (comfy_version_helpers).
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

import test_h3_sharded_masked_rows_comfy as masked
from checkout_dir_helpers import comfy_dir_configured, has_comfy_options, optional_comfy_dir
from comfy_version_helpers import H3_ADDITIONS_RELEASE, skip_or_fail
from dgx_monarch import h3_context_windows as windows
from dgx_monarch import h3_rows
from dgx_monarch.actor import context_windows_render
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.nodes.h3_context_windows import DGXMonarchMiniMaxH3ContextWindows
from module_location_helpers import from_checkout

SETTINGS = [
    {"context_length": 124, "context_overlap": 39},
    {"context_length": 22, "context_overlap": 5},
    {"context_length": 73, "context_overlap": 56},
    {"context_length": 260, "context_overlap": 600},
]


def _is_comfy_module(name: str) -> bool:
    return name in ("folder_paths", "comfy", "nodes", "node_helpers") or name.startswith(("comfy.", "comfy_"))


@pytest.fixture(scope="module")
def comfy():
    """Import real ComfyUI, then leave sys.modules as found."""
    configured = comfy_dir_configured()
    comfy_path = optional_comfy_dir()
    comfy_dir = str(comfy_path) if comfy_path is not None else None
    preserved = {n: m for n, m in sys.modules.items() if _is_comfy_module(n)}
    for name in preserved:
        sys.modules.pop(name, None)
    path_before = list(sys.path)
    argv_before = sys.argv
    if comfy_dir is not None and comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    try:
        sys.argv = ["pytest-h3-context-windows-comfy", "--cpu"]
        try:
            if not configured and not has_comfy_options(comfy_path):
                pytest.skip("no ComfyUI on sys.path (comfy-canary job covers it)")
            import comfy.options as options
            options.enable_args_parsing()
            import comfy.model_patcher as model_patcher
            try:
                # Gated on comfy.* above: tests/test_release_surfaces.py
                # admits only comfy.* import gates outside the dev extra.
                import comfy_extras.nodes_context_windows as nodes_context_windows
            except ModuleNotFoundError as exc:
                if exc.name in {"comfy_extras", "comfy_extras.nodes_context_windows"}:
                    skip_or_fail(options, f"MiniMax H3 context windows ({exc.name})",
                                 since=H3_ADDITIONS_RELEASE)
                raise
            try:
                import comfy_extras.nodes_minimax_h3 as nodes_minimax_h3
            except ModuleNotFoundError as exc:
                if exc.name in {"comfy_extras", "comfy_extras.nodes_minimax_h3"}:
                    skip_or_fail(options, f"MiniMax H3 context windows ({exc.name})",
                                 since=H3_ADDITIONS_RELEASE)
                raise
            if not hasattr(nodes_context_windows, "MiniMaxH3ContextWindowsNode") or not hasattr(
                nodes_minimax_h3, "video_latent_t"
            ):
                skip_or_fail(options, "MiniMaxH3ContextWindowsNode or nodes_minimax_h3.video_latent_t",
                             since=H3_ADDITIONS_RELEASE)
            MiniMaxH3ContextWindowsNode = nodes_context_windows.MiniMaxH3ContextWindowsNode
            video_latent_t = nodes_minimax_h3.video_latent_t
            import comfy.conds
            import comfy.context_windows
            import comfy.ldm.minimax.model
            import comfy.model_base
            import comfy.patcher_extension
            import comfy.utils
        finally:
            sys.argv = argv_before
        yield SimpleNamespace(
            node=MiniMaxH3ContextWindowsNode, video_latent_t=video_latent_t,
            model_patcher=model_patcher, conds=comfy.conds, cw=comfy.context_windows,
            h3=comfy.ldm.minimax.model, model_base=comfy.model_base,
            patcher_extension=comfy.patcher_extension, utils=comfy.utils)
    finally:
        gone = [name for name, module in list(sys.modules.items())
                if _is_comfy_module(name) or (comfy_dir is not None and from_checkout(module, comfy_dir))]
        for name in gone:
            sys.modules.pop(name, None)
        sys.modules.update(preserved)
        sys.path[:] = path_before


def _wire(**changes) -> windows.ContextWindowsWire:
    value = {"context_length": 124, "context_overlap": 39, "fuse_method": "pyramid",
             "freenoise": True, "split_conds_to_windows": False}
    value.update(changes)
    wire = windows.normalize_context_windows(value)
    assert wire is not None
    return wire


def _patcher(comfy):
    module = torch.nn.Module()
    cpu = torch.device("cpu")
    return comfy.model_patcher.ModelPatcher(module, load_device=cpu, offload_device=cpu)


def _request(**changes) -> dict:
    mesh = MeshSpec(handle=SimpleNamespace(world=2), topology_preset="auto",
                    attention="TORCH_FLASH", sync_ulysses=True)
    model = ModelSpec(mesh=mesh, unet_name="h3.safetensors")
    patched, = DGXMonarchMiniMaxH3ContextWindows().patch(model, **_wire(**changes))
    return {"model": patched.request_dict()}


def _stock_handler(comfy, wire):
    return comfy.node.execute(_patcher(comfy), wire["context_length"], wire["context_overlap"],
                              wire["fuse_method"], wire["freenoise"])[0].model_options["context_handler"]


def _takes_sequential(comfy) -> bool:
    """Whether this ComfyUI's node takes the sequential inputs (master from 2026-12-06)."""
    return context_windows_render.stock_takes_sequential(comfy.node)


def test_the_carrier_node_copies_the_stock_widgets(comfy):
    stock = {item.id: item for item in comfy.node.define_schema().inputs}
    inputs = DGXMonarchMiniMaxH3ContextWindows.INPUT_TYPES()
    ours, optional = inputs["required"], inputs["optional"]
    # Up to 0.47 stock has the five widgets; master adds the two sequential
    # ones as optional inputs. The carrier offers all seven on both.
    joint = ["model", "context_length", "context_overlap", "fuse_method", "freenoise",
             "split_conds_to_windows"]
    assert list(stock) in (joint, [*joint, *optional]), list(stock)
    assert list(ours) == joint and list(optional) == list(windows.SEQUENTIAL_KEYS)
    assert _takes_sequential(comfy) is (len(stock) > len(joint))
    for name in optional if _takes_sequential(comfy) else ():
        item, (kind, spec) = stock[name], optional[name]
        assert kind == "INT" and item.optional is True
        assert (spec["default"], spec["min"], spec.get("max"), spec.get("step")) == (
            item.default, item.min, item.max, item.step), name
    for name in ("context_length", "context_overlap"):
        item, (kind, spec) = stock[name], ours[name]
        assert kind == "INT"
        assert (spec["default"], spec["min"], spec.get("max"), spec["step"]) == (
            item.default, item.min, item.max, item.step), name
    assert ours["fuse_method"][0] == list(stock["fuse_method"].options)
    assert ours["fuse_method"][1]["default"] == stock["fuse_method"].default
    for name in ("freenoise", "split_conds_to_windows"):
        assert ours[name][0] == "BOOLEAN"
        assert ours[name][1]["default"] == stock[name].default
        assert ours[name][1]["advanced"] is bool(stock[name].advanced)


def test_the_frame_arithmetic_matches_comfy(comfy):
    assert windows.FRAME_PER_TOKEN == tuple(comfy.h3.FRAME_PER_TOKEN)
    for frames in range(1, 700):
        assert h3_rows.latent_t_for_frames(frames) == comfy.video_latent_t(frames), frames


@pytest.mark.parametrize("setting", SETTINGS)
def test_the_window_schedule_is_the_one_the_stock_handler_runs(comfy, setting):
    wire = _wire(**setting)
    handler = _stock_handler(comfy, wire)
    assert (handler.context_length, handler.context_overlap) == windows.latent_window_settings(wire)
    assert handler.dim == 2 and handler.causal_window_fix is False
    assert handler.context_schedule.name == comfy.cw.ContextSchedules.STATIC_STANDARD
    for latent_t in range(1, 240):
        assert handler.context_schedule.func(latent_t, handler, {}) == windows.latent_windows(latent_t, wire)


@pytest.mark.parametrize("latent_t", [7, 37, 52, 107, 152])
def test_audio_spans_match_the_stock_modality_map(comfy, latent_t):
    wire = _wire()
    model = comfy.model_base.MiniMaxH3.__new__(comfy.model_base.MiniMaxH3)
    audio_t = h3_rows.audio_t_for_frames(h3_rows.frames_for_latent_t(latent_t))
    shapes = [torch.Size([1, 48, latent_t, 4, 6]), torch.Size([1, 64, 2, audio_t])]
    assert comfy.model_base.MiniMaxH3.context_window_modality_dims(model, shapes, 2) == [2, 3]
    for window in windows.latent_windows(latent_t, wire):
        video, audio = comfy.model_base.MiniMaxH3.map_context_window_to_modalities(model, window, shapes, 2)
        assert video == window
        assert len(audio) == windows.audio_span(window, latent_t, audio_t)


def test_the_worker_applies_the_stock_node_on_the_render_clone(comfy, monkeypatch):
    calls = []
    original = comfy.node.execute

    def spy(cls, *args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(comfy.node, "execute", classmethod(spy))
    render = _patcher(comfy)
    out = context_windows_render.apply(render, _request(fuse_method="flat"))
    assert calls == [((render, 124, 39, "flat", True), {"split_conds_to_windows": False})]
    assert out is not render and "context_handler" not in render.model_options
    # The freenoise wrapper raises on a render with no handler, so nothing may
    # reach the patcher the Worker keeps between renders.
    assert not any(key.startswith("ContextWindows_")
                   for kind in render.wrappers.values() for key in kind)
    handler = out.model_options["context_handler"]
    assert isinstance(handler, comfy.cw.IndexListContextHandler)
    assert handler.fuse_method.name == "flat" and handler.freenoise is True
    keys = comfy.patcher_extension.WrappersMP
    assert "ContextWindows_prepare_sampling" in out.wrappers[keys.PREPARE_SAMPLING]
    assert "ContextWindows_sampler_sample" in out.wrappers[keys.SAMPLER_SAMPLE]
    plain = context_windows_render.apply(render, _request(freenoise=False))
    assert "ContextWindows_sampler_sample" not in plain.wrappers.get(keys.SAMPLER_SAMPLE, {})
    assert context_windows_render.apply(render, {"model": {"unet_name": "h3.safetensors"}}) is render


SEQUENTIAL = {"sequential_steps": 2, "carry_frames": 22}


def test_a_sequential_render_gets_stocks_own_handler_or_refuses(comfy):
    """The carrier's sequential values reach stock's node whole, or the render refuses.

    Only a stock node without the input refuses: the Worker's check takes no
    topology, since the sharded forward runs the carried frames' masked rows
    at stock's times (tests/test_h3_sharded_masked_rows_comfy.py).
    """
    request = _request(**SEQUENTIAL)
    if not _takes_sequential(comfy):
        with pytest.raises(UnsupportedModelError, match="sequential_steps to 0") as caught:
            context_windows_render.assert_sequential_supported(request)
        assert str(caught.value).startswith("[dgxm:P] ")
        return
    context_windows_render.assert_sequential_supported(request)
    ours = context_windows_render.apply(_patcher(comfy), request)
    stock = comfy.node.execute(_patcher(comfy), 124, 39, "pyramid", True, split_conds_to_windows=False,
                               **SEQUENTIAL)[0]
    mine, theirs = ours.model_options["context_handler"], stock.model_options["context_handler"]
    fields = ("context_length", "context_overlap", "dim", "freenoise", "sequential_steps",
              "sequential_carry", "split_conds_to_windows", "causal_window_fix")
    assert [getattr(mine, name) for name in fields] == [getattr(theirs, name) for name in fields]
    assert (mine.sequential_steps, mine.sequential_carry) == (2, comfy.video_latent_t(22))
    keys = comfy.patcher_extension.WrappersMP
    for kind in (keys.PREPARE_SAMPLING, keys.SAMPLER_SAMPLE):
        assert set(ours.wrappers.get(kind, {})) == set(stock.wrappers.get(kind, {}))
    # Without FreeNoise the sequential steps alone still put stock's sampler wrapper on.
    plain = context_windows_render.apply(_patcher(comfy), _request(freenoise=False, **SEQUENTIAL))
    assert "ContextWindows_sampler_sample" in plain.wrappers[keys.SAMPLER_SAMPLE]


def _h3_model(comfy):
    model = comfy.model_base.MiniMaxH3.__new__(comfy.model_base.MiniMaxH3)
    torch.nn.Module.__init__(model)
    model.latent_format = SimpleNamespace(temporal_downscale_ratio=4)
    return model


@pytest.mark.parametrize("side", ["driver", "driver_helper", "worker"])
@pytest.mark.parametrize("case, refuses", [
    ("first_split", True), ("exact_fit", False), ("short", False),
    ("zero_steps", False), ("joint", False), ("ordinary_cfg", False),
    ("cfg_one", False), ("cfg_close", False), ("cfg_outside", True),
    ("cfg_zero", True), ("tag_larger", True), ("tag_smaller", False),
    ("nonempty", True), ("empty_negative", False), ("delayed", False),
    ("adaptive", False), ("unfamiliar", False), ("negative_node", True),
])
def test_two_model_window_preflight(comfy, monkeypatch, side, case, refuses):
    import comfy.samplers as samplers

    from dgx_monarch.nodes import model_patch_preflight as preflight

    settings = {} if case == "joint" else {"sequential_steps": 1, "carry_frames": 5}
    request = _request(context_length=22, context_overlap=5, **settings)
    wire = request["model"][windows.FIELD]
    monkeypatch.setattr(preflight, "_sniffed_family", lambda _: windows.FAMILY)
    model = SimpleNamespace(context_windows=wire)
    t = {"exact_fit": 7, "short": 6, "tag_larger": 4}.get(case, 8)
    video = torch.zeros(1, 24, t, 4, 4)
    latent = {"samples": video}
    if case in {"tag_larger", "tag_smaller", "nonempty"}:
        latent["downscale_ratio_temporal"] = 8 if case == "tag_larger" else 2
        if case == "nonempty":
            video.fill_(1)
    else:
        from comfy.nested_tensor import NestedTensor

        audio_t = h3_rows.audio_t_for_frames(h3_rows.frames_for_latent_t(t))
        latent["samples"] = NestedTensor([video, torch.zeros(1, 32, 2, audio_t)])
    negative = [] if case == "empty_negative" else [
        [torch.ones(1, 5, 40), {"start_percent": 0.7} if case == "delayed" else {}]]
    cfg = {"cfg_one": 1., "cfg_close": 1. + 5e-10, "cfg_outside": 1. + 2e-9, "cfg_zero": 0.}.get(case, 2.)
    guider = {"kind": "dual_model", "cfg": cfg, "negative": negative}
    sampler = samplers.sampler_object("dpm_adaptive" if case == "adaptive" else "euler")
    request.update(kind="custom", guider=guider, latent=latent,
                   uncond_model={"unet_name": request["model"]["unet_name"]},
                   sampler_object=object() if case == "unfamiliar" else sampler,
                   sigmas=torch.tensor([0.] if case == "zero_steps" else [1., 0.]))
    if case == "ordinary_cfg":
        guider["kind"] = "cfg"
        request["uncond_model"] = None
    if case == "negative_node":
        request["uncond_model"][windows.FIELD] = wire

    def check():
        if side == "driver":
            preflight.preflight_model_patches(model, SimpleNamespace(), request)
        elif side == "driver_helper":
            preflight.preflight_context_windows(model, request)
        else:
            context_windows_render.assert_sequential_supported(request)
            context_windows_render.assert_supported(request, windows.FAMILY)

    if side == "worker" and settings and not _takes_sequential(comfy):
        with pytest.raises(UnsupportedModelError, match="no sequential_steps input"):
            check()
    elif refuses:
        with pytest.raises(UnsupportedModelError) as caught:
            check()
        text = str(caught.value)
        assert text.startswith("[dgxm:P] ") and "#142" in text
        if case == "negative_node":
            assert "negative model here" in text
        else:
            assert "whole clip" in text and "sequential_steps to 0" in text
    else:
        check()


@pytest.mark.parametrize("preset, world", [("single", 1), ("uly2", 2)])
@pytest.mark.parametrize("t,cfg,refuses", [
    pytest.param(8, 2., True, id="first_split"),
    pytest.param(7, 2., False, id="exact_fit"),
    pytest.param(8, 1., False, id="cfg_one"),
])
def test_submit_forwards_window_request_and_latent(comfy, monkeypatch, t, cfg, refuses, preset, world):
    """The caller holds the packed latent separately until the model preflight."""
    from contextlib import nullcontext
    from unittest.mock import Mock

    from comfy.nested_tensor import NestedTensor
    from comfy.samplers import sampler_object

    from dgx_monarch.nodes import common, render_submit
    from dgx_monarch.nodes import model_patch_preflight as preflight
    from dgx_monarch.nodes.submit_guard import SubmitRenderGuard
    from dgx_monarch.topology import Topology

    mesh = MeshSpec(handle=SimpleNamespace(world=world), topology_preset=preset,
                    attention="TORCH_FLASH", sync_ulysses=True)
    model, = DGXMonarchMiniMaxH3ContextWindows().patch(
        ModelSpec(mesh=mesh, unet_name="positive.safetensors"),
        **_wire(context_length=22, context_overlap=5, sequential_steps=1, carry_frames=5))
    audio_t = h3_rows.audio_t_for_frames(h3_rows.frames_for_latent_t(t))
    latent = {"samples": NestedTensor([torch.zeros(1, 24, t, 4, 4), torch.zeros(1, 32, 2, audio_t)])}
    prompt = [[torch.ones(1, 5, 40), {}]]
    request = {"kind": "custom", "model": model.request_dict(),
               "uncond_model": {"unet_name": "negative.safetensors"},
               "guider": {"kind": "dual_model", "cfg": cfg, "positive": prompt, "negative": prompt},
               "sampler_object": sampler_object("euler"), "sigmas": torch.tensor([1., 0.])}

    topo = Topology(ulysses=world, world=world)
    assert topo.describe() == preset
    session = SimpleNamespace(activate=nullcontext)
    monkeypatch.setattr(common, "_bind_packed_render_model", lambda *_: (model, mesh.handle))
    monkeypatch.setattr(common, "_resolve_topology_for_latent", lambda *_: (topo, False, preset))
    monkeypatch.setattr(render_submit, "claim_render_session", lambda *_: (session, False))
    monkeypatch.setattr(render_submit.vae_decode_relief, "note_serving", lambda _: None)
    monkeypatch.setattr(preflight, "_sniffed_checkpoint", lambda *_: (windows.FAMILY, "bf16"))

    class PastModelCheck(Exception):
        pass

    check = Mock(wraps=preflight.preflight_model_patches)
    monkeypatch.setattr(preflight, "preflight_model_patches", check)
    monkeypatch.setattr(preflight, "preflight_h3_sigma_shift", Mock(side_effect=PastModelCheck))
    with pytest.raises(UnsupportedModelError if refuses else PastModelCheck) as caught:
        render_submit._submit_render_guarded(
            model, request, latent, cfg, steps_hint=1, seq=0, depth=1, progress_on_step=None,
            handoff=None, guard=SubmitRenderGuard())
    if refuses:
        text = str(caught.value)
        assert text.startswith("[dgxm:P] ") and "whole clip" in text and "#142" in text
    check.assert_called_once()
    checked_model, checked_topo, forwarded = check.call_args.args
    assert checked_model is model and checked_topo == topo
    assert forwarded.get("latent") is latent
    for key in ("guider", "uncond_model", "sampler_object", "sigmas"):
        assert forwarded.get(key) is request[key]


def test_dynamic_negative_checks_actual_packed_shapes_on_each_rank(comfy, monkeypatch):
    if not _takes_sequential(comfy):
        return  # The preflight test pins the older node's refusal.
    request = _request(context_length=22, context_overlap=5, sequential_steps=1, carry_frames=5)
    request.update(kind="custom", uncond_model={"unet_name": "second.safetensors"},
                   guider={"kind": "dual_model", "cfg": 2.,
                           "negative": [[torch.ones(1, 5, 40), {"start_percent": 0.4}]]})
    packed, local = comfy.utils.pack_latents([torch.zeros(1, 24, 7, 4, 4), torch.zeros(1, 32, 2, 37)])
    full, stale = comfy.utils.pack_latents([torch.zeros(1, 24, 8, 4, 4), torch.zeros(1, 32, 2, 42)])
    from comfy.samplers import calc_cond_batch

    from dgx_monarch.actor import cond_batch_agreement as agreement

    monkeypatch.setattr(agreement, "_world", lambda: 2)
    monkeypatch.setattr(agreement, "_announced", True)

    def run_rank(memory):
        exchanges = []

        def minimum(local_memory):
            exchanges.append(local_memory)
            return 256

        monkeypatch.setattr(agreement, "leanest_free_memory", minimum)
        original = _patcher(comfy)
        render = context_windows_render.apply(original, request)
        render.add_wrapper(comfy.patcher_extension.WrappersMP.CALC_COND_BATCH, agreement.make_wrapper())
        model = _h3_model(comfy)
        calls = []
        model.current_patcher = SimpleNamespace(
            prepare_state=lambda *a: None, apply_hooks=lambda **kw: {}, get_free_memory=lambda _: memory)
        model.memory_required = lambda *a, **kw: 1

        def forward(x, *args, **kwargs):
            calls.append((x.shape, model.current_patcher.get_free_memory(x.device)))
            return x

        model._apply_model = forward
        options = {"transformer_options": {"wrappers": render.wrappers}}

        def predict(x, shapes, start):
            entry = {"uuid": "negative", "timestep_start": start,
                     "model_conds": {"latent_shapes": comfy.conds.CONDConstant(shapes)}}
            calc_cond_batch(model, [[entry]], x, torch.ones(1), options)

        predict(packed, stale, 0.4)  # inactive, so stock skips the negative
        for x, shapes in ((packed, local), (full, stale)):
            predict(x, shapes, 1.)
        with pytest.raises(UnsupportedModelError, match="whole clip") as caught:
            predict(packed, stale, 1.)
        assert calls == [(packed.shape, 256), (full.shape, 256)]
        assert exchanges == [memory] * 4
        assert model.current_patcher.get_free_memory(packed.device) == memory
        assert original.get_all_wrappers(comfy.patcher_extension.WrappersMP.APPLY_MODEL) == []
        return str(caught.value)

    assert run_rank(256) == run_rank(1024)


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("family", ["minimax_h3", "minimax_h3_image", "ideogram4"])
@pytest.mark.parametrize("case", ["active", "one", "text", "zero_steps", "empty", "delayed", "adaptive"])
def test_missing_negative_text_depends_on_the_called_model(comfy, monkeypatch, dual, family, case):
    from dataclasses import replace

    from comfy.samplers import sampler_object

    from dgx_monarch.nodes import model_patch_preflight as preflight
    from dgx_monarch.nodes.guiders import DGXMonarchDualModelGuider

    mesh = MeshSpec(handle=SimpleNamespace(world=1), topology_preset="auto",
                    attention="TORCH_FLASH", sync_ulysses=True)
    model = ModelSpec(mesh=mesh, unet_name="positive.safetensors")
    other = replace(model, unet_name="negative.safetensors", slot="uncond") if dual else None
    prompt = [[torch.ones(1, 5, 40), {}]]
    cfg = 1. if case == "one" else 2.
    packet, = DGXMonarchDualModelGuider().get_guider(
        model, prompt, cfg, model_negative=other, negative=prompt if case == "text" else None)
    spec = packet["spec"]
    if case in {"empty", "delayed"}:
        spec["negative"] = [] if case == "empty" else [[None, {"start_percent": .7}]]
    request = {"kind": "custom", "guider": spec, "uncond_model": packet["uncond_model"],
               "sampler_object": sampler_object("dpm_adaptive" if case == "adaptive" else "euler"),
               "sigmas": torch.tensor([0.] if case == "zero_steps" else [1., 0.])}
    primary = "ideogram4" if dual and family != "ideogram4" else "minimax_h3" if dual else family
    monkeypatch.setattr(preflight, "_sniffed_family", lambda _: primary)
    monkeypatch.setattr(preflight, "_sniffed_family_of_request", lambda *_: family)
    if case == "active" and family != "ideogram4":
        with pytest.raises(UnsupportedModelError, match=r"^\[dgxm:P\].*negative text"):
            preflight.preflight_model_patches(model, SimpleNamespace(), request)
    else:
        preflight.preflight_model_patches(model, SimpleNamespace(), request)


@pytest.mark.parametrize("dual", [False, True])
def test_textless_h3_negative_votes_before_sampling(comfy, monkeypatch, dual):
    from comfy.samplers import sampler_object

    from dgx_monarch.actor import partial_load_guard
    from test_rank_readiness import _ensure_ok, _run, _run_env, _worker

    protocol = _run_env(monkeypatch)
    monkeypatch.setattr(protocol.store_fsdp, "ensure", _ensure_ok)
    votes = []
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: votes.append(flag) or flag)
    request = {"model": {"unet_name": "positive.safetensors"}, "kind": "custom",
               "latent": {"samples": torch.zeros(1, 24, 8, 4, 4)},
               "guider": {"kind": "dual_model" if dual else "cfg", "cfg": 2.,
                          "positive": [[torch.ones(1, 5, 40), {}]], "negative": None if dual else [[None, {}]]},
               "uncond_model": {"unet_name": "negative.safetensors"} if dual else None,
               "sampler_object": sampler_object("euler"), "sigmas": torch.tensor([1., 0.])}
    for rank in (0, 1):
        worker = _worker(ulysses=2, rank=rank)
        worker.store.current = SimpleNamespace(family="minimax_h3")
        worker.store.uncond = SimpleNamespace(family="minimax_h3")
        with pytest.raises(UnsupportedModelError, match="negative text"):
            _run(protocol, worker, request)
    assert votes == [False, False]


@pytest.mark.parametrize("family", ["MiniMaxH3", "MiniMaxH3Image"])
def test_cfg_one_with_forced_negative_checks_the_actual_context(comfy, family):
    from comfy.samplers import sampling_function

    from dgx_monarch.actor.sampling import build_guider

    cls = getattr(comfy.model_base, family)
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model._apply_model = lambda x, *a, **kw: x
    cpu = torch.device("cpu")
    patcher = comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)
    text = torch.ones(1, 5, 40)
    spec = {"kind": "cfg", "cfg": 1., "positive": [[text, {}]], "negative": [[None, {}]]}
    build_guider(patcher, spec)
    model.current_patcher = SimpleNamespace(
        prepare_state=lambda *a: None, apply_hooks=lambda **kw: {}, get_free_memory=lambda _: 256)
    model.memory_required = lambda *a, **kw: 1
    options = {"transformer_options": {"wrappers": patcher.wrappers}}
    positive = [{"uuid": "positive", "model_conds": {"c_crossattn": comfy.conds.CONDRegular(text)}}]
    negative = [{"uuid": "negative", "model_conds": {}}]
    x = torch.zeros(1, 24, 1, 4, 4)
    sampling_function(model, x, torch.ones(1), negative, positive, 1., options)
    options["disable_cfg1_optimization"] = True
    sampling_function(model, x, torch.ones(1), [], positive, 1., options)
    sampling_function(model, x, torch.ones(1), [{**negative[0], "timestep_start": .5}], positive, 1., options)
    with pytest.raises(UnsupportedModelError, match="negative text"):
        sampling_function(model, x, torch.ones(1), negative, positive, 1., options)


def _run_handler(comfy, wire, latent_t, *, keyframes):
    """Drive the stock handler over a packed H3 latent; return the recorded model calls."""
    lat_h, lat_w, text_len = 4, 6, 9
    audio_t = h3_rows.audio_t_for_frames(h3_rows.frames_for_latent_t(latent_t))
    video = torch.randn(1, 48, latent_t, lat_h, lat_w)
    audio = torch.randn(1, 64, 2, audio_t)
    x_in, shapes = comfy.utils.pack_latents([video, audio])
    guides = [{"resolved_frame_index": 0, "latent": torch.randn(1, 48, 5, lat_h, lat_w)}] if keyframes else []
    layout = comfy.h3.PackedLayout(text_len, latent_t, lat_h, lat_w, audio_t, keyframes=guides or None)
    payload = {"keyframes": guides, "layout": layout, "audio_scale": 1.0, "seed": 0}
    cond = [{"model_conds": {"latent_shapes": comfy.conds.CONDConstant(shapes),
                             "minimax_payload": comfy.conds.CONDConstant(payload)}}]
    handler = _stock_handler(comfy, wire)
    sigmas = torch.tensor([1.0, 0.5, 0.0])
    options = {"transformer_options": {"sample_sigmas": sigmas}}
    calls = []

    def calc_cond_batch(model, conds, x, timestep, model_options):
        sub_shapes = conds[0][0]["model_conds"]["latent_shapes"].cond
        calls.append((comfy.utils.unpack_latents(x, sub_shapes), conds[0][0]["model_conds"]["minimax_payload"].cond,
                      model_options["transformer_options"]["context_window"]))
        return [torch.zeros_like(x)]

    out = handler.execute(calc_cond_batch, _h3_model(comfy), [cond], x_in, sigmas[:1], options)
    assert out[0].shape == x_in.shape
    return calls, (text_len, lat_h, lat_w, audio_t)


@pytest.mark.parametrize("keyframes", [False, True])
def test_each_window_is_one_call_whose_payload_layout_the_forward_rebuilds(comfy, keyframes):
    wire, latent_t = _wire(), 107
    calls, (text_len, lat_h, lat_w, audio_t) = _run_handler(comfy, wire, latent_t, keyframes=keyframes)
    expected = windows.latent_windows(latent_t, wire)
    assert len(calls) == len(expected) > 1
    for (video, audio), payload, window in ((c[0], c[1], c[2]) for c in calls):
        index = window.index_list
        assert index in expected
        assert video.shape[2] == len(index)
        assert audio.shape[-1] == windows.audio_span(index, latent_t, audio_t)
        # The adapter keeps a layout only on an exact signature match
        # (adapters/minimax_h3.py), so a kept one must be the rebuilt one.
        layout = payload.get("layout")
        signature = (text_len, len(index), lat_h, lat_w, audio.shape[-1])
        if layout is not None and layout.signature == signature:
            fresh = comfy.h3.PackedLayout(*signature, keyframes=payload.get("keyframes") or None)
            assert layout.segments == fresh.segments
        if keyframes:
            assert all(0 <= kf["resolved_frame_index"] for kf in payload["keyframes"])
            assert len(payload["cond_video_latents"]) == len(payload["keyframes"])


def test_the_deadline_counts_the_rows_every_window_samples(comfy):
    wire, latent_t, fixed = _wire(context_length=73, context_overlap=22), 152, 123
    calls, (_text_len, lat_h, lat_w, audio_t) = _run_handler(comfy, wire, latent_t, keyframes=False)
    frame_rows = h3_rows.frame_rows(lat_h, lat_w)
    per_call = sum(fixed + video.shape[2] * frame_rows + 2 * audio.shape[-1] for (video, audio), _p, _w in calls)
    assert windows.windowed_rows(latent_t=latent_t, frame_rows=frame_rows, audio_t=audio_t,
                                 fixed_rows=fixed, wire=wire) == per_call


def _compare_carried_window(comfy, monkeypatch, noise, model_conds):
    """Pass the second window's actual masks and packed rows through both inner forwards."""
    from comfy import ops
    from comfy.ldm.modules import attention

    runtime = SimpleNamespace(h3=comfy.h3, ops=ops, attention=attention)
    model = masked._tiny(runtime)
    inputs = masked._inputs(runtime)
    video, audio = comfy.utils.unpack_latents(noise, model_conds["latent_shapes"].cond)
    # Keep the window extents and use the tiny model's channel widths and text dimension.
    inputs.x = [video[:, :24].contiguous(), audio[:, :32].contiguous()]
    inputs.context = torch.randn(1, 9, masked.TEXT_DIM)
    inputs.payload = model_conds["minimax_payload"].cond
    masks = {key: model_conds[key].cond for key in ("denoise_mask", "audio_denoise_mask")}
    stock = masked._call(model, inputs, True, masks)
    with monkeypatch.context() as local:
        outputs, _ = masked._sharded(runtime, local, model, inputs, 2, inner=True, masks=masks)
    masked._assert_stock_bits(outputs, stock)


def test_stocks_sequential_steps_hold_the_carry_with_a_mask_and_keep_the_call_count(comfy, monkeypatch):
    """What stock's sequential sampling does with the windows (master from 2026-12-06).

    Each window samples the first steps alone, as its own sampler run without
    the context handler; from the second window on, a denoise mask holds the
    carried video rows and the overlapping audio. Then one joint run
    finishes with the handler. The window calls add up to the joint count, so
    the deadline's per-step rows hold.
    """
    if not _takes_sequential(comfy):
        # Up to 0.47 there is no sequential pass at all; the carrier refuses the input instead.
        assert not hasattr(comfy.cw.IndexListContextHandler, "sample_sequential")
        return
    wire, latent_t, steps, total = _wire(**SEQUENTIAL), 107, 2, 4
    audio_t = h3_rows.audio_t_for_frames(h3_rows.frames_for_latent_t(latent_t))
    generator = torch.Generator().manual_seed(17)
    noise, shapes = comfy.utils.pack_latents(
        [torch.randn(1, 48, latent_t, 4, 6, generator=generator),
         torch.randn(1, 64, 2, audio_t, generator=generator)])
    layout = comfy.h3.PackedLayout(9, latent_t, 4, 6, audio_t)
    cond = [{"model_conds": {"latent_shapes": comfy.conds.CONDConstant(shapes),
                             "minimax_payload": comfy.conds.CONDConstant(
                                 {"layout": layout, "keyframes": [], "audio_scale": 1.0, "seed": 0})}}]
    model = _h3_model(comfy)
    model.diffusion_model = SimpleNamespace(patch_size=(1, 2, 2))
    model.model_sampling = SimpleNamespace(
        noise_scaling=lambda sigma, noise, latent: sigma * noise + (1.0 - sigma) * latent,
        inverse_noise_scaling=lambda sigma, latent: latent)
    model.latent_shapes = shapes
    request = _request(**SEQUENTIAL)
    context_windows_render.assert_supported(request, "minimax_h3")
    context_windows_render.assert_sequential_supported(request)
    windowed = context_windows_render.apply(_patcher(comfy), request)
    handler = windowed.model_options["context_handler"]
    guider = SimpleNamespace(inner_model=model, conds={"positive": cond})
    runs = []

    spans = windows.latent_windows(latent_t, wire)

    def executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar):
        model_conds = guider.conds["positive"][0]["model_conds"]
        index = len(runs)
        if index < len(spans):
            span = spans[index]
            width = windows.audio_span(span, latent_t, audio_t)
            expected = {}
            if index:
                overlap = sorted(set(spans[index - 1]).intersection(span))
                video = torch.ones(1, 1, len(span), 4, 6)
                video[:, :, max(0, len(overlap) - handler.sequential_carry):len(overlap)] = 0
                audio = torch.ones(1, 1, 2, width)
                audio[..., :windows.audio_span(overlap, latent_t, audio_t)] = 0
                expected = {"denoise_mask": video, "audio_denoise_mask": audio}
            video_shape, audio_shape = model_conds["latent_shapes"].cond
            assert video_shape[2] == len(span) and audio_shape[3] == width
            for key in ("denoise_mask", "audio_denoise_mask"):
                if key in expected:
                    assert torch.equal(model_conds[key].cond, expected[key])
                else:
                    assert key not in model_conds
            if index == 1:
                _compare_carried_window(comfy, monkeypatch, noise, model_conds)
            callback(0, torch.full_like(noise, index + 1), noise, len(sigmas) - 1)
            if index:
                assert torch.all(latent_image[denoise_mask == 0] == index)
        runs.append((len(sigmas) - 1, "context_handler" in extra_args["model_options"],
                     denoise_mask is not None, "denoise_mask" in model_conds))
        return latent_image.clone()

    sigmas = torch.linspace(1.0, 0.0, total + 1)
    handler.sample_sequential(executor, guider, sigmas, {"model_options": windowed.model_options, "seed": 0},
                              None, noise, torch.zeros_like(noise), None, True)
    count = len(spans)
    assert count > 1
    assert runs[:count] == [(steps, False, index > 0, index > 0) for index in range(count)]
    assert runs[count:] == [(total - steps, True, False, False)]
    assert sum(run[0] for run in runs[:count]) + runs[count][0] * count == count * total


# --- a two-checkpoint render: the negative model's pass runs in windows too ----------------
#
# The activation checks price a windowed render at its largest window
# (h3_activation.largest_window_rows). With a two-checkpoint guider that holds
# only if the negative model, which carries no windows node of its own (the
# carrier refuses one there), never runs the whole clip in one call. Two stock
# behaviours make it so, one for each way the Workers run the pair, and each is
# held here against ComfyUI's own code with a recording model call.


def _packed_clip(comfy, latent_t):
    """A packed H3 latent and one processed cond for it, as the handler reads them."""
    audio_t = h3_rows.audio_t_for_frames(h3_rows.frames_for_latent_t(latent_t))
    x_in, shapes = comfy.utils.pack_latents(
        [torch.randn(1, 48, latent_t, 4, 6), torch.randn(1, 64, 2, audio_t)])

    def cond():
        payload = {"keyframes": [], "layout": comfy.h3.PackedLayout(9, latent_t, 4, 6, audio_t),
                   "audio_scale": 1.0, "seed": 0}
        return [{"model_conds": {"latent_shapes": comfy.conds.CONDConstant(shapes),
                                 "minimax_payload": comfy.conds.CONDConstant(payload)}}]

    return x_in, cond


def _record_model_calls(monkeypatch):
    """Stand in for the one function below ComfyUI's window dispatch that runs
    the model; each entry is (model, the window's latent indexes or None for a
    call outside any window, latent frames in the call)."""
    import importlib

    samplers = importlib.import_module("comfy.samplers")
    utils = importlib.import_module("comfy.utils")
    calls = []

    def outer(model, conds, x, timestep, model_options):
        window = model_options.get("transformer_options", {}).get("context_window")
        shapes = conds[0][0]["model_conds"]["latent_shapes"].cond
        video = utils.unpack_latents(x, shapes)[0]
        calls.append((model, None if window is None else list(window.index_list), video.shape[2]))
        return [torch.zeros_like(x)]

    monkeypatch.setattr(samplers, "_calc_cond_batch_outer", outer)
    return calls


def _sampler_options(comfy, guider, sigmas):
    """The options ComfyUI's sampler hands ``predict_noise``: a clone of the
    guider's own, which are its positive model's (CFGGuider.inner_sample)."""
    options = comfy.model_patcher.create_model_options_clone(guider.model_options)
    options.setdefault("transformer_options", {})["sample_sigmas"] = sigmas
    return options


def test_stocks_two_checkpoint_guider_runs_the_negative_model_in_the_positives_windows(
        comfy, monkeypatch):
    """Both checkpoints on one rank (``dual_model_guider``, a subclass of stock's
    ``Guider_DualModel`` that leaves ``predict_noise`` alone). Stock hands the
    negative pass the positive model's options, context handler included, so the
    negative model is called once per window on a window-length clip and never
    on the whole one, although its own patcher carries no handler."""
    from dgx_monarch.actor.dual_model_guider import make_both_resident_guider

    wire, latent_t = _wire(), 107
    positive = context_windows_render.apply(_patcher(comfy), _request())   # the Worker's render clone
    negative = _patcher(comfy)
    guider = make_both_resident_guider(positive, negative)
    guider.set_cfg(4.0)
    x_in, cond = _packed_clip(comfy, latent_t)
    guider.conds, guider._uncond_conds = {"positive": cond()}, cond()
    guider.inner_model, guider.uncond_inner = _h3_model(comfy), _h3_model(comfy)
    calls = _record_model_calls(monkeypatch)
    sigmas = torch.tensor([1.0, 0.5, 0.0])
    out = guider.predict_noise(x_in, sigmas[:1], _sampler_options(comfy, guider, sigmas))
    assert out.shape == x_in.shape
    expected = [list(window) for window in windows.latent_windows(latent_t, wire)]
    assert len(expected) > 1 and max(map(len, expected)) < latent_t
    for model in (guider.inner_model, guider.uncond_inner):
        mine = [(window, frames) for called, window, frames in calls if called is model]
        assert [window for window, _frames in mine] == expected
        assert [frames for _window, frames in mine] == [len(window) for window in expected]
    assert len(calls) == 2 * len(expected), "no call of either model outside the windows"
    assert "context_handler" not in negative.model_options
    assert "context_handler" in guider.model_options


def test_the_rank_that_renders_only_the_negative_model_windows_it_by_its_own_handler(
        comfy, monkeypatch):
    """One checkpoint a rank (``dual_model_cfg``): the second rank renders the
    negative model as its own model. The Worker puts the request's windows on
    the clone of whichever model its rank renders, and the split guider hands
    ComfyUI that clone's options, so this rank's pass is windowed as well."""
    import importlib

    from dgx_monarch.actor import dual_model_cfg

    wire, latent_t = _wire(), 107
    request = _request()
    request["uncond_model"] = {"unet_name": "negative.safetensors"}
    rendered = context_windows_render.apply(_patcher(comfy), request)      # this rank's clone
    assert isinstance(rendered.model_options["context_handler"], comfy.cw.IndexListContextHandler)

    class _Group:
        @staticmethod
        def all_gather(local, dim=0):
            return torch.cat([local, local], dim=dim)                      # its peer's reply

    distributed = SimpleNamespace(get_cfg_group=lambda: _Group)
    for name in ("xfuser", "xfuser.core"):
        monkeypatch.setitem(sys.modules, name, importlib.import_module("types").ModuleType(name))
    monkeypatch.setitem(sys.modules, "xfuser.core.distributed", distributed)
    monkeypatch.setattr(dual_model_cfg, "_SPLIT_GUIDER_CLASS", None)       # bound to this ComfyUI import
    guider = dual_model_cfg._split_guider_class()(rendered, "negative", [[torch.zeros(1, 4, 8), {}]], 4.0)
    x_in, cond = _packed_clip(comfy, latent_t)
    guider.conds, guider.inner_model = {"negative": cond()}, _h3_model(comfy)
    calls = _record_model_calls(monkeypatch)
    sigmas = torch.tensor([1.0, 0.5, 0.0])
    out = guider.predict_noise(x_in, sigmas[:1], _sampler_options(comfy, guider, sigmas))
    assert out.shape == x_in.shape
    expected = [list(window) for window in windows.latent_windows(latent_t, wire)]
    assert [window for _model, window, _frames in calls] == expected
    assert [frames for _model, _window, frames in calls] == [len(window) for window in expected]
