"""The Worker releases what stock's sampler marked ephemeral, after each sample.

ComfyUI after 0.47 loads a writable model's state for one sampling run
(``CFGGuider.inner_sample``: Qwen Image 2.1's prefix K/V cache under dynamic
VRAM with cache device ``auto``), registers it with
``register_ephemeral_model``, and its executor calls
``cleanup_ephemeral_models`` in the ``finally`` around each node. A Worker
samples outside that executor, so ``run_sample`` wraps its sampler call in
``comfy_ephemeral.ephemeral_models_released``. The real-ComfyUI cases run in the
comfy-canary job against master and the newest release (``COMFYUI_DIR``);
elsewhere they skip.

Under comfy-managed residency the executor also closes the allocation graph,
returns the cast buffers and lets go of the pins after each node, and the
Worker does the same after each sample.
"""
from __future__ import annotations

import ast
import inspect
import sys
import textwrap
import types

import pytest
import torch

from dgx_monarch.actor import comfy_ephemeral, sample_protocol
from dgx_monarch.refusal import RefusalClass, parse_leading_refusal_tag, refusal
from real_comfy_helpers import real_comfy


def _stock(monkeypatch, cleanup=None):
    """Put a stand-in ``comfy.model_management`` in place, with or without the clean-up."""
    management = types.ModuleType("comfy.model_management")
    if cleanup is not None:
        management.cleanup_ephemeral_models = cleanup
    package = types.ModuleType("comfy")
    package.model_management = management
    monkeypatch.setitem(sys.modules, "comfy", package)
    monkeypatch.setitem(sys.modules, "comfy.model_management", management)
    return management


def test_without_stocks_clean_up_the_release_does_nothing(monkeypatch):
    monkeypatch.delitem(sys.modules, "comfy.model_management", raising=False)
    comfy_ephemeral.release_ephemeral_models()  # nothing loaded, nothing registered, nothing imported
    assert "comfy.model_management" not in sys.modules
    _stock(monkeypatch)
    seen = []
    comfy_ephemeral.release_ephemeral_models()
    with comfy_ephemeral.ephemeral_models_released():
        seen.append("sample")
    assert seen == ["sample"]


def test_the_release_runs_after_the_sample_and_after_a_refusal(monkeypatch):
    seen: list[str] = []
    _stock(monkeypatch, cleanup=lambda: seen.append("release"))
    with comfy_ephemeral.ephemeral_models_released():
        seen.append("sample")
    assert seen == ["sample", "release"]

    seen.clear()
    refused = RuntimeError(refusal(RefusalClass.PHYSICS, "this render refuses. Use one GPU instead."))
    with pytest.raises(RuntimeError) as caught, comfy_ephemeral.ephemeral_models_released():
        seen.append("sample")
        raise refused
    assert caught.value is refused
    assert seen == ["sample", "release"]


class _Cancel(BaseException):
    """Stands in for a cancel that is not an ordinary Exception."""


def test_a_failed_release_keeps_the_samples_own_error(monkeypatch):
    def failing():
        raise RuntimeError("the release failed")

    _stock(monkeypatch, cleanup=failing)
    refused = RuntimeError(refusal(RefusalClass.PHYSICS, "this render refuses. Use one GPU instead."))
    with pytest.raises(RuntimeError) as caught, comfy_ephemeral.ephemeral_models_released():
        raise refused
    assert caught.value is refused
    tag = parse_leading_refusal_tag(str(caught.value))
    assert tag is not None and tag.refusal_class is RefusalClass.PHYSICS

    cancel = _Cancel("cancelled")
    with pytest.raises(_Cancel) as cancelled, comfy_ephemeral.ephemeral_models_released():
        raise cancel
    assert cancelled.value is cancel


@pytest.mark.parametrize("kind", [ValueError, RuntimeError])  # RuntimeError: torch's CUDA errors
def test_a_failed_release_after_a_good_sample_fails_the_render_and_says_why(monkeypatch, kind):
    failed = kind("the release failed")

    def failing():
        raise failed

    _stock(monkeypatch, cleanup=failing)
    with pytest.raises(RuntimeError) as caught, comfy_ephemeral.ephemeral_models_released():
        pass
    text = str(caught.value)
    assert caught.value is not failed and caught.value.__cause__ is failed
    assert text.startswith("The sample finished, but its result was dropped because ComfyUI's "
                           "release of its one-run model state failed: ")
    assert f"{kind.__name__}('the release failed')" in text
    assert "This Worker may still hold that state" in text
    assert "to clear it, finish or stop every other render on these Workers, then run `dgxm restart`. ComfyUI" in text
    assert parse_leading_refusal_tag(text) is None  # a failure, not a refusal

    cancel = _Cancel("cancelled during the release")

    def cancelled():
        raise cancel

    _stock(monkeypatch, cleanup=cancelled)
    with pytest.raises(_Cancel) as stopped, comfy_ephemeral.ephemeral_models_released():
        pass
    assert stopped.value is cancel


def _managed(monkeypatch, seen, *, enabled=True, failing=None):
    """Stand-ins for every module the managed steps call, recording the calls in order."""
    def step(name):
        def run():
            seen.append(name)
            if name == failing:
                raise RuntimeError(f"{name} failed")
        return run

    management = _stock(monkeypatch, cleanup=step("ephemeral states"))
    management.reset_cast_buffers = step("cast buffers")
    pins = {"gpu": {"active": True}}
    dynamic = types.SimpleNamespace(is_dynamic=lambda: True, load_device="gpu",
                                    model=types.SimpleNamespace(dynamic_pins=pins))
    management.loaded_models = lambda: [None, types.SimpleNamespace(is_dynamic=lambda: False), dynamic]
    comfy = sys.modules["comfy"]
    for name, attributes in (("memory_management", {"aimdo_enabled": enabled}),
                             ("model_prefetch", {"cleanup_prefetch_queues": step("prefetch queues")})):
        module = types.ModuleType(f"comfy.{name}")
        vars(module).update(attributes)
        setattr(comfy, name, module)
        monkeypatch.setitem(sys.modules, f"comfy.{name}", module)
    aimdo = types.ModuleType("comfy_aimdo")
    aimdo.model_vbar = types.ModuleType("comfy_aimdo.model_vbar")
    aimdo.model_vbar.vbars_reset_watermark_limits = step("watermarks")
    monkeypatch.setitem(sys.modules, "comfy_aimdo", aimdo)
    monkeypatch.setitem(sys.modules, "comfy_aimdo.model_vbar", aimdo.model_vbar)
    return pins["gpu"]


def test_under_managed_residency_the_release_takes_the_executors_steps_in_order(monkeypatch):
    seen: list[str] = []
    pins = _managed(monkeypatch, seen)
    with comfy_ephemeral.ephemeral_models_released():
        seen.append("sample")
    assert seen == ["sample", "prefetch queues", "cast buffers", "watermarks", "ephemeral states"]
    assert pins["active"] is False


def test_without_managed_residency_only_the_ephemeral_states_are_released(monkeypatch):
    seen: list[str] = []
    pins = _managed(monkeypatch, seen, enabled=False)
    with comfy_ephemeral.ephemeral_models_released():
        seen.append("sample")
    assert seen == ["sample", "ephemeral states"]
    assert pins["active"] is True


def test_a_failed_managed_step_still_releases_the_states_and_fails_the_render(monkeypatch):
    seen: list[str] = []
    _managed(monkeypatch, seen, failing="prefetch queues")
    with (pytest.raises(RuntimeError, match=r"its result was dropped.*prefetch queues failed"),
          comfy_ephemeral.ephemeral_models_released()):
        pass
    assert seen == ["prefetch queues", "ephemeral states"]


def test_run_sample_calls_every_sampler_inside_the_release():
    tree = ast.parse(textwrap.dedent(inspect.getsource(sample_protocol.run_sample)))
    samplers = {"run_ksampler", "run_custom"}
    inside: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        if not any(isinstance(item.context_expr, ast.Call)
                   and ast.unparse(item.context_expr.func).endswith("ephemeral_models_released")
                   for item in node.items):
            continue
        inside |= {ast.unparse(call.func) for stmt in node.body for call in ast.walk(stmt)
                   if isinstance(call, ast.Call) and ast.unparse(call.func) in samplers}
    every = [ast.unparse(call.func) for call in ast.walk(tree)
             if isinstance(call, ast.Call) and ast.unparse(call.func) in samplers]
    assert inside == samplers, "run_sample samples outside the ephemeral release"
    assert sorted(every) == sorted(samplers), "run_sample calls a sampler twice or not at all"


# --- against a real ComfyUI -----------------------------------------------------------


def _tiny() -> torch.nn.Module:
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))


def _held(management, held) -> tuple:
    """What a residency setting relies on: the loaded entry, the model and its weights."""
    entries = [entry for entry in management.current_loaded_models if entry.model is held]
    assert len(entries) == 1, "the held model is not loaded once"
    model = held.model
    return (id(entries[0]), id(model),
            tuple((name, str(p.device), p.data_ptr()) for name, p in model.named_parameters()),
            getattr(model, "model_loaded_weight_memory", None),
            sorted(held.attachments))


def _load_held(patcher_module, management):
    cpu = torch.device("cpu")
    held = patcher_module.ModelPatcher(_tiny(), load_device=cpu, offload_device=cpu)
    management.load_models_gpu([held])
    return held


def test_the_worker_releases_stocks_ephemeral_state_and_leaves_a_held_model_in_place():
    with real_comfy("ephemeral-release", "comfy.model_management", "comfy.model_patcher") as (
            _ops, management, patcher_module):
        held = _load_held(patcher_module, management)
        if not hasattr(management, "cleanup_ephemeral_models"):
            # 0.47.0 and earlier: the sampler registers nothing, so the release has nothing to do.
            assert not hasattr(management, "register_ephemeral_model")
            before = _held(management, held)
            with comfy_ephemeral.ephemeral_models_released():
                pass
            assert _held(management, held) == before
            return

        import comfy.model_state

        assert management.EPHEMERAL_MODELS == []
        with comfy_ephemeral.ephemeral_models_released():
            # What CFGGuider.inner_sample does with a writable model before it samples.
            state = comfy.model_state.ModelState()
            state.load(_tiny(), torch.device("cpu"))
            management.register_ephemeral_model(state)
            own = state.patcher
            assert own is not None and own is not held
            assert own.attachments.get("model_state") is not None
            before = _held(management, held)
            entries = list(management.current_loaded_models)
        assert management.EPHEMERAL_MODELS == [], "the Worker left stock's ephemeral state registered"
        assert state.patcher is None and "model_state" not in own.attachments
        assert _held(management, held) == before, "the release touched the held model"
        after = list(management.current_loaded_models)
        assert len(after) == len(entries) and all(a is b for a, b in zip(after, entries, strict=True))


def test_the_held_model_check_sees_a_clean_up_that_unloads(monkeypatch):
    """The check above is not empty: a clean-up that unloads every model fails it."""
    with real_comfy("ephemeral-release-unload", "comfy.model_management", "comfy.model_patcher") as (
            _ops, management, patcher_module):
        held = _load_held(patcher_module, management)
        before = _held(management, held)
        monkeypatch.setattr(management, "cleanup_ephemeral_models", management.unload_all_models,
                            raising=False)
        with comfy_ephemeral.ephemeral_models_released():
            pass
        with pytest.raises(AssertionError, match="not loaded once"):
            _held(management, held)
        assert before[0] not in {id(entry) for entry in management.current_loaded_models}


class _Graph:
    """Stands in for comfy-aimdo's allocation graph, which needs a GPU."""

    rogue_count = 0

    def __init__(self):
        self.calls: list[str] = []

    def push(self):
        self.calls.append("push")

    def pop(self):
        self.calls.append("pop")

    def abort(self):
        self.calls.append("abort")


@pytest.mark.parametrize("refused", [False, True], ids=["closed", "left open by a refusal"])
def test_no_allocation_graph_outlives_the_sample(monkeypatch, refused):
    """ComfyUI keeps the graph in a table by thread, and only its end-of-node clean-up removes it."""
    with real_comfy("ephemeral-release-graph", "comfy.model_management", "comfy.model_patcher") as (
            _ops, _management, _patcher_module):
        import comfy.memory_management
        import comfy.model_prefetch as prefetch
        import comfy_aimdo.malloc_graph
        import comfy_kitchen

        graph = _Graph()
        monkeypatch.setattr(comfy.memory_management, "aimdo_enabled", True)
        monkeypatch.setattr(prefetch, "malloc_graph_enabled", lambda _device: True)
        monkeypatch.setattr(comfy_aimdo.malloc_graph, "record", lambda *_args: graph)
        monkeypatch.setattr(comfy_kitchen, "set_allocation_context", lambda _context: None, raising=False)
        monkeypatch.setattr(prefetch, "_warmup_blas", lambda _device: None, raising=False)  # 0.49: a GPU call
        error = RuntimeError("the forward refused")
        try:
            with comfy_ephemeral.ephemeral_models_released():
                # What a stock model forward does around its blocks, with no try around the end.
                prefetch.malloc_graph_begin(torch.device("cpu"))
                assert prefetch.malloc_graph_recording()
                if refused:
                    raise error
                prefetch.malloc_graph_end()
        except RuntimeError as caught:
            assert refused and caught is error
        assert not prefetch.MALLOC_GRAPHS
        assert graph.calls == (["abort"] if refused else ["pop"])
