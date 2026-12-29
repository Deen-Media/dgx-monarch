"""Distinguish the activation peak from the negative calls guaranteed at every step."""
from __future__ import annotations

import sys
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import custom_guidance, driver_exit, h3_activation, h3_rows, mesh_safety
from dgx_monarch.adapters import stream_rows
from dgx_monarch.nodes import auto_streams, render_preflight, render_rows, samplers
from dgx_monarch.nodes.called_rows import CALLED_ROWS_METADATA_KEY

_TAG = render_preflight.CFG_KEEPS_UNCOND_METADATA_KEY
_MISSING = object()


def sample_gradient_estimation(*args, cfg_pp=False, **kwargs):
    pytest.fail("pricing ran a sampler")


def res_multistep(*args, cfg_pp=False, **kwargs):
    pytest.fail("pricing ran a sampler")


class KSAMPLER:
    def __init__(self, operation, extra=_MISSING):
        self.sampler_function = operation
        self.extra_options = {} if extra is _MISSING else {"cfg_pp": extra}
        self.inpaint_options = {}

    def sample(self, *args, **kwargs):
        pytest.fail("pricing called sample")


@pytest.fixture
def submit(monkeypatch):
    """Supply a synthetic registry and stop the real node at its wire handoff."""
    registry = SimpleNamespace(sample_gradient_estimation=sample_gradient_estimation,
                               res_multistep=res_multistep)
    monkeypatch.setitem(sys.modules, "comfy.samplers", SimpleNamespace(KSAMPLER=KSAMPLER))
    monkeypatch.setitem(sys.modules, "comfy.k_diffusion", SimpleNamespace(sampling=registry))
    monkeypatch.setattr(driver_exit, "hold_at_entry", lambda: None)
    monkeypatch.setattr(driver_exit, "hold_after_failure", lambda cause: None)
    monkeypatch.setattr(samplers.requeue_price, "price_cached_loader", lambda *args: None)
    monkeypatch.setattr(stream_rows, "unet_config", lambda path: {})
    monkeypatch.setattr(auto_streams, "header_heads", lambda path: (56,))
    captures = []

    def capture(model, request, latent, cfg_value, steps_hint):
        captures.append((request, latent, cfg_value))
        return {"samples": latent["samples"], "_dgxm_denoised": object()}

    monkeypatch.setattr(samplers, "run_render", capture)

    def send(sampler, *, delayed=False, schedule=(0.8, 0.0)):
        spec = {"kind": "cfg", "cfg": 1.0,
                "positive": [[SimpleNamespace(shape=(1, 8, 8)), {}]],
                "negative": [[SimpleNamespace(shape=(1, 9, 8)), {"start_percent": 0.7} if delayed else {}]]}
        packet = {"model": SimpleNamespace(mesh=SimpleNamespace(topology_preset="auto")),
                  "cfg": 1.0, "spec": spec}
        latent = {"samples": SimpleNamespace(shape=(1, 24, 1, 8, 8)), _TAG: True}
        sigmas = torch.tensor(schedule, dtype=torch.float32, device="cpu")
        samplers.DGXMonarchSamplerCustom().sample(SimpleNamespace(seed=1), packet, sampler, sigmas, latent)
        assert len(captures) == 1 and latent[_TAG] is True
        request, tagged, value = captures.pop()
        assert request["sampler_object"] is sampler and request["guider"] is spec
        assert request["sigmas"].shape == sigmas.shape
        return request, tagged, value

    yield send
    assert not captures


def _check_route(captured, *, forced, whole):
    request, latent, cfg = captured
    assert latent.get(_TAG) == (render_preflight.CUSTOM_UNCOND if forced else None)
    assert render_rows.h3_calls_per_step(request, latent, cfg) == 1 + int(whole)
    tags = auto_streams.call_tags("synthetic", "minimax_h3_image", latent["samples"].shape, 4,
                                  True, latent[CALLED_ROWS_METADATA_KEY])
    assert tags["stream_rows"] == ((24, 25) if whole else (24,))


def _peak(request, latent):
    return h3_rows.rows_from_request(request, latent, image=True).text


@pytest.mark.parametrize("operation", [sample_gradient_estimation, res_multistep])
@pytest.mark.parametrize("bound,extra,active", [
    (_MISSING, _MISSING, False), (_MISSING, False, False), (_MISSING, 0.0, False),
    (True, 0, False), (0, -0.5, True), (1, _MISSING, True),
])
def test_effective_option_reaches_the_actual_activation_budget(monkeypatch, submit, operation, bound, extra, active):
    fn = operation if bound is _MISSING else partial(operation, cfg_pp=bound)
    sampler = KSAMPLER(fn, extra)
    captured = submit(sampler)
    _check_route(captured, forced=active, whole=active)
    request, latent, _ = captured
    assert custom_guidance.forces_negative(sampler) is active

    # The sampled grid has 30 rows, unlike the incoming latent's 16.
    # Price the positive to exact fit. One more row must cause a refusal.
    sampled = (1, 24, 1, 10, 12)
    budget = h3_activation.activation_bytes_for(h3_rows.H3Rows(video=30, text=8), 2)
    monkeypatch.setattr(h3_activation, "preflight_disabled", lambda: False)
    monkeypatch.setattr(mesh_safety, "gpu_is_integrated", lambda: True)
    monkeypatch.setattr(mesh_safety, "mem_available_bytes", lambda: budget)
    monkeypatch.setattr(h3_activation.driver_footprint, "reserve_bytes", lambda args: 0)
    monkeypatch.setattr(h3_activation.driver_footprint, "file_size_bytes", lambda path: 0)
    checked = []
    guard = h3_activation.h3_activation_preflight

    def observe(estimate, *, unet_name):
        checked.append(estimate.rows.total)
        return guard(estimate, unet_name=unet_name)

    monkeypatch.setattr(h3_activation, "h3_activation_preflight", observe)

    def price():
        h3_activation.preflight_h3_activation_for_request(
            SimpleNamespace(mesh=SimpleNamespace(world=2)), request, latent,
            family="minimax_h3_image", path="synthetic", unet_name="synthetic",
            credit=True, latent_shape=sampled)

    if active:
        with pytest.raises(mesh_safety.StockLoadCapacityError, match="39 rows"):
            price()
    else:
        price()
    assert checked == [38 + int(active)]


class Unknown(int):
    def __bool__(self):
        pytest.fail("pricing called third-party truth")


@pytest.mark.parametrize("case", ["truth", "tensor", "text", "null", "corrupt", "override", "subclass",
                                  "same_name", "positional", "absent", "missing_operation", "missing_schedule"])
def test_uncertainty_costs_the_larger_call_without_forcing_a_route(submit, case):
    sampler = KSAMPLER(sample_gradient_estimation, False)
    if case == "truth":
        sampler.extra_options["cfg_pp"] = Unknown(0)
    elif case == "tensor":
        sampler.extra_options["cfg_pp"] = torch.tensor([0, 1], device="cpu")
    elif case == "text":
        sampler.extra_options["cfg_pp"] = "false"
    elif case == "null":
        sampler.extra_options["cfg_pp"] = None
    elif case == "corrupt":
        sampler.extra_options = None
    elif case == "override":
        sampler.sample = res_multistep
    elif case == "subclass":
        class Other(KSAMPLER):
            pass

        sampler = Other(sample_gradient_estimation, False)
    elif case == "same_name":
        def different(*args, **kwargs):
            pytest.fail("pricing ran an unrelated callable")

        different.__name__ = "sample_gradient_estimation"
        sampler.sampler_function = different
    elif case == "positional":
        sampler.sampler_function = partial(sample_gradient_estimation, 1)
    elif case == "missing_operation":
        del sampler.sampler_function
    captured = submit(sampler)
    _check_route(captured, forced=False, whole=False)
    request, latent, _ = captured
    if case == "absent":
        del request["sampler_object"]
    elif case == "missing_schedule":
        del request["sigmas"]
    assert _peak(request, latent) == 9


def test_reused_sampler_rechecks_effective_options_and_delayed_peak(submit):
    sampler = KSAMPLER(partial(res_multistep, cfg_pp=False), 1)
    delayed = submit(sampler, delayed=True)
    _check_route(delayed, forced=True, whole=False)
    assert _peak(*delayed[:2]) == 9
    sampler.extra_options["cfg_pp"] = False
    plain = submit(sampler)
    _check_route(plain, forced=False, whole=False)
    assert _peak(*plain[:2]) == 8
    # A stale stamp cannot discount either direction of a disagreement.
    assert _peak(*delayed[:2]) == 9
    sampler.extra_options["cfg_pp"] = 1
    assert _peak(*plain[:2]) == 9


def test_an_alias_does_not_override_the_registered_operation(submit):
    alias = sample_gradient_estimation
    sampler = KSAMPLER(partial(alias, cfg_pp=Unknown(0)), False)
    captured = submit(sampler)
    _check_route(captured, forced=False, whole=False)
    request, latent, _ = captured
    assert _peak(request, latent) == 8
    # The wire still carries the same partial, but its bound flag is now
    # effective. Reading that flag must not call its truth method.
    del sampler.extra_options["cfg_pp"]
    assert _peak(request, latent) == 9


def test_only_a_valid_single_sigma_is_a_zero_step_request(submit):
    sampler = KSAMPLER(res_multistep, True)
    with pytest.raises(ValueError, match="sigmas"):
        submit(sampler, schedule=(float("nan"),))
    idle = submit(sampler, schedule=(0.8,))
    _check_route(idle, forced=False, whole=False)
    assert _peak(*idle[:2]) == 8


@pytest.mark.parametrize("replacement", ["function", "descriptor"])
def test_replacing_the_class_method_revokes_an_accepted_price(monkeypatch, submit, replacement):
    def sample(self, *args, **kwargs):
        pytest.fail("pricing called the replacement method")

    class Descriptor:
        def __get__(self, instance, owner):
            pytest.fail("pricing bound a third-party descriptor")

    sampler = KSAMPLER(sample_gradient_estimation, False)
    request, latent, _ = submit(sampler)
    assert _peak(request, latent) == 8
    # Keep the class, instance, function and explicit option identical.
    # The new method need not honor any of those options.
    with monkeypatch.context() as patch:
        patch.setattr(KSAMPLER, "sample", sample if replacement == "function" else Descriptor())
        assert _peak(request, latent) == 9
    assert _peak(request, latent) == 8


@pytest.mark.parametrize("change", ["enabled", "opaque", "removed"])
def test_recheck_the_live_keyword_default(monkeypatch, submit, change):
    operation = sample_gradient_estimation
    request, latent, _ = submit(KSAMPLER(operation))
    assert _peak(request, latent) == 8
    defaults = operation.__kwdefaults__
    if change == "removed":
        monkeypatch.delitem(defaults, "cfg_pp")
    else:
        monkeypatch.setitem(defaults, "cfg_pp", True if change == "enabled" else Unknown(0))
    assert _peak(request, latent) == 9


def test_recheck_the_live_positional_default(monkeypatch, submit):
    def operation(model, x, sigmas, extra_args=None, cfg_pp=False, eta=0.0):
        pytest.fail("pricing called the registered operation")

    registry = sys.modules["comfy.k_diffusion"].sampling
    monkeypatch.setattr(registry, "res_multistep", operation)
    request, latent, _ = submit(KSAMPLER(operation))
    assert _peak(request, latent) == 8
    # The trailing option stays falsey. Its value says nothing about cfg_pp.
    operation.__defaults__ = (None, True, 0.0)
    assert _peak(request, latent) == 9


def test_overridden_defaults_do_not_decide_the_peak(monkeypatch, submit):
    sampler = KSAMPLER(partial(res_multistep, cfg_pp=False))
    request, latent, _ = submit(sampler)
    assert _peak(request, latent) == 8
    monkeypatch.setitem(res_multistep.__kwdefaults__, "cfg_pp", Unknown(0))
    assert _peak(request, latent) == 8
    sampler.sampler_function.keywords["cfg_pp"] = True
    assert _peak(request, latent) == 9
    sampler.extra_options["cfg_pp"] = 0
    assert _peak(request, latent) == 8


@pytest.mark.parametrize("decorated", [False, True], ids=["plain", "no_grad"])
def test_recheck_the_accepted_operation_code(monkeypatch, submit, decorated):
    def body(model, x, sigmas, cfg_pp=False, **kwargs):
        pytest.fail("pricing called the original operation")

    def replacement(model, x, sigmas, cfg_pp=False, **kwargs):
        pytest.fail("pricing called the changed operation")

    # Create a local wrapper without entering its context or running the body.
    operation = torch.no_grad()(body) if decorated else body
    registry = sys.modules["comfy.k_diffusion"].sampling
    monkeypatch.setattr(registry, "sample_gradient_estimation", operation)
    request, latent, _ = submit(KSAMPLER(operation))
    assert _peak(request, latent) == 8
    original = body.__code__
    with monkeypatch.context() as patch:
        patch.setattr(body, "__code__", replacement.__code__)
        assert body.__defaults__ == (False,)
        assert request["sampler_object"].sampler_function is operation
        changed = _peak(request, latent)
    assert body.__code__ is original
    assert _peak(request, latent) == 8
    assert changed == 9


def _local_body():
    def body(model, x, sigmas, cfg_pp=False, **kwargs):
        pytest.fail("pricing ran a local sampler")

    return body


@pytest.mark.parametrize("name", ["sample_gradient_estimation", "res_multistep"])
@pytest.mark.parametrize("change", ["outer_code", "target"])
def test_recheck_the_no_grad_binding(monkeypatch, submit, name, change):
    body = _local_body()
    operation = torch.no_grad()(body)
    # Reproduce the current Torch frame rename even on older versions.
    operation.__code__ = operation.__code__.replace(co_name="no_grad", co_qualname="no_grad")
    original = operation.__code__
    cells = dict(zip(original.co_freevars, operation.__closure__, strict=True))
    target = cells["func"]
    monkeypatch.setattr(sys.modules["comfy.k_diffusion"].sampling, name, operation)
    request, latent, _ = submit(KSAMPLER(operation))
    assert _peak(request, latent) == 8
    with monkeypatch.context() as patch:
        if change == "outer_code":
            patch.setattr(operation, "__code__", original.replace())
            assert operation.__code__ is not original
        else:
            other = _local_body()
            assert other is not body and other.__code__ is body.__code__
            patch.setattr(target, "cell_contents", other)
            assert _peak(request, latent) == 9
            # Even a consistent closure and marker now name a different body.
            patch.setattr(operation, "__wrapped__", other)
        changed = _peak(request, latent)
    assert operation.__code__ is original
    assert operation.__wrapped__ is target.cell_contents is body
    assert _peak(request, latent) == 8
    assert changed == 9


@pytest.mark.parametrize("name", ["sample_gradient_estimation", "res_multistep"])
def test_no_grad_frame_name_alone_is_not_proof(monkeypatch, submit, name):
    operation = torch.no_grad()(_local_body())
    code = operation.__code__
    operation.__code__ = code.replace(co_name="no_grad", co_qualname="no_grad",
                                      co_firstlineno=code.co_firstlineno + 1)
    monkeypatch.setattr(sys.modules["comfy.k_diffusion"].sampling, name, operation)
    request, latent, _ = submit(KSAMPLER(operation))
    assert _peak(request, latent) == 9


@pytest.mark.parametrize("name", ["sample_gradient_estimation", "res_multistep"])
@pytest.mark.parametrize("decorated", [False, True], ids=["plain", "no_grad"])
def test_pricing_releases_the_local_operation(monkeypatch, submit, name, decorated):
    from weakref import ref

    def price_once():
        body = _local_body()
        operation = torch.no_grad()(body) if decorated else body
        with monkeypatch.context() as patch:
            patch.setattr(sys.modules["comfy.k_diffusion"].sampling, name, operation)
            request, latent, _ = submit(KSAMPLER(operation))
            assert _peak(request, latent) == 8
        return ref(body), ref(operation)

    # The acyclic locals leave scope without running a global collection.
    body_ref, operation_ref = price_once()
    assert operation_ref() is None
    assert body_ref() is None
