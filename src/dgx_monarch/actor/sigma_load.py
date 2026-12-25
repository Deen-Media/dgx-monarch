"""Authorize a Basic Scheduler load against a single current setup and price."""
from __future__ import annotations

import socket
from typing import Any

from ..loader_options import validate_model_spec_weight_dtype
from ..mesh_capacity_consent import RESIDENCY_MODE_CAPACITY_CONSENT
from . import worker_env

_MAX_EXPANDED_STEPS = 1_000_000


def validate_inputs(scheduler: str, steps: int, denoise: float) -> None:
    """Bound stock's temporary grid before the driver or a Worker loads a model."""
    if not isinstance(scheduler, str) or not scheduler.strip():
        raise ValueError("Basic Scheduler requires a scheduler name")
    if type(steps) is not int or not 1 <= steps <= 10_000:
        raise ValueError("Basic Scheduler steps must be an integer from 1 to 10000")
    if type(denoise) not in (int, float) or not 0 <= denoise <= 1:
        raise ValueError("Basic Scheduler denoise must be a number between zero and one")
    if denoise == 0:
        return
    # First exclude divisors too small even for one step, without dividing by
    # them. Near the boundary use the same floating quotient and truncation
    # as stock, so an expansion of 1000000.75 still takes 1000000 steps.
    if (denoise < 1 / (_MAX_EXPANDED_STEPS + 2)
            or steps / denoise >= _MAX_EXPANDED_STEPS + 1):
        raise ValueError(
            "Basic Scheduler would calculate more than 1000000 steps before slicing "
            "the schedule. Reduce steps or increase denoise.")


def single_model_authority(mode: object, grant: Any) -> bool:
    """Whether a single-model load carries a grant exactly when its mode needs one.

    ``required`` needs an identity gate PASS and ``capacity_consent`` a capacity
    rescue; the other two modes must not carry a grant. The driver and every
    Worker then check what the grant is bound to, as they do for a render
    (mesh_residency.assert_normal_render_residency_grant).
    """
    if mode in ("required", RESIDENCY_MODE_CAPACITY_CONSENT):
        return isinstance(grant, dict)
    return mode in ("stock", "operator_off") and grant is None


def validate(model_spec: dict, request: dict | None, scheduler: str, steps: int, denoise: float) -> None:
    """Reject a missing or misdirected envelope before submitting GPU work."""
    validate_inputs(scheduler, steps, denoise)
    if (not isinstance(model_spec, dict) or not isinstance(model_spec.get("unet_name"), str)
            or not model_spec["unet_name"] or not isinstance(request, dict)
            or request.get("model") != model_spec
            or not isinstance(request.get("_dgxm_sigma_price"), dict)
            or request.get("_dgxm_fleet_residency_grant") is not None
            or request.get("_dgxm_fleet_job") or request.get("uncond_model") is not None
            or not isinstance(request.get("_dgxm_artifact_sets"), list)
            or len(request["_dgxm_artifact_sets"]) != 1):
        raise RuntimeError("Scheduler load requires a matching single-model request and price")
    if not single_model_authority(request.get("_dgxm_normal_residency_mode"),
                                  request.get("_dgxm_normal_residency_grant")):
        raise RuntimeError("Scheduler load lacks a single-model residency authorization")


def compute(worker, model_spec, request, scheduler, steps, denoise, identity):
    """Run on the GPU executor under the same lock as setup and policy changes."""
    from ..adapters import family_supports_dual_model_cfg
    from ..sigma_price import require_worker_price

    validate(model_spec, request, scheduler, steps, denoise)
    validate_model_spec_weight_dtype(request["model"])
    setup = worker._setup_key
    if (setup is None or len(setup) < 12 or worker._setup_cleanup_failed
            or request.get("sage_kernel") != setup[10] or request.get("sync_ulysses") is not setup[11]):
        raise RuntimeError("Scheduler load requires the authorized attention and current setup")
    model = request["model"]
    artifacts = worker_env.verify_sample_artifact_authorization(worker, request, identity)
    price = request["_dgxm_sigma_price"]
    must_skip = require_worker_price(worker, model, price)
    host = socket.gethostname()
    actor = price["actors"][worker.rank]
    if actor["host"] != host:
        raise RuntimeError("Scheduler price belongs to a different Worker")
    skip = worker._dual_model_cfg2_nonleader(model)
    # A billed actor can still be the nonleader. Its exact role must survive
    # the final header check even when pricing did not discount it.
    expected = (worker.rank == 1 and actor["cfg_rank"] == 1 and actor["family"] is not None
                and family_supports_dual_model_cfg(actor["family"]))
    if (must_skip and not skip) or skip is not expected:
        raise RuntimeError("Scheduler owner changed since the conditional price")
    values = worker._compute_sigmas_impl(model, scheduler, steps, denoise, checked=(skip, artifacts[0]))
    return {"host": host, "rank": worker.rank, "world": worker.world, "operation": price["operation"],
                "generation": worker._setup_generation, "skipped": skip, "sigmas": values}
