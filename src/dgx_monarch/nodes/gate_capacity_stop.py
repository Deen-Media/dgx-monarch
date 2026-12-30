"""Stop an identity ceremony whose request cannot fit the path it would prove.

An ordinary residency ceremony (no FSDP clean-reload scope) runs the render
site's capacity checks for the whole request first, priced for the residency
it is about to prove (:func:`ceremony_activation_preflight`), and only then
writes its RETESTING row (``gate_ceremony``), the same place the FSDP proof
prices its clean reload. A refusal there means no proof render could finish,
so the ceremony runs none. It records one terminal INCONCLUSIVE row in the
vocabulary of the FSDP proof's capacity stop
(``fsdp_reload_price.record_capacity_stop``) and raises
:class:`CeremonyCapacityStop`, with no RETESTING row, no process-local verdict
and no lever taken. On the automatic path the render it gates then dispatches
on stock residency, because no PASS authorizes more, and the next request of
the combination meets the same check (docs/DESIGN.md, "Where the ceremony
cannot help").
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .. import residency_mode
from ..compile_policy import compile_dit_blocks_slab
from ..driver_unload import CAPACITY_REFUSALS
from ..error_utils import failure_text, safe_call
from ..fsdp_reload_price import (
    CAPACITY_CROSS_MODE,
    CAPACITY_STOP_VERDICT,
    capacity_classification,
)
from ..gate_ledger_withdrawal import NAME_NOT_DURABLE
from ..log import get_logger
from . import render_preflight

log = get_logger(__name__)


class CeremonyCapacityStop(RuntimeError):
    """The ceremony stopped before its proof render: the request cannot fit.

    Its text is the refusal's own, class tag and budget first, so the guard's
    class and remedy stay on the wire, with one sentence added. Not a
    ``StockLoadCapacityError``: the refusal it carries may be a render memory
    refusal, which stays outside that family on purpose (render_memory_price).
    """


def ceremony_activation_preflight(model: Any, request: dict, latent: dict) -> None:
    """The render site's capacity checks for the path a ceremony would prove.

    ``model`` carries the ceremony's own worker policy, so the driver footprint
    check prices that residency. The DiT is credited when the residency record
    holds it (a load or render of it reached the Workers, the loader node's
    eager load under an explicit preset included) and charged as a pending load
    when it does not: the ceremony's load has not happened. A refusal raises
    as at the render site, after the same rescue.
    """
    render_preflight.activation_footprint_preflight_for_request(
        model, request, latent)


def stop_unless_request_fits(
    model: Any, request: dict, latent: dict, capacity_row: tuple[Any, ...], *,
    origin: str, run_id: str, loras: int, worker_args: Mapping[str, Any] | None,
    fsdp: bool = False,
) -> None:
    """Raise :class:`CeremonyCapacityStop` when ``request`` cannot fit.

    ``capacity_row`` is the ledger, key, artifacts, commit, capability context
    and checkpoint name the ceremony bound before this check. The light auto
    request keeps the request's conditioning and latent, the only parts the
    checks read. Anything but a capacity refusal fails open, as every preflight
    does: the proof render's own preflight meets the same checks and raises
    what it raises today.
    """
    try:
        ceremony_activation_preflight(model, request, latent)
    except CAPACITY_REFUSALS as refused:
        from .gate_nothing_to_gate import _family

        raise record_capacity_stop(
            *capacity_row, origin=origin, run_id=run_id, loras=loras,
            worker_args=worker_args, fsdp=fsdp, family=_family(model)[0], refused=refused) from refused
    except Exception as unpriced:
        safe_call(log.warning, "identity gate: the capacity check before the "
                  "proof render failed open (%r)", unpriced)


def proved_path(worker_args: Mapping[str, Any] | None, fsdp: bool = False,
                family: str | None = None, loras: int = 0) -> str:
    """The residency path a ceremony under ``worker_args`` would prove.

    ``fsdp`` is the resolved topology's: a sharded load runs neither the slab
    nor the lazy-swap path, whatever the worker policy asks for. ``family`` is
    the checkpoint's: ``auto`` and ``compile_dit`` give some families no slab.
    With no slab and no lazy LoRA swap, the proof runs on stock residency.
    """
    if fsdp:
        return "the sharded FSDP path"
    if residency_mode.requested(worker_args):
        return "comfy-managed residency"
    policy = worker_args or {}
    if (residency_mode.slab_expected(policy, family) is False
            or compile_dit_blocks_slab(family, bool(policy.get("compile_dit")))):
        return "the lazy-swap path" if loras and policy.get("lora_low_rss", True) else "stock residency"
    return "the slab path"


def record_capacity_stop(
    ledger: Any,
    key: str,
    artifacts: Any,
    commit: Any,
    capability_context: Any,
    unet_name: str,
    *,
    origin: str,
    run_id: str,
    loras: int,
    worker_args: Mapping[str, Any] | None,
    fsdp: bool = False,
    family: str | None = None,
    refused: BaseException,
) -> CeremonyCapacityStop:
    """Record the stop's one INCONCLUSIVE row and return the error to raise.

    The row names what refused in the bounded classification the FSDP stop
    uses, never the refusing text (``capacity_classification`` says why); the
    operator reads that text in the error and the driver log. A failed append
    is logged and the stop still stands: the next request prices again.
    """
    path = proved_path(worker_args, fsdp, family, loras)
    row = {
        "model": unet_name,
        "loras": int(loras),
        "origin": origin,
        "run_id": run_id,
        "max_abs_latent_diff": None,
        "quarantine_levers": [],
        "cross_mode": CAPACITY_CROSS_MODE,
        "inconclusive_reasons": [
            f"the request's capacity check refused {path} before the proof "
            "render, so the ceremony ran none"],
        "measured": None,
        "capacity_detail": capacity_classification(refused) or None,
    }
    try:
        # GateLedger.record answers False for a ledger it could not write, and
        # NAME_NOT_DURABLE for a row written whose directory sync then failed.
        written = ledger.record(key, artifacts, commit, CAPACITY_STOP_VERDICT, row,
                                capability_context)
    except Exception as record_exc:
        written = False
        safe_call(log.warning,
                  "could not persist the identity gate's capacity row: %r",
                  record_exc)
    outcome = ("took no residency lever; it could not record its INCONCLUSIVE capacity "
               "row, because the gate ledger did not take it (the driver log says why)."
               if written is False else
               "recorded one INCONCLUSIVE capacity row and took no residency lever; the "
               "row is in the gate ledger and readers read it, though a power cut could "
               "lose it, because the ledger's directory did not sync."
               if written == NAME_NOT_DURABLE else
               "recorded one INCONCLUSIVE capacity row and took no residency lever.")
    head, newline, tail = failure_text(refused).partition("\n")
    return CeremonyCapacityStop(
        f"{head.rstrip()} The identity gate ran no proof render: this request "
        f"cannot fit {path}, so it {outcome}{newline}{tail}")
