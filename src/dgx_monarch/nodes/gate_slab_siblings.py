"""The explicit-on slab sibling contexts an identity-gate verdict also covers.

Kept out of ``nodes/gate_identity`` for that module's line limit;
``gate_identity`` re-exports the one function, and ``nodes/gate`` publishes it
to the ceremony through its runtime namespace.
"""
from __future__ import annotations

from typing import Any


def equivalent_slab_mode_contexts(model, handle, slab_proof, verdict, cross_mode,
                                  effective_worker_args: dict,
                                  resolved_topology: Any = None,
                                  resolved_attention: str | None = None) -> list[dict]:
    """The explicit-on sibling context an auto-mode slab PASS also covers.

    One direction only, auto to on. A ceremony whose effective policy was auto
    (neither explicit True nor False), and whose workers all reported slab residency in a vouched
    family, has already run what explicit True resolves to on these workers:
    ``worker_env.slab_mode_effective`` (FSDP) and ``capacity_quote.price``
    (compile) gate True as they gate auto, and this context binds both. The
    reverse is never stamped: an omitted key resolves per hardware (integrated
    worker defaults inject "auto"; discrete leaves it absent, which is stock),
    so an explicit-on ceremony proves nothing about the sibling's residency.
    Stamp only on worker-reported state plus a passed cross-residency leg,
    never on a driver-side prediction.

    Revocation is bounded the same way. A FAIL reaches the sibling only when
    the cross-residency leg itself diverged, because that leg is the only part
    of the ceremony slab residency ran. A swap-lineage FAIL with no failing
    cross leg says nothing about a sibling it never rendered.
    """
    from .. import residency_mode

    effective = dict(effective_worker_args)
    if effective.get("slab_weights") is True:
        return []  # on -> auto is hardware-dependent; never stamped
    if residency_mode.slab_expected(effective) is False or residency_mode.requested(effective):
        # Slab off, auto under a forced family and comfy-managed residency never
        # run the slab path, so a ceremony under one of them neither revokes nor
        # stamps the on contexts: an earlier PASS there stands, and no denial is
        # left behind for them.
        return []
    if verdict == "PASS":
        from ..actor.model_store import SLAB_VOUCHED_FAMILIES

        if (not slab_proof.active
                or not (cross_mode and cross_mode.get("verdict") == "PASS")
                or slab_proof.family not in SLAB_VOUCHED_FAMILIES):
            return []
    elif verdict == "FAIL" and not (cross_mode and cross_mode.get("verdict") == "FAIL"):
        # A lazy-swap-only FAIL never exercised slab residency. A ledger FAIL
        # is sticky for these artifact bytes and terminal for the automatic
        # path, so stamping it here would convert "untested" into "proven
        # broken" and force both residency levers off for good. The preflight
        # RETESTING rows already deny both siblings and read back as a retest,
        # which keeps the untested capability denied and recoverable.
        return []
    # What reaches here revokes the deterministic explicit-on sibling: a
    # diverged cross-residency leg, or an INCONCLUSIVE/ERROR that reads back
    # as a retest, even when this ceremony could not rediscover the earlier
    # PASS's family/residency facts. Negative evidence never grants
    # equivalence. The retest is the whole revocation: the session cache
    # carries no denial for the sibling of a no-material ceremony, since that
    # ceremony never ran slab residency (gate_inconclusive.session_denial_tokens).
    from .gate import fleet_residency_capability_context, gate_capability_context

    variant = {**effective, "slab_weights": True}
    return [
        gate_capability_context(
            model,
            handle,
            effective_worker_args=variant,
            resolved_topology=resolved_topology,
            resolved_attention=resolved_attention,
        ),
        fleet_residency_capability_context(model, handle, effective_worker_args=variant),
    ]
