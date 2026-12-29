"""Tell the Workers when the identity gate has passed this render's in-place LoRA bake.

With ``lora_low_rss`` off a Worker bakes a LoRA stack ComfyUI's classic way.
Where that bake's price does not fit and baking in place on the loaded model
would, the store may bake in place (``actor/in_place_fallback.py``). That is
another bake path, and a memory rule must not move a combination onto a path
the identity gate has not passed. A graph that turns the switch off runs no
first-use ceremony: a Worker then loads no slab and swaps no stack lazily
(``residency_mode.slab_expected``). The Identity Gate node still runs one, and
that ceremony renders without this permission, so where the classic bake does
not fit its proof cannot finish and no lora-off PASS is written; "the pack did
not force the switch off" proves nothing either way. ``render_submit`` stamps
from the policy the graph asked for (after any FAIL quarantine), never from the
stock policy that authorization can fall back to: that one turns the switch and
``slab_weights`` off for any graph, so it shows neither what the graph asked for
nor the settings under which its PASS stands.

``stamp`` therefore sends a permission and never a prohibition. It sets the
request's ``capacity_classic_bake.IN_PLACE_BAKE_PROVEN`` to ``True`` only
when the gate ledger holds an exact PASS under the key the gate's own grant
reads (the pair's key for a dual-model render, the model's own otherwise), and
no FAIL in the ledger or in this session under that key or, for a dual-model
render, either slot's own key. The capability context it reads is this
render's own with ``lora_low_rss`` on (or auto, or unset: the three ways a
graph asks for the in-place bake), which is where a default render of the
same combination records its PASS and is the context the in-place bake runs
under. A FAIL under any of the three withholds it, and so does a FAIL under
this render's own settings, where a PASS grants nothing. Anything else leaves the
field out: a combination never rendered with
the switch on, a FAIL, a ledger that cannot be read, a render with no stack
or with the switch already on, a gate ceremony in progress. An absent field is
no permission on every Worker, so an older driver, a requeue built without it
and a recycle all keep the classic bake.

The field rides the per-dispatch sample request and never the worker
arguments: the gate's capability context holds those whole
(``nodes/gate_identity.py``), and a new one would change every combination's
key. ``render_submit`` strips the field from every incoming request before it
stamps, so nothing but this lookup can set it.
"""
from __future__ import annotations

from typing import Any

from ..capacity_classic_bake import IN_PLACE_BAKE_PROVEN
from ..dual_bake_binding import BINDING
from ..log import get_logger
from . import dual_bake_candidate

log = get_logger(__name__)


def proven(model: Any, handle: Any, *, resolved_topology: Any = None, resolved_attention: str | None = None,
           uncond: dict | None = None) -> bool:
    """Whether the gate ledger holds an exact PASS for this render's in-place bake, and no FAIL."""
    return bool(_decision(model, handle, resolved_topology, resolved_attention, uncond, None))


def _decision(model: Any, handle: Any, resolved_topology: Any, resolved_attention: str | None,
              uncond: dict | None, request: dict | None) -> bool | str | None:
    """Return single-slot eligibility or the exact dual candidate from this scan."""
    from .common import _AUTO_GATE_ACTIVE

    if getattr(_AUTO_GATE_ACTIVE, "on", False) or handle is None:
        return False
    if not (getattr(model, "loras", None) or (uncond or {}).get("loras")):
        return False
    try:
        from ..gate_ledger import GateLedger, comfy_commit, gate_verdict_token
        from .common import _process_gate_verdict
        from .gate import _combo_of, _effective_worker_args, _ledger_dir, gate_capability_context

        effective = dict(_effective_worker_args(model, handle))
        if effective.get("lora_low_rss") is not False:
            return False  # the default already bakes in place; there is nothing to permit
        if uncond is not None:
            return dual_bake_candidate.select(
                model, uncond, handle, effective, resolved_topology, resolved_attention, request)
        key, artifacts = _combo_of(model)
        digest = artifacts if isinstance(artifacts, str) else artifacts.current
        ledger, commit = GateLedger(_ledger_dir()), comfy_commit()
        rest = {name: value for name, value in effective.items() if name != "lora_low_rss"}
        passed = False
        # The three ways a graph says "bake in place": the switch on, auto, or not set at all.
        # The render's own settings come last: a FAIL there counts and a PASS does not.
        for worker_args in ({**rest, "lora_low_rss": True}, {**rest, "lora_low_rss": "auto"}, rest, effective):
            context = gate_capability_context(
                model, handle, effective_worker_args=worker_args,
                resolved_topology=resolved_topology, resolved_attention=resolved_attention)
            if _process_gate_verdict(gate_verdict_token(key, digest, commit, context)) == "FAIL":
                return False
            state = ledger.lookup(key, artifacts, commit, context)
            if state == "fail":
                return False
            if state == "pass" and worker_args is not effective:
                passed = True
        return passed
    except Exception as exc:
        # No permission is always safe: the classic bake keeps its own price and its own refusal.
        log.info("in-place bake permission: the gate ledger could not be read (%r), so none is sent", exc)
        return False


def stamp(request: dict, model: Any, handle: Any, *, resolved_topology: Any = None,
          resolved_attention: str | None = None) -> None:
    """Set the request's permission field when ``proven``; leave it absent otherwise."""
    request.pop(IN_PLACE_BAKE_PROVEN, None)
    request.pop(dual_bake_candidate.CANDIDATE, None)
    request.pop(BINDING, None)
    uncond = request.get("uncond_model")
    if uncond is not None:
        candidate = _decision(model, handle, resolved_topology, resolved_attention, uncond, request)
        if isinstance(candidate, str):
            request[dual_bake_candidate.CANDIDATE] = candidate
            request[IN_PLACE_BAKE_PROVEN] = True
        return
    if proven(model, handle, resolved_topology=resolved_topology, resolved_attention=resolved_attention):
        request[IN_PLACE_BAKE_PROVEN] = True
        log.info("in-place bake permission: the identity gate has passed this combination's in-place "
                 "bake, so a Worker may bake its stack in place where the classic bake does not fit")


__all__ = ["proven", "stamp"]
