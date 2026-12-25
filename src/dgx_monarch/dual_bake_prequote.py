"""One dual bake decision, from rank evidence through both quoted loads.

The candidate records the Gate decision. Only the sealed pair carries permission
to the Worker. Settlement and the final send also check the original operation.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from time import monotonic
from typing import Any

from . import capacity_reply, dual_bake_binding, mesh_setup, refusal
from .capacity_classic_bake import IN_PLACE_BAKE_PROVEN
from .dual_bake_binding import BINDING as BINDING
from .mesh_safety import ArtifactBindingError

ECHO = "_dgxm_dual_bake_sha256"
_CANDIDATE = "_dgxm_dual_bake_candidate"
_SETS = "_dgxm_artifact_sets"
_MODE = "_dgxm_normal_residency_mode"
_OTHER_AUTHORITY = {ECHO, "_dgxm_normal_residency_grant", "_dgxm_normal_policy", "_dgxm_fleet_job",
                    "_dgxm_fleet_residency_grant", "_dgxm_artifact_binding", "sigma", "_dgxm_sigma_price"}


def echo(question: dict) -> str | None:
    """Only a bounded correlation tag travels back, never the Gate record."""
    if BINDING not in question:
        return None
    return hashlib.sha256(question[BINDING].encode("ascii")).hexdigest()


def _require(ok: bool) -> None:
    if not ok:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "dual bake evidence does not match this operation." + refusal.BINDING_ALTERNATIVE))


def _budget(deadline: float) -> None:
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or monotonic() >= deadline:
        raise TimeoutError("dual bake exceeded the shared sample deadline")


def require_evidence(handle: Any, request: dict, proof: str) -> None:
    """Keep driver-only Gate imports off the Worker quote path."""
    from .nodes import dual_bake_candidate

    dual_bake_candidate.require_evidence(handle, request, proof)


def _same(actual: Any, expected: Any) -> bool:
    """Setup tuples cannot compare a bool equal to a degree or a rank."""
    if type(actual) is not type(expected):
        return False
    if type(expected) is tuple:
        return len(actual) == len(expected) and all(_same(a, b) for a, b in zip(actual, expected, strict=True))
    return actual == expected


def _ready(handle: Any, token: mesh_setup.SetupToken) -> None:
    """Optimistic read. Dispatch owns the bounded lock and final publication check."""
    mesh_setup.require_not_dirty(handle, "price a dual bake")
    _require(type(token) is mesh_setup.SetupToken and type(handle.setup_generation) is int
             and type(token.generation) is int and handle.workers is not None
             and not getattr(handle, "teardown_complete", False))
    mesh_setup.refuse_defunct(handle, "price a dual bake")
    if (handle.setup_generation != token.generation or not _same(handle.setup_key, token.key)
            or not _same(handle.worker_args_key, token.worker_args_key)):
        raise mesh_setup.StaleSetupGenerationError(token, handle.setup_generation)


def _facts(handle: Any, request: dict, token: mesh_setup.SetupToken) -> dict:
    _ready(handle, token)
    key, policy = token.key, token.worker_args_key
    topo = handle.topology
    _require(type(key) is tuple and len(key) == 8 and type(policy) is tuple
             and all(type(row) is tuple and len(row) == 2 for row in policy)
             and type(handle.world) is int and handle.world == key[5] and topo is not None
             and _same(mesh_setup.nccl_setup_key(topo, key[6], key[7]), key)
             and getattr(handle, "attention", key[6]) == key[6])
    reports = getattr(handle, "worker_capabilities", None)
    _require(isinstance(reports, (list, tuple)) and type(reports) in (list, tuple) and len(reports) == handle.world
             and all(type(row) is dict and capacity_reply.actor_matches(
                 handle, i, row.get("host"), i, handle.world) for i, row in enumerate(reports)))
    _require(request.get(IN_PLACE_BAKE_PROVEN) is True and _OTHER_AUTHORITY.isdisjoint(request))
    active = {
        "worker_args": handle.active_worker_args, "mode": request.get(_MODE),
        "resolved_topology": {k: getattr(topo, k) for k in ("ulysses", "ring", "cfg", "dp", "fsdp")},
        "world": handle.world, "resolved_attention": request.get("sage_kernel"),
        "sync_ulysses": request.get("sync_ulysses"),
    }
    context = {"active_context": active, "setup_key": list(key), "worker_args_key": [list(row) for row in policy]}
    return {"specs": [request.get("model"), request.get("uncond_model")], "artifact_sets": request.get(_SETS),
            "context": context, "render_id": request.get("_dgxm_render_id"), "setup_generation": token.generation}


def _classic(request: dict) -> None:
    request.pop(_CANDIDATE, None)
    request.pop(IN_PLACE_BAKE_PROVEN, None)


def prepare(handle: Any, request: dict, *, setup_token: mesh_setup.SetupToken, deadline: float,
            collect: Callable) -> None:
    """Collect once, before pricing. Only an explicit unsupported result permits classic."""
    _budget(deadline)
    _require(BINDING not in request)
    if _CANDIDATE not in request:
        if request.get("uncond_model") is not None:
            _classic(request)
        return
    _ready(handle, setup_token)
    candidate = request[_CANDIDATE]
    sets = dual_bake_binding.candidate_sets(candidate)
    _require(request.get(IN_PLACE_BAKE_PROVEN) is True)
    if request.get(_MODE) in ("required", "capacity_consent"):
        _require(type(request.get("_dgxm_normal_residency_grant")) is dict)
        _classic(request)
        return
    # Before parity these sets live only on the Gate candidate. Check them
    # against the real sources here. Never replace a set already on the sample.
    request.setdefault(_SETS, sets)
    stamp = capacity_reply.setup_stamp(handle)
    core = dual_bake_binding.core(candidate, **_facts(handle, request, setup_token))

    def current() -> None:
        _budget(deadline)
        _require(request.get(_CANDIDATE) == candidate and BINDING not in request)
        dual_bake_binding.validate_core(core, **_facts(handle, request, setup_token))
        _require(capacity_reply.setup_stamp(handle) == stamp)
        _budget(deadline)

    _budget(deadline)
    require_evidence(handle, request, core)
    current()
    receipts = collect(handle, core, setup_token=setup_token, deadline=deadline)
    current()
    require_evidence(handle, request, core)
    current()
    if receipts is None:
        _classic(request)
        return
    proof = dual_bake_binding.seal(core, rank_receipts=receipts)
    current()
    request[BINDING] = proof
    del request[_CANDIDATE]


def require_current(handle: Any, request: dict, *, setup_token: mesh_setup.SetupToken, deadline: float) -> None:
    """Outside the mesh lock, check physical evidence and bracket it with exact live facts."""
    _budget(deadline)
    _require(_CANDIDATE not in request)
    if BINDING not in request:
        _require(IN_PLACE_BAKE_PROVEN not in request)
        return
    proof = request[BINDING]
    stamp = capacity_reply.setup_stamp(handle)
    dual_bake_binding.validate(proof, **_facts(handle, request, setup_token))
    _budget(deadline)
    require_evidence(handle, request, proof)
    _budget(deadline)
    _require(request.get(BINDING) == proof and _CANDIDATE not in request)
    dual_bake_binding.validate(proof, **_facts(handle, request, setup_token))
    _require(capacity_reply.setup_stamp(handle) == stamp)
    _budget(deadline)


def agree(handle: Any, request: dict, *, setup_token: mesh_setup.SetupToken | None,
          deadline: float | None, price: Callable) -> None:
    """Keep the admission check on the exact sample, not on a new Gate decision."""
    from .actor.worker_authorization import sample_rescue_consent

    _require(_CANDIDATE not in request)
    if deadline is not None:
        _budget(deadline)
    kwargs: dict[str, Any] = {} if deadline is None else {"deadline": deadline}
    model = request.get("model")
    if not isinstance(model, dict):
        _require(BINDING not in request)
        return
    specs = [dict(model, slot="cond")]
    uncond = request.get("uncond_model")
    if isinstance(uncond, dict):
        specs.append(dict(uncond, slot="uncond"))
    permission = request.get(IN_PLACE_BAKE_PROVEN) is True and uncond is None
    question = capacity_reply.quote_request(specs, sample_rescue_consent(request), permission)
    if BINDING in request:
        if deadline is None:
            raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "a sealed dual bake requires the original deadline." + refusal.BINDING_ALTERNATIVE))
        # Direct price callers can only compare against the sealed operation.
        # Real dispatch supplies the original token and also guards final send.
        token = setup_token if setup_token is not None else mesh_setup.SetupToken(
            handle.setup_generation, handle.setup_key, handle.worker_args_key)
        cutoff = deadline
        proof = request[BINDING]
        question[BINDING] = proof
        question["in_place_bake_proven"] = True

        def recheck() -> None:
            _require(request.get(BINDING) == question.get(BINDING) == proof)
            quoted_permission(question)
            require_current(handle, request, setup_token=token, deadline=cutoff)

        recheck()
        kwargs["recheck"] = recheck
    if deadline is not None:
        _budget(deadline)
    price(handle, question, unet_name=str(model.get("unet_name") or "this checkpoint"), **kwargs)
    if deadline is not None:
        _budget(deadline)
    if "recheck" in kwargs:
        kwargs["recheck"]()


def quoted_permission(question: dict) -> bool:
    """Validate the exact narrow projection before slot selection on either side."""
    _require(_CANDIDATE not in question)
    specs = question.get("specs")
    allowed = question.get("in_place_bake_proven") is True
    if BINDING not in question:
        return allowed and type(specs) is list and len(specs) == 1 and "sigma" not in question
    _require(allowed and question.get("rescue_consent") is None and set(question) == {
        "specs", "in_place_bake_proven", "rescue_consent", BINDING})
    pair = dual_bake_binding.bound_specs(question[BINDING])
    expected = [{"unet_name": spec["unet_name"], "options": spec.get("options"),
                 "loras": spec.get("loras"), "slot": slot}
                for slot, spec in zip(("cond", "uncond"), pair, strict=True)]
    _require(dual_bake_binding.canonical(specs) == dual_bake_binding.canonical(expected))
    return True


def _decision(worker: Any, question: dict, reply: dict) -> bool:
    """Read the same two prices the driver will read, before granting local use."""
    from . import capacity_measurements
    from .actor import capacity_quote as cq
    from .capacity_question import Load, Question

    _require(type(reply) is dict and reply.keys() == {"host", "rank", "world", "setup", "quotes"})
    _require(reply["setup"] is True and type(reply["host"]) is str and bool(reply["host"].strip())
             and type(reply["rank"]) is int and reply["rank"] == worker.rank
             and type(reply["world"]) is int and reply["world"] == worker.world)
    rows = reply["quotes"]
    _require(type(rows) is list and len(rows) == 2
             and all(type(row) is dict and row.keys() == cq.ROW_KEYS for row in rows))
    # A dual binding requires stock on both slots, with no sharding or
    # rescue consent. The Worker deducts the first charge before measuring
    # the second slot. Free memory can change between those two readings.
    try:
        loads = tuple(Load.requested(spec) for spec in question["specs"])
        asked = Question(loads, world=worker.world, fsdp=False, managed=False, low_rss=False,
                         slab=False, in_place=True, consent=False, bake_digest=echo(question))
        prices = capacity_measurements.read_prices(reply, rows, asked)
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "inconsistent dual bake capacity measurement." + refusal.BINDING_ALTERNATIVE)) from exc
    _require(all(price.verdict in (cq.VERDICT_FITS, cq.VERDICT_REFUSE) for price in prices))
    if any(price.refuses() for price in prices):
        return False  # Return the actual refusal and its remedy to the driver.
    for load, price in zip(loads, prices, strict=True):
        _require(not price.failed_load_cleanup_pending and not price.retained_failed_load_slabs)
        if price.would_load == cq.WOULD_LOAD_REUSE:
            # Reuse performs no load and carries no placement charge.
            _require(not price.priced and price.resident_names.get(price.slot) == load.name)
        else:
            _require(price.would_load in (cq.WOULD_LOAD_FRESH, cq.WOULD_LOAD_SWAP)
                     and price.priced and price.checkpoint_bytes > 0 and price.measured is not None)
    return True


def worker_quote(worker: Any, question: dict, quote: Callable, *,
                 before_exit: Callable[[], None] | None = None) -> dict:
    """Finish this receipt only after the complete quote has been checked."""
    from .actor import dual_bake_use

    proof = question[BINDING]
    quoted_permission(question)
    specs = question["specs"]
    with dual_bake_use.measurement(worker, proof, specs) as owner:
        # Detach the answer from callback-owned rows before checking or publishing it.
        reply = json.loads(dual_bake_binding.canonical(quote(worker, question)))
        _require(question.get(BINDING) == proof and question.get("specs") is specs)
        quoted_permission(question)
        admissible = _decision(worker, question, reply)
        reply[ECHO] = echo(question)
        owner.finish(proof, specs, admissible=admissible)
        _require(question.get(BINDING) == proof and question.get("specs") is specs)
        quoted_permission(question)
        if before_exit is not None:
            before_exit()
            _require(question.get(BINDING) == proof and question.get("specs") is specs)
            quoted_permission(question)
        return reply


async def submit_quote(worker: Any, request: Any, quote: Callable) -> dict:
    """A cancelled await must not let a late reader authorize a load."""
    from .actor import worker_io

    if not isinstance(request, dict) or BINDING not in request:
        return await worker_io.off_loop(worker, quote, worker, request, limit=worker_io.QUOTE)

    from .actor import dual_bake_use

    proof = request[BINDING]
    specs = request.get("specs")
    completed: str | None = None

    def measure(actor: Any, question: dict) -> str:
        nonlocal completed
        _require(actor is worker and question is request and question.get(BINDING) == proof
                 and question.get("specs") is specs)
        answer = quote(actor, question)
        _require(type(answer) is dict and answer.get(ECHO) == echo(question))
        completed = dual_bake_binding.canonical(answer)
        return completed

    # The reader inherits this context. Publication waits for the submitting
    # task to accept its result. A timeout can leave the reader running.
    with dual_bake_use.quote_submission(worker, proof):
        result = await worker_io.off_loop(worker, measure, worker, request, limit=worker_io.QUOTE)
        _require(type(result) is str and result == completed
                 and request.get(BINDING) == proof and request.get("specs") is specs)
        quoted_permission(request)
        return json.loads(result)
