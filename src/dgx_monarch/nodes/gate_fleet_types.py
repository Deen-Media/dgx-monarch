"""The closed list of faults of the fleet an identity check reads by type.

Kept out of ``gate_retest`` for that module's line limit. ``gate_retest.fleet_fault_cause``
is the one reader. docs/DESIGN.md gives the same list by name, and
tests/test_gate_fleet_faults.py pins the two to each other.
"""
from __future__ import annotations

import json


def fleet_types() -> tuple[type, ...]:
    """The closed list of faults of the fleet, never of the model.

    Every other type the driver's guards on the ceremony's calls raise is in
    ``gate_retest.NOT_FLEET_FAULTS`` with its reason; tests/test_gate_fleet_faults.py
    fails on a raised type in neither, so a driver change cannot reopen this unseen.
    The two types that need torchmonarch are imported apart: one that will not
    import never drops the other.
    """
    from .. import fault_cleanup, mesh_safety, mesh_session, mesh_setup_state, worker_loss
    from ..mesh import MeshAttachError

    types: list[type] = [
        *typed_refusals(), worker_loss.WorkerLostError, MeshAttachError,
        mesh_setup_state.TopologyTransitionError, mesh_setup_state.LifecycleBusyError,
        mesh_setup_state.StaleSetupGenerationError, mesh_session.RetiredRenderHandleError,
        mesh_safety.PriorTeardownUnknownError, mesh_setup_state.DefunctFleetError,
        fault_cleanup.FleetLostError]
    try:
        from monarch._rust_bindings.monarch_hyperactor.supervision import SupervisionError
    except ImportError:
        pass
    else:
        types.append(SupervisionError)
    stalled = _stalled_type()
    if stalled is not None:
        types.append(stalled)  # a Worker's own answer: also read through its endpoint error
    poisoned = _poisoned_cuda_type()
    if poisoned is not None:
        types.append(poisoned)  # pre-endpoint refusal after an earlier sticky device fault
    return tuple(types)


def typed_refusals() -> tuple[type, ...]:
    """The two fleet faults that are class-tagged refusals as well.

    Any other typed refusal answers for itself, so ``gate_retest.fleet_fault``
    reads these before it reads a refusal's tag: the Worker loops restarted, and
    a load's price refused because every silent rank's I/O thread is stalled or
    its wait failed with a fault of the fleet.
    """
    from ..capacity_quote_errors import FleetQuoteStalledError
    from ..delivery_faults import WorkerDeliveryError

    return (WorkerDeliveryError, FleetQuoteStalledError)


def _stalled_type() -> type | None:
    try:
        from ..actor.worker_io import IoThreadStalled
    except ImportError:  # the actor package needs torchmonarch; without it no Worker answers
        return None
    return IoThreadStalled


def _poisoned_cuda_type() -> type | None:
    try:
        from ..actor.failure import CudaContextPoisonedError
    except ImportError:
        return None
    return CudaContextPoisonedError


def _actor_error_type() -> type | None:
    try:
        from monarch.actor import ActorError
    except ImportError:
        return None
    return ActorError


def stalled_io(link: BaseException) -> BaseException | None:
    """The stalled I/O thread a Worker's endpoint error carries, or None.

    Monarch's ``ActorError`` holds the Worker's own exception in ``exception``, off
    the cause chain: its answer about the call, so every other one keeps today's
    rule. The typed stall alone says the host could not answer. That thread reads
    bounded sample windows and headers of the model files, capacity and status; it
    never loads the weights and never runs the path under test.
    """
    actor_error = _actor_error_type()
    if actor_error is None or not isinstance(link, actor_error):
        return None
    inner = getattr(link, "exception", None)
    if not isinstance(inner, BaseException):
        return None
    stalled = _stalled_type()
    return inner if stalled is not None and isinstance(inner, stalled) else None


def worker_fleet_fault(link: BaseException) -> BaseException | None:
    """A Worker-originated fleet fault carried inside Monarch's ``ActorError``, or None.

    Only two Worker types qualify through ``ActorError.exception``:
    ``IoThreadStalled`` (a stuck I/O thread that never loads weights or runs the
    path under test) and ``CudaContextPoisonedError`` (a pre-endpoint refusal
    raised before any GPU work runs because an earlier render poisoned that
    Worker's CUDA context). Fresh kernel faults remain plain ``RuntimeError`` and
    never match here.
    """
    actor_error = _actor_error_type()
    if actor_error is None or not isinstance(link, actor_error):
        return None
    inner = getattr(link, "exception", None)
    if not isinstance(inner, BaseException):
        return None
    allowed = tuple(kind for kind in (_stalled_type(), _poisoned_cuda_type()) if kind is not None)
    return inner if allowed and isinstance(inner, allowed) else None


def _quote_fault_names(exc: BaseException) -> str:
    parts = [
        part.strip()
        for item in getattr(exc, "faults", ())
        for part in str(item).split(",")
        if part.strip()
    ]
    return ", ".join(dict.fromkeys(parts)) or type(exc).__name__


def fault_name(exc: BaseException) -> str:
    """The fault's type in a row or a log line, traversing cause chains like ``fleet_fault``.

    A load's price refused for faults of the fleet alone names what its silent
    ranks met, each once, in rank order ("IoThreadStalled, WorkerLostError"),
    never the refusal or an outer driver wrapper. Worker-originated faults
    carried in ``ActorError`` name the Worker's own type without remote text.
    An outer settled typed refusal outside ``typed_refusals()`` answers for
    itself and never unwraps a nested fleet fault behind it.
    """
    from ..capacity_quote_errors import FleetQuoteStalledError
    from ..error_utils import exception_chain
    from .gate_abort import settled_refusal_tag

    if not isinstance(exc, Exception):
        return type(exc).__name__
    chain = exception_chain(exc)
    refusals = typed_refusals()
    for link in chain:
        if isinstance(link, FleetQuoteStalledError):
            return _quote_fault_names(link)
        if isinstance(link, refusals):
            return type(link).__name__
    if settled_refusal_tag(exc) is not None:
        return type(exc).__name__
    types = fleet_types()
    for link in chain:
        inner = worker_fleet_fault(link)
        if inner is not None:
            return type(inner).__name__
        if isinstance(link, types):
            return type(link).__name__
    return type(worker_fleet_fault(exc) or exc).__name__


# Truthful withdrawal outcome facts attached by Retest.withdraw.
OUTCOME = "dgxm_fleet_outcome"


def outcome_of(exc: BaseException | None, *, fsdp: bool = False) -> dict[str, bool]:
    """Truthful withdrawal facts recorded on ``exc`` (defaults safe when absent)."""
    raw = getattr(exc, OUTCOME, None)
    if isinstance(raw, dict):
        return {
            "denial_stands": bool(raw.get("denial_stands", False)),
            "capped": bool(raw.get("capped", False)),
            "fsdp": fsdp,
        }
    return {"denial_stands": False, "capped": False, "fsdp": fsdp}


def waited_denial_reason(subject_text: str, denial_stands: bool) -> str:
    outcome = "the ledger could not confirm its retest withdrawal" if denial_stands else "recorded no verdict"
    return (
        f"automatic FSDP execution of {subject_text} denied: the clean-reload Gate "
        f"check this render waited for stopped on a fault of the Worker fleet and "
        f"{outcome}, and no Gate PASS stands"
    )


def set_outcome(exc: BaseException, *, denial_stands: bool, capped: bool) -> None:
    try:
        setattr(exc, OUTCOME, {"denial_stands": denial_stands, "capped": capped})
    except Exception:
        pass


def outcome_clauses(exc: BaseException) -> tuple[str, str]:
    facts = outcome_of(exc)
    verdict_clause = (
        "the ledger could not confirm its retest withdrawal"
        if facts["denial_stands"]
        else "it recorded no verdict"
    )
    retry_clause = (
        "automatic checks are now paused for this combination until you run the Identity Gate node"
        if facts["capped"]
        else "it runs again on the next render"
    )
    return verdict_clause, retry_clause


def context_worker_args(token: tuple[str, ...]) -> dict:
    """The worker args a gate token's capability context carries, or none."""
    try:
        context = json.loads(token[3])
        worker_args = context.get("worker_args") if isinstance(context, dict) else None
    except (IndexError, TypeError, ValueError):
        return {}
    return worker_args if isinstance(worker_args, dict) else {}
