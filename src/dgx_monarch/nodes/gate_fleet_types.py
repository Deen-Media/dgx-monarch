"""The closed list of faults of the fleet an identity check reads by type.

Kept out of ``gate_retest`` for that module's line limit; ``gate_retest.fleet_fault``
is the one reader. docs/DESIGN.md gives the same list by name, and
tests/test_gate_fleet_faults.py pins the two to each other.
"""
from __future__ import annotations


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


def stalled_io(link: BaseException) -> BaseException | None:
    """The stalled I/O thread a Worker's endpoint error carries, or None.

    Monarch's ``ActorError`` holds the Worker's own exception in ``exception``, off
    the cause chain: its answer about the call, so every other one keeps today's
    rule. The typed stall alone says the host could not answer. That thread reads
    bounded sample windows and headers of the model files, capacity and status; it
    never loads the weights and never runs the path under test.
    """
    inner = getattr(link, "exception", None)
    if not isinstance(inner, BaseException):
        return None
    stalled = _stalled_type()
    return inner if stalled is not None and isinstance(inner, stalled) else None


def fault_name(exc: BaseException) -> str:
    """The fault's type in a row or a log line: the Worker's own for a stalled I/O thread.

    A load's price refused for faults of the fleet alone names what its silent
    ranks met, each once, in rank order ("IoThreadStalled, WorkerLostError"),
    never the refusal: the row says what happened on the Worker, whichever
    call of the proof render it stopped.
    """
    from ..capacity_quote_errors import FleetQuoteStalledError

    if isinstance(exc, FleetQuoteStalledError):
        return ", ".join(dict.fromkeys(getattr(exc, "faults", ()))) or type(exc).__name__
    return type(stalled_io(exc) or exc).__name__
