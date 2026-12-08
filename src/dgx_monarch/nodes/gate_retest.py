"""An identity ceremony's retest, and what a fault of the fleet costs it: nothing.

A ceremony opens its retest with one RETESTING row and publishes INCONCLUSIVE for
every context that row names before its first proof leg, so a crash leaves a
denial and never the PASS it was re-examining. A fault of the fleet (a lost or
restarted Worker, a call the actors never received, a mesh being torn down or
replaced under the ceremony, a Worker whose I/O thread is stalled on a stuck
read) is no verdict about the model. So a ceremony such a
fault cut short, before any comparison counted against the model, withdraws its
retest with one appended row (``gate_ledger_withdrawal``), puts back every
process verdict it published as it found it, and takes no residency lever; the
render that asked for it follows the gate ledger as it stood. A comparison that
counted against the model (inconclusive swap evidence, proof renders that
differ, a failed cross-residency leg) keeps today's rule: the denial stands and
the levers go off. "In hand" means everything that returned before the fault:
the ceremony keeps each proof render and classifies each swap cycle the moment
it returns (``Retest.note_render``, ``Retest.note_cycle``), so a fault in a later
call, a worker-policy restore after the stock reference render included, is
decided on all of it. ``fleet_fault`` reads the fault by type along its cause
chain, from a closed list; anything it cannot place keeps today's rule too.

A fault in a proof leg can come from the fast path itself, so the automatic path
counts, per capability token, the ceremonies a fleet fault cut short after a
proof leg reached the fleet. At ``FLEET_ABORT_LIMIT`` in a row it runs no more
ceremonies for that combination this session: each render follows the ledger,
which holds no PASS for it, so it renders on stock residency (under FSDP or
comfy-managed residency, which have no stock to fall back to, the driver refuses
class P), with one line saying why and that the Identity Gate node tries again. A completed ceremony
clears the count; a fault before any leg (a render refused at attach) is no
evidence and counts for nothing. No ledger row and no graph setting changes.
"""
from __future__ import annotations

import json
import threading
import uuid
from typing import Any

from ..error_utils import exception_chain, raise_with_distinct_cause, reconcile_error
from ..log import get_logger
from ..transfer_utils import safe_call

log = get_logger(__name__)

FLEET_ABORT_LIMIT = 2
# Set on an exception whose ceremony recorded nothing and took no lever.
MARK = "dgxm_fleet_abort"
# Set on the cap's own refusal, which the automatic path raises as it is.
CAP = "dgxm_fleet_cap"
# Session lifetime, never evicted: one small count per capability token of a
# combination whose ceremonies a fleet fault cut short after a proof leg.
_FLEET_ABORTS: dict[tuple[str, ...], int] = {}
# Session lifetime: the tokens whose last ceremony withdrew its retest, read by
# a render that waited for that ceremony; the next ceremony of a token clears it.
_WITHDRAWN: set[tuple[str, ...]] = set()
_LOCK = threading.Lock()


def _fleet_types() -> tuple[type, ...]:
    """The closed list of faults of the fleet, never of the model.

    Every other type the driver's guards on the ceremony's calls raise is in
    ``NOT_FLEET_FAULTS`` with its reason; tests/test_gate_fleet_faults.py fails on
    a raised type in neither, so a driver change cannot reopen this unseen.
    """
    from .. import fault_cleanup, mesh_safety, mesh_session, mesh_setup_state, worker_loss
    from ..delivery_faults import WorkerDeliveryError
    from ..mesh import MeshAttachError

    types: list[type] = [
        WorkerDeliveryError, worker_loss.WorkerLostError, MeshAttachError,
        mesh_setup_state.TopologyTransitionError, mesh_setup_state.LifecycleBusyError,
        mesh_setup_state.StaleSetupGenerationError, mesh_session.RetiredRenderHandleError,
        mesh_safety.PriorTeardownUnknownError, mesh_setup_state.DefunctFleetError,
        fault_cleanup.FleetLostError]
    try:
        from ..actor.worker_io import IoThreadStalled

        types.append(IoThreadStalled)  # a Worker's own answer: read through its endpoint error
        from monarch._rust_bindings.monarch_hyperactor.supervision import SupervisionError
    except ImportError:
        return tuple(types)
    return (*types, SupervisionError)


def _stalled_io(link: BaseException) -> BaseException | None:
    """The stalled I/O thread a Worker's endpoint error carries, or None.

    Monarch's ``ActorError`` holds the Worker's own exception in ``exception``, off
    the cause chain: its answer about the call, so every other one keeps today's
    rule. The typed stall alone says the host could not answer; that thread reads
    file headers, capacity and status, never the weights or the path under test.
    """
    inner = getattr(link, "exception", None)
    if not isinstance(inner, BaseException):
        return None
    try:
        from ..actor.worker_io import IoThreadStalled
    except ImportError:  # the actor package needs torchmonarch; without it no Worker answers
        return None
    return inner if isinstance(inner, IoThreadStalled) else None


def fault_name(exc: BaseException) -> str:
    """The fault's type in a row or a log line: the Worker's own for a stalled I/O thread."""
    return type(_stalled_io(exc) or exc).__name__


# Read-only after import: the types the driver's guards on the ceremony's calls
# (dispatch, policy apply, unload, status, provenance, the render's collection)
# raise that are deliberately NOT faults of the fleet: they keep today's rule.
NOT_FLEET_FAULTS = {
    "RuntimeError": "misuse of a lifecycle-internal endpoint, a setup token or a lease, a "
                    "setup that never completed, or a reply the driver could not read; "
                    "none is a lost fleet, and none names one (the scan checks the words)",
    "ValueError": "a setup token passed to an endpoint that takes none: a caller's mistake",
    "SetupVerdictError": "the setup or worker policy never completed on a live handle "
                         "(a defunct one is refused first, typed)",
    "ConcurrentRenderSessionError": "another render session owns the handle: contention, "
                                    "not a lost fleet",
    "SampleStallError": "the fleet said nothing for the stall budget, a verdict the driver "
                        "reached itself; the fast path may hang, so the denial stands",
}


def fleet_fault(exc: BaseException | None) -> bool:
    """Whether a fault of the fleet stopped this, read by type along its cause chain.

    The restart check's refusal is typed and still the fleet's; any other typed
    refusal answers for itself. An exception nobody can read is not one.
    """
    if not isinstance(exc, Exception):
        return False
    try:
        from ..delivery_faults import WorkerDeliveryError
        from .gate_abort import settled_refusal_tag

        chain = exception_chain(exc)
        if any(isinstance(link, WorkerDeliveryError) for link in chain):
            return True
        if settled_refusal_tag(exc) is not None:
            return False
        types = _fleet_types()
        return any(isinstance(link, types) or _stalled_io(link) is not None for link in chain)
    except Exception:
        return False


def _mark(exc: BaseException) -> None:
    try:
        setattr(exc, MARK, True)
    except Exception:  # an exception that takes no attribute keeps today's rule
        pass


def recorded_nothing(exc: BaseException | None) -> bool:
    """Whether this ceremony's error says it withdrew its retest and took no lever."""
    return getattr(exc, MARK, False) is True


def session_took_nothing(exc: BaseException, state: dict) -> bool:
    """Whether a Gate session's error is a fleet fault its ceremony recorded nothing for.

    True when the ceremony withdrew its retest, or when the fault came before
    any retest opened; then the session takes no lever and the error is marked
    for the automatic path. A retest the ceremony kept keeps today's rule.
    """
    if state.get("retest") not in (None, "withdrawn") or not fleet_fault(exc):
        return False
    _mark(exc)
    return True


def subject(model: Any) -> str:
    """The model and the topology preset a verdict is read for, in a few words."""
    preset = getattr(getattr(model, "mesh", None), "topology_preset", None) or "unknown"
    return f"{getattr(model, 'unet_name', None) or 'this model'} on topology {preset}"


def told(exc: BaseException, model: Any) -> BaseException:
    """``exc``, its type unchanged, carrying one Gate sentence in the text the user reads.

    A fault keeps its own type (the lost-Worker cleanup and its remedy words key
    on it), so the sentence joins its message: in place where the message is the
    type's arguments, else in a new error of the same type raised from it.
    """
    from .gate_abort import settled_refusal_tag

    sentence = (f"The identity check of {subject(model)} was cut short by this fault of the "
                "Worker fleet: it recorded no verdict and changed no setting, and it runs "
                "again on the next render.")
    if sentence in str(exc) or settled_refusal_tag(exc) is not None:
        return exc  # a typed refusal already says what happened, and ends on its remedy
    if _stalled_io(exc) is not None:
        # Monarch's wrapper builds its text from its own fields, never its arguments:
        # the sentence joins the first line, ahead of the Worker's traceback.
        wrapper: Any = exc
        try:
            wrapper.message = f"{getattr(exc, 'message', '')} {sentence}".strip()
        except Exception:
            pass
        return exc
    head = str(exc)
    try:
        exc.args = (f"{head} {sentence}".strip(),)
    except Exception:  # an error that takes no new arguments keeps its own words
        pass
    if sentence in str(exc):
        return exc
    try:
        fresh = type(exc)(f"{head} {sentence}".strip())
    except Exception:
        return exc
    if sentence not in str(fresh):
        return exc
    fresh.__cause__ = exc
    _mark(fresh)
    return fresh


def fleet_dispatch(model: Any, uncond: dict | None, exc: BaseException, *, fsdp: bool) -> str:
    """The automatic path's answer to a check a fleet fault stopped, recording nothing.

    The render follows the gate ledger as it stood: a PASS standing there
    grants its residency, and with none the render runs on stock residency for
    this dispatch only. Under FSDP there is no stock to fall back to, so the
    fault answers the render, in its own type, with one Gate sentence added
    (``told``). The cap's own refusal (``cut_twice``) passes through as raised.
    """
    from .gate_inconclusive import FLEET_FAULT_DISPATCH_VERDICT
    from .gate_quarantine_scope import combination_label

    if getattr(exc, CAP, False) is True:
        raise exc
    if fsdp:
        fresh = told(exc, model)
        if fresh is exc:
            raise exc
        raise fresh from exc
    safe_call(log.error, "auto-gate: the identity check of %s stopped on a fault of the Worker "
              "fleet (%s), not on the model; it recorded no verdict and took no residency "
              "lever, so this render follows the gate ledger as it stood and the next render "
              "of this combination checks again", combination_label(model, uncond),
              fault_name(exc))
    return FLEET_FAULT_DISPATCH_VERDICT


def cut_twice(model: Any, uncond: dict | None, token: tuple[str, ...], *,
              fsdp: bool = False) -> str:
    """No endless ceremony: say why this combination gets no more automatic checks.

    Its renders follow the ledger, which holds no PASS for it, so they run on
    stock residency. FSDP and comfy-managed residency have no stock to fall back
    to: there the driver refuses class P itself, with what works instead, rather
    than leave the Worker's refusal to send the user back to the automatic check.
    """
    from .. import residency_mode
    from ..refusal import RefusalClass, refusal
    from .gate_inconclusive import FLEET_FAULT_DISPATCH_VERDICT
    from .gate_quarantine_scope import combination_label

    managed = not fsdp and residency_mode.requested(_context_worker_args(token))
    gets = ("refuses its FSDP renders" if fsdp else "refuses its renders, since comfy-managed "
            "residency has no stock to fall back to" if managed
            else "renders it on stock residency")
    safe_call(log.warning, "auto-gate: the identity check of %s was cut short by a fault of "
              "the Worker fleet %d times in a row after its proof renders began, and the fast "
              "path itself may be the cause, so this session runs no more automatic checks of "
              "it and %s; run the Identity Gate node on this graph to try the check again",
              combination_label(model, uncond), FLEET_ABORT_LIMIT, gets)
    if not (fsdp or managed):
        return FLEET_FAULT_DISPATCH_VERDICT
    head = (f"faults of the Worker fleet cut the automatic identity check of {subject(model)} "
            f"short {FLEET_ABORT_LIMIT} times in a row this session, so it runs no more "
            "automatic checks of it, and no Gate PASS stands for it")
    if fsdp:
        from .gate_abort import fsdp_pass_refusal

        refused: BaseException = fsdp_pass_refusal(head)
    else:
        refused = residency_mode.ComfyManagedResidencyError(refusal(
            RefusalClass.PHYSICS,
            f"{head}, and comfy-managed residency has no stock residency to fall back to. "
            "What works instead: run the Identity Gate node on this graph to try the check "
            "again, or turn the Init node's comfy_managed widget off.",
            troubleshooting=residency_mode.TROUBLESHOOTING))
    _mark(refused)
    setattr(refused, CAP, True)
    raise refused


def _context_worker_args(token: tuple[str, ...]) -> dict:
    """The worker args a gate token's capability context carries, or none."""
    try:
        context = json.loads(token[3])
        worker_args = context.get("worker_args") if isinstance(context, dict) else None
    except (IndexError, TypeError, ValueError):
        return {}
    return worker_args if isinstance(worker_args, dict) else {}


def fleet_aborts(token: tuple[str, ...]) -> int:
    with _LOCK:
        return _FLEET_ABORTS.get(tuple(token), 0)


def clear_fleet_aborts(tokens: Any) -> None:
    """A completed ceremony clears its contexts' counts."""
    with _LOCK:
        for token in tokens or ():
            _FLEET_ABORTS.pop(tuple(token), None)
            _WITHDRAWN.discard(tuple(token))


def reset_fleet_aborts() -> None:
    """Forget every count (driver teardown, tests)."""
    with _LOCK:
        _FLEET_ABORTS.clear()
        _WITHDRAWN.clear()


def waited_on_withdrawal(token: tuple[str, ...], *, fsdp: bool, model: Any = None) -> bool:
    """Whether the ceremony a render waited for withdrew its retest and recorded nothing.

    Then the render follows the ledger as it stood, as the ceremony's own render
    does. Under FSDP, which has no stock to fall back to, it refuses class P
    (raised here), since the waiter has no fault of its own to answer with.
    """
    with _LOCK:
        if tuple(token) not in _WITHDRAWN:
            return False
    if fsdp:
        from .gate_abort import fsdp_pass_refusal

        raise fsdp_pass_refusal(
            f"automatic FSDP execution of {subject(model)} denied: the clean-reload Gate "
            "check this render waited for stopped on a fault of the Worker fleet and "
            "recorded no verdict, and no Gate PASS stands")
    return True


def forget_withdrawal(token: tuple[str, ...]) -> None:
    """A new claim on ``token``: its waiters read this ceremony, not an older one's withdrawal."""
    with _LOCK:
        _WITHDRAWN.discard(tuple(token))


class Retest:
    """One ceremony's retest: what it denied, what each context read before, and how far it got.

    ``state`` is the session's shared dict (``gate_session``): ``retest`` reads
    "open", "withdrawn" or "kept", so the session's own abort arm takes no lever
    from a ceremony that recorded nothing.
    """

    def __init__(self, state: dict) -> None:
        self.retest_id = uuid.uuid4().hex
        self.state = state
        self.opened = False
        self.dispatched = False  # a proof leg reached the fleet
        self.against = False  # a comparison counted against the model
        # Every proof render that returned, in order (note_render): all render one
        # frozen transaction, so a PASS needs them identical byte for byte.
        self.renders: list[dict] = []
        self.where: tuple[Any, ...] = ()
        self.tokens: list = []
        self.before: dict = {}

    def open(self, runtime: Any, ledger: Any, key: str, artifacts: Any, commit: Any,
             contexts: list, tokens: list) -> None:
        """After the RETESTING row: publish its denial, keeping what each token read before."""
        from .gate_process_verdicts import snapshot_process_gate_verdicts

        self.opened, self.where, self.tokens = True, (ledger, key, artifacts, commit, contexts), tokens
        self.state["retest"] = "open"
        with _LOCK:
            _WITHDRAWN.difference_update(tuple(token) for token in tokens[:1])
        self.before = snapshot_process_gate_verdicts(tokens)
        runtime["_publish_process_gate_verdicts"](tokens, "INCONCLUSIVE")

    def lift(self, covered: Any) -> None:
        """Give back what the tokens the final verdict did not cover read before the retest."""
        from .gate_process_verdicts import restore_process_gate_verdicts

        kept = {tuple(token) for token in covered or ()}
        restore_process_gate_verdicts({token: before for token, before in self.before.items()
                                       if token not in kept})

    def note_render(self, rendered: Any) -> Any:
        """Keep a proof render the moment it returns, before any later call can fail."""
        self.renders.append(rendered)
        return rendered

    def note_cycle(self, rows: Any, swaps: bool, handle: Any) -> None:
        """Classify a swap cycle the moment it returns, before any later call can fail.

        With a stack to swap, a report that is not conclusive (and is not every
        rank saying it had nothing to swap) is swap evidence against the model,
        as the ceremony reads it once the proof is in. A cycle with no stack is
        classified there, with the slab proof. A first cycle that a slab retry
        would have replaced counts too: the retry never ran, so it stands.
        """
        from .gate_inconclusive import CYCLE_KEY
        from .slab_proof import _cycle_state

        complete, conclusive = _cycle_state(rows, handle)[1:3]
        nothing = complete and all(row.get(CYCLE_KEY) is True for row in rows)
        if swaps and not conclusive and not nothing:
            self.against = True

    def _counted_against(self) -> bool:
        """Whether any evidence in hand counts against the model.

        Every proof render renders the same frozen transaction, so two that
        differ in any byte (the stock lineage, a retry's fresh load, the swap
        lineage, the stock reference) are a comparison against it, whichever
        call failed after them.
        """
        if self.against:
            return True
        from .latent_identity import compare_latents

        samples = [rendered["samples"] for rendered in self.renders]
        return any(not compare_latents(later, samples[0])[0] for later in samples[1:])

    def withdrawable(self, exc: BaseException) -> bool:
        try:
            return fleet_fault(exc) and not self._counted_against()
        except Exception:
            return False

    def withdraw(self, exc: BaseException, *, origin: str, run_id: str, model: str) -> None:
        """Withdraw the retest (when one opened) and give every token back its verdict."""
        from .gate_process_verdicts import restore_process_gate_verdicts

        outcome = "no retest was open"
        if self.opened:
            ledger, key, artifacts, commit, contexts = self.where
            # Without the row the RETESTING denial stands on disk, and the ledger
            # still denies this process too: no process verdict grants over it.
            outcome = "its retest withdrawn" if ledger.withdraw_retest(
                key, artifacts, commit, contexts, self.retest_id, {
                    "model": model, "origin": origin, "run_id": run_id,
                    "fault": fault_name(exc), "after_proof_leg": self.dispatched}) is not False \
                else "its retest denial stands, because the ledger did not take the withdrawal"
            restore_process_gate_verdicts(self.before)
        if self.tokens:
            with _LOCK:
                token = tuple(self.tokens[0])
                _WITHDRAWN.add(token)  # a render that waited for this ceremony reads it
                if self.dispatched:
                    _FLEET_ABORTS[token] = _FLEET_ABORTS.get(token, 0) + 1
        self.state["retest"] = "withdrawn"
        _mark(exc)
        safe_call(log.error, "identity gate for %s stopped on a fault of the Worker fleet "
                  "(%s), not on the model: it recorded no verdict (%s) and changed no "
                  "residency setting", model, fault_name(exc), outcome)


def settle_residency_abort(runtime: Any, retest: Retest, exc: BaseException, *, model: Any,
                           handle: Any, request: dict, ceremony_error: BaseException,
                           origin: str, run_id: str) -> BaseException:
    """A residency ceremony's abort: withdraw for a fleet fault, else force stock as before.

    Returns the error the ceremony raises; a failed quarantine push may replace it.
    """
    from .. import driver_exit
    from ..adapters.sol_attention import is_sol_waiver_refusal

    if retest.withdrawable(exc):
        retest.withdraw(exc, origin=origin, run_id=run_id,
                        model=str(getattr(model, "unet_name", "")))
        return ceremony_error
    retest.state["retest"] = "kept"
    if not driver_exit.exiting():  # at exit the abort is the exit's, and no stock is forced
        safe_call(runtime["log"].error, "identity gate aborted (%r); forcing stock residency", exc)
    # A ceremony that aborted on the sol-attn accuracy waiver proves nothing
    # about residency either, and quarantining slab and lazy-swap would blame
    # them for a kernel the operator chose. Bounded like the class-U rescue
    # exemption in quarantine_unproven_paths: one named guard, read from the
    # refusal tag, not from the message text.
    if is_sol_waiver_refusal(exc):
        safe_call(runtime["log"].error, "identity gate aborted on the sol-attn accuracy waiver "
                  "(%r); residency levers unchanged", exc)
        return ceremony_error
    if handle is None:
        return ceremony_error
    try:
        runtime["_force_stock_quarantine"](model, handle, cause=exc,
                                           uncond=request.get("uncond_model"))
    except BaseException as cleanup_exc:
        safe_call(runtime["log"].error, "identity-gate stock quarantine failed while "
                  "preserving %r: %r", ceremony_error, cleanup_exc)
        winner, cause = reconcile_error(
            ceremony_error, cleanup_exc, "identity-gate stock fallback failed")
        if winner is not exc:
            raise_with_distinct_cause(winner, cause)
        return winner
    return ceremony_error
