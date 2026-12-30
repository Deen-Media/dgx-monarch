"""Lead the prompt error with a Worker's refusal, and say when the driver forced stock.

A Worker's refusal reaches the driver inside Monarch's ``ActorError``, whose
text is "Actor call ... failed." and the remote traceback, with the tagged
sentence at its end; ComfyUI shows that text as the prompt error. The node
methods that can meet one (the samplers, Fleet KSampler, the UNET loaders) run
under ``lead_with_refusal``. A refusal whose text leads with a dgxm tag is
raised as itself, chained from the wrapper, as ``driver_unload`` reads it
through ``consent_observe.refusal_text`` (#139): the prompt error then leads
with the sentence and the card it names, and ComfyUI's log keeps the remote
traceback through the chain. Everything that decides on the wrapper (the sample
lease, eviction, card registration) has already run below the node method, so
the error the user reads ends with the sentence and the card's plain words: the
machine blocks after them (the measured numbers and the consent descriptor) stay
in the log, on the original error the shortened one is chained from, whether a
Worker raised it inside Monarch's wrapper or the driver raised it directly.

When a combination has no exact Identity Gate PASS, the driver dispatches it on
stock residency, ``slab_weights`` and ``lora_low_rss`` off, and notes it here
(``note_if_slab_dropped``, and ``fleet_policy`` for a Fleet call). A Worker that
then refuses saw only the settings arrive off, so its sentence asks for a setting
the graph already has or the driver would turn off again. The same seam puts the
cause and the remedy in place of its two slab clauses, and adds them as one
sentence to a text that asks for ``lora_low_rss`` on. A normal render on
``slab_weights=auto`` keeps the Worker's slab clauses: ``slab_weights=on`` there
is a context of its own, which that render's first use checks. A Fleet call runs
no check, and neither does a render under a SOL_ATTN kernel or one with two models
on a cfg-parallel topology, so there ``auto`` is noted too, and under such a kernel
the remedy is another kernel and not the gate.
A check that could not finish has turned both settings off on the Init node for
the session, and then the text names that check and what clears it
(``gate_quarantine_scope.session_blocker``). A setting that the user turned off
keeps the Worker's words, on the Init node and, where the caller gives
cluster.toml's settings, there too. With ``lora_low_rss`` turned off that way the
Worker turns slab off itself, whatever ``slab_weights`` says, so a slab text then
names that setting first (``note_users_lora_off``).

A lost Worker's error is Monarch's, not a refusal. The receive point recorded
its cause in plain words (worker_box), and the prompt error opens with them as
a ``worker_loss.WorkerLostError``, chained from Monarch's error as a refusal is.
Only an error of Monarch's or Python's own type, with no refusal tag, is
reworded, and only from the words on it or on the errors it was raised
``from``: a refusal the driver raised while it handled the loss (the trim after
a memory refusal, ``driver_unload``) is raised ``from None`` or carries its tag
and its own type, and stays exactly as it was.

A node that starts once the driver is exiting holds at the wrapper, before any
of its own work (a loader's relief or the requeue price ask the Workers for a
quote before the mesh entry): ``driver_exit.hold_at_entry``, at a thread's
outermost decorated method only, so a node already running, or one called from
inside another, is not held.
"""
from __future__ import annotations

import functools
import re
import threading
from collections.abc import Callable, Iterable
from typing import Any, TypeVar, cast

from .. import driver_exit, mesh_safety
from ..consent_descriptor import DESCRIPTOR_BEGIN, DESCRIPTOR_END
from ..consent_observe import refusal_text
from ..gate_audit_vocab import MEASURED_TAG_PREFIX
from ..refusal import RefusalClass, parse_leading_refusal_tag, read_rank

# The Worker's words for a render that arrived on stock (actor/worker_env
# slab_mode_reason and actor/rescue_offer rescue_blocker). The tests hold both
# against those functions, so a one-sided edit fails there, not here.
SLAB_OFF_BLOCKER = ("Slab rescue is unavailable here because slab_weights is off in "
                    "the effective worker args.")
FITS = "What would fit: "
EXPLICIT_STOCK_OPTIONS = ("clear the quarantine with an identity ceremony, or set "
                          "slab_weights=on when the combination is not quarantined, or ")
# The gate's stock reference must load where this one refused, so the remedy
# says how to make it fit: the same model in a lighter graph. No box is named
# here (box_names.py); the Worker's own sentence before it names the load.
GATE_REMEDY = ("run Identity Gate (DGX Monarch) on this model with slab_weights=on in a "
               "graph whose stock reference fits the box that refused, for example with an optional "
               "driver model such as a prompt upsampler switched off, then queue the render "
               "again with slab_weights=on, or ")
# A Worker's advice on a LoRA stack that ran with lora_low_rss off (actor/lora_partial_load,
# actor/backup_agreement, and rank_readiness.PEER_CAUSE_TAIL on the peers). Held by the tests too.
LORA_ON_ADVICE = ("lora_low_rss on (the default on a DGX Spark)",
                  "lora_low_rss on, which keeps no weight backup")
# The same advice where the ranks disagree about residency (actor/partial_load_guard). A render
# with no LoRA meets that text too, and there the setting changes nothing.
LORA_BAKE_ADVICE = "lora_low_rss on so the LoRA stack bakes"
LORA_GATE_REMEDY = (" Run Identity Gate (DGX Monarch) on this model and LoRA stack with the same "
                    "Init settings, then queue the render again.")
LORA_DUAL_REMEDY = (" Queue this render again where its first-use identity gate can prove both "
                    "models.")
# The state a dual-model render on a cfg-parallel topology notes: each rank
# holds one of its two models, so the gate cannot prove it there, no PASS can
# authorize slab for it, and the remedy names none (nodes/gate_dual.py).
DUAL_MODEL = "two models"
# A dual-model render the first-use gate can prove but has not: the Identity
# Gate node proves one model, so the remedy names the render's own first use.
DUAL_UNPROVEN = "two models, no dual PASS"
DUAL_GATE_REMEDY = ("queue this render again in a graph whose stock reference fits the box "
                    "that refused, for example with an optional driver model such as a prompt "
                    "upsampler switched off, so its first-use identity gate proves both "
                    "models, or ")
# A recorded FAIL of the pair or of either model alone (nodes/render_quarantine.py). The first
# use does not check the pair again after it, so no remedy is named; the note's context is the
# combination that failed.
DUAL_FAILED = "two models, a FAIL"
# The user turned lora_low_rss off. A Worker then runs no slab (residency_mode.slab_request), so
# neither a gate run nor a restart brings slab back before the setting is on.
SLAB_NEEDS_LORA_ON = ("lora_low_rss is off, on the Init node or in cluster.toml, and slab residency "
                      "needs it on")
LORA_ON_FIRST = "set lora_low_rss=on on the Init node, then "
# The user turned both off: neither setting alone brings slab back.
SLAB_NEEDS_BOTH_ON = ("lora_low_rss and slab_weights are off, on the Init node or in cluster.toml, and slab "
                      "residency needs both on")
BOTH_ON_FIRST = "set lora_low_rss=on and slab_weights=on on the Init node, then "
# An identity check that could not finish turned the settings off on the Init node for the
# session, so no setting and no gate run brings them back in it; the note's context says so.
UNFINISHED_CHECK = "unfinished check"
# No identity check runs under a SOL_ATTN kernel, the Identity Gate node's included
# (adapters/sol_attention.sol_ceremony_skip_reason), so the remedies name another kernel.
SOL_KERNEL = "a SOL_ATTN kernel"
SOL_SLAB_REMEDY = ("set attention to an exact kernel and slab_weights=on on the Init node, in a graph "
                   "whose stock reference fits the box that refused, so that the render's first use "
                   "can run that check, or ")
SOL_LORA_REMEDY = (" With an exact attention kernel on the Init node the render's first use runs that "
                   "check, and a PASS gives the setting back.")

# The machine blocks a refusal carries after its sentence: the measured numbers
# (gate_audit_evidence.measured_tag) and the consent descriptor
# (consent_descriptor.encode). Their readers take them below the node method,
# where the receive point registers the card and the gate records the numbers,
# so the prompt error drops both: a user reads the sentence and the card's
# plain words, and ComfyUI's log keeps the blocks in the chained wrapper.
_MACHINE_BLOCKS = re.compile(
    r"\n?(?:" + re.escape(MEASURED_TAG_PREFIX) + r"\{.*?\}\]|"
    + re.escape(DESCRIPTOR_BEGIN) + r".*?" + re.escape(DESCRIPTOR_END) + r")", re.DOTALL)

# Render lifetime, one per ComfyUI executor thread: set while the render is
# authorized, read by the node method's own wrapper, and cleared at its entry
# and exit, so no note outlives the node call that wrote it.
_NOTE = threading.local()
# Render lifetime, one per ComfyUI executor thread: how many decorated node
# methods this thread is inside, raised at a node method's entry and put back at
# its exit, so it is 0 between node calls and only the outermost entry holds.
_ENTRY = threading.local()

_Method = TypeVar("_Method", bound=Callable[..., Any])


def note_forced_stock(state: object, context: str | None = None, *, asked: bool = True) -> None:
    """This node call's render runs with slab_weights off by the driver's hand: no Gate
    PASS for ``state``, or ``DUAL_MODEL``. ``context`` names the capability context
    that state was read in (gate_contexts.context_label), since the ledger keeps
    one verdict per context. ``asked`` is whether the Init node sets
    slab_weights=on. The first note of a node call stands."""
    if forced_stock_state() is None:
        _NOTE.state, _NOTE.context, _NOTE.asked = str(state or "unknown"), context, asked


def note_lora_off(state: str, context: str | None = None, *, stacked: bool = False) -> None:
    """This node call's render runs with lora_low_rss off by the driver's hand, for the
    same states; the first note stands. Kept as the sentence a text that asks for the
    setting then carries. ``stacked`` says that the render is known to carry LoRAs."""
    if getattr(_NOTE, "lora", None) is None:
        remedy = {DUAL_MODEL: "", DUAL_FAILED: "", UNFINISHED_CHECK: "", DUAL_UNPROVEN: LORA_DUAL_REMEDY,
                  SOL_KERNEL: SOL_LORA_REMEDY}.get(state, LORA_GATE_REMEDY)
        _NOTE.lora = ("lora_low_rss was off for this render whatever the Init node says: "
                      f"{_cause(state, context)}.{remedy}")
        _NOTE.stacked = stacked


def note_users_lora_off(*, slab_off: bool = False) -> None:
    """lora_low_rss is off for this node call's render by the user's own setting, and with
    ``slab_off`` slab_weights too. A later call that sees less then adds no sentence on it,
    and a slab text names what is off."""
    if getattr(_NOTE, "lora", None) is None:
        _NOTE.lora, _NOTE.slab_off = "", slab_off


def note_if_slab_dropped(requested: Any, dispatched: Any, *, state: str | None = "unknown",
                         context: str | None = None, effective: Any = None, handle: Any = None,
                         attention: str | None = None, models: Iterable[Any] = ()) -> None:
    """Note a dispatch that turned off the slab_weights=on the user asked for, or a
    lora_low_rss nobody turned off, and one whose lora_low_rss=off keeps slab off.

    Every stock fallback of a normal render comes here (a missing PASS, a recorded
    FAIL, a failed authorization, a second model); ``state`` is ``DUAL_MODEL`` or
    ``DUAL_UNPROVEN`` for a dual-model render (``gate_dual.forced_stock_state``).
    A ``state`` of None notes nothing: a pair of models under ``auto_gate=off``.
    The no-PASS path has already noted its ledger state, and the first note stands.
    ``requested`` is the graph's own policy dict. cluster.toml's settings stand
    under it, read from ``handle`` or merged already in ``effective``; a caller
    that gives neither is judged by the graph alone. ``attention`` is the
    resolved kernel, and ``models`` the model requests the dispatch carries.
    """
    from ..adapters.sol_attention import sol_ceremony_skip_reason
    from .gate_identity import resolve_effective_worker_args

    if state is None:
        return
    asked, held = _as_the_graph_asked(requested)
    policy = {**dict(effective or {}), **asked}
    if handle is not None:
        policy = resolve_effective_worker_args(None, handle, requested_worker_args=policy)
    users_lora_off = policy.get("lora_low_rss") is False
    if held and not users_lora_off:  # else a restart would give no slab back
        state, context = UNFINISHED_CHECK, held
    elif sol_ceremony_skip_reason(attention) is not None:
        state = SOL_KERNEL
    sent, slab = dict(dispatched or {}), policy.get("slab_weights")
    unchecked = state in (UNFINISHED_CHECK, SOL_KERNEL, DUAL_MODEL)  # slab_weights=on, too
    # Both off can also be a dispatch copy, whose settings an earlier step of the driver took.
    both_off = users_lora_off and slab is False and not getattr(_NOTE, "lora", None)
    if both_off or (slab is not False and (users_lora_off or (
            sent.get("slab_weights") is False and (slab is True or unchecked)))):
        note_forced_stock(state, context, asked=not held and asked.get("slab_weights") is True)
    if users_lora_off:
        note_users_lora_off(slab_off=slab is False)
    elif sent.get("lora_low_rss") is False:
        note_lora_off(state, context, stacked=any((model or {}).get("loras") for model in models))


def _as_the_graph_asked(requested: Any) -> tuple[dict, str]:
    """The graph's settings as they stood before an identity check that could not finish turned
    them off in this same dict, and that check in words, or "" where none did."""
    from . import gate_quarantine_scope as scope

    asked, held = dict(requested or {}), scope.session_blocker(requested)
    if held:
        with scope._LOCK:
            record = scope._record_for(requested)
            if record is not None:
                scope._give_back({**record, "worker_args": asked})  # into the copy only
    return asked, held


def forced_stock_state() -> str | None:
    return getattr(_NOTE, "state", None)


def _clear() -> None:
    _NOTE.state = _NOTE.context = _NOTE.lora = None
    _NOTE.asked, _NOTE.stacked, _NOTE.slab_off = True, False, False


def _cause(state: str, context: str | None) -> str:
    """Why the driver ran a render on stock residency, for ``state``, with no full stop."""
    if state == DUAL_MODEL:
        return ("a render with two models on a cfg-parallel topology runs on stock "
                "residency, because each rank holds one of the two models and the identity "
                "gate cannot swap-test the model a rank does not hold")
    if state == UNFINISHED_CHECK:
        return str(context)
    if state == DUAL_FAILED:
        return (f"an identity gate FAIL stands for {context}, so the driver ran this render on "
                "stock residency")
    if state == SOL_KERNEL:
        return ("no identity check runs under a SOL_ATTN attention kernel, so the driver ran "
                "this render on stock residency")
    if state == DUAL_UNPROVEN:
        return ("this pair of models has no dual identity-gate PASS for its current "
                "state, so the driver ran this render on stock residency")
    return ("this combination has no Identity Gate PASS for its current state "
            f"({state}{f', read in the context {context}' if context else ''}), "
            "so the driver ran this render on stock residency")


def forced_stock_text(text: str, state: str) -> str:
    """The stock refusal with the real cause and remedy in place of the setting.

    The fleet card prints the options without the Worker's sentence on what blocks
    slab, so there the cause goes ahead of them.
    """
    although = (", although the Init node sets slab_weights=on"
                if getattr(_NOTE, "asked", True) else "")
    why = _cause(state, getattr(_NOTE, "context", None))
    remedy = {DUAL_MODEL: "", DUAL_FAILED: "", UNFINISHED_CHECK: "", DUAL_UNPROVEN: DUAL_GATE_REMEDY,
              SOL_KERNEL: SOL_SLAB_REMEDY}.get(state, GATE_REMEDY)
    if remedy and getattr(_NOTE, "lora", None) == "":  # the user's own lora_low_rss=off
        why, remedy = ((SLAB_NEEDS_BOTH_ON, BOTH_ON_FIRST + remedy) if getattr(_NOTE, "slab_off", False)
                       else (SLAB_NEEDS_LORA_ON, LORA_ON_FIRST + remedy))
    cause = f"Slab residency was not used{although}: {why}."
    if SLAB_OFF_BLOCKER not in text:
        return text.replace(FITS + EXPLICIT_STOCK_OPTIONS, f"{cause} {FITS}{remedy}", 1)
    return text.replace(SLAB_OFF_BLOCKER, cause, 1).replace(EXPLICIT_STOCK_OPTIONS, remedy, 1)


def _with_lora_cause(text: str) -> str:
    """``text`` with the note on lora_low_rss, where it asks for the setting; ahead of its
    troubleshooting entry."""
    note = getattr(_NOTE, "lora", None)
    advice = (*LORA_ON_ADVICE, *((LORA_BAKE_ADVICE,) if getattr(_NOTE, "stacked", False) else ()))
    if not note or not any(words in text for words in advice):
        return text
    body, entry, number = text.rpartition(" See docs/TROUBLESHOOTING.md #")
    return f"{body} {note}{entry}{number}" if entry else f"{text} {note}"


def surfaced(exc: BaseException, forced: str | None = None) -> BaseException | None:
    """The refusal to raise for ``exc``: the inner one, ``exc`` reworded, or None as it is.

    The point that received the error has already put its box ahead of the
    Worker's sentence (``worker_box.py``); a rank mark that path did not take
    off is dropped here, so no prompt error shows one, and so are the
    measured numbers and the consent descriptor, whose readers took them below
    the node method. The error passed in is never changed: a shortened text
    comes back as a new error (``_shortened``) that the caller chains from it.
    """
    inner = getattr(exc, "exception", None)
    wrapped = isinstance(inner, Exception)
    raw = refusal_text(exc) if wrapped else str(exc)
    text = read_rank(raw)[0]
    tag = parse_leading_refusal_tag(text)
    if tag is None:
        return None
    worded = _with_lora_cause(_MACHINE_BLOCKS.sub("", forced_stock_text(text, forced)
                              if forced and tag.refusal_class is RefusalClass.CAPACITY else text))
    if not wrapped and worded == raw:
        return None
    target = cast(BaseException, inner if wrapped else exc)
    if wrapped and str(target) == worded:
        return target
    return _shortened(target, worded, tag.refusal_class)


def _shortened(original: BaseException, worded: str, refusal_class: RefusalClass) -> BaseException:
    """A new error of ``original``'s type that says ``worded``; ``original`` is left whole.

    ``lead_with_refusal`` raises it chained from the error it caught, so
    ComfyUI's log keeps the original, its measured numbers and consent block
    included, while the prompt error reads the sentence alone.
    """
    try:
        fresh: BaseException | None = type(original)(worded)
    except Exception:  # a constructor that takes other arguments
        fresh = None
    if fresh is None or str(fresh) != worded:  # or a type that prints something else
        fresh = (mesh_safety.StockLoadCapacityError(worded)
                 if refusal_class is RefusalClass.CAPACITY else RuntimeError(worded))
    return fresh


def _lost_worker(exc: BaseException) -> BaseException | None:
    """A prompt error that opens with a lost Worker's cause, or None (worker_box.lost_worker_words).

    The eviction and the lease below the node method have already read
    Monarch's error; its own text follows the words, and the chain keeps it.
    A type the pack declares means its own words (a refusal, a consent card's
    error, a lifecycle fault), and a tagged text is a refusal, so neither is
    reworded, whatever it was raised from.
    """
    from ..worker_box import lost_worker_words
    from ..worker_loss import WorkerLostError

    origin = type(exc).__module__.split(".", 1)[0]
    if origin not in ("builtins", "monarch") or parse_leading_refusal_tag(read_rank(str(exc))[0]):
        return None
    words = lost_worker_words(exc)
    return WorkerLostError(f"{words}\n{exc}") if words else None


def lead_with_refusal(method: _Method) -> _Method:
    """Run a node method so a Worker refusal reaches the prompt error sentence first."""
    @functools.wraps(method)
    def lead(*args: Any, **kwargs: Any) -> Any:
        depth = getattr(_ENTRY, "depth", 0)
        if not depth:  # a node that starts at exit does none of its own work
            driver_exit.hold_at_entry()
        try:  # the depth goes up inside the try, so the finally always puts it back
            _ENTRY.depth = depth + 1
            _clear()
            return method(*args, **kwargs)
        except Exception as exc:
            if not depth:  # a node cut by an exit the user asked for: the notice says it all
                driver_exit.hold_after_failure(exc)
            refusal = surfaced(exc, forced_stock_state())
            if refusal is None:
                refusal = _lost_worker(exc)
            if refusal is None or refusal is exc:
                raise
            raise refusal from exc
        finally:
            _ENTRY.depth = depth
            _clear()

    return cast(_Method, lead)
