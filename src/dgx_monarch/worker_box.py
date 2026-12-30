"""Name the box a Worker's own error came from, where the driver receives it.

A Worker words its walls with no host ("stock residency cannot load X here"):
it does not know which box the driver runs on (DESIGN.md section 5.9). The
driver does, and it knows the actor it dispatched to, except at a collective
call of more than one rank, where Monarch's wrapper carries no rank; there the
Worker marks its rank on the error (``actor/failure.mark_rank``). Each point
that receives a Worker's error (``mesh_rpc.call_all_bound``,
``mesh_lease.collect_sample``, the Fleet drain, the Fleet parity proof, and
``mesh_setup_transition.ensure_setup`` for the rank whose setup failed)
calls ``name``. It puts the box ahead of the Worker's sentence in ``box_names``'
words, after the tag when there is one, and removes the mark, so every later
reader (the #145 lift, the driver unload, the gate report, the consent card,
Studio) reads "On the sibling, stock residency cannot load X here: ...".

An untagged error stays Monarch's wrapper in the prompt error (#145 lifts only
a tagged one), so the wrapper's own first line names the box too: "On the
sibling, actor call dgxm_worker.load_model failed." ``message`` and
``exception_formatted`` are plain attributes ``ActorError.__init__`` sets; this
module reads them with ``getattr`` and writes only strings.

A lost Worker is not its own error but Monarch's (a ``SupervisionError`` naming
the actor's point, its process gone or out of reach). ``name`` records its cause
in plain words on that error (worker_loss.read and words, with this fleet's
boxes; an error that is not a loss resolves no box), and ``nodes.refusal_lead``
leads the prompt error with them.
"""
from __future__ import annotations

import re
import threading
from typing import Any

from . import box_names
from .log import get_logger
from .refusal import RANK_ATTRIBUTE, parse_leading_refusal_tag, read_rank

log = get_logger(__name__)
# The attribute a receive point leaves on Monarch's error for a lost Worker.
LOST_WORKER = "_dgxm_lost_worker"


def name(exc: BaseException, handle: Any, index: int | None = None) -> None:
    """Put the box ahead of a Worker error's own words, in place; never raises.

    ``index`` is the actor the driver dispatched to (a Fleet job). Without it
    the rank is the one the Worker marked, or 0 on a fleet of one rank; with
    none, the error only loses its mark. A driver-side error, with no Worker
    inside and no mark, is left as it is.
    """
    try:
        _name(exc, handle, index)
    except Exception as err:  # Wording must never replace the error it words.
        log.debug("could not name the box of a Worker error (%r)", err)


# Names that look like ordinary words and open an error text. One with a capital inside ("ComfyUI") needs no entry.
_NAMES = frozenset(("Anima", "Boogu", "Chroma", "Comfy", "Flux", "Git", "Kandinsky", "Krea", "Lens", "Monarch", "Python",
                    "Qwen", "Ring", "Studio", "Ulysses", "Wan"))


def lead(text: str, words: str) -> str:
    """``words`` ahead of a message's first word, after its tag when it has one.

    A first word that is a capitalized ordinary word ("Actor call ...") is
    lowercased behind the words; an acronym ("CUDA error") and a name ("Wan
    ...", "ComfyUI's ...") are not. Text that already carries the words is
    returned as it is.
    """
    if not words:
        return text
    tagged = parse_leading_refusal_tag(text) is not None
    head, body = text.split("] ", 1) if tagged else ("", text)
    if body.startswith(words):
        return text
    first = re.split(r"[^\w]", body, maxsplit=1)[0]
    if first[:1].isupper() and first[1:].islower() and first not in _NAMES:
        body = body[:1].lower() + body[1:]
    return (f"{head}] " if tagged else "") + words + body


def _name(exc: BaseException, handle: Any, index: int | None) -> None:
    inner = getattr(exc, "exception", None)
    wrapped = isinstance(inner, BaseException)
    if not wrapped:
        _note_loss(exc, handle)
    target = inner if isinstance(inner, BaseException) else exc
    text = _message(target)
    marked = getattr(target, RANK_ATTRIBUTE, None)
    rank = marked if type(marked) is int else None
    if text is not None:
        text, rank = read_rank(text)
    if not wrapped and rank is None:
        return
    world = _world(handle)
    if index is not None:
        rank = int(index)
    elif rank is None and world == 1:
        rank = 0
    words = ""
    if rank is not None:
        labels = box_names.fleet_labels(handle, world)
        if 0 <= rank < len(labels):
            words = box_names.on_box(labels[rank])
    if text is not None:  # any other error keeps its arguments, and the wrapper alone names the box
        _set(target, lead(text, words))
    if not wrapped:
        return
    message = getattr(exc, "message", None)
    if isinstance(message, str):
        exc.message = lead(message, words)  # type: ignore[attr-defined]
    formatted = getattr(exc, "exception_formatted", None)
    if isinstance(formatted, str):
        exc.exception_formatted = read_rank(formatted)[0]  # type: ignore[attr-defined]


def _note_loss(exc: BaseException, handle: Any) -> None:
    """Record a lost Worker's cause, in plain words, on Monarch's own error (worker_loss).

    A call's error names the actor's point, so the boxes are this fleet's, the
    one the caller called. Monarch builds a ``SupervisionError``'s text from its
    own fields, not from ``args``, so the words ride on the error and the node
    layer leads the prompt error with them (``lost_worker_words``).
    """
    from . import driver_exit, worker_loss

    if driver_exit.exiting():  # Monarch's exit step stopped the call: no Worker was lost
        return
    if getattr(exc, LOST_WORKER, None):  # warn_in_wait read it first
        return
    try:
        loss = worker_loss.read(str(exc))
        if loss is not None:  # the fleet's box names are resolved only for a loss
            setattr(exc, LOST_WORKER, worker_loss.words(loss, box_names.fleet_labels(handle, _world(handle))))
    except Exception as err:  # the words are extra; the box naming below must still run
        log.debug("could not word a lost Worker's error (%r)", err)


LOSS_WARNED = "_dgxm_loss_warned"
_WARN_LOCK = threading.Lock()  # a leaf: held only to read and set that flag


def warn_in_wait(exc: BaseException, handle: Any) -> None:
    """``warn_lost_once`` for a wait that evicts the fleet itself; never raises.

    ``MeshHandle._await_or_evict`` (the file identity check, the scheduler's
    model load, the split VAE decode, a setup, a load, a Fleet job) and the
    dual render's own round call it ahead of the eviction: a render that holds
    no sample lease waits there for the dead fleet's stop, and only then does
    the caller name the box. It says nothing for a Worker's own error, whose
    text is never read here, for a status poll, which no render waits on
    (``reconcile_running.caller_does_not_wait``), or for a call that a Reset
    or another asked-for stop ended, since such a stop can end a process with
    signal 9 too.
    """
    from . import mesh_safety, reconcile_running

    try:
        if isinstance(getattr(exc, "exception", None), BaseException) or not reconcile_running.caller_waits():
            return
        stopping = mesh_safety.token_present(id(handle)) or getattr(handle, "teardown_complete", False)
        if stopping and not getattr(handle, "_supervision_death_report", None):
            return
        _note_loss(exc, handle)
    except Exception as err:  # the warning is extra; the call's own error still follows
        log.debug("could not read a lost Worker's error (%r)", err)
        return
    warn_lost_once(exc, handle)


def warn_lost_once(exc: BaseException, handle: Any) -> None:
    """One WARNING and one browser toast when a render's call fails on a lost Worker; never raises.

    The driver stops the dead fleet once no render holds it (a held lease
    defers the reconcile), and the render that retires the last lease waits
    for that stop before its error shows, within reconcile_running.lost_fleet_stop_s:
    the line is logged only for an error carrying the lost-Worker words, whose
    group teardown fails at once on the dead actor, so that figure leaves the
    group phase out. A stall eviction never reaches it: collect_sample sends
    a SampleStallError down its own branch (and a RankFailedError, which logs
    its own line), and that text names no Worker mesh, so it carries no words.
    In a two-deep Pipeline render 1's error comes at once and render 2's after
    the stop, so the line says both.

    The toast carries the same line. Monarch's fault hook sends one of its own
    at the failure when the whole Worker service was killed, in Monarch's
    words, and none when the box froze or the Worker process died alone. Its
    fault names no mesh and can come with no call pending, so nothing holds it
    back: a killed service shows both toasts.

    A flag on the handle, set at the first warning, keeps it to one line and
    one toast when several calls fail together on one loss. Once the driver is
    exiting it says nothing: a call that Monarch's exit step stopped reads like
    a lost contact, and no Worker was lost.
    """
    from . import driver_exit

    if driver_exit.exiting():
        return
    try:
        words = lost_worker_words(exc)
        if not words:
            return
        with _WARN_LOCK:  # a Fleet's jobs and a split decode's ranks each fail on a thread of their own
            if getattr(handle, LOSS_WARNED, False):
                return
            setattr(handle, LOSS_WARNED, True)
        from . import fault_repeats
        from .reconcile_running import lost_fleet_stop_s

        line = (f"{words} The driver stops that fleet once no render holds it; a render still waiting "
                f"on it gets its error when that stop ends, within about {lost_fleet_stop_s():.0f} s.")
        log.warning("%s", line)
        fault_repeats.show(line)
    except Exception as err:  # the warning is extra; the render's own error still follows
        log.debug("could not warn of a lost Worker (%r)", err)


def lost_worker_words(exc: BaseException) -> str | None:
    """The plain-words cause a receive point recorded on this error or one it was raised ``from``.

    Only the explicit ``__cause__`` chain counts, so it ends at ``from None``:
    an error raised while another was handled, with no ``from``, was not caused
    by it (a refusal the driver raised during the trim after a lost Worker).
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(seen) < 16:
        seen.add(id(current))
        words = getattr(current, LOST_WORKER, None)
        if isinstance(words, str) and words:
            return words
        current = current.__cause__
    return None


def _message(target: BaseException) -> str | None:
    """The one message an exception prints, or None for any other shape."""
    args: tuple[Any, ...] = tuple(getattr(target, "args", ()) or ())
    message = args[0] if len(args) == 1 else None
    if not isinstance(message, str) or str(target) != message:
        return None
    return message


def _set(target: BaseException, text: str) -> None:
    if target.args != (text,):
        target.args = (text,)


def _world(handle: Any) -> int:
    try:
        return max(int(getattr(handle, "world", 1) or 1), 1)
    except (TypeError, ValueError):
        return 1
