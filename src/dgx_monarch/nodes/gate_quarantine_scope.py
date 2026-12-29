"""Scope residency quarantine to the combination whose ceremony aborted.

A waivable class-K accuracy refusal proves nothing about residency, so it
changes no levers or worker policy. Classification uses the refusal tag and
frozen guard vocabulary, never message prose.

Other unproven aborts disable the combination's residency levers for the session.
The record retains the shared graph policy dict and restores its original values
when a different combination uses it; an aborted proof cannot quarantine unrelated
artifact bytes. ``restore_requested_levers`` says what gives the aborting
combination its own levers back.
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from types import SimpleNamespace
from typing import Any

from ..log import get_logger

log = get_logger(__name__)

# What a quarantine writes. A lever that no longer reads False was set by
# somebody after the quarantine, so it is not this record's to give back.
_OFF = False

# Stands for a lever the graph never named. Absent means worker-side auto, and
# restoring it as an explicit None would name a value no ceremony ever proved
# and would change every capability context the graph builds afterwards.
_ABSENT = object()

# Session lifetime, one record per policy dict. A record retires when a
# different combination takes its levers back. The list is bounded because each
# record holds its graph's policy dict alive; past the limit the oldest record
# gives its graph the levers it asked for, then drops. Its own combination's
# next render reads its process denial again and turns them off again.
# _LOCK guards the list and every policy dict a record names.
_RECORDS: list[dict[str, Any]] = []
_RECORD_LIMIT = 16
_LOCK = threading.Lock()


def measured_abort_guard(cause: BaseException | None) -> str | None:
    """The waivable class K guard an aborted ceremony answered on, or None.

    Never raises: an abort whose class cannot be read counts as unproven, the
    fail-closed answer.
    """
    if cause is None:
        return None
    try:
        from ..adapters.sol_attention import is_sol_waiver_refusal
        from ..refusal import GUARDS, RefusalClass
        from .gate_abort import settled_refusal_tag

        tag = settled_refusal_tag(cause)
        guard = getattr(tag, "guard", None)
        spec = GUARDS.get(guard) if isinstance(guard, str) else None
        if (tag is not None and tag.refusal_class is RefusalClass.KNOWN_WRONG
                and tag.waivable and spec is not None and spec.waivable_now):
            return str(guard)
        if is_sol_waiver_refusal(cause):
            # The kernel exemption this rule generalizes, kept as its own read
            # so a sol abort answers here whatever text carried its tag.
            return "sol_attn"
    except BaseException as exc:  # An abort nobody can read is an unproven one.
        log.warning("an aborted ceremony's refusal class was not read (%r)", exc)
    return None


def abort_class(cause: BaseException | None) -> str:
    """What the operator's log calls the thing that stopped this ceremony."""
    if cause is None:
        return "an unproved verdict"
    try:
        from .gate_abort import settled_refusal_tag

        tag = settled_refusal_tag(cause)
        if tag is not None:
            return f"class {tag.refusal_class.value} {tag.guard or 'no guard'}"
        return f"an untyped abort, {type(cause).__name__}"
    except BaseException:  # A log line never replaces the caller's answer.
        return "an abort of unreadable class"


def combination(model: Any, uncond: dict | None = None) -> str:
    """This combination's gate ledger key, the dual key for a dual render, or empty."""
    try:
        from ..gate_ledger import combo_key

        loras = getattr(model, "loras", ()) or ()
        if uncond is not None:  # a dual proof's own key (gate_dual_identity.py)
            from ..gate_dual_identity import dual_combo_key

            return dual_combo_key({"unet_name": model.unet_name,
                                   "options": dict(getattr(model, "options", None) or {}),
                                   "loras": loras}, uncond)
        return combo_key(
            str(model.unet_name), dict(getattr(model, "options", None) or {}),
            [str(entry["name"]) for entry in loras])
    except BaseException:
        return ""


def combination_label(model: Any, uncond: dict | None = None) -> str:
    """The combination as the driver log names it: file first, then key."""
    name = str(getattr(model, "unet_name", "") or "an unnamed model")
    key = combination(model, uncond)
    return f"{name} (combination {key})" if key else name


def _record_for(worker_args: Any) -> dict[str, Any] | None:
    for record in _RECORDS:
        if record["worker_args"] is worker_args:
            return record
    return None


def _give_back(record: dict[str, Any]) -> list[str]:
    """Put back each lever the graph asked for that still reads as the quarantine left it."""
    worker_args, restored = record["worker_args"], []
    for lever, value in record["requested"].items():
        if worker_args.get(lever) is not _OFF:
            continue  # Somebody set this after the quarantine; leave it.
        if value is _ABSENT:
            worker_args.pop(lever, None)
        else:
            worker_args[lever] = value
        restored.append(lever)
    return restored


def write_scoped_quarantine(
    model: Any, levers: dict[str, bool], cause: BaseException | None = None,
    uncond: dict | None = None,
) -> list[str]:
    """Turn the unproven levers off for one combination, and say whose.

    ``uncond`` names a dual render's second model: its ceremony proved the
    pair, so the quarantine belongs to the pair, not to the conditional model.
    """
    guard = measured_abort_guard(cause)
    if guard is not None:
        log.error(
            "auto-gate could not complete for %s: the class K guard %s refused "
            "inside the ceremony. That guard is measured, so it answers this "
            "combination's accuracy and takes no residency lever from the "
            "graph", combination_label(model, uncond), guard)
        return []
    from .consent_projection import quarantine_request

    worker_args = model.mesh.worker_args
    dropped = None
    with _LOCK:
        changed = [lever for lever in levers if worker_args.get(lever) is not _OFF]
        requested = {
            lever: (worker_args[lever] if lever in worker_args else _ABSENT)
            for lever in changed
        }
        # One dict operation is the graph's atomic quarantine publication.  An
        # asynchronous exception at the Python line boundary therefore cannot
        # expose one lever disabled while the other remains risky.
        worker_args.update(**levers)
        if changed:
            quarantine_request(model.mesh, requested, _ABSENT)
            dropped = _remember(model, worker_args, requested, abort_class(cause), uncond)
    if changed:
        log.error(
            "auto-gate could not complete for %s on %s; %s disabled for that "
            "combination for the rest of this session",
            combination_label(model, uncond), abort_class(cause), ", ".join(changed))
    if dropped is not None and dropped[1]:
        log.warning(
            "the session quarantine for %s was the oldest of %d and gave %s back to its "
            "graph; that combination's next render reads its process verdict again",
            dropped[0], _RECORD_LIMIT, ", ".join(sorted(dropped[1])))
    return changed


def _remember(model: Any, worker_args: Any, requested: dict[str, Any],
              cause: str = "an unproved verdict", uncond: dict | None = None,
              ) -> tuple[str, list[str]] | None:
    """Bind this quarantine to its combination; return what a dropped record gave back.

    The caller holds ``_LOCK``.
    """
    dropped = None
    try:
        record = _record_for(worker_args)
        if record is None:
            if len(_RECORDS) >= _RECORD_LIMIT:
                oldest = _RECORDS.pop(0)
                dropped = (str(oldest.get("label", "a combination")), _give_back(oldest))
            record = {"worker_args": worker_args, "requested": {}}
            _RECORDS.append(record)
        # Keep the first value seen for each lever. A second quarantine on the
        # same graph would otherwise record what the first one wrote and hand
        # the next combination a quarantine back instead of the graph's ask.
        for lever, value in requested.items():
            record["requested"].setdefault(lever, value)
        record["combination"] = combination(model, uncond)
        record["models"] = {combination(model)} | ({combination(SimpleNamespace(**uncond))} if uncond else set())
        record["label"], record["cause"] = combination_label(model, uncond), cause
        # Last, so a record that could not be bound names no file and holds at every loader.
        record["checkpoints"] = frozenset(
            {str(model.unet_name)} | ({str(uncond["unet_name"])} if uncond else set()))
    except BaseException as exc:  # An unscoped quarantine is still a quarantine.
        log.warning(
            "an unproven quarantine was not bound to its combination (%r)", exc)
    return dropped


def session_blocker(worker_args: Any) -> str:
    """Name the session quarantine holding slab residency off in this policy, or "".

    A refusal that cannot offer slab says which ceremony took the levers and
    what clears them, rather than pointing at an Init widget the operator never
    set. Empty when the graph itself set slab_weights off, or nothing is known.
    """
    try:
        with _LOCK:
            record = None if worker_args is None else _record_for(worker_args)
        if (record is None or "slab_weights" not in record["requested"]
                or worker_args.get("slab_weights") is not _OFF):
            return ""
        return (f"the identity gate for {record.get('label', 'a combination')} could "
                f"not complete on {record.get('cause', 'an unproved verdict')} earlier "
                f"in this session and turned {', '.join(sorted(record['requested']))} off "
                "on this Init node for the rest of the session, and no consent can turn "
                "them back on; restart ComfyUI to clear it, and the next session prices "
                "this load with the graph's own settings")
    except BaseException:  # A refusal's wording never replaces the refusal.
        return ""


def restore_requested_levers(model: Any, uncond: dict | None = None) -> list[str]:
    """Give a different combination the levers the graph asked for.

    The aborting combination keeps its quarantine for the session: its cached denial
    answers every later automatic check, and an Identity Gate run on it tests with the
    levers off, so a PASS there gives nothing back. After a restart its next render is
    checked with the levers on again. In the session only an Identity Gate PASS right
    after another combination took them back here does it, before a render of the
    aborting one turns them off again. Every other combination starts from the
    graph's request, because a ceremony that never looked at those bytes proved
    nothing about them. A capacity price reads the levers too, so every sampler and
    the Identity Gate node call this above their price. Two entries that see less
    have a form of their own: the UNET Loader (``restore_for_load``) and Basic
    Scheduler (``restore_for_sigmas``).
    """
    asking = combination(model, uncond)
    return _restore_unless(
        getattr(model, "mesh", None), lambda record: record.get("combination") == asking,
        lambda: combination_label(model, uncond))


def restore_for_sigmas(model: Any) -> list[str]:
    """``restore_requested_levers`` for Basic Scheduler, which sees one model and no pair.

    A dual render's quarantine holds at either of its two models: the sampler
    behind this node sees both, and asks for the pair.
    """
    asking = combination(model)
    return _restore_unless(
        getattr(model, "mesh", None), lambda record: asking in record.get("models", ()),
        lambda: combination_label(model))


def restore_for_load(mesh: Any, unet_name: str, covered: Iterable[str] = ()) -> list[str]:
    """Give the UNET Loader of another checkpoint the levers the graph asked for, above its price.

    The loader refuses before any sampler can call ``restore_requested_levers``,
    and it sees no LoRA, so it goes by the files: while the graph (``covered``)
    still loads one the aborted ceremony ran on, the quarantine holds. The same
    file counts as the same checkpoint here, whatever its weight_dtype or LoRA
    stack. Another LoRA stack usually keeps its loader's output, and its sampler
    asks; where the loader runs again, as after a weight_dtype change, it holds.
    """
    loads = {unet_name, *covered}
    return _restore_unless(
        mesh, lambda record: loads.intersection(record.get("checkpoints") or loads),
        lambda: f"{unet_name}, at its loader,")


def _restore_unless(mesh: Any, holds: Callable[[dict[str, Any]], object],
                    asking: Callable[[], str]) -> list[str]:
    """Give this mesh's policy its levers back and drop the record, unless the quarantine ``holds``."""
    try:
        worker_args: Any = getattr(mesh, "worker_args", None)
        with _LOCK:
            record = None if worker_args is None else _record_for(worker_args)
            if record is None or holds(record):
                return []
            restored = _give_back(record)
            _RECORDS.remove(record)
    except BaseException as exc:  # A stale quarantine is the safe direction.
        log.warning("the graph's requested levers were not restored (%r)", exc)
        return []
    if restored:
        log.warning(
            "%s asked for %s, which an earlier combination's aborted ceremony "
            "turned off; restoring them, because that abort proved nothing about this combination",
            asking(), ", ".join(restored))
    return restored


def reset_quarantine_scope() -> None:
    """Forget every remembered quarantine (driver teardown, tests)."""
    with _LOCK:
        _RECORDS.clear()
