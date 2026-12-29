"""Name where a verified update that stopped short left the hosts, from its own steps.

Every end state after the Worker stop says which release each host is on,
whether its Worker runs, and the repair: one command where one exists, else the
case in TROUBLESHOOTING entry 118 for the update's code. The steps are the ones
the receipt records, so the sentence and the receipt cannot disagree. Each
sentence, with its prefix, fits one receipt note (240 characters).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

from ..restart_words import START
from .release_slot import TROUBLESHOOTING as _SLOT_ENTRY
from .update_types import Certainty, OperationResult

_ENTRY = "TROUBLESHOOTING entry " + _SLOT_ENTRY.rsplit("#", 1)[1]
_FORWARD = f"use the forward repair in {_ENTRY}"
_BY_CODE = f"repair it as {_ENTRY} says for this code"
END_STATES: Mapping[str, str] = {
    "old_some_stopped": (
        "Nothing was activated: every host still runs the old release and some Workers may be stopped; "
        f"{START}, then rerun the update."),
    "old_stopped": (
        "Nothing was activated: every host keeps the release it had, every Worker stopped; clear the cause, "
        "run `dgxm up`, then rerun the update."),
    "old_running": "Every host runs the old release again with its Worker; clear the cause and rerun the update.",
    "old_not_running": (
        f"Every host is back on the old release, but not every Worker runs (named above); {START}."),
    "split": (
        "The hosts may run different releases, every Worker stopped: when every host's link names the old "
        f"release, `dgxm up` starts them; otherwise {_FORWARD}."),
    "split_switched": (
        "At least one host runs the new release, one could not be read back, the rest run the old one, every "
        f"Worker stopped; {_FORWARD}."),
    "new_stopped": (
        "Every host's link names the new release, its Worker stopped, and the driver was not confirmed on it; "
        f"{_BY_CODE}."),
    "new_unconfirmed": (
        "Every host's link names the new release, its Worker may still run, and the driver was not confirmed "
        f"on it; {_BY_CODE}."),
    "new_running": (
        "The driver and every Worker run the new release; only the cleanup of the previous release or of the "
        "staging area was not confirmed."),
}
_RESTORE_AFTER = frozenset({"activation", "worker_start", "doctor", "cluster_smoke", "exact_readback", "driver_commit"})
RESTORE_UNCONFIRMED = "The restore was not confirmed. "
# Causes found after the Worker stop and before any host was sent an activation: no host is in doubt then.
NOT_SENT: Mapping[str, str] = {
    "config_changed": "the cluster config file changed or could not be read",
    "release_changed": "the release of a Worker changed after staging, or could not be read back",
    "checkout_unread": "the driver checkout could not be read",
    "checkout_changed": "the driver checkout has changed or untracked files, or its commit moved",
    "release_unrecorded": "the old release was not recorded on every host",
}

# Causes of a failed check or driver commit that lie beside the new release: something else changed meanwhile.
CHANGED_MEANWHILE: Mapping[str, str] = {
    "config_changed": NOT_SENT["config_changed"],
    "checkout_changed": ("files in the driver's checkout changed during the update: git status shows them, and the "
                         "driver keeps them as they are"),
}


def because(cause: str) -> str:
    """The end of a message for a failure whose cause is a key of CHANGED_MEANWHILE; for any other it is empty."""
    return f", because {CHANGED_MEANWHILE[cause]}" if cause in CHANGED_MEANWHILE else ""


def activation_not_sent(cause: str, hosts: int) -> OperationResult:
    """An activation that stopped before the first of ``hosts`` hosts was sent one."""
    return OperationResult(Certainty.UNKNOWN, cause, {"hosts_switched": 0, "hosts_not_reached": hosts})


def activation_stop(cause: str) -> tuple[str, str]:
    """The result code and message for an activation that did not confirm; ``cause`` is a key of NOT_SENT or empty."""
    if cause in NOT_SENT:
        return "activation_not_sent", f"no host was sent an activation, because {NOT_SENT[cause]}"
    return "activation_unknown", (
        "activation could not be read back on one host and no later host was switched; "
        "the update did not roll back or start workers")


class _Step(Protocol):
    @property
    def name(self) -> str: ...
    @property
    def status(self) -> str: ...
    @property
    def counts(self) -> Mapping[str, int] | None: ...


def end_sentence(steps: Sequence[_Step]) -> str:
    """The sentence for ``end_state``, saying first when a restore of the old release fell short."""
    key = end_state(steps)
    restoring = any(step.name in _RESTORE_AFTER and step.status == "failed" for step in steps)
    prefix = RESTORE_UNCONFIRMED if restoring and key not in ("old_running", "old_stopped") else ""
    return prefix + END_STATES[key]


def find_end_sentence(notes: object) -> str | None:
    """The first receipt note that is a sentence ``end_sentence`` returns, so a reader can show it whole; else None."""
    if not isinstance(notes, (list, tuple)):
        return None
    return next((note for note in notes if isinstance(note, str)
                 and note.removeprefix(RESTORE_UNCONFIRMED) in END_STATES.values()), None)


def end_state(steps: Sequence[_Step]) -> str:
    """The key of ``END_STATES`` for an update that started its Worker stop and stopped short."""
    seen: dict[str, list[_Step]] = {}
    for step in steps:
        seen.setdefault(step.name, []).append(step)

    def last(name: str) -> str | None:
        return seen[name][-1].status if name in seen else None

    if last("worker_stop") != "succeeded":
        return "old_some_stopped"
    if last("driver_commit") == "succeeded":
        return "new_running"
    if "prior_release_start" in seen:
        return "old_running" if last("prior_release_start") == "succeeded" else "old_not_running"
    compensation = last("compensation") or last("post_activation_compensation")
    if compensation is not None:
        return "old_not_running" if compensation == "succeeded" else "split"
    if last("activation") != "succeeded":
        counts = seen["activation"][-1].counts if "activation" in seen else None
        if counts and "hosts_not_reached" in counts and not {"hosts_unknown", "hosts_failed"} & counts.keys():
            return "old_stopped"
        switched = last("activation") == "unknown" and counts and counts.get("hosts_switched", 0) > 0
        return "split_switched" if switched else "split"
    if "fail_closed_stop" in seen:
        # The first stop after target start decides; a later one follows a restore.
        return "new_stopped" if seen["fail_closed_stop"][0].status == "succeeded" else "new_unconfirmed"
    return "new_unconfirmed"
