"""Pending card publication. Only a validator signals outside the registry lock."""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from .consent_descriptor import KIND_CLEAR_RETRY
from .consent_kinds import KIND_SPECS

if TYPE_CHECKING:
    from .consent_pending import PendingConsent


@dataclass(eq=False, slots=True)
class Candidate:
    entry: PendingConsent
    ready: deque[float] | None = None

    def arm(self) -> deque[float]:
        """Give one check a private signal immediately after settling under lock."""
        self.ready = deque(maxlen=1)
        return self.ready


class PromptChanged(Exception):
    """The invitation still exists but this client can no longer dismiss it."""


def check_dismissal(current: PendingConsent | None, pending_id: str) -> None:
    """A failed named dismissal conflicts only if the same invitation survives."""
    if current is not None and current.id == pending_id:
        raise PromptChanged


def version(entry: PendingConsent, prior: PendingConsent | None, now: float) -> PendingConsent:
    """Preserve displayed IDs while keeping earlier readers' versions intact."""
    if prior is None:
        entry.first_seen = entry.seen_at = now
        return entry
    # A refresh without an identified prompt leaves a manual invitation.
    return replace(prior, occurrences=prior.occurrences + 1, seen_at=now,
                   descriptor=entry.descriptor, prompt_id=entry.prompt_id,
                   binding=entry.binding if entry.descriptor.kind == KIND_CLEAR_RETRY else prior.binding)


def trim(visible: OrderedDict[str, PendingConsent], checking: dict[str, Candidate], limit: int) -> None:
    while len(visible) > limit:
        oldest, _ = visible.popitem(last=False)
        checking.pop(oldest, None)  # any refresh keeps its place and leaves with it


def settle(visible: OrderedDict[str, PendingConsent], checking: dict[str, Candidate],
           now: float, ttl: float, limit: int, *, contest: str | None = None) -> None:
    """Bring the registry up to date before observing or changing it.

    Every observation detaches the signal *before* sampling it. A writer's
    thread-safe append publishes if it beats this pop. Otherwise the reader
    sees the old state and the late append reaches only a retired deque.
    Even a stopped writer holds no other entry through that one float.

    Each registry pass retires all signals and starts at most one fresh
    check. Thus at most one signal can win, regardless of reservation order.
    Uncontested reservations survive for bounded checks outside the lock.
    """
    for key, candidate in list(checking.items()):
        expires = visible.get(key, candidate.entry).seen_at + ttl
        if key == contest or now > expires:
            del checking[key]
        signal, candidate.ready = candidate.ready, None
        if signal is None:
            continue
        try:
            approved = signal.popleft()
        except IndexError:
            continue
        checking.pop(key, None)
        if approved <= expires and now - approved <= ttl:
            candidate.entry.seen_at = approved
            visible[key] = candidate.entry
    for key, entry in list(visible.items()):
        if now - entry.seen_at > ttl:
            checking.pop(key, None)
            del visible[key]
    # An expired card must not cost a live one its place.
    trim(visible, checking, limit)


def card(entry: PendingConsent) -> dict[str, Any]:
    spec = KIND_SPECS[entry.descriptor.kind]
    return {
        "id": entry.id,
        "key": entry.key,
        "consent_id": entry.consent_id,
        **({"prompt_id": entry.prompt_id} if entry.prompt_id else {}),
        "kind": spec.kind,
        "class": spec.refusal_class,
        "style": spec.style,
        "title": spec.title.format(artifact=entry.descriptor.artifact),
        "artifact": entry.descriptor.artifact,
        "risk": spec.risk, "detail": entry.descriptor.detail,
        "evidence": spec.evidence,
        # An action kind's accept runs its action; its checkbox makes that standing.
        **({"runs": spec.action, "always": spec.always_label} if spec.action else {}),
        "numbers": entry.descriptor.numbers,
        "measured": spec.measured_for(entry.descriptor.target_guard),
        "primary": {"label": spec.primary_label, "action": "accept"},
        "dismissible": True,
        "auto_eligible": spec.auto_eligible,
        "occurrences": entry.occurrences,
        "seen_at": entry.seen_at,
    }
