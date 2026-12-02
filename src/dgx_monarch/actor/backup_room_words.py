"""The words of the pair backup agreement's room refusal (``backup_agreement._refuse_room``).

Each rank's own facts cross the ranks' gather, and every rank's refusal is
built from the same gathered list, so every rank says the same words whichever
rank's error the driver receives.
"""
from __future__ import annotations

_GIB = 2 ** 30
NAMED_PEERS = 6  # the most other ranks a room refusal names by figure, tightest first


def need_words(unmapped: int) -> str:
    """What the need is made of, for a refusal's figures."""
    shared = (f", and {unmapped / _GIB:.1f} GiB of shared memory the rank had yet to map, which ComfyUI's "
              "estimate does not count" if unmapped > 0 else "")
    return f"1.15 times ComfyUI's estimate for the latent plus 1 GiB{shared}"


def figures(fact: dict) -> str:
    """One rank's room and need in words, from its own facts."""
    rank = fact.get("rank")
    if fact.get("own"):
        return f"rank {rank}'s device has memory of its own, so it took no part in the reading"
    need = int(fact.get("need", -1))
    if need < 0:
        return f"rank {rank} could not work out what its sampler needs"
    unmapped = int(fact.get("unmapped", 0))
    shared = f", {unmapped / _GIB:.1f} GiB of it shared memory yet to map" if unmapped > 0 else ""
    return (f"rank {rank} read {int(fact.get('room', 0)) / _GIB:.1f} GiB of room (its idle device pool "
            f"counted) against {need / _GIB:.1f} GiB needed{shared}")


def named_peers(facts: list[dict]) -> list[str]:
    """The figures of the ``NAMED_PEERS`` tightest other ranks, and a count of the rest.

    The tightest come first (least room above the need), then by rank number,
    so every rank names the same ranks. A large fleet would otherwise pass the
    refusal's 4,000-character bound and raise a formatting error in place of
    the refusal; each Worker's journal keeps its own figures.
    """
    def order(fact: dict) -> tuple[float, int]:
        need, rank = int(fact.get("need", -1)), fact.get("rank")
        left = float("inf") if fact.get("own") or need < 0 else float(int(fact.get("room", 0)) - need)
        return left, rank if isinstance(rank, int) else 1 << 30

    ordered = sorted(facts, key=order)
    named = [figures(fact) for fact in ordered[:NAMED_PEERS]]
    rest = len(ordered) - NAMED_PEERS
    return named + ([f"and {rest} more ranks, whose figures their own journals give"] if rest > 0 else [])
