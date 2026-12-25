"""Canonical ordered reduction-plan identity for shared NVFP4 activation scales.

Each rank that participates in a shared NVFP4 activation scale must run the
exact same ordered sequence of wrapped Linears, slots, and reducer groups.
Comparing only the total wrapped count misses changed projections, permuted
module order, moved slots, and differing reducer sets; this module hashes the
live ordered plan into signed 29-bit chunks that ride one ``int32`` MIN
all-reduce inside ``actor/rank_readiness.py``.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

# 9 * 29 = 261 bits covers the full 256-bit SHA-256 digest while keeping every
# chunk and its negation strictly inside signed 32-bit integer range.
_CHUNK_BITS = 29
_CHUNK_MASK = (1 << _CHUNK_BITS) - 1
_CHUNK_COUNT = 9
PLAN_WORDS_LEN = 2 + 2 * _CHUNK_COUNT

_WRAPPED_ATTR = "_dgxm_shared_activation_scale"
_COVERAGE_ATTR = "_dgxm_shared_activation_scale_coverage"


@dataclass(frozen=True, slots=True)
class SharedScalePlanIdentity:
    """Ordered reduction-plan summary for one render's loaded patchers."""

    wrapped: int
    digest: str
    entries: tuple[tuple[int, str, tuple[str, ...]], ...] = ()


def _module_is_live_wrapped(module: Any) -> tuple[str, ...] | None:
    """Return active reducer names if this module will execute shared-scale reduction."""
    mark = getattr(module, _WRAPPED_ATTR, None)
    if not isinstance(mark, tuple) or not mark:
        return None
    if getattr(module, "input_scale", None) is not None:
        return None
    if getattr(module, "_full_precision_mm", False):
        return None
    if getattr(module, "comfy_force_cast_weights", False):
        return None
    if getattr(module, "weight_function", None) or getattr(module, "bias_function", None):
        return None
    return tuple(str(name) for name in mark)


def wrapped_plan(*patchers: Any) -> SharedScalePlanIdentity:
    """Build a stable ordered reduction-plan identity for ``patchers`` (slot order).

    Walks live wrapped modules in ``named_modules()`` order rather than trusting
    registration totals alone, and binds slot index, module path, and reducer
    tuple without ever reading Python object identities.
    """
    total = 0
    all_entries: list[tuple[int, str, tuple[str, ...]]] = []
    payload: list[Any] = []
    for slot_index, patcher in enumerate(patchers):
        model = getattr(getattr(patcher, "model", None), "diffusion_model", None)
        if model is None:
            continue
        walk = getattr(model, "named_modules", None)
        if callable(walk):
            slot_entries: list[tuple[int, str, tuple[str, ...]]] = []
            for path, module in walk():
                reducers = _module_is_live_wrapped(module)
                if reducers is not None:
                    slot_entries.append((slot_index, str(path), reducers))
            if slot_entries:
                total += len(slot_entries)
                all_entries.extend(slot_entries)
                payload.append(["live", slot_index, [[p, list(r)] for _, p, r in slot_entries]])
            continue
        coverage = getattr(model, _COVERAGE_ATTR, None)
        count = int(getattr(coverage, "wrapped", 0) or 0) if coverage is not None else 0
        if count > 0:
            total += count
            reducers_cov = tuple(str(r) for r in (getattr(coverage, "reducers", ()) or ()))
            payload.append(["count", slot_index, count, list(reducers_cov)])
    canonical = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(canonical.encode("ascii")).hexdigest()
    return SharedScalePlanIdentity(wrapped=total, digest=digest, entries=tuple(all_entries))


def encode_plan_words(plan: SharedScalePlanIdentity | int) -> list[int]:
    """Encode ``plan`` (or legacy int count) into ``int32``-safe MIN/NEG-MAX pairs."""
    if isinstance(plan, SharedScalePlanIdentity):
        count, digest = int(plan.wrapped), plan.digest
    else:
        count = int(plan)
        canonical = json.dumps(["count_only", count], separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("ascii")).hexdigest()
    value = int(digest, 16)
    words = [count, -count]
    for shift in range(_CHUNK_COUNT):
        chunk = (value >> (shift * _CHUNK_BITS)) & _CHUNK_MASK
        words.append(chunk)
        words.append(-chunk)
    return words


def disagreement_reason(reduced: Sequence[int]) -> str | None:
    """Return a clear disagreement clause if reduced plan words differ across ranks."""
    if len(reduced) < 2:
        return "the ranks exchanged an incomplete shared-scale plan"
    low_count, neg_high_count = int(reduced[0]), int(reduced[1])
    if low_count != -neg_high_count:
        return (
            f"the ranks hold different counts of nvfp4 Linears under the shared "
            f"activation scale ({low_count} on one rank, {-neg_high_count} on another)"
        )
    if len(reduced) == PLAN_WORDS_LEN:
        for idx in range(2, PLAN_WORDS_LEN, 2):
            if int(reduced[idx]) != -int(reduced[idx + 1]):
                return (
                    f"the ranks hold {low_count} nvfp4 Linears under the shared "
                    "activation scale with different ordered reduction plans "
                    "(projection, order, slot, or reducer group)"
                )
    elif len(reduced) != 2:
        return "the ranks exchanged an incompatible shared-scale plan"
    return None
