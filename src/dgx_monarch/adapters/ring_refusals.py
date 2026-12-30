"""What ring and hybrid attention cannot do exactly, refused before they try.

Ring and hybrid layouts shard the key axis, so the pack has no point at which
a rank holds the whole sequence and can leave divisibility pad rows out of the
softmax, or apply a bias over the key axis where the kernel reads it. Wan's
TORCH_FLASH ring2 path does gather the whole K and V onto each rank for one
flash call, but the exclusion is not wired there (docs/MODELS.md), so it
refuses as the others do. Pure Ulysses does both exactly. The adapters call
these from their forwards (re-exported through ``adapters/base.py``).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from .. import accuracy_waiver
from ..refusal import RefusalClass, refusal

RING_PAD_GUARD = "ring_pad"


@torch.compiler.disable
def assert_ulysses_only_padding(ring_world: int, n_pad_rows: int,
                                remedy: str | None = None) -> None:
    """Refuse pad rows that ring or hybrid attention cannot exclude.

    Ring has no full-sequence exclusion point, and attended pads produced
    measured left-edge corruption. A default-off class-K waiver is checked on
    every call so grants and revocations apply per render; compilation is
    disabled so one decision cannot persist into another render. ``remedy``,
    where a family can name the shapes that divide, replaces the generic one.
    """
    if ring_world > 1 and n_pad_rows:
        if accuracy_waiver.waived(RING_PAD_GUARD):
            return
        from .base import UnsupportedModelError

        raise UnsupportedModelError(refusal(
            RefusalClass.KNOWN_WRONG,
            "this sequence length needs divisibility padding, and the exact "
            "pad exclusion is ulysses-only; ring/hybrid attention would "
            "attend the synthetic pad rows (left-edge corruption, "
            "measured 2026-07-10). "
            + (remedy or "Use a uly* topology, a single one (mode=local with "
               "gpus_per_host=1), or a resolution and prompt lengths whose token counts are multiples of the SP degree")
            + " (docs/ADAPTERS.md).",
            guard=RING_PAD_GUARD,
            waivable=True,
            panel_action=accuracy_waiver.panel_action(RING_PAD_GUARD),
            troubleshooting=21,
        ) + accuracy_waiver.card_tail(RING_PAD_GUARD))


# The module attributes a head count lives under in comfy's attention classes; the
# driver's header read (nodes/auto_streams.py) walks the same names.
QUERY_HEAD_ATTRIBUTES = ("heads", "num_heads", "n_heads", "num_attention_heads", "head_num", "n_head")
KV_HEAD_ATTRIBUTES = ("num_kv_heads", "n_kv_heads", "kv_heads", "num_key_value_heads")
HEAD_ATTRIBUTES = QUERY_HEAD_ATTRIBUTES + KV_HEAD_ATTRIBUTES


def _module_head_counts(model: Any, attributes: tuple[str, ...]) -> tuple[int, ...]:
    modules = getattr(model, "modules", None)
    if not callable(modules):
        return ()
    counts = set()
    for module in modules():
        for name in attributes:
            value = getattr(module, name, None)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                counts.add(value)
    return tuple(sorted(counts))


def head_counts(model: Any) -> tuple[int, ...]:
    """Every head count a module of ``model`` carries: an over-count, since a module
    no forward shards counts too, so a remedy can only under-promise. () for an
    object with no modules, whose refusal then keeps the generic remedy."""
    return _module_head_counts(model, HEAD_ATTRIBUTES)


def ulysses_head_counts(model: Any) -> tuple[int, ...]:
    """Query attention head counts split by Ulysses.

    USP expands GQA key/value heads up to the query head count before Ulysses
    partitions the head axis (adapters/base.py), so raw KV head counts do not
    constrain Ulysses divisibility.
    """
    return _module_head_counts(model, QUERY_HEAD_ATTRIBUTES)


def ulysses_heads_incompatible(counts: tuple[int, ...], degree: int) -> tuple[int, ...]:
    """Sorted head counts not divisible by ``degree``, or () when every count is."""
    if degree <= 1 or not counts:
        return ()
    return tuple(sorted({int(c) for c in counts if int(c) % degree != 0}))


def ulysses_heads_remedy(
    known_groups: tuple[tuple[int, ...], ...],
    degree: int,
    *,
    has_unknown: bool = False,
) -> str:
    """Working alternatives when Ulysses ``degree`` cannot split a model's heads.

    Names a smaller Ulysses preset only when every participating model has known
    head counts that this preset divides (unknown never proves fit). Always offers
    topology 'single'.
    """
    import math

    from ..topology_fold import ulysses_presets

    alternatives: list[str] = []
    if not has_unknown and known_groups and all(known_groups):
        all_counts = tuple(count for group in known_groups for count in group)
        shared = math.gcd(*all_counts)
        for d, name in sorted(ulysses_presets().items()):
            if d < degree and shared > 0 and shared % d == 0:
                alternatives.append(f"{name} on {d} machines")
    alternatives.append("topology 'single' on one GPU (mode=local with gpus_per_host=1)")
    return "Use " + ", or ".join(alternatives) + "."


def refuse_indivisible_ulysses_heads(
    degree: int,
    named_counts: tuple[tuple[str, tuple[int, ...]], ...],
) -> None:
    """Refuse Ulysses ``degree`` when any named model's head counts are no multiple of it."""
    if degree <= 1:
        return
    bad: list[tuple[str, tuple[int, ...]]] = []
    known_groups: list[tuple[int, ...]] = []
    has_unknown = False
    for label, counts in named_counts:
        if not counts:
            has_unknown = True
            continue
        known_groups.append(counts)
        indivisible = ulysses_heads_incompatible(counts, degree)
        if indivisible:
            bad.append((label, indivisible))
    if not bad:
        return
    from .base import UnsupportedModelError

    parts = [
        f"{label} ({' and '.join(str(c) for c in counts)} attention heads)"
        for label, counts in bad
    ]
    remedy = ulysses_heads_remedy(tuple(known_groups), degree, has_unknown=has_unknown).removeprefix("Use ")
    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        f"Ulysses degree {degree} (uly{degree}) splits attention heads {degree} ways, "
        f"and {' and '.join(parts)} do not split {degree} ways. Use {remedy}",
    ))


def heads_remedy(heads: int, kv_heads: int, degree: int,
                 *, sizes: str | Callable[[int], str] | None = None) -> str:
    """The way out of a padded ring call, by whether the heads split ``degree`` ways."""
    count = f"{heads}" if heads == kv_heads else f"{heads} query and {kv_heads} key-value"
    return counts_remedy((heads, kv_heads), degree, count, sizes=sizes)


def counts_remedy(counts: tuple[int, ...], degree: int, words: str | None = None,
                  *, sizes: str | Callable[[int], str] | None = None) -> str:
    """The way out of a padded ring call, by whether every head count splits ``degree`` ways.

    Where they all do and a preset runs that many ranks on pure Ulysses, that
    preset leaves the pad rows out exactly at the same world (auto at four
    Sparks takes it where it can count the streams,
    topology_fold.padded_ulysses_fold). Otherwise no pure-Ulysses route runs
    at this world, so the words name the smaller Ulysses presets whose degree
    every count splits, one GPU, and the sizes that pad nothing; the class K
    waiver card follows either way. Every preset named is one topology's
    table holds (topology_fold.ulysses_presets), never a name spelled here.
    ``sizes`` overrides the generic size hint when a family knows its packed
    row breakdown (a string or a ``degree -> str`` formatter).
    """
    why, routes = ulysses_routes(counts, degree, words)
    size_text = (sizes(degree) if callable(sizes) else sizes) or (
        f"a resolution and prompt lengths whose token counts are multiples of {degree}"
    )
    if not why:
        return (f"{routes[0]}, or topology 'single' on one GPU (mode=local with gpus_per_host=1), "
                f"or {size_text}")
    machines = "".join(f"{route}, or " for route in routes)
    return (f"{why}: {machines}render with topology 'single' on one GPU (mode=local with gpus_per_host=1), "
            f"or pick {size_text}")


def ulysses_routes(counts: tuple[int, ...], degree: int,
                   words: str | None = None) -> tuple[str, list[str]]:
    """The pure-Ulysses half of ``counts_remedy``: ("", [the preset at this world])
    where every count splits ``degree`` ways and one exists, else (why none runs
    here, [each smaller preset every count splits, as a render on that many
    machines]). A family whose way out may not name 'single' (MiniMax H3's)
    builds its own words around these."""
    import math

    from ..topology_fold import ulysses_presets

    presets = ulysses_presets()
    shared = math.gcd(*counts)
    split = shared > 0 and degree > 1 and shared % degree == 0
    if split and degree in presets:
        return "", [f"Use {presets[degree]}, which leaves the pad rows out exactly at this world"]
    words = words or " and ".join(str(count) for count in sorted(set(counts)))
    lead = (f"No preset runs {degree} ranks on pure Ulysses" if split
            else f"This model's {words} attention heads do not split {degree} ways")
    return (f"{lead}, so no pure-Ulysses route runs at this world",
            [f"render on {d} machines with {name}" for d, name in sorted(presets.items())
             if d < degree and shared > 0 and shared % d == 0])


def ulysses_way_here(counts: tuple[int, ...], *others: str) -> str | None:
    """``ulysses_routes`` at this process's sequence-parallel world, then the
    family's ``others`` ways out, as one clause with no full stop; None where
    unread (no head count, no world). Where no Ulysses preset runs the heads
    here, the clause says so and the ``others`` are all it offers."""
    if not counts:
        return None
    try:
        from .base import sp_world

        degree = int(sp_world())
    except Exception:
        return None
    if degree <= 1:
        return None
    why, routes = ulysses_routes(tuple(counts), degree)
    if not why:
        return ", or ".join([*routes, *others])
    return f"{why}: " + ", or ".join([*routes, *others])


def counts_remedy_here(counts: tuple[int, ...]) -> str | None:
    """``counts_remedy`` at this process's sequence-parallel world, or None where unread.

    None keeps the refusal's generic remedy: a fabric that answers no
    sequence-parallel world (a stand-in in a test), or no head count, still
    gets the typed refusal.
    """
    if not counts:
        return None
    try:
        from .base import sp_world

        degree = int(sp_world())
    except Exception:
        return None
    return counts_remedy(tuple(counts), degree) if degree > 1 else None


def heads_remedy_here(heads: int, kv_heads: int,
                      *, sizes: str | Callable[[int], str] | None = None) -> str | None:
    """``heads_remedy`` at this process's sequence-parallel world, or None where unread."""
    try:
        from .base import sp_world

        degree = int(sp_world())
    except Exception:
        return None
    return heads_remedy(heads, kv_heads, degree, sizes=sizes) if degree > 1 else None


@torch.compiler.disable
def assert_ulysses_only_query_bias(ring_world: int) -> None:
    """Refuse a query-group bias that ring or hybrid attention cannot apply.

    Ulysses hands each rank the whole key axis, so a bias over that axis applies
    exactly. Ring never does: its ranks see the keys one block at a time, and
    the kernel that walks those blocks takes no bias argument (yunchang
    ring_flash_attn_func). There is nothing to waive, because no ring rank can
    be handed the weights.

    Divisibility padding is allowed with a bias. A biased stream shards alone,
    which puts its pads at the tail of the token axis, past every group
    boundary, so dropping them leaves each group biasing the tokens it named
    (adapters/usp_pad_exclusion.assert_pads_are_a_tail holds that layout).
    """
    if ring_world == 1:
        return
    from .base import UnsupportedModelError

    raise UnsupportedModelError(refusal(
        RefusalClass.PHYSICS,
        "this render biases attention between token groups, and ring or hybrid "
        "attention shards the key axis, so the weights cannot be applied where "
        "the kernel reads them. Use a pure-ulysses topology (uly2 on a two-rank "
        "fleet), or topology 'single' (mode=local with gpus_per_host=1) for a "
        "stock one-GPU run.",
        troubleshooting=80,
    ))
