"""What auto does with data-parallel ranks a batch cannot split (topology.choose_auto_topology).

A pure-Ulysses row that leaves spare ranks at a world folds them into
sequence parallelism. Ring is the head-count-free fold, but its attention does
not give one GPU's latent exactly, and ring and hybrid attention cannot leave
divisibility pad rows out of the softmax, so the adapters refuse a padded ring
call (class K, the ring_pad waiver; adapters/ring_refusals.py).
``exact_ulysses_fold`` takes pure Ulysses instead at four Sparks, for a render
whose sharded streams the driver can count and whose file's own heads tile four
ranks; every other render folds as before, a dual-model guider's among them (it
runs a second file the driver does not read).
A cfg row's spare ranks have no fold auto may derive (``refuse_stranded_cfg``).
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from .refusal import RefusalClass, refusal

# The one world this fold runs at: four Sparks, where a uly2 row leaves two
# spare ranks an odd batch cannot split.
ULYSSES_FOLD_WORLD = 4
# What the logged reason says the fold rests on: exact by construction and
# proved on CPU, with one community report of renders on four machines (docs/BENCHMARKS.md).
ULYSSES_FOLD_STANDING = ("proved on CPU against stock at four ranks; on four Sparks one community "
                         "user reported Krea2 INT8 latents identical to one GPU, and this "
                         "project's two Sparks cannot run it")


def exact_ulysses_fold(topo: Any, world: int, stream_rows: tuple[int, ...],
                        heads: tuple[int, ...]) -> tuple[Any, str] | None:
    """Pure Ulysses for a fold that would otherwise go to ring, else None.

    ``topo`` is the row's layout with its spare data-parallel ranks, which a
    ring fold would turn into ring degree. ``stream_rows`` holds the row count
    of every stream the family's forward shards on the calls this render makes
    whole (adapters/stream_rows.py), and ``heads`` every head count of the
    model built from the file's header (the head reader in
    nodes/auto_streams.py); either is empty where the driver cannot read it,
    and both are for a dual-model guider's render.
    The fold takes Ulysses only at four Sparks, on a cfg-free layout whose
    degrees multiply to the world, where the driver counted a stream and the
    degree divides every head count (so the all-to-all splits whole heads).
    A stream the degree does not divide would make ring refuse the render; one
    it divides would run on ring, but not to one GPU's exact latent.
    """
    degree = topo.ulysses * topo.ring * topo.dp
    if world != ULYSSES_FOLD_WORLD or topo.cfg != 1 or degree != world:
        return None
    if not stream_rows or not heads or any(count % degree for count in heads):
        return None
    padded = sorted({rows for rows in stream_rows if rows % degree})
    why = (f"a sharded stream of {padded[0]} rows pads to split {degree} ways, which ring "
           "would attend and Ulysses leaves out exactly" if padded else
           "ring attention does not give one GPU's latent exactly and Ulysses does")
    folded = replace(topo, ulysses=degree, ring=1, dp=1)
    return folded, (
        f"folded into ulysses{degree}, not ring: {why}, and the file's heads "
        f"({', '.join(map(str, sorted(set(heads))))}) tile {degree}; {ULYSSES_FOLD_STANDING}")


def ulysses_presets() -> dict[int, str]:
    """Each degree a preset runs on pure Ulysses and nothing else, with that preset's name.

    Read from topology's own table, so words that name one name a preset that
    resolves (adapters/ring_refusals.heads_remedy).
    """
    from .topology import PRESETS

    return {int(degrees["ulysses"]): name for name, degrees in PRESETS.items()
            if set(degrees) == {"ulysses"} and int(degrees["ulysses"]) > 1}


def presets_tiling(world: int) -> list[str]:
    """Preset names whose degrees multiply to ``world``, so dp stays at one.

    The operator's escape from an auto refusal: every one of these runs the
    whole world on model parallelism, whatever the batch size is.
    """
    from .topology import PRESETS

    names = []
    for name, degrees in PRESETS.items():
        product = 1
        for key in ("ulysses", "ring", "cfg"):
            product *= int(degrees.get(key, 1))
        if product == world:
            names.append(name)
    return names


def refuse_stranded_cfg(row: int, family: str, topo: Any, batch_size: int, world: int,
                        sequence_refused: bool) -> None:
    """Refuse, class K, a cfg row whose spare ranks this batch cannot split.

    A ring fold fails the same way a Ulysses fold does: either builds a
    cfg-plus-sequence composite no row names, so auto refuses rather than
    resolve a shape nothing measured. World 2 never reaches this: a cfg2 row
    leaves no spare rank there.
    """
    from .adapters.base import UnsupportedModelError

    choices = "" if sequence_refused else ", ".join(presets_tiling(world))
    if sequence_refused:  # every preset that tiles the world splits the sequence
        clause = (f"render at world 2 or on one GPU: every preset that tiles world "
                  f"{world} splits the sequence, and {family}'s sharded forward "
                  "refuses what this pair carries")
    elif choices:
        clause = f"pick an explicit preset that tiles world {world}: {choices}"
    else:
        clause = (f"no shipped preset tiles world {world} exactly, so render this "
                  "at a world size one of them tiles")
    # DESIGN 5.9: a waiver is an expert choice about a typed topology,
    # so this auto refusal is class K with no guard.
    owned = (
        "That list names what tiles the world, not what auto would "
        "grant: a typed preset is the operator's choice, and one of "
        "them can be the composite auto just declined to derive. "
        if choices else "")
    raise UnsupportedModelError(refusal(
        RefusalClass.KNOWN_WRONG,
        f"auto matched table row {row} for {family}, which is "
        f"cfg{topo.cfg}, and batch {batch_size} cannot split the "
        f"{topo.dp} data-parallel rank(s) world {world} leaves over. "
        "Folding them into ulysses or ring would build a "
        "cfg-plus-sequence topology no auto table row names and no "
        f"fidelity matrix has measured. Either {clause}, or send a "
        f"batch size that is a multiple of {topo.dp}. {owned}There is "
        "no waiver for this refusal: auto resolves measured rows only.",
    ))


def refuse_ring_fsdp(row: int, family: str, topo: Any, world: int) -> None:
    """Refuse, class K, an auto FSDP route that would combine FSDP with ring."""
    from .adapters.base import UnsupportedModelError

    raise UnsupportedModelError(refusal(
        RefusalClass.KNOWN_WRONG,
        f"auto matched table row {row} for {family} at world {world} with "
        f"fits_resident=False, which would form {topo.describe()}; ring "
        "sequence parallelism cannot combine with FSDP, because a ring render after "
        "a model reload differed from the one before it when it was last measured "
        "(2026-08-27), so no supported automatic route exists. "
        "There is no waiver for this refusal. Pick an explicit FSDP preset "
        "without ring that fits this model's attention heads, world size and "
        "batch (such as uly2+fsdp only where the model and world support pure "
        "Ulysses degree 2), use a world size or batch that does not fold into "
        "ring, or choose a resident topology without FSDP.",
    ))
