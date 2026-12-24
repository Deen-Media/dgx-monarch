"""The parallel degrees the loader prices an LTX render's rows at.

Sequence parallelism divides each stream's rows (``ltx25_activation``). Data
parallelism divides the batch before that: each rank samples whole clips of its
own, so its sharded and its replicated rows are both those clips' alone.
"""
from __future__ import annotations

import re
from typing import Any, Final

from .topology import PRESETS, Topology
from .topology_table import AUTO_TABLE

LTX_FAMILY: Final = "ltx"

# Presets whose parallel degree does not divide a row axis. Sequence parallel is
# the only one that does.
_NON_SEQUENCE_PRESET_PREFIXES: Final[tuple[str, ...]] = (
    "cfg", "dp", "single", "stock", "local")


class SequenceDegree(int):
    """The degree a mesh prices a whole batch at, with the layout that can split one.

    ``pays_shared`` is False where the box that is priced has nothing more to find for a
    shared render (``shares_render``): no Worker is on it, or its Worker holds this model, and
    the memory reading then has it. The loader's memo says so from the moment it admits a
    load, so a price between that and the first render leaves it out too early. It is False too
    for a model that ComfyUI manages, which need not fit whole. A Worker that rendered another
    model has part of it too. The driver cannot see that, so all is priced.
    """

    layout: Topology | None = None
    pays_shared: bool = True


def priced_as(sp_degree: int, value: int | None = None, *, pays_shared: bool | None = None) -> int:
    """``sp_degree`` with another value or another word on the shared render, its layout kept.

    A plain number names no layout and stays one."""
    if not isinstance(sp_degree, SequenceDegree):
        return sp_degree if value is None else value
    degree = SequenceDegree(sp_degree if value is None else value)
    degree.layout = sp_degree.layout
    degree.pays_shared = sp_degree.pays_shared if pays_shared is None else pays_shared
    return degree


def shares_render(sp_degree: int) -> bool:
    """Whether a rank's price has to hold what a Worker keeps where ranks share one render."""
    layout = getattr(sp_degree, "layout", None)
    return getattr(sp_degree, "pays_shared", True) and (
        int(sp_degree) > 1 or (layout is not None and layout.cfg > 1))


def rank_split(batch: int, sp_degree: int, audio: int) -> tuple[int, int]:
    """The data-parallel ranks that split a canvas's batch, and the sequence degree then.

    A rank samples ``batch // dp`` whole clips (``sampling.split_batch_for_dp``). Two
    kinds of batch keep the whole price, because no rank holds a share of one. A named
    preset refuses a batch dp does not divide, and ``auto`` folds the data-parallel
    ranks into the sequence degree for it. Video packed with audio is refused under dp.
    """
    layout = getattr(sp_degree, "layout", None)
    if layout is None or audio or batch % layout.dp:
        return 1, sp_degree
    return layout.dp, priced_as(sp_degree, layout.sequence_parallel)


def _layout(preset: str, world: int) -> Topology | None:
    """The degrees an evenly split batch renders on, or None where they cannot run.

    ``auto`` keeps its table row's degrees for such a batch and leaves the other ranks to
    data parallelism. Read from the tables, because resolving a topology logs it.
    """
    declared = (next(rule.topology for rule in AUTO_TABLE if rule.family == LTX_FAMILY)
                if preset == "auto" else PRESETS.get(preset))
    if declared is None:
        return None
    layout = Topology(world=world, **declared).with_derived_dp()  # type: ignore[arg-type]
    try:
        layout.validate()
    except ValueError:
        return None
    return layout


def sp_degree_for_mesh(mesh: Any) -> int:
    """Return the degree that divides a whole batch's rows, with the mesh's layout.

    An explicit cfg, dp or single-rank preset shards no row axis, so it prices
    at one. A uly or ring preset prices at the product of its named degrees,
    capped at world. ``auto`` prices at world: ltx has no cfg row, and at batch 1
    ``choose_auto_topology`` folds the ranks its ulysses 2 leaves over into the
    sequence degree, or runs pure ring where 2 does not divide world. A batch the
    layout's dp divides is priced on that layout instead (``rank_split``). Any other
    preset, and unreadable state, prices at one, which keeps the larger charge.
    """
    try:
        preset = str(getattr(mesh, "topology_preset", "auto") or "auto").lower()
        world = getattr(mesh, "world", None)
        if isinstance(world, bool) or not isinstance(world, int) or world < 1:
            world = getattr(getattr(mesh, "handle", None), "world", 1)
        if isinstance(world, bool) or not isinstance(world, int) or world < 1:
            return 1
        named = 1
        if not preset.startswith(_NON_SEQUENCE_PRESET_PREFIXES):
            for token in ("uly", "ring"):
                match = re.search(token + r"(\d+)", preset)
                named *= int(match.group(1)) if match else 1
        degree = SequenceDegree(world if preset == "auto" else max(1, min(named, world)))
        degree.layout = _layout(preset, world)
        return degree
    except Exception:
        return 1
