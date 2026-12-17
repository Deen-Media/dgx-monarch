"""What auto reads off a render's tagged calls (nodes/called_rows.py), for resolve_topology.

- ``cfg_refused``: on a pixel-space grid the Worker's equalizer pads a cfg
  pair whose entries carry text rows of different lengths and refuses the
  pad (cfg_parallel.pixel_space_pad_refused), so auto skips the cfg rows for
  it. A pair in which an entry ships its own keep-mask the equalizer leaves
  unpadded (actor/sampling.equalize_cond_lengths), and cfg2 runs it, each
  side on its own GPU where the per-cond dispatch takes it
  (adapters/cfg_dispatch.py). Where the single-entry pair tag
  (cfg_pair.text_rows_differ) reads one plain entry a side, its answer
  stands, as before; where it cannot, the tag of every entry answers as the
  equalizer would (``cfg_pair_refused``). Without that tag, the pair tag
  answers.
- ``stream_rows`` and ``header_heads``: at four Sparks, the rows each
  sharded stream holds on the calls the render makes whole
  (adapters/stream_rows.py), and the head counts of the model the file's
  header builds, for topology_fold.padded_ulysses_fold. The heads are read
  only where a stream pads at four ranks, the one case the fold reads them.
  A dual-model guider's render gets neither, so it keeps its route: it runs
  a second file on every rank, whose heads nothing here reads, and the fold's
  proof is one model's forward.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from ..adapters import cfg_cond_padding_for
from ..adapters.cfg_parallel import pixel_space_pad_refused
from ..adapters.ring_refusals import head_counts
from ..log import get_logger
from ..topology_fold import PADDED_FOLD_WORLD
from .called_rows import CUSTOM_NEGATIVE, MASK, UNCOND_MODEL, Entry, extras_of, runs_whole

log = get_logger(__name__)


def _dual_model(entries: tuple[Entry, ...]) -> bool:
    """Whether a dual-model guider made these calls (its negative runs on its second model)."""
    return any(entry[0] == UNCOND_MODEL for entry in entries)


def _rows_differ(entries: tuple[Entry, ...]) -> bool:
    """Whether the pair's entries, both sides, carry text rows of more than one length."""
    rows = {entry[1] for entry in entries if entry[1] is not None}
    return len(rows) > 1


def cfg_pair_refused(rule: str, shape: tuple[int, ...], pair_differs: bool,
                     entries: tuple[Entry, ...] | None) -> bool:
    """Whether a cfg row's equalizer would pad this pair and refuse the pad here.

    ``rule`` is the family's ``cfg_cond_padding``, ``pair_differs`` the single-entry
    pair tag's answer, which stands where it reads the pair (where it reads equal
    rows, the entries agree), and ``entries`` the tag of every entry, read where it
    cannot: rows of more than one length and no entry whose keep-mask is set (the
    tag holds its shape), as actor/sampling.equalize_cond_lengths reads them. A
    dual-model guider's pair the Worker never pads. tests/test_uly4_padded_fold.py
    runs the two over one grid of pairs.
    """
    if not pixel_space_pad_refused(rule, shape):
        return False
    if pair_differs or entries is None:
        return pair_differs
    if _dual_model(entries):
        return False
    return _rows_differ(entries) and all(extras_of(entry).get(MASK) is None for entry in entries)


def call_tags(path: str, family: str, shape: tuple[int, ...], world: int, pair_differs: bool,
              entries: tuple[Entry, ...] | None) -> dict[str, Any]:
    """The choose_auto_topology arguments read from the tagged calls."""
    tags: dict[str, Any] = {}
    if cfg_pair_refused(cfg_cond_padding_for(family), shape, pair_differs, entries):
        tags["cfg_refused"] = True
    if world != PADDED_FOLD_WORLD or entries is None or _dual_model(entries):
        return tags
    from ..adapters.stream_rows import sharded_stream_rows

    whole = runs_whole(entries)
    if family != "minimax_h3_image":
        # Only the H3 image fold uses a Custom negative forced at CFG one.
        whole = [entry for entry in whole if entry[0] != CUSTOM_NEGATIVE]
    rows = sharded_stream_rows(family, path, shape, whole)
    if not rows:
        return tags
    tags["stream_rows"] = rows
    if any(count % world for count in rows):
        heads = header_heads(path)
        if heads:
            tags["header_heads"] = heads
    return tags


def header_heads(path: str) -> tuple[int, ...]:
    """Every head count the model this header builds carries, or () where unread.

    The stock class comfy's detection names for the header, built on the
    meta device from the header's shapes and its metadata, as comfy's loader
    hands them over (a class such as MiniMax-H3-Image's takes a value only the
    metadata holds), with every attention module's head attributes walked: an
    over-count (a module no forward shards counts too), so the fold can only
    decline where it might have run. Cached by the file's identity.
    """
    try:
        stat = os.stat(path)
    except OSError:
        return ()
    return _heads_by_identity(str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)


@lru_cache(maxsize=16)
def _heads_by_identity(path: str, _mtime_ns: int, _ctime_ns: int, _size: int) -> tuple[int, ...]:
    kind = "header"
    try:
        import torch

        from ..render_memory_price import loader_config

        # The class comfy's loader builds, from the header and its metadata.
        config, sd = loader_config(path)
        if config is None:
            return ()
        kind = type(config).__name__
        with torch.device("meta"):
            model = config.get_model(sd, "", device=torch.device("meta"))
        return head_counts(model.diffusion_model)
    except Exception as exc:  # comfy absent, a class that will not build on meta
        # Declining keeps the render's route; the line says which file and why, once
        # per file identity (the cache), so a class this cannot build is seen.
        log.warning("auto read no attention heads from %s (%s, %s: %s), so a padded "
                    "four-Spark render of it keeps the ring fold", os.path.basename(path),
                    kind, type(exc).__name__, str(exc)[:200])
        return ()
