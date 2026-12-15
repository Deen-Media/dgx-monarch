"""What auto reads off a render's tagged calls (nodes/called_rows.py), for resolve_topology.

- ``cfg_refused``: on a pixel-space grid a cfg row runs no pair whose
  entries carry text rows of different lengths, so auto skips the cfg rows.
  The Worker's equalizer pads such a pair to one length and refuses the pad
  there (cfg_parallel.pixel_space_pad_refused); a pair that ships its own
  attention mask it leaves alone (actor/sampling.equalize_cond_lengths), and
  ComfyUI then batches no such pair, so cfg-parallel refuses its batch-one
  calls. Read from the tag, so a combined or hooked pair counts as the Worker
  counts it. Without the tag, the single-entry pair tag answers, as before.
- ``stream_rows`` and ``header_heads``: at four Sparks, the rows each
  sharded stream holds on the calls the render makes whole
  (adapters/stream_rows.py), and the head counts of the model the file's
  header builds, for topology_fold.padded_ulysses_fold. The heads are read
  only where a stream pads at four ranks, the one case the fold reads them.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from ..adapters import cfg_cond_padding_for
from ..adapters.cfg_parallel import pixel_space_pad_refused
from ..adapters.ring_refusals import HEAD_ATTRIBUTES, head_counts  # noqa: F401  (the walk)
from ..log import get_logger
from ..topology_fold import PADDED_FOLD_WORLD
from .called_rows import Entry, runs_whole

log = get_logger(__name__)


def _rows_differ(entries: tuple[Entry, ...]) -> bool:
    """Whether the pair's entries, both sides, carry text rows of more than one length."""
    rows = {entry[1] for entry in entries if entry[1] is not None}
    return len(rows) > 1


def call_tags(path: str, family: str, shape: tuple[int, ...], world: int, pair_differs: bool,
              entries: tuple[Entry, ...] | None) -> dict[str, Any]:
    """The choose_auto_topology arguments read from the tagged calls."""
    tags: dict[str, Any] = {}
    differ = _rows_differ(entries) if entries is not None else pair_differs
    if differ and pixel_space_pad_refused(cfg_cond_padding_for(family), shape):
        tags["cfg_refused"] = True
    if world != PADDED_FOLD_WORLD or entries is None:
        return tags
    from ..adapters.stream_rows import sharded_stream_rows

    rows = sharded_stream_rows(family, path, shape, runs_whole(entries))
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
