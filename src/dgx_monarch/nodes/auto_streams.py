"""What auto reads off a render's tagged calls (nodes/called_rows.py), for resolve_topology.

- ``cfg_refused``: the Worker pads a pair of different text rows to one
  length on a cfg row, and refuses that on a pixel-space grid
  (cfg_parallel.pixel_space_pad_refused), so auto skips the cfg rows. The
  Worker's equalizer reads every entry of both sides and pads where their
  rows differ, unless an entry ships its own attention mask
  (actor/sampling.equalize_cond_lengths); read from the tag, so a combined
  or hooked pair counts as the Worker counts it. Without the tag, the
  single-entry pair tag answers, as before.
- ``stream_rows`` and ``header_heads``: at four Sparks, the rows each
  sharded stream holds on the calls the render makes whole
  (adapters/stream_rows.py), and the head counts of the model the file's
  header builds, for topology_fold.padded_ulysses_fold. The heads are read
  only where a stream pads at four ranks, the one case the fold reads them.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from ..adapters import cfg_cond_padding_for
from ..adapters.cfg_parallel import pixel_space_pad_refused
from ..log import get_logger
from ..topology_fold import PADDED_FOLD_WORLD
from .called_rows import Entry, runs_whole

log = get_logger(__name__)

# Attributes a stock attention module keeps its head counts in, across the
# families' ComfyUI classes (query heads and key-value heads alike).
HEAD_ATTRIBUTES = ("heads", "num_heads", "n_heads", "num_attention_heads", "head_num", "n_head",
                   "num_kv_heads", "n_kv_heads", "kv_heads", "num_key_value_heads")


def _pair_pads(entries: tuple[Entry, ...]) -> bool:
    """Whether the Worker's equalizer would pad this pair (both sides, every entry)."""
    if any("attention_mask" in dict(entry[2]) for entry in entries):
        return False  # the equalizer leaves a pair that ships its own mask alone
    rows = {entry[1] for entry in entries if entry[1] is not None}
    return len(rows) > 1


def call_tags(path: str, family: str, shape: tuple[int, ...], world: int, pair_differs: bool,
              entries: tuple[Entry, ...] | None) -> dict[str, Any]:
    """The choose_auto_topology arguments read from the tagged calls."""
    tags: dict[str, Any] = {}
    pads = _pair_pads(entries) if entries is not None else pair_differs
    if pads and pixel_space_pad_refused(cfg_cond_padding_for(family), shape):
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
    meta device from the header's shapes (render_memory_price, shared and
    cached), with every attention module's head attributes walked: an
    over-count (a module no forward shards counts too), so the fold can only
    decline where it might have run. Cached by the file's identity.
    """
    import os

    try:
        stat = os.stat(path)
    except OSError:
        return ()
    return _heads_by_identity(str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)


@lru_cache(maxsize=16)
def _heads_by_identity(path: str, _mtime_ns: int, _ctime_ns: int, _size: int) -> tuple[int, ...]:
    try:
        import comfy.model_detection as model_detection
        import comfy.utils
        import torch

        from ..render_memory_price import _meta_state_dict, detect_comfy_model_config

        config = detect_comfy_model_config(path)
        if config is None:
            return ()
        # The state dict as the detection read it (render_memory_price._detect_uncached).
        sd, _metadata = comfy.utils.convert_old_quants(_meta_state_dict(path), "", metadata=None)
        prefix = model_detection.unet_prefix_from_state_dict(sd)
        sd = comfy.utils.state_dict_prefix_replace(sd, {prefix: ""}, filter_keys=True) or sd
        with torch.device("meta"):
            model = config.get_model(sd, "", device=torch.device("meta"))
        counts = set()
        for module in model.diffusion_model.modules():
            for name in HEAD_ATTRIBUTES:
                value = getattr(module, name, None)
                if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                    counts.add(value)
        return tuple(sorted(counts))
    except Exception as exc:  # comfy absent, a class that will not build on meta
        log.debug("header heads unavailable for %s: %r", path, exc)
        return ()
