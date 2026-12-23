"""The conditioning a render hands its model, tagged on the sampler's latent for auto.

Two auto choices depend on the rows a render's prompts carry, and several
sites resolve a render's topology and must agree (nodes/common.py
``resolve_topology``), so the sampler nodes read the conditioning once and tag
the latent with it, as they tag the pair (render_preflight.sampler_latent):

- at four Sparks, whether a sharded stream pads, where a ring fold would
  refuse it and pure Ulysses runs it exactly (topology_fold.py,
  adapters/stream_rows.py);
- on Chroma Radiance, whether the Worker would pad the pair to one length on
  a cfg row, which it refuses on a pixel-space latent (cfg_parallel).

Each entry of the tag is one conditioning entry: its side (``positive``,
``negative``, or ``UNCOND_MODEL`` for a dual-model guider's negative), its
text rows (the middle axis of a ``[batch, rows, width]`` tensor, None for
anything else), the
shape of each extra it carries (a tensor, or a list of tensors such as
reference latents; None for any other value), and whether ComfyUI calls the
model on it whole at every step (h3_ring_pad.model_calls' rules: the negative
runs on this model only where the sampler keeps the unconditional pass, and
an entry with a step window, an area or a default may not run whole). The one
value it reads is whether a text keep-mask keeps every row (``MASK_ALL_ONES``);
beside that it notes whether the two sides hold the same entries as ComfyUI
joins them (``SIDES_ALIKE``), and what decides whether cfg2 runs a list of prompts
(adapters/cfg_list_plan.py). So the tag is cheap and the same on every site.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..adapters import cfg_list_plan
from ..cfg_pair import sides_alike
from .h3_ring_pad import _called_whole, _entries, _uncond_runs

CALLED_ROWS_METADATA_KEY = "_dgxm_called_text_rows"
# A text encoder's keep-mask, and the extra the tag adds beside it when the
# mask keeps every row (most encoders ship one even for a single prompt).
MASK = "attention_mask"
MASK_ALL_ONES = "attention_mask.all_ones"
# The extra the tag adds to the first entry of a pair with several text lengths whose
# two sides the Worker leaves unpadded because they hold the same (cfg_pair.sides_alike).
SIDES_ALIKE = "sides_alike"
# The side of a dual-model guider's negative, which runs on its second model:
# the Worker pads no such pair against the first (actor/sample_protocol.run_sample
# pads a KSampler's pair or a CFG guider's), and with no negative wired it runs an
# image-only call there (actor/dual_model_cfg.build_dual_model_guider). The tag
# always holds one, so auto knows the render loads a second file
# (nodes/auto_streams.py keeps such a render's route). For an empty list the
# Worker runs the empty list, not an image-only call, and the entry is only a
# marker that the render loads two files: nothing reads its rows.
UNCOND_MODEL = "uncond_model"
# Forced by Sampler Custom at CFG one, for the H3 image fold alone.
CUSTOM_NEGATIVE = "custom_negative"

Shapes = tuple[tuple[int, ...], ...] | None
Entry = tuple[str, int | None, tuple[tuple[str, Any], ...], bool]


def _shape(value: Any) -> tuple[int, ...] | None:
    shape = getattr(value, "shape", None)
    if shape is None or getattr(value, "is_nested", False):
        return None
    try:
        return tuple(int(size) for size in shape)
    except (TypeError, ValueError):
        return None


def _extra_shapes(value: Any) -> Shapes:
    """A tensor's shape, each shape of a list of tensors, or None for anything else."""
    single = _shape(value)
    if single is not None:
        return (single,)
    if isinstance(value, (list, tuple)) and value:
        shapes = tuple(_shape(item) for item in value)
        if all(shape is not None for shape in shapes):
            return shapes  # type: ignore[return-value]
    return None


def _entry(side: str, entry: Any, runs: bool) -> Entry | None:
    if not isinstance(entry, (list, tuple)) or not entry:
        return None
    extra = entry[1] if len(entry) > 1 else {}
    if not isinstance(extra, Mapping):
        return None
    text = _shape(entry[0])
    rows = text[1] if text is not None and len(text) == 3 else None
    shapes = {str(key): _extra_shapes(value) for key, value in extra.items()}
    if _all_ones(extra.get(MASK)):
        shapes[MASK_ALL_ONES] = ()
    return side, rows, tuple(sorted(shapes.items())), bool(runs and _called_whole(entry))


def _all_ones(mask: Any) -> bool:
    """Whether a text encoder's keep-mask keeps every row (the one value the tag reads)."""
    try:
        import torch

        return torch.is_tensor(mask) and not mask.is_nested and bool(torch.all(mask != 0))
    except Exception:
        return False


def called_rows(source: Any, latent: Mapping[str, Any], cfg_value: Any) -> tuple[Entry, ...] | None:
    """Every conditioning entry of a sampler's pair, as the tag records it, or None.

    ``source`` holds ``positive`` and ``negative`` (a KSampler's own pair), or
    is a guider's spec with its ``kind``. ``latent`` is the tagged sampler
    latent, whose cfg++ tag says the sampler keeps the unconditional pass at
    CFG 1.0. None where an entry cannot be read at all, so auto keeps its
    present answer.
    """
    from .render_preflight import CFG_KEEPS_UNCOND_METADATA_KEY, CUSTOM_UNCOND

    if not isinstance(source, Mapping):
        return None
    uncond = _uncond_runs(source, cfg_value, latent)
    negative = source.get("negative")
    dual = source.get("kind") == "dual_model"
    if dual and not _entries(negative):
        negative = [[None, {}]]
    side_name = UNCOND_MODEL if dual else "negative"
    if not dual and latent.get(CFG_KEEPS_UNCOND_METADATA_KEY) == CUSTOM_UNCOND:
        side_name = CUSTOM_NEGATIVE
    tagged = []
    for side, runs, conditioning in (("positive", True, source.get("positive")),
                                     (side_name, uncond, negative)):
        for entry in _entries(conditioning):
            read = _entry(side, entry, runs)
            if read is None:
                return None
            tagged.append(read)
    if (len({rows for _side, rows, *_rest in tagged} - {None}) > 1
            and sides_alike(source.get("positive"), negative)):
        side, rows, extras, whole = tagged[0]
        tagged[0] = side, rows, (*extras, (SIDES_ALIKE, ())), whole
    if uncond and (plan := cfg_list_plan.read_list(
            source.get("positive"), negative, _shape(latent.get("samples")))) is not None:
        side, rows, extras, whole = tagged[0]
        tagged[0] = side, rows, (*extras, (cfg_list_plan.TAG, plan)), whole
    return tuple(tagged) or None


def runs_whole(entries: tuple[Entry, ...] | None) -> list[Entry]:
    """The entries ComfyUI calls the model on whole at every step."""
    return [entry for entry in entries or () if entry[3]]


def extras_of(entry: Entry) -> dict[str, Shapes]:
    return {name: shapes for name, shapes in entry[2] if name != cfg_list_plan.TAG}


def list_plan_of(entries: tuple[Entry, ...] | None) -> cfg_list_plan.ListPlan | None:
    """What decides whether cfg2 runs these entries, from the first one; None for a plain pair."""
    return dict(entries[0][2]).get(cfg_list_plan.TAG) if entries else None
