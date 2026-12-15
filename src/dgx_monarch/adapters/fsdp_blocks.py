"""The block lists the FSDP wrap shards, in the order a forward runs them.

``apply_fsdp_capacity_mode`` (adapters/fsdp.py) wraps every block of these
lists, in this order, and at ``fsdp_prefetch_depth`` 2 or more names the next
blocks in that same order as each block's forward prefetch. Prefetch changes
no result, since FSDP gathers the same weights, but a block that prefetches a
block that already ran this step holds it whole until its next forward, which
costs the memory FSDP is there to save. So the order is the forwards' own,
read from ComfyUI's model classes and the pack's sharded forwards:

- the refiners run first: Z-Image's NextDiT runs ``context_refiner`` then
  ``noise_refiner``, and Omnigen2 and Boogu run ``context_refiner``, then
  ``noise_refiner`` and ``ref_image_refiner`` (Omnigen2's
  ``img_patch_embed_and_refine``, which Boogu reuses), then their main stacks;
- Kandinsky5 runs its text blocks before its visual blocks, PixelDiT its patch
  stage before its pixel stage, and FLUX.3 its image content-mode blocks
  before its single blocks;
- the Flux family and Hunyuan run their double blocks before their single
  blocks, and Boogu its double-stream layers before its single-stream ones.

A model holds a few of these lists at most (tests/test_fsdp_block_order.py
names each multi-list class and holds the order against its stock forward).
"""
from __future__ import annotations

from typing import Any

BLOCK_LIST_ATTRS: tuple[str, ...] = (
    # Refiners, before any main stack (Z-Image, Omnigen2, Boogu).
    "context_refiner", "noise_refiner", "ref_image_refiner",
    # A first stage before its family's main stack: Kandinsky5's text
    # (encoder) blocks, PixelDiT's patch stage (the MMDiTBlockT2I stack that
    # holds most of its parameters), FLUX.3 Klein's image content-mode blocks.
    "text_transformer_blocks", "patch_blocks", "content_mode_blocks.image",
    "blocks", "transformer_blocks", "double_blocks", "single_blocks", "layers",
    # Omnigen2's and Boogu's staged stacks, and the last stage of Kandinsky5
    # (visual, holding most parameters) and of PixelDiT (pixel). The wrap finds
    # block lists by attribute name, not by class; without Kandinsky5's names it
    # hits the sharded_lists == 0 refusal, and PixelDiT's patch_blocks would fall
    # through to the root fully_shard(dm) instead of a wrap per block.
    "double_stream_layers", "single_stream_layers",
    "visual_transformer_blocks", "pixel_blocks",
)

# Lists a forward runs only for some inputs: Omnigen2's and Boogu's reference
# refiner runs only when the render carries reference images. They are wrapped
# and sharded like any other, but they take no part in the prefetch chain, so
# a render without references never gathers them and keeps them gathered.
CONDITIONAL_LISTS = frozenset({"ref_image_refiner"})


def forward_prefetch(wrapped: list[tuple[str, Any]], depth: int) -> dict[int, list[Any]]:
    """Each wrapped block's forward prefetch list, keyed by ``id`` of the block.

    ``wrapped`` holds ``(list name, block)`` in wrap order. Depth 1 names
    nothing (torch's default); depth 2 or more names that many blocks ahead in
    the chain of blocks every forward runs, so a conditional list's blocks
    neither prefetch nor are prefetched.
    """
    chain = [block for name, block in wrapped if name not in CONDITIONAL_LISTS]
    ahead: dict[int, list[Any]] = {id(block): [] for _name, block in wrapped}
    if depth > 1:
        for index, block in enumerate(chain):
            ahead[id(block)] = chain[index + 1:index + 1 + depth]
    return ahead
