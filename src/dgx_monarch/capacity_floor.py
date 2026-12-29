"""The absolute host floor every load price charges, and why it is 5 GiB.

One constant and its derivation. Operators meet this floor in refusal cards,
so the derivation below stays whole; ``capacity_fit`` re-exports the constant.
"""
from __future__ import annotations

# The room this host must still hold after the load. Every load price (stock,
# slab, FSDP shard build, comfy-managed, and the driver footprint's default
# reserve) charges at least this much as an absolute term, not a share of the
# file, because the room ComfyUI asks for beside a model's weights does not
# scale with the checkpoint. Step 3 sets the figure; steps 1 and 2 say what it
# does not promise. docs/VALIDATION.md has the legs under Memory calibration,
# in the partial-load margin row:
#
# 1. ComfyUI's rule. ``load_models_gpu`` in comfy/model_management.py keeps the
#    weights whole only while the free memory left after the load stays at or
#    above ``minimum_memory_required``, which is
#    max(minimum_inference_memory(), memory_required + extra_reserved_memory()),
#    that is max(0.8 GiB + R, A + R) for R the reserve of the process that
#    loads the model and A the sampler's activation estimate for this latent.
#    Below it, ``lowvram_model_memory`` comes out under the model size and comfy
#    loads the weights partially. The Workers load the model, and on unified
#    memory their R is 8 GiB unless ``reserve_vram_gb`` sets another
#    (``_uma_memory_defaults`` in actor/comfy_bridge.py); the driver's own
#    reserve-vram is not in this sum. So a Worker at its default keeps a model
#    whole only with 8.8 GiB or more left, and this floor, which is lower, does
#    not promise a whole model.
#
# 2. What the legs of 2026-09-03 show. flux2 bf16 60.02 GiB, slab residency,
#    512 px, no reserve set in the graph: the batch-1 legs on one Spark (the
#    holds at 66, 70 and 90 GiB and one unconstrained leg) rendered and ended
#    with 12.5 to 13.2 GiB available; the dp2 batch-2 leg ended at 11.0 GiB and
#    refused class C at partial_load_divergence. They give no value for A and do
#    not bracket the rule: the Worker's log of the batch-1 legs has R at 8 GiB
#    and each model loaded partially too, with 55 to 56 GiB counted as
#    offloaded. ComfyUI did not count the slab's bytes as loaded on any of these
#    legs (``actor/resident_ledger`` declares them to it, and these legs ran
#    without that), so it asked for the room of the whole model a second time.
#    A single rank renders like that; at two ranks the guard refuses it.
#
# 3. The upper bound: nothing that provably ran may be refused. The hold-66
#    leg was priced at 64.0 GiB against 65.4 GiB available and rendered.
#    That log figure carries one decimal, so the reading it rounds from is at
#    least 65.35, and the bound is 65.35 minus the 60.02 file: about 5.33 GiB.
#    5 GiB is the largest round figure under it, with 0.33 GiB to spare, and a
#    leg that pins the band tighter is what a raise would need.
#
# 4. On the stock side that rule has nothing to protect. On 2026-09-03 the
#    sweep corpus held 220 residency rows across 2529 cells, every one of them
#    residency=slab rung=vouched_auto, so no successful stock load of any
#    checkpoint is on file for this floor to refuse, and the price claims no
#    such record. Its one supporting datum is the 2026-09-02 incident the stock
#    multiplier in ``capacity_fit`` also cites: the rank that placed the
#    checkpoint read about 113 GiB at the price against the 111.0 GiB the
#    multiplier alone charged (1.85x that day), a margin near 2 GiB, then filled
#    100.77 GiB of anonymous pages and stopped answering, and the cell's
#    recorded outcome is a crash. The floor refuses that admission; it is one
#    crash, not a band. The other box of that run is the one recorded as
#    rung=stock_fits at 108.75 GiB available, under the 111.0 GiB price either
#    way; the record cannot say whether that rung was a price or a skipped
#    probe, and that box never placed the checkpoint in anonymous memory at all.
#
# This floor does not refuse the load that found the fault. Rank 0 of that dp2
# leg was admitted with 11.5 GiB of headroom over its price, so refusing it
# needs a floor above 15.5 GiB, which would refuse the holds at 66 and 70 GiB,
# and both of them rendered. A depends on the latent,
# and this price runs at the loader, before any latent exists, so the term
# meant to close the remaining gap is the driver-stack projection at the loader
# site (``nodes/loader_graph``), not a larger constant here. What the floor does
# buy is the marginal band: an admission priced to leave less than 5 GiB, where
# no leg on this record rendered, is refused before the load rather than after.
#
# Raising this number needs a leg that refuses nothing on the 2026-09-03 hold
# record; lowering it needs a leg that renders below the band.
ABSOLUTE_HOST_FLOOR_BYTES = 5 * (1 << 30)
