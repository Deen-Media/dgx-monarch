"""Evidence-backed LTX dual-stream activation constants.

Calibration data stays separate from guard logic so a recalibration is
reviewable on its own. This module has no project or third-party imports.
"""
from __future__ import annotations

# Checkpoint architecture, read from the 2.5 DiT's ``__metadata__[config]``:
# 48 blocks, video 32 heads x 128 = 4096, audio 32 heads x 64 = 2048, ff 16384
# video / 8192 audio. LTX 2.3's 22B config is identical apart from ``ff_bias``,
# so these constants price the whole ``ltx`` family, not 2.5 alone.
LTX_VIDEO_DIM = 4096
LTX_AUDIO_DIM = 2048
_LTX_BF16_BYTES = 2

# CALIBRATION, 2026-08-12. The series and its instrument are
# docs/VALIDATION.md, "LTX calibration".
#
#   sibling idle                                          115.17 GiB
#   stock load spike                                       74.63
#   post-load settled                                      88.37  ->  26.80 spent
#   after M1, 32,640 video rows (16,320/rank)              85.06  ->  30.11 spent
#   after M2, 57,600 video rows (28,800/rank)              81.68  ->  33.49 spent
#
# The staging arena is returned before the render starts (74.63 -> 88.37), and
# the allocator then keeps its render high-water, so each post-render step is an
# unmasked peak. Two readings result.
#
# 1. THE SLOPE. M2 loaded nothing, so its step over M1's is pure activation:
#        12,480*S_v + 24,960*R_v = 3.38 GiB   ->   S_v + 2*R_v = 290,797 B
#    The two absolute points bracket it from below, 218 KB and 249 KB
#    per per-rank row, as an intercept-free slope over a positive floor must.
#
# 2. THE PER-RANK FLOOR. 26.80 spent minus the 20.03 GiB file leaves 6.77 GiB
#    of CUDA context, torch, NCCL buffers and worker runtime. Only about
#    0.85 GiB of it exists before the load, so at the loader node the rest is
#    unspent and nothing else charges it.
#
# Splitting the slope needs the adapter's anatomy, because one world-2 series
# constrains only the sum. Replicated bytes are charged per total row because
# sequence parallelism does not divide them: adapters/ltx.py shards inside the
# block loop only, so the full-sequence x, the sp_gather buffer, the stock
# patchify_proj and _process_output, and the fp64 rope build all run undivided.
# That is about seven bf16 copies of a 4096-wide row, 57,344 B, and half that
# on the 2048-wide audio stream. The measured sum then fixes the sharded term
# at 290,797 - 114,688 = 176,109 B, or 21.5 bf16 copies of a per-rank row.
#
# SHIPPED: block factor 27, which is 221,184 B and 1.26x the fitted sharded
# term. Against the measured per-rank non-weight footprint (floor plus
# activations) the whole charge is 1.18x at M1 and 1.17x at M2. Never borrow
# the H3 slope here: when this was fitted the H3 block factor at LTX's width,
# 96 x 4096 x 2 = 786,432 B a row, was 2.7x the measured cost and would refuse
# shapes this hardware completes. The H3 refits since moved it on H3's own
# evidence, to 59 on 2026-10-29 and 12 on 2026-10-31, which gives 98,304 B,
# 0.34x; the two factors stay fitted apart.
#
# VERDICTS this calibration is pinned to (tests/test_ltx25_activation_preflight):
#   * every measured pass fits, at its own recorded MemAvailable: Config A and
#     Config B on int8 and on bf16, M1, M2, and single-rank Config B;
#   * native 4K at 121 frames, 130,560 video rows, fits at world 2 on either
#     text-encoder tier, and completed on hardware;
#   * native 4K at 361 frames, 375,360 video rows, refuses at world 2 on both
#     text-encoder tiers and in both graph execution orders.
# Both 4K renders are text to video. Image to video sets an even noise mask, 5.5 GiB more at
# 121 frames: with the DiT and the encoder in BF16 it needs 113.4 GiB free before the load.
# The refusal threshold is text-encoder dependent. Before the encoder loads,
# the int8 encoder is charged about 11.7 GiB less than bf16 (10.1 GiB less file
# at loader_graph's 1.15 resident ratio); with it resident, the 4K rows the
# test pins read about 14 GiB more MemAvailable with int8 (94.4 against
# 80.5 GiB). A shape near the line can flip on that alone.
_LTX_BLOCK_FACTOR = 27
LTX_SHARDED_VIDEO_ROW_BYTES = _LTX_BLOCK_FACTOR * LTX_VIDEO_DIM * _LTX_BF16_BYTES
# Derived from the dimension ratio, not fitted: 121 frames at 24 fps is 126
# audio rows against 130,560 video rows at 4K, too few to measure separately.
LTX_SHARDED_AUDIO_ROW_BYTES = _LTX_BLOCK_FACTOR * LTX_AUDIO_DIM * _LTX_BF16_BYTES

LTX_REPLICATED_VIDEO_ROW_BYTES = 57_344      # 56 KiB
LTX_REPLICATED_AUDIO_ROW_BYTES = 28_672      # 28 KiB

# A NOISE MASK THAT VARIES INSIDE A FRAME, 2026-12-23. ComfyUI then holds one timestep
# row a video token instead of one a frame (av_model.py, _prepare_timestep), in widths of
# a hidden row: 9 of block modulation, 4 of audio-video cross scale and shift, 1 of cross
# gate, 1 for the output head. Every rank holds those 15 for the whole clip. Under
# sequence parallelism the AdaLN route also fills a scale and a shift to the whole clip's
# rows during a call (adapters/ltx_parity.py), and a rank of a padded clip holds its own
# copy of the first 14. Peak bytes alive in a whole forward of toy models on the CPU, in
# hidden rows a video row above the same clip without a mask, against this charge:
#
#   degree                          1      2      4      2 padded   4 padded
#   LTX 2.3 and 2.5                 15.0   16.0   17.0   22.0       18.5
#   LTXV, any mask                  13.0   10.0    9.0   13.0       10.0
#   LTXV, cross-attention AdaLN     19.0   14.5   12.0   17.5       13.8
#   charged                         15     17     17     25         21
#
# So these bytes are at or above every reading but one: video-only LTXV with cross-attention
# AdaLN on one GPU.
#
# A NOISE MASK THAT IS EVEN IN EVERY FRAME, 2026-12-27. LTX 2.3 and 2.5 hold one row a frame
# in the end, but _prepare_timestep makes 5 of the hidden rows for every token of the clip
# first: the audio-video cross scale and shift, 4, and the cross gate, 1. CompressedTimestep
# cuts them after. The embeddings on the way take up to 3 more for a moment. Every rank does
# this, whatever the degree. LTXV has no such step: any mask costs it what the table says.
#
# WHAT TORCH'S POOL KEEPS ON TOP. Read on two DGX Sparks, LTX 2.5 INT8 on uly2: the lowest
# free memory against the same render without a mask, in hidden rows a video row, on the
# Spark with the driver and on the other one:
#
#   video rows                      32,640        57,600        32,025, padded
#   varies inside, 2026-12-27       13.9, 17.5    17.6, 17.4    27.0, 26.2
#   varies inside, 2026-12-28       18.0, 16.6    14.6, 16.6    21.4, 27.0
#   varies inside, 2026-12-30       17.1, 16.8    18.7, 17.5    27.6, 26.6
#   the terms above                 17            17            25
#   even, 2026-12-27                4.7, 4.2      4.3, 4.3      not read
#   even, 2026-12-28                4.0, 3.5      1.9, 3.7      not read
#   even, 2026-12-30                4.5, 3.5      7.5, 4.3      not read
#   the term above                  5             5             5
#
# A tenth on top, for what the pool most likely keeps, makes 18.7, 27.5 and 5.5. That covers
# every reading of the other Spark. On the Spark with the driver, where ComfyUI and other
# programs run, two readings of 2026-12-30 lie above it: 27.6 for the padded clip, 0.03 GiB
# more, and 7.5 for the even mask at 57,600 rows, 0.88 GiB more. That even mask read 1.9 there
# two days before, so the charge stays, and the loader's reserve of 5 GiB covers both
# (docs/VALIDATION.md#ltx-masks-2026-12-30).
# The 14 rows that a rank of a padded clip copies would make 26.4 of the 27.5, under four of
# the six readings, so the charge for them is 16.
# LTXV does not get the tenth. It holds 7 of those rows, 10 with cross-attention AdaLN, against the
# 15 charged, so the charge is 15 percent or more over the first table in every case but the
# one named there.
_LTX_HIDDEN_ROW_BYTES = LTX_VIDEO_DIM * _LTX_BF16_BYTES
LTX_MASK_ROW_BYTES = 15 * _LTX_HIDDEN_ROW_BYTES        # 120 KiB
LTX_MASK_FILL_ROW_BYTES = 2 * _LTX_HIDDEN_ROW_BYTES    # 16 KiB
LTX_MASK_PAD_ROW_BYTES = 16 * _LTX_HIDDEN_ROW_BYTES    # 128 KiB, per rank row
LTX_EVEN_MASK_ROW_BYTES = 5 * _LTX_HIDDEN_ROW_BYTES    # 40 KiB
LTX_MASK_POOL_TENTHS = 11

# 6.75 GiB, just under the 6.77 measured, so the margin lives in the slope
# rather than in a term that does not grow with the request. A warm re-render
# is charged this again while its previous floor is already inside the reading;
# that double charge is deliberate slack and stays far below the weight term it
# replaces on the warm path. The part below, of a shared render, is not charged again.
LTX_RANK_FLOOR_BYTES = 7_247_757_312

# WHERE RANKS SHARE ONE RENDER, by sequence or cfg parallelism, 2026-12-23. The floor was
# read from a load, and a Worker that shares a render holds more. Records of November 2026
# on two DGX Sparks, with this release's development builds, text to video on LTX 2.3 FP8
# and 2.5 INT8 without a LoRA: the most a fresh Worker held beside its weights, its private,
# shared and GPU memory together, in GiB, against the price without this term:
#
#                          Workers   held             priced without
#   uly2, 512x512x57       8         10.45 to 10.51   7.07
#   auto, 1280x704x121     42        14.51 to 15.45   8.95
#   dp2, 1280x704x121      6          8.23 to  8.31   10.40
#
# The term holds two things. One is shared memory that the first forward maps for the
# exchange: 3.4 GiB over the price in the first row, and 4.5 by what the box lost. The
# other is private memory that a Worker keeps after a load with slab_weights and
# lora_low_rss at auto: 4.5 to 5.3 GiB in the second row, against 1.8 in the first, where
# both were off. Its cause is not known. If a later release gives that memory back after a
# load, read the number again: it should then be near 4.5.
#
# 6.75 GiB puts the price at or above all 50 readings of a Worker's own memory in the first
# two rows. Image to video and guide renders held up to 1.1 GiB more than that price. The even
# mask they set is charged now, 0.6 GiB there, and the loader's reserve covers the rest. The
# renders of 2026-12-27 read cfg2 and two clips in one call: 11.85, 13.68 and 18.03 GiB held
# against prices of 17.15, 17.90 and 23.71 (docs/VALIDATION.md). More than two Sparks are an
# estimate: no record reads them. Not covered: a second load in the same Workers, after which a process kept up to 14.5 GiB of
# private memory. One constant of its own, so a measurement can change it alone; that the
# floor has the same number is chance.
LTX_SHARED_RENDER_BYTES = int(6.75 * 2 ** 30)
