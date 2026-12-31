# Adapter authoring guide

An adapter implements one model family (DESIGN.md §5.3). Family-specific
branches belong in adapters. Code outside `src/dgx_monarch/adapters/` must not branch
on model class.

## Independent implementation rules

Work from [DESIGN.md §5](DESIGN.md), the current ComfyUI model source, and the
public xfuser and Monarch APIs. Keep project logic independently expressed.
In each PR, identify the source used for each implemented behavior.

## What an adapter provides

```python
class MyFamilyAdapter(Adapter):
    family = "myfamily"
    model_base_classes = ("MyModelBase",)     # comfy.model_base names
    cfg_parallel_supported = True
    cfg_cond_padding = "none"
    cfg_split_seam = "diffusion_model"
    cfg_batch_constant = None

    def inject_usp(self, diffusion_model, ctx): ...
```

The three `cfg_` strings take these values (`adapters/base.py`):
`cfg_cond_padding` is `"none"`, `"pad"` or `"pad+mask"`;
`cfg_split_seam` is `"diffusion_model"` or `"apply_model"`; and
`cfg_batch_constant` is `None` or the key of the family's `CONDConstant`.

`cfg_parallel_supported` defaults to `True`. Set it to `False` when the family
executes conditional and unconditional guidance as separate model calls, so no
batched call exists for cfg-parallel to split. `GPUWorker` then raises a typed
physics refusal immediately after adapter detection, before wrapper setup or
sampling; wrapper construction repeats the guard as a backstop. A family that
also sets `dual_model_cfg_supported` (Ideogram4) is exempt at cfg2 with no
sequence parallelism on a two-rank fleet without FSDP: there it runs the split
guider (dm-cfg2), one model per rank ([MODELS.md](MODELS.md)). The operator
remedy is `auto`, a family- and world-compatible topology with physical cfg
degree 1, or a true one-GPU run; do not name one ring degree as always
available. For supported families the wrapper slices every forward argument
whose tensors carry the batched call's dim-0 size. What ComfyUI keeps once per
conditioning and not per row, the labels and UUIDs in `transformer_options` and
the slots of Qwen Image 2.1's writable `prefix_cache`, it cuts by whole
conditionings. Two declarations decide where it runs and when it can run at
all.

Where the family's Linears share an NVFP4 activation scale over the cfg ranks,
each call of such a Linear is an all-reduce, so every rank must call the blocks
equally often. Where the number of block calls follows something only one rank
knows, the ranks must agree over the cfg group. Qwen Image 2.1's prefix caches
are such a case: a fill calls each block twice, a reuse once.
`adapters/qwen_image21_cache_agreement.py` settles the writable one before the
forward and the older one where the forward picks it.

`cfg_split_seam` names the comfy wrapper type the split installs on. The
family's forward must build the `DIFFUSION_MODEL` executor. If it does not,
the installed split wrapper is never called: every rank renders the whole
batch, preserving correctness but losing the parallel split. Read the family's
forward in the installed ComfyUI. If it calls
`get_all_wrappers(WrappersMP.DIFFUSION_MODEL, ...)`, keep the default; if it
does not, declare `"apply_model"`, the seam `BaseModel.apply_model` applies
for every family. The `cfg split` seam in
`tests/canary/comfy_seam_contracts.py` holds the declaration to the installed
comfy in both directions, so an incorrect declaration fails the CPU tests.

`cfg_batch_constant` names a per-cond `CONDConstant` the family publishes, such
as a caption's real token count. ComfyUI compares a constant by value, so two
prompts whose values differ are never folded into one call and no pad rule can
change that. Declaring it is optional. It makes the dispatch below certain for
a differing pair rather than decided per render, so the driver can skip the
pad and the sweep can label the cell without a tokenizer.

**The two cfg seams, and which one a render takes.** Every family on a cfg
topology installs both wrappers and the decision is per step, not per family:

| conds | seam | what each rank does |
|---|---|---|
| concatenate and fit one call | `cfg_split_seam` | runs a contiguous half of the batched call's rows |
| do not concatenate, or are split for memory | `WrappersMP.CALC_COND_BATCH` | runs its own conditionings, whole |

The dispatch is in `adapters/cfg_dispatch.py`. ComfyUI hands every family's
cond list to one central seam before any model call, so the wrapper there can
give each cfg rank a contiguous group of that list, mask the rest to `None`,
and all-gather the per-cond outputs back into the list the sampler expects.
Stock `_calc_cond_batch` returns zeros for a cond index that ran no call: it
allocates them before the calls up to ComfyUI 0.47.0 and after them from 0.48.0.
So a masked index returns exact zeros and each rank's model call is
the call a single GPU makes for that conditioning. Both ranks decide the same
branch from the cond list, the latent shape, the step, `cfg_world()` and one
agreed free-memory figure, before any collective of the call, preventing one
rank from gathering while another skips it. The slice wrapper passes a
dispatched call straight through: a rank running one cond owns every row of it
already.

**The fold rule is ComfyUI's own.** `can_concat_cond` in `comfy/samplers.py`
takes every conditioning against the first, and its `cond_equal_size` half
compares the keys and then asks each cond object's own `can_concat`. The
dispatch reads the calls ComfyUI's loop makes (`cfg_dispatch.comfy_calls`) and
calls those same methods, so the shape rule for a regular cond, the repeat rule
for a cross-attention cond of unequal length, and the value rule for a constant
are defined by ComfyUI. It reads the rest of a conditioning as ComfyUI does
too: outside its timestep range it takes no part in the step, an `area` narrows
the latent it is compared on, a hook group and a control object are compared by
identity, and a `mask` changes the weight of an output and no call. Not read
are a `default` conditioning, which runs only where the rest of its side leaves
the latent uncovered, and a `gligen` patch. A list with one of these keeps the
slice path, and so does one whose two sides differ in their hook groups or
control objects, a case without a measurement on the dispatch. In such a list a
declared constant still decides: where its values differ, the conditionings
never share a call.

**So is the memory rule.** ComfyUI runs conditionings that concatenate as one
call only while 1.5 times the model's `memory_required` for that call is under
the free memory, and otherwise tries a half of the group, a third and so on.
`comfy_calls` asks the same two methods. The free-memory figure differs between
boxes; `actor/cond_batch_agreement.py` holds it at the leanest rank's for the
whole call, on every rank, so both ranks still decide from identical inputs.

**FSDP needs equally many calls.** There every model call gathers weights over
all ranks, so a rank that made one call more would wait for a peer that is
done. The dispatch takes a step only where both ranks make the same number of
calls. Any other list keeps the slice path. It splits there if every call of
ComfyUI's holds an even number of conditionings, and otherwise, as with two
combined prompts and one negative of three different lengths, both ranks refuse
alike, at every latent batch.

A family declaring a constant is never cond-padded: `equalize_cond_lengths` is
skipped for it in `actor/sample_protocol.py`. The pad could never make a
constant fold, and under the dispatch it would hand exactly one rank a padded
cond, whose forward can refuse where the other rank's returns and leave the
survivor alone in an all-gather. The skip reads a static family attribute, so
every rank takes it. `inject_cfg_pad_forward` stays installed and is a no-op
with no pad rows.

For concatenable conditionings, slicing retains the faster single two-row call
instead of two one-row calls. The dispatch takes a step where the ranks can
make ComfyUI's own calls between them, equally many each, or where a call of
ComfyUI's holds a number of conditionings that does not divide by the cfg
degree. The latent batch does not count: the slice gives a rank whole
conditionings, so one conditioning of two latents is not two halves. A longer
list whose calls all divide keeps the slice: three prompts and a negative of
one length, with free memory for two, are two calls of two, and each splits. A
step that is one single call of three, such as two prompts and a negative of
one length, is still refused.

One limit: where the calls do not all divide and one of them holds
conditionings of both ranks, a rank's calls hold fewer conditionings than
ComfyUI's. The outputs are the same with plain weights. NVFP4 weights whose
activation scale is measured on each call would get another scale on each rank
than one GPU takes over the whole call, so such a step refuses there, class P
(`cfg_scale_calls.ranks_run_own_calls`). Two prompts and one negative, where the
negative has the length of one of the prompts, are such a list: ComfyUI makes
one call of one prompt and one of the other prompt with the negative.

The dispatch costs one all-gather of `world * ceil(conds / world)` latent-sized
tensors per sampler step. Where Qwen Image 2.1's older prefix cache is on and
the weights are not sharded by `fsdp`, one flag a rank goes ahead of it, so
that a rank which that cache stops does not leave its peer in the gather. Under
`fsdp` the ranks agree inside each call. No family declares the dispatch seam;
comfy applies it itself. The `cond dispatch` seam in
`tests/canary/comfy_seam_contracts.py` holds the stock properties it relies on,
the cond classes' own `can_concat`, and the pack's rule against ComfyUI's own
`can_concat_cond` on real conds.

A family that declares a pad rule for asymmetric cfg prompts (`"pad"` /
`"pad+mask"`) shapes how the driver equalizes cond and uncond so ComfyUI keeps
them in one batched call (`equalize_cond_lengths`, actor/sampling.py):
`"pad"` appends zero rows to the shorter text tensor; `"pad+mask"` also
attaches an additive attention bias. A `"pad"` family whose stock forward cannot
see the synthetic rows adds `inject_cfg_pad_forward`, a cfg-only forward that
cuts the pad back off, and declares `cfg_pad_restores_stock_call`: Krea2,
Qwen-Image, Mage-Flow, Z-Image, Kandinsky5 and Lens. The cut goes by count,
never by looking for zero rows. A zeroed negative (ConditioningZeroOut) is
nothing but zero rows of real conditioning, and a prompt can end in zero rows
of its own, so the pad stamps every entry of the pair with its own row count
from before the pad, as a model cond (`adapters/cfg_pad_rows.py`). ComfyUI
batches and slices that count with the text and hands it to the forward as a
keyword; the forward pops it and cuts the text, and a shipped keep-mask with
it, to that count. A call with no stamp was not padded and reaches stock as it
came. Each such forward carries the `reads_rows` mark, and the cfg split
refuses a stamped call whose model forward lacks it, so a stamp never reaches
a forward that would ignore it. The Worker also notes each render whose pair it
stamped, and the cfg split refuses, class P, a call of that render that carries
text but no count, so a count lost on the way never leaves the pad in the
attention unseen. The stamp lives only in the copies the
Worker's pad makes of one sample's conditioning. The `cfg pad row stamp` seam
in `tests/canary/comfy_seam_contracts.py` holds the ComfyUI behaviour the path
rests on, end to end through `calc_cond_batch` and `BaseModel.apply_model`. With the pad cut away, the common cfg-split batch=1 case runs
mask-free on the flash SDPA fast path. Lens's shipped template keeps its
mask: its GPT-OSS text encoder always returns a keep-mask, which the pad
extends over its rows and the forward cuts back to the entry's own, so stock
gets the mask it gets on one GPU. A float mask disqualifies flash, and masked
SDPA measured about 3x slower per attention call on GB10 (14.75 ms against
4.94 ms on Krea2 RAW FP8 at 1024 square, 2026-07-04, before the public
releases). The cut is exact because the synthetic rows are
removed before attention and never become keys: each rank makes stock's own
call for its entry. A ragged batch may keep an additive bias over only the
residual per-entry pad when the stock path can honor it; maskless families
reject the ragged case. A family that dispatches per cond
(`cfg_batch_constant`: Boogu, Omnigen2) is never padded, and Boogu's cfg
forward trims only by a shipped keep-mask.

A pad that is not cut off again changes the numbers, so a family without such a
forward declares `"none"` and leaves an unequal pair to the dispatch. A pad row
cost each of these something: HunyuanImage 2.1 and HunyuanVideo 1.5 divide the
text's sum by its row count in the token refiner; Flux 2 numbers its text
positions by row, and ComfyUI pads the front to 512 rows after the Worker would
have padded the tail; LongCat-Image shifts the image's positions by the text's
row count; and the joint mask that a pad on Flux 1.x or LongCat-Image needs has
no columns for reference latents. Two Flux 2 prompts of at most 512 rows still
share one call, since ComfyUI's own pad makes them equal.
`tests/test_cfg2_unequal_pairs_comfy.py` holds each of them to one GPU's calls.

Two sides that hold the same text lengths, each as often as the other, are not
padded on any family: two combined prompts and their Conditioning Zero Out copy
are the common case. ComfyUI joins the entries of each length in a call of
their own, the ranks split each call, and an NVFP4 layer with no static input
scale takes one scale a call, as on one GPU. A pad would make one call of them
all. The rule holds where the entries also agree in what ComfyUI joins and
schedules them by: hook group, ControlNet, area, timestep range, default mark
and the other inputs they hold, such as reference latents
(`cfg_pair.sides_alike`); no two entries with gligen boxes do. A list with a
hook on the prompts alone is still padded, because each of its entries would
otherwise be a call of its own, which cfg2 refuses, and so is one whose two
sides run the same lengths at different steps. Radiance, whose pixel-space
latent takes no pad, renders a list that agrees on cfg2, and `auto` reads the
same facts from the sampler's tag, so it keeps cfg2 for it.

Where NVFP4 Linears share an activation scale over the cfg ranks, no list of
more than one prompt a side is padded, unless an entry has a hook group, gligen
boxes or the default mark: which entries share a call can change from step to
step with their timestep ranges, and a padded call can stand for several of
ComfyUI's. A padded pair settles its scale on each model call from the entries
in it (`adapters/cfg_scale_calls.py`): one length and the ranks share one scale,
a length on each rank and each keeps its own, anything else and the step
refuses, class P. A list that keeps its pad can also be parted by free memory in
other places than one GPU parts the entries of each length. The step then
refuses too (`cfg_scale_calls.padded_calls_hold_one_gpus`). The families that
pad hold their text as `CONDRegular`, so a length and its double are two calls.
`tests/test_cfg2_step_scales_comfy.py` holds Chroma, Qwen-Image, Mage-Flow and
Lens to one GPU's outputs on both sides of a step boundary, with and without a
ControlNet.

One function, `cfg_step.step`, says which path the conditionings of a step take
and whether cfg2 refuses them. The Worker asks it at each step. The driver asks
it for `auto`, with stand-ins for the conditionings
(`adapters/cfg_list_plan.py`), and takes no cfg row where any possible answer is
a refusal, unless the family's sequence-parallel forward refuses what the list
carries, so that no other route is left. Put a new refusal of the dispatch, the
pad or the scale rule into that function, and both ends keep to it. The Worker
does not ask ahead for later steps: ComfyUI reads its free memory again at each
step, and with less of it makes smaller calls, which cfg2 may run.

A pair with a ControlNet is not padded on any family. ComfyUI runs the
ControlNet before the model's forward, on the text of the call it makes
(`comfy/controlnet.py` `get_control`), and hands most ControlNets no text mask,
so a pad that the family's forward cuts off again would still be real text to
the ControlNet. `equalize_cond_lengths` leaves such a pair as it came, and the
dispatch gives each rank ComfyUI's own call for its prompt, ControlNet
included. `tests/test_cfg2_control_pairs_comfy.py` holds Chroma, Qwen-Image,
Mage-Flow and Lens, the padding families whose forward adds a ControlNet's
output, to one GPU's calls, with and without one. The one exception is the
refusal on a pixel-space latent (Radiance), which comes first. With data
parallelism beside cfg2,
`split_conditioning_for_dp` copies the ControlNet once for the prompt and once
for the negative. ComfyUI joins no two ControlNet objects and the dispatch
reads two as different ones, so a ControlNet set on both sides refuses there,
class P, at any prompt length.

Chroma is the one `"pad+mask"` family. A stock forward that applied the
driver-attached bias as it is would pay the masked-SDPA cost, and because the
mask sends the call to a different SDPA kernel than an unmasked one, it would
be a fidelity gap against a true one-GPU call as well as a speed one: Chroma's
shipped pair read 0.09 bf16 and 0.16 fp8 against one GPU before its trim and
0.0 after. `ChromaAdapter.inject_cfg_pad_forward` reads the real length off the
driver's own bias, its zero prefix rather than the context's content, then
trims the context and drops the bias before stock's `_forward` runs, so stock
gets the unpadded, maskless shape a true single-GPU call would carry. It trims
only hard padding: each text entry must be 0 or at or below float16's minimum,
which every value the driver's bias takes after ComfyUI casts it to the model
dtype satisfies, and which attention weights at exactly zero. A custom mask
with a finite bias on some text tokens keeps its tokens and its mask. A batch
whose rows disagree on that length refuses rather than guessing one shape for
all of them.

An adapter may also define `prepare_base_model(base_model)`. The worker calls
it from `_inject_for_topology` on every load path (resident, the dual-model
slots, the Gate cycle and the FSDP Gate cycle), right after it selects the
adapter and before any sequence-parallel or cfg install, so it precedes the
first `extra_conds` of every sample; an adapter without the attribute is left
as it was. FLUX.3 and MOSS-Image use it to bind `extra_conds` on the base model
(their paragraphs below). Qwen Image 2.1 uses it to bind `select_prefix_cache`
on the diffusion model on every topology, because stock's own forward, which
calls it, runs where there is no sequence-parallel degree. A hook that binds
through `Adapter.bind` on the shared `BaseModel` instance survives the patcher
clones a LoRA makes and the baked hot-swap arm, and one that reads the class
function replaces rather than stacks on a repeat call.

`inject_usp` binds, on the live diffusion model instance:

1. **A sharded top-level forward.** Implement the family's distributed forward with
   `shard_seq` after the token embeddings and `sp_gather` before the output
   head. Every per-token tensor (RoPE freqs, per-token time embeddings,
   control adds) shards identically. Divisibility padding is zero-pad + trim
   as transport: every aligned per-token tensor receives the same pad and
   `sp_gather` removes it before the output head. A pad row is still a key:
   measured on Krea2, post-norm a zero embedding is a real key at
   RoPE (0,0,0), producing left-edge artifacts at odd token counts. cfg_pp
   samplers evaluate the short uncond even at cfg 1.0, so the surface is every
   render with an empty negative. A forward that excludes the pad rows passes
   `padded_row_indices(segments)` as `drop_rows`, through `usp_options` for a
   joint sequence or straight to a patched attention, and the Ulysses path
   then excludes exactly those rows. Ring and hybrid have no full-sequence
   point to drop them at, so every family names its rows on every topology,
   and a padded sequence on ring or hybrid raises a typed class K refusal
   instead of rendering known-wrong math: Krea2, Lens, MiniMax H3, LTX, Mage
   Flow, FLUX.3, MOSS-Image, the flux family (Chroma, Flux, Flux2, LongCat),
   Qwen-Image, Hunyuan, Boogu, Ernie-Image, Ideogram4, CogVideoX, the Wan
   family (Wan 2.1 and 2.2, SCAIL, SCAIL-2, WanDancer), Anima and Kandinsky5
   (CogVideoX's text and video streams, Kandinsky5's video stream, whose text
   is replicated and never sharded, and SCAIL's pose stream are named with the
   video's own rows). The Wan family's refusal comes before the
   block loop and names pure Ulysses where the heads divide the world, and
   the nearest frame counts whose whole stream divides. Qwen-Image, Hunyuan,
   Boogu, Ernie-Image and Ideogram4 named their rows under pure Ulysses only
   before 1.5.0, so ring and hybrid attended the pad there without a word;
   since 1.5.0 DESIGN's class K rule governs them as every other family. A family whose
   attention gathers each rank's keys itself and trims the pad in the gather
   (Qwen Image 2.1's target, PixelDiT) never meets a pad key and names none.
   Every exclusion is proved on CPU against the family's own unsplit comfy
   forward at an odd length (the `*_pad_exclusion.py` and
   `*_stock_equivalence.py` tests), with the pad rows filled with NaN so an
   attended one cannot hide.

   The listed families outside the flux-family forward wire the exclusion
   into their own forward and declare no `usp_pad_exclusion_probe`; that
   attribute applies to the flux family alone (below).

   The same pad rows stay out of the shared NVFP4 activation scale
   (adapters/quant_activation_scale.py), which reduces each rank's amax over
   the group. Around its block loop a sharded forward names, by module path,
   which Linears read which sharded stream and how many of that stream's
   local rows are real on this rank (`scale_rows.real_rows`), and the scale
   takes the amax over those rows alone; a Linear named for a stream whose
   input has other rows refuses as a dgx-monarch fault. Check whether stock
   runs any of those Linears in pieces above a row count (a compare of
   `x.shape` with a limit, then `chunk`, `split` or `tensor_split`, or a plain
   `split` of a fixed size). One scale a piece is then what one GPU takes, and
   a rank's own rows cut the same way are not stock's pieces: bind that layer's
   forward and run it through `scale_rows.stock_pieces` with stock's own cut,
   as `kandinsky5.py` and `minimax_h3.py` do. Where stock's block does more
   than the layer once a piece (FLUX normalizes the rows and splits the
   projection there too), take the pieces with `any_layer=True` and walk them
   with `StockPieces.visit`, as `flux_pieces.py` does. The canary's stock row
   pieces seam reads the stock source of every sharded family, and the
   `comfy.ldm` modules it imports, and fails on a place its table does not
   name: a value compared with a number of 1,024 or more or with an upper-case
   constant, or a `split`, `chunk`, `tensor_split` or `range` step of such a
   size. A cut whose size is in a lower-case name, with no such compare around
   it, is not seen, nor is a new cut inside a function the table already names,
   so read the
   forwards too. Mage Flow keeps its own row scope (`mage_nvfp4_scale.py`). A
   scope belongs to the block call it was opened around: a forward of the whole
   model that a patch or a wrapper starts inside a block begins with no scope,
   so its input, time and final layers count their whole input as in any other
   forward, and the block finds its own rows again when that forward returns or
   raises (`scale_rows.clear_at_model_entry`; the wrapped method keeps its name
   and the signature a reader saw before). `tests/test_scale_rows_coverage.py`
   holds every sharding adapter to a scope and a test, or to a written reason
   it needs neither, `tests/test_scale_rows_families.py` runs each family's
   Linears under the shared scale with NaN pad rows against one GPU,
   `tests/test_scale_rows_pieces.py` holds the placement of stock's pieces over
   row counts, degrees and cuts, and `tests/test_scale_rows_nested_families.py`
   runs each family once more with its forward entered again inside a block.

   That ring/hybrid refusal
   carries an expert class K waiver: default off, never automatic, output
   stamped rendered-under-waiver, one permanent ledger row per grant and per
   use ([docs/TROUBLESHOOTING.md #55](TROUBLESHOOTING.md#55-rendering-under-an-accuracy-waiver-and-what-the-stamp-means)). Under an accepted waiver the exact
   exclusion is skipped entirely rather than applied on one slice, because
   `drop_rows` indices address the whole SP sequence while a ring rank holds
   one ring slice, so the waived render attends the pad rows and remains
   mathematically incorrect. Unpadded sequences remain byte-identical. A family
   that shards two streams passes a second row set as `kv_drop_rows`: LTX pairs
   video queries with audio keys and the reverse, each stream pads on its own,
   and one row set applied to both sides would drop real keys at the other
   stream's coordinates. Adapters that pass no `drop_rows` keep their own
   measured contracts. Wiring another family onto the exclusion requires its
   own probe, which may be a named acceptance test while the family still
   has status `impl`: MiniMax H3's probe was included in its acceptance checks
   ([VALIDATION.md](VALIDATION.md)), FLUX.3's is the odd-grid case of
   `tests/test_flux3_comfy_exactness.py`, and MOSS-Image's is the odd-stream
   case of `tests/test_moss_image_comfy_exactness.py`. An adapter with a
   stronger fail-closed invariant may opt into `shard_seq(..., allow_padding=False)`. Omnigen2 does
   so for its joined ring stream. It has no exact pad-row exclusion evidence,
   so a non-divisible stream typed-refuses instead of attending a synthetic
   key. Wan-Animate 2 refuses a frame whose patches do not divide, in its own
   forward. The driver asks both before the first step, and under `auto` before
   the load.
   This is a capability reduction, not hardware evidence; see [TROUBLESHOOTING #77](TROUBLESHOOTING.md#77-a-chroma-omnigen2-or-z-image-usp-render-refuses-a-mask-or-sequence-length).

   In the flux-family forward, whether a family pads or refuses is one
   declared attribute rather than a family name written into the forward:
   `Adapter.usp_pad_exclusion_probe` names the probe whose measured result
   validates pad exclusion for that family, and defaults to `None`, which preserves the
   refusal. Chroma names `benchmark/reports/chroma_pad_fidelity_matrix.toml`
   and therefore pads, drops and restores like Krea2; Flux, Flux2 and LongCat
   run the same forward under one inherited
   attribute naming `benchmark/reports/flux_family_pad_fidelity_matrix.toml`.
   The benchmark sweep derives its label rule from that attribute too, so a
   family that gains a probe moves from a shard-time class P refusal to a
   render on pure Ulysses and to the waivable ring card on ring or hybrid,
   with nothing renamed. If a family's acceptance leg fails, remove its probe attribute so the
   shared forward refuses again. The flux-family
   legs passed on every gate, each padded leg inside its
   own divisible companion's band in the same run ([VALIDATION.md](VALIDATION.md)).
   Chroma's padded renders on pure Ulysses, FP8-scaled at 1040 square and BF16
   with 45/45 and 101/29 text rows, equalled one GPU
   ([VALIDATION.md](VALIDATION.md#evidence-chroma)).

   A family whose `single` preset is unusable (H3's derives dp, which its
   packed latent refuses) owns its own ring refusal in its adapter, so the
   remedy names something the operator can run; the generic
   `assert_ulysses_only_padding` in `base.py` stays underneath as the backstop
   and keeps its `uly*/single` wording for everyone else. Both guards are class
   K and both carry the same waiver, scoped per family so a grant for one
   family's guard can never silence another's.

   **RoPE alignment under sharding.** Compute each rank's positional embedding
   from that rank's local ID/position shard. Shard the IDs, then embed locally.
   Do not chunk an
   embedded full sequence: whenever the token layout differs from the layout
   the ids were embedded in (separately sharded streams attending jointly, a
   re-concatenated [txt, img] stream with a text length that does not divide
   the SP degree), the chunk hands the rank a contiguous run of the wrong
   positions and every image token shifts by the padding, producing a vertical
   artifact band with no error raised. `flux_family.py` shows both cases.

   **Flux-family double-stream order.** Chroma, Flux, Flux2 and LongCat double
   blocks share this path. Pure Ulysses restores canonical
   `[text, image]` order after its head all-to-all, before calling attention.
   The separately sharded streams otherwise arrive as
   `[text0, image0, text1, image1]`; that permutation preserves real-number
   attention algebra but changes Flash rounding enough to reproduce the
   measured Chroma fp8_scaled/int8_convrot failures.
   Query and key pad coordinates are remapped independently, and the inverse
   permutation restores the original rank layout before the return all-to-all.
   The permutation, its inverse and the pad exclusion's keep index depend
   only on integer row counts, so the order and the pad exclusion build them
   on the device once per layout and keep them in a small cache keyed by
   shape and device, which drops its least recently used entry past the
   bound (`adapters/index_cache.py`). The pad-row remap reads a host copy
   of the inverse, computed by the same arithmetic on the CPU, and the keep
   index comes from `arange` runs rather than a `nonzero`, so no attention
   call waits on the device
   ([VALIDATION.md](VALIDATION.md#padded-ulysses-index-cache)). A
   self-attention that names one row set for both sides remaps it once and
   shares one keep index between queries and keys, and the output restore
   reuses the cached inverse.
   The single-block stream is already canonical. Ring and hybrid topologies
   retain their existing order. With the order restored,
   every Flux 1 Dev, Flux2 fp8mixed and LongCat pad-matrix leg matches
   its dp2 reference exactly, and the Flux 1 Dev and LongCat
   templates matched one GPU exactly (VALIDATION.md).

   **Flux-family and Qwen Image 2.1 fused-norm parity.** Up to 0.2.41,
   comfy-kitchen's fused `adaln` picks its CUDA kernel by a call's kernel rows (the FLUX.3
   paragraph below), and a sharded block normalizes only its rank's window.
   At 512 square a single block's joint call holds 1536 rows on one GPU and
   768 on a rank on Flux 2, 1280 and 640 on Flux 1, and a little over 1024
   and half of that on Chroma, across the 1024-row switch, and on 2026-11-07 uly2 there
   read one-step NRMS 0.006 to 0.062 against one GPU on Flux 1, Flux 2,
   Chroma and Qwen Image 2.1 (VALIDATION.md). The Flux-family forward puts
   stock's row count of each stream in the block options
   (`adaln_parity_blocks.with_norm_rows`): the image and text rows for the
   double loop, the joint rows for the single loop. Each sharded block whose
   class forward reads the `modulated_norm` global gets a per-instance
   `forward` that runs stock's code with that global sent through FLUX.3's
   `at_stock_rows`, keyed by the norm module: `img_norm1` and `img_norm2` fill
   to the image rows, `txt_norm1` and `txt_norm2` to the text rows,
   `pre_norm` to the joint rows. Qwen Image 2.1's target blocks get the
   prefix plus the whole target as their count, and their `_modulated_norm`
   fills its first call to it; its second call redoes the prefix rows, which
   every rank holds whole. The final layers run after the gather, on stock's
   rows. Options without the counts, the cache-miss prefix fill and every
   topology without sequence parallelism run the class forward. A block whose
   class forward reads no such global, or a Qwen Image 2.1 block whose forward
   takes other parameters than the bound one repeats, is left unbound and
   logged, and `tests/test_adaln_parity_blocks.py` names the change against an
   installed ComfyUI.

   <a id="flux-family-view-conditioning-ultratex"></a>
   **Flux-family view conditioning (UltraTex).** ComfyUI 0.45.0 gave the Flux
   forward three conditioning inputs for the UltraTex LoRAs: `view_grid`,
   which tiles each run of n consecutive batch rows (one sample's views) into
   one image; `token_keep`, which `model_base.Flux.extra_conds` computes once
   through the diffusion model's `preprocess_token_masks` and which keeps only
   foreground tokens of the target and the references; and `reference_views`,
   which places a reference over its view's tile. Stock `Flux._forward`
   applies all three around `forward_orig`, and the Flux, Flux2 and LongCat
   adapters rebind `forward_orig` alone, so stock's own code tiles, drops and
   places on every topology, and the sharded forward shards the stream stock's
   `forward_orig` takes. The kept count is usually odd, which the vouched pad
   exclusion covers, and the fused-norm counts above are that stream's, so they
   stay stock's. With token masks, ComfyUI 0.47.0 and later also run the image
   projection and MLP of a double block, and both projections of a single one,
   over 16,384 rows at a time once the stream is longer, and normalize and
   rotate q and k in one call. A rank that handed stock's block its own rows
   would decide and cut by those, so `bind_flux_norm_parity` asks stock's
   `chunk_tokens` for the whole stream and sends such a call to
   `adapters/flux_pieces.py`: stock's two forwards with each piece of the whole
   stream placed on the rank's rows. The `flux row pieces` seam holds both to
   stock's blocks. `tests/test_flux_views_comfy_exactness.py` holds uly2
   to stock's bits on a real ComfyUI on CPU: in FLUX.2's layout with the view
   grid alone, the token masks alone, a view reference on a tile away from the
   front (where `reference_views` moves stock's positions; on the front tile it
   changes nothing) and all three together, batch 1 and 2, odd and even
   streams, every fused-norm launch at stock's rows, and the FSDP2 wrap running
   `preprocess_token_masks` and the forward; and in Flux 1's and LongCat's
   layouts with all three together and with the moved view reference. The same
   file repeats part of that with the piece size lowered, once below a rank's
   rows and once between those and the whole stream's: FLUX.2's layout with the
   token masks alone, with the moved view reference and with all three, and
   Flux 1's and LongCat's with all three. It also holds each rank to stock's
   kernel for q and k, which no CPU output shows.
   `tests/test_scale_rows_families.py` holds each rank's NVFP4 scales to
   stock's pieces at 2, 3, 4 and 8 ranks. `preprocess_token_masks` touches no
   module and no parameter, so FSDP replicates nothing for it; the `outside
   forward modules` seam holds that with the module-free table below.
   cfg-parallel and data parallelism split the batch, whose rows are the views,
   ring is not stock's math, and no Ulysses degree above 2 is proven, so
   `adapters/flux_views.py` refuses a render whose prompts carry any of the
   three on those topologies, on the
   driver and on every Worker rank, and auto skips the cfg rows for it
   (TROUBLESHOOTING #148). ComfyUI's sample-time memory estimate counts every
   token of every view and reference, not the kept ones, so
   `actor/held_rows_price.py` hands that estimate the kept counts for the
   length of ComfyUI's own `prepare_sampling`, on every Worker at every world
   size, and the load decision stays ComfyUI's
   ([TROUBLESHOOTING #79](TROUBLESHOOTING.md#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency)).
2. **USP attention routing** for every attention over the sharded sequence:
   * blocks that are pure self-attention: thread
     `usp_options(transformer_options, ctx.usp_attention)` into the block loop;
     ComfyUI's `optimized_attention_override` hook completes the routing;
   * blocks that mix self- and cross-attention (wan, ltx): bind a replacement
     forward on self-attention modules only. Cross-attention needs no
     patch: local q against full/replicated k/v is already correct.

   The callable behind `ctx.usp_attention` comes from
   `make_usp_attention(kernel, sync_ulysses)`. The kernel name picks the
   inner attention (TORCH_FLASH validated on GB10, re-selectable per render
   for the fp8 sage gate). The Init `sync_ulysses` widget (default True)
   reaches `xFuserLongContextAttention.__init__` as `use_sync`, but
   xfuser 0.7.0 and 0.8.0 override `forward` and never pass `use_sync` to
   `SeqAllToAll4D.apply`, so the widget has no effect on the Ulysses
   all-to-all. It is still part of a setup's identity, so a graph that
   differs in it from the live setup rebuilds the setup, which unloads every
   model on every Worker
   ([TROUBLESHOOTING #33](TROUBLESHOOTING.md#33-a-live-topology-or-residency-policy-change-times-out-while-retiring-a-large-resident));
   every shipped workflow leaves it on. The widget stays, because removing a
   node key needs a major release.

   Qwen Image 2.1 is an exception: its block-causal prefix path gathers
   target K/V and calls native Comfy attention, so its Ulysses forward
   rechecks the mutable dispatcher on every call and admits only
   `TORCH_FLASH`. Other selected kernels and a foreign
   `optimized_attention_override` refuse before sequence construction.

   Wan-Animate 2 likewise gathers frame-indexed K/V and calls native Comfy
   attention. Its outer forward admits only mutable `TORCH_FLASH` before patch
   embedding or collectives; other selected kernels and a foreign
   `optimized_attention_override` refuse there too.

   **Per-module attention preference and q/k/v containers.** ComfyUI lets a
   model file pin an attention kernel on each attention module. Models pass
   `preferred_attention=self.comfy_attention` to their attention call and box
   q, k and v in `AttentionTensorContainer`. Comfy's `wrap_attn` drops the
   keyword and takes the tensors out of their boxes before it calls
   `optimized_attention_override`, so the `usp_options` overrides see
   neither. An op or callback the pack installs on the model itself runs
   before `wrap_attn` and sees both. Anima's `attn_op` is one such op: it
   takes the boxes once and ignores the keyword
   (`adapters/attention_inputs.py`). It accepts no other keyword. The
   dispatcher drops an unknown keyword for an ordinary kernel, so the op
   refuses one with a class P refusal that names it
   (docs/TROUBLESHOOTING.md #116) rather than let it pass unapplied. Qwen
   Image 2.1's attention callbacks also receive both, but they do not refuse
   an unknown keyword as Anima's op does: the two callbacks its forward
   builds drop any keyword but the preference without a word, and the
   prefix-fill wrapper hands one to comfy's own callback, which accepts no
   keyword but the preference.
   Under sequence parallelism the Init `attention` widget and the dispatcher
   choose the kernel, so the pack logs the preference at debug level once
   per call site where the pack runs the attention and otherwise ignores it.
   Qwen Image 2.1 and Wan-Animate 2, whose
   distributed paths call native Comfy attention themselves, follow the same
   rule: they log the preference once and pass `preferred_attention=None`,
   so comfy's default backend runs, and these paths admit no widget value
   but `TORCH_FLASH`. A worker starts ComfyUI with no attention flags, so on
   NVIDIA, when the worker interpreter cannot import xformers, that default
   is torch's scaled dot product attention. With xformers importable, comfy
   picks xformers attention instead. For a call with at least 131,072 query
   elements, comfy's wrapper asks torch to try flash first, then cuDNN, the
   efficient kernel and math; it leaves smaller calls to torch's own order.
   Flash takes no mask, so Qwen's masked text rows run one of the other
   backends. Each of these is exact, so no approximate kernel runs under the
   `TORCH_FLASH` stamp, though the stamp does not name the one kernel that
   ran. Qwen's cache-miss prefix fill runs comfy's own
   `block_causal_attention` callback, which hands the preference on, so the
   adapter wraps that callback to pass none. A checkpoint that pins a kernel
   on its attention modules (the comfy-kitchen int8 kernel, or the
   comfy-kitchen Sol kernel, `comfy_kitchen_sol`, with its tau) therefore renders this
   attention with the widget's kernel where stock ComfyUI on one GPU would
   use the pinned one. Under sequence parallelism the pack asks for the
   class-K Sol-Attn waiver only when the widget selects Sol.

   Under sequence parallelism no attention call honors a module's pin. The
   pack also leaves some stock attention in place, and those calls run
   comfy's default backend, as stock runs them for a checkpoint with no pin;
   the widget picks only the sharded attention's kernel. A read of every
   adapter against ComfyUI e8665ca8 on 2026-10-14 found these sites; on
   2026-10-15 the inventory was checked again against 29e28e2b4, whose
   commits since e8665ca8 change none of the modules below except to add
   FLUX.3. On 2026-10-20 the MOSS-Image sites were added from d52a7a5ef; the
   other sites were not read again against that tree:

   * cross-attention: every block's `cross_attn` in Wan 2.1 and 2.2, Wan
     SCAIL, WanDancer and Wan-Animate 2; `attn2` in LTX, and `audio_attn2`
     as well in LTX audio-video; the visual blocks' `cross_attention` in
     Kandinsky 5; and Anima's cross-attention, which runs cosmos' stock
     `torch_attention_op`;
   * self-attention that every rank runs whole before the sharded block
     loop: the context and noise refiners in Z-Image; the context, noise and
     reference-image refiners in OmniGen2; Boogu's context refiner; the
     token refiner (`txt_in`) in HunyuanImage 2.1 and HunyuanVideo 1.5;
     Kandinsky 5's text transformer blocks; the text fusion blocks in Krea2
     and Kroma (all of them under pure Ulysses, the layerwise blocks under
     ring or hybrid); WanDancer's music encoder; and MOSS-Image's two
     text-embedder blocks;
   * text refiners that comfy runs from `extra_conds` on every rank, before
     the forward: MiniMax H3's token refiner, which also runs inside the
     forward when the text arrives unrefined, and the video and audio text
     connectors in LTX audio-video;
   * FLUX.3's five text blocks and five reference blocks, which comfy runs
     from `extra_conds` for the base model and at the start of the forward
     for the step-distilled one, in both cases without options.

   The forward hands each such module a copy of `transformer_options` that
   carries an override (`adapters/stock_attention.py`). Comfy's `wrap_attn`
   checks the override before the preference, and the override hands the
   call, with its arguments unchanged, to the backend function `wrap_attn`
   would run itself with no pin. An unpinned checkpoint therefore renders
   exactly as before, and a pinned one renders as stock does unpinned.
   `wrap_attn` removes the preference before it calls the override, so
   these sites cannot log the pin. Where comfy hands a module no options, as
   for the `extra_conds` refiners, the pack binds the module's forward to add
   the override itself; that bound forward sees the module and logs its
   preference once per site at debug level. WanDancer's music encoder passes
   attention no options at all, so the pack binds a copy of its forward that
   passes `preferred_attention=None` and logs the preference, as the Qwen
   Image 2.1 and Wan-Animate 2 paths do. These bound forwards log that
   comfy's default backend runs the call. The copy keeps an override the
   graph installed already, such as an attention backend node's, and
   `wrap_attn` runs it ahead of the pin, as stock does, where the forward
   admits one: LTX and Wan-Animate 2 refuse a foreign override before they
   build the copy, as Qwen Image 2.1 does
   ([docs/TROUBLESHOOTING.md #72](TROUBLESHOOTING.md#72-a-distributed-render-refuses-a-comfy-attention-patch-or-nag-style-hook)),
   and in the families that admit one the pack's sharded attention never
   runs it, so it runs only at these stock sites. One default backend would
   differ: with `--use-ck-attention` comfy runs the comfy-kitchen int8
   kernel, whose own path for boxed q, k and v the override would skip. A
   worker never passes that flag.

   The other families leave no stock attention call under sequence
   parallelism: their sharded forwards call the pack's kernel directly,
   install an override that `wrap_attn` checks before the preference, or,
   as in Qwen Image 2.1, hand comfy no preference.
   Every topology without sequence parallelism (its ulysses and ring
   degrees are both 1; on a two-rank pair that is single, cfg2, dp2,
   cfg2+fsdp and dp2+fsdp) leaves every stock attention call in place, so a
   pin runs there as it does in stock ComfyUI on one GPU, with the FSDP
   cases below. Dropping the pin there would break the cfg2
   same-math gate, which compares against one GPU, so the pack detects and
   records it instead and, off a world of one GPU or for a LoRA's pin,
   waives it (`attention_pins.py`):

   * **Detection.** Once per fresh load, before injection and before
     ComfyUI stages any LoRA, the pack walks the loaded model and keeps every
     `comfy_attention` module whose `config` names a kernel, with the kernel
     ComfyUI bound in `function`. Injection, which includes the FSDP shard
     build, runs after that walk, so the pack then rereads only the pinned
     modules. Each render reads the cached walk and adds the pins a LoRA
     stages: ComfyUI's patcher stages a LoRA's `.config` key as an object patch
     at `diffusion_model.<module>.comfy_attention`, and `patch_model` puts it
     in place before the render. It takes the key as the file spells it and
     skips one that names no module, so the driver, which reads the LoRA's
     header before the load, counts only keys that start with
     `diffusion_model.`, or the bare keys of the three control formats whose
     every key `convert_lora` prefixes
     (`attention_pins_source.lora_pin_paths`). It cannot tell from the header
     that this model lacks a module, so a key for one still asks. When such a
     key names another kernel than the pins the Worker asks about, no grant
     clears the render: the driver's grant names that key's kernel as well, the
     Worker asks only for the kernels pinned on modules the model has, and the
     two sets must be equal. Removing the LoRA, or a sequence-parallel
     topology, is the way out. At each pinned path the render reads the module
     the forward will run: the staged patch, else the backup ComfyUI restores
     before the forward, else the live module, so a LoRA's module left live is
     recorded, and asked about, under its own kernel. A path that no longer
     resolves keeps the cached pin. A model with no pin costs that one walk per
     load and a read of the patcher's few object patches per render; nothing
     runs per step.
   * **Record.** The render finish record carries `attention_pins` (pinned
     attention modules per kernel; Sol's tau is part of the kernel's name),
     `attention_pins_ran` and `attention_pins_dropped` (modules per reason a
     pin does not run). `attention_pins_ran` is true when the pack kept every
     pinned module's kernel: the pins come from the load and the topology,
     and the record does not count attention calls. A kept pin is dispatched
     by ComfyUI to its pinned kernel, as on one GPU; the kernel
     itself still runs exact attention on a masked call (Sol) or on a float32
     call with `low_precision_attention` off (int8). The count is per
     attention module, so a block whose self- and cross-attention are both
     pinned counts twice. The fields sit beside the `attention` fact, which
     still names the widget's kernel. The widget's kernel, which also feeds
     the gate ledger's capability context, is unchanged, so no combination
     gates again. The sidebar's last-render line and the
     `benchmark/run_matrix.py` console show them as, for example, "pinned:
     comfy_kitchen_sol tau=0.7 x 40 modules, kept"; run_matrix result rows
     carry the three fields. Under dual-model cfg2 each cfg rank renders its
     own checkpoint, so the fields add the two models' modules, as one rank
     holding both does. When both models pin, `attention_pins_models` keeps
     each model's own three fields under `cond` and `uncond`, run_matrix rows
     carry it too, and the line gives one clause per model, for example
     "pinned: cond model: comfy_kitchen_sol tau=0.7 x 20 modules, kept; uncond
     model: comfy_kitchen_sol tau=0.7 x 10 modules, dropped (kernel
     unavailable on this host)".
   * **Waiver.** Every kernel ComfyUI binds is approximate by construction.
     `comfy_kitchen_sol` attends a routed subset of key blocks exactly and
     pools the rest, so it is not identity preserving. `comfy_kitchen_spark`
     (ComfyUI 0.48.0 and later) is bound through Sol's function with
     `spark_topk_ratio`, attends only that share of key blocks and skips the
     rest; the record reads the share at the pin ("comfy_kitchen_spark
     keep=20%"), and an older ComfyUI ignores the method, as the pack does
     there. No waiver covers spark yet: its card, risk text, rank agreement,
     stamp and audit evidence are not built, so where a spark pin would run the
     render refuses class K with no card. The Sol-Attn waiver's key holds the
     exact kernels with their parameters, so a grant for another kernel does
     not let spark run. `comfy_kitchen_int8` rounds q, k and v to signed 8-bit
     integers and the softmax weights to unsigned ones (comfy-kitchen's
     `int8_attention`; the rotation it applies first keeps q.k exact, and the
     rounding that follows does not). A SAGE kernel runs because the operator
     picked it on the Init widget, or because auto picked it on a measured
     combination. A pinned int8 kernel is neither: the checkpoint or LoRA
     picked it, and it runs on both legs of the cfg2 same-math gate, so that
     gate cannot see it. So it takes the waiver too. A kernel this project has
     not classified counts as approximate. In a world of one GPU (one rank:
     `mode=local` with one GPU, or one Spark by itself) a checkpoint's own
     header pins run as stock ComfyUI runs them, so they ask nothing: no
     refusal, no stamp and no ledger row, and the first-use ceremony runs every
     leg with them. A `single` preset on a two-rank mesh resolves to dp2 on the
     Worker and keeps the card. "Its own" is read strictly
     (`attention_pins_source.py`): any LoRA object patch on a `comfy_attention`
     path counts as a LoRA pin, one that restates the header pin unchanged
     included, and so does a module the forward would run that differs from the
     load scan in kernel, tau or kept share, such as a LoRA's module left live.
     Everywhere else, when a pinned approximate kernel would run, the render
     refuses with class K under the guard `sol_attn:checkpoint_pin` before any
     sampling, and runs, stamped, once the operator grants the Sol-Attn waiver
     for that checkpoint with its LoRA stack, that topology and world, and
     exactly those kernels with their parameters ([docs/TROUBLESHOOTING.md #117](TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel)).
     cfg2, dp2 and their `+fsdp` forms keep that rule for a header pin wherever
     the pins run, which is the fp8 and int8 direct wrap and every form without
     FSDP: docs/VALIDATION.md records cfg2 against the pinned one-GPU render
     identical on the vendor-length prompt and at one-step NRMS 0.015 to 0.016
     on the one-block prompt, and the cause of that gap is not established. A
     bf16 or fp16 file under `+fsdp` follows the shard-build rule stated with
     the FSDP cases below. The card says the kernel is approximate by
     construction and claims no measurement for it. The pack decides from the
     pins, the LoRA stack and the topology, never from whether ComfyUI could
     bind the kernel on this host, so every rank of a fleet reaches the same
     verdict. That matters under cfg2+fsdp and dp2+fsdp, which run no readiness
     exchange: a rank that refused alone there would leave its peer waiting at
     the first collective until the group timeout. On the other multi-rank
     topologies the check also sits inside the sample path's load guard, so a
     rank that refuses for any reason still crosses the readiness flag and its
     peer refuses with it. A render on one GPU has no peer, so it reads its own
     binding: a pin whose kernel ComfyUI could not bind there runs ComfyUI's
     default backend and asks nothing. A pinned exact kernel would only be
     recorded; ComfyUI ships none today.

   Under sequence parallelism the pack asks nothing and the record says it
   dropped the pins. The record names two other cases where a pin does not
   run. The FSDP shard build of a bf16 or fp16 checkpoint reloads the
   sharded weights through `load_state_dict`, and `ComfyAttention` clears
   its config on any load whose state dict lacks the key, so the build
   clears every pin it meets, and the record says dropped. The FSDP
   launch check does not count a uint8 config tensor
   (`fsdp_islands.proof_bytes_by_dtype`), since it is no weight, so a bf16 or
   fp16 checkpoint whose own header pins now proves its precision and reaches
   that build, which clears its pins. The rule: class K guards a pinned kernel
   that runs; where the bf16 or fp16 FSDP shard build drops the pins, nothing
   approximate runs, no card asks, and the record says dropped (FSDP shard
   build), on every `+fsdp` preset and for every family. The Init widget's
   kernel runs instead, so the render differs from stock's pinned
   render on one GPU by construction, as on uly2. The one such shipped file,
   MiniMax-H3-Image's BF16 DiT, renders this way on `uly2+fsdp`, its pins
   dropped and recorded.
   A checkpoint ComfyUI loads as quantized tensors (the fp8 and int8 files
   listed here) takes the direct wrap, which reloads nothing, so its pins
   stay, run and ask for the waiver as on a resident topology. A
   LoRA's pin is
   expected to run under either wrap, since `patch_model` puts it in place
   after the wrap; no hardware run has checked that yet. A kernel ComfyUI
   cannot bind on a host leaves ComfyUI's default backend running there, as
   on one GPU.

   ComfyUI decodes the config tensor with `Tensor.numpy()`, which a GPU
   tensor refuses, so slab residency and the low-RSS LoRA staging keep these
   uint8 tensors on the host. Without that, a pinned checkpoint under slab
   residency and a pinned LoRA under low-RSS staging would each fail to load:
   a CPU reproduction shows the decode error. Since a checkpoint's own pins
   run in a world of one GPU, slab residency with pins runs there;
   `tests/test_attention_pin_slab_comfy.py` holds a slab load against a stock
   load of the same pinned file through ComfyUI's real `ComfyAttention`
   (config, kernel and tau equal), and no hardware load has checked either
   path yet. Slab residency prices a LoRA that holds only these tensors as no
   bake, because it patches no weight.

   Under dual-model cfg2 each rank checks the checkpoint it holds and its
   LoRA stack, and the dm-cfg2 readiness exchange makes the other rank
   refuse with it. Each slot's card names that slot's own checkpoint and LoRA
   stack, and a grant for one checkpoint and LoRA stack never covers another,
   even for the same kernel. When both slots hold the same file with the same
   options and the same stack, one grant covers both.

   The first-use ceremony carries no waiver, so a ceremony on a pinned
   combination that asks ends on this guard, as it does for every class-K
   guard, and changes no residency setting; in a world of one GPU the
   checkpoint's own pins ask nothing, so there the ceremony runs as for an
   unpinned file. On a resident topology a risky combination (a LoRA stack, or
   slab residency requested) then renders under stock
   residency, the limit TROUBLESHOOTING #84 describes for Sol. FSDP has no
   stock residency to fall back to. Under `auto_gate=first_use`, a render on
   cfg2+fsdp or dp2+fsdp needs a Gate PASS, and the ceremony that would earn
   one ends on this guard, so a pin that runs there (a LoRA's, or an fp8 or
   int8 checkpoint's) refuses even after the grant. Render it on uly2+fsdp,
   where dgx-monarch drops the pin, with `auto_gate=off`, or on a topology
   without fsdp. `tools/make_pin_probe_lora.py` writes a LoRA that pins a
   kernel on one family's attention modules, for a hardware check without a
   patched checkpoint.

   The "attention keyword handoff" seam in
   `tests/canary/comfy_seam_contracts.py` holds the Anima op, the
   `usp_options` override, the Qwen Image 2.1 attention and the Wan-Animate 2
   attention against the real ComfyUI tree, and with tiny real models the
   stock sites in the Wan 2.1, LTX, Kandinsky 5, Anima (on its cosmos DiT),
   Z-Image and Krea2 forwards, WanDancer's music encoder, MiniMax H3's token
   refiner, the LTX audio-video text connectors, FLUX.3's text and
   reference blocks, where a tiny real FLUX.3 model carries real config
   tensors on two early and two sharded blocks, and MOSS-Image's text-embedder
   and sharded blocks, where a tiny real MOSS-Image model carries a real pin
   on every block. The other sites (SCAIL,
   WanDancer cross-attention, LTX audio-video `attn2` and `audio_attn2`,
   OmniGen2, Boogu and the Hunyuan token refiner) have CPU tests with
   stand-in models (`tests/test_stock_attention_pins.py`). The same seam
   loads a tiny real Wan 2.1 model with two real config tensors and applies a
   real LoRA pin through ComfyUI's own patcher, and the detector must report
   both; it also checks the probe tool's key patterns against tiny real
   Krea2, Anima, Kandinsky 5, Wan 2.1, Qwen Image 2.1, FLUX.3 and MOSS-Image
   models, FLUX.3 for both the `flux3` and the `flux3_early` pattern and
   MOSS-Image for both `moss_image` and `moss_image_text`. The
   detection, record and waiver have CPU tests with stand-in modules
   (`tests/test_attention_pins.py`, `tests/test_attention_pins_wiring.py`).

   **Lens joint order, key bias and text rows.** Each Lens block joins
   `[image, text]`, so Ulysses' head all-to-all gathers `[image0, text0,
   image1, text1]` while stock attends `[image0, image1, text0, text1]`. Under
   pure Ulysses the forward passes `LensJointOrder`, a `RankMajorJointOrder`
   that lists the real rows in stock's order and the divisibility pad rows
   after them; Lens already names its pad rows as `drop_rows` in every mode,
   and the descriptor maps them to that tail. Stock Lens also always builds
   its joint key mask, all zeros for an unmasked prompt, and hands it to
   comfy's attention, so torch's SDPA runs a masked backend rather than flash.
   An all-ones mask is no mask in real arithmetic but not in bits. xFuser's
   kernels take no mask, so the forward passes stock's bias as one query-bias
   group over every real row, and the full-axis call runs comfy's own SDPA
   wrapper with it (`usp_query_bias`). A uniform trailing text pad stays in
   the sequence, its keys under stock's float32 minimum, because the kernel's
   bits depend on how many keys it reduces over; ring and hybrid trim it,
   except where NVFP4 Linears share one activation scale: stock computes the
   trimmed rows and they enter its statistic, so there every rank refuses,
   class P, before any Linear runs, naming uly2.
   Each block's `txt_qkv`, `to_add_out` and SwiGLU `txt_mlp` run on
   all text rows in stock's layout through the `chroma_text.py` helper;
   `txt_mlp` is wrapped whole, so its three Linears share one gather, and
   `to_add_out` gets stock's joint batch stride. Only `torch.nn.Linear`
   weights are wrapped, so the mxfp8 checkpoint keeps its sharded text GEMMs.
   Ring and hybrid get none of these and keep the ring pad refusal.

   The bias call replaces the kernel the Init node names for Lens's joint
   attention under pure Ulysses, as the two exceptions above do for their
   native paths, though without refusing another selection. The selected name
   never described stock Lens's kernel either: comfy's sage entry hands a
   masked call to `attention_pytorch` unless the installed sage accepts
   `attn_mask`, which sageattention 2.2.0 does not, so one-GPU Lens runs
   masked torch SDPA under comfy's pytorch and sage attention alike, whichever
   kernel the Init node names. The gate ledger and the capability context
   still record the selected name. Recording Lens as kernel-agnostic remains a
   maintainer decision pending hardware evidence.

   Hardware results: the shipped BF16 graph's uly2 one-step
   render matched one GPU exactly on the template route. A test on comfy's
   own `LensTransformer2DModel` in float32 shows every rank's kernel call
   receiving stock's queries, keys, values and bias for its heads in stock's
   order, and the output equal to stock's, with no mask, an all-ones mask and
   a trailing pad. On the CPU the output already matches once the order is
   restored for unmasked prompts; the bias and the text rows show only in the
   operands there. The image-stream GEMMs still run on half the rows, and
   comfy's masked SDPA runs on half the heads. At the shipped graph's shapes
   on GB10 the template reading, a uly2 one-step image equal pixel for pixel
   to one GPU's, shows no pixel change from either; no latent comparison and
   no other shape has a reading. The comfy-canary job runs
   these files against comfy master: the exactness test, which skips on a
   runner whose GEMM gives a row other bits at half the rows; a check that
   stock still hands its kernel the bias the forward rebuilds; and the text
   module selection.

   Performance cost (not timed), pure Ulysses only. Per block per model call: the order
   treatment copies q, k, v and the output once each and reads nothing back
   from the device; even streams take the full-axis call too. The text
   treatment adds three `all_gather` calls with their copies and a
   joint-stride buffer, beside the four
   all-to-alls each block already makes. The bias adds one small tensor cast
   per call, as stock casts its own, and one output copy, and the masked
   backend's speed against flash is unknown. The shipped graph makes 40
   model calls of 48 blocks.

   **Qwen-Image joint order, pad rows and text rows.** Each rank joins `[text,
   image]` from its own two shards, so Ulysses' head all-to-all gathers
   `[text0, image0, text1, image1]` while stock attends `[text0, text1,
   image0, image1]`. Under pure Ulysses the forward passes the same
   `RankMajorJointOrder` that Chroma and Mage Flow use, so the kernel sees
   stock key order. It also passes `padded_row_indices` for both streams as
   `drop_rows`, so the zero rows that padding adds are not attended and the
   kernel sees stock's key set. The image stream's length counts reference
   tokens, so an Edit render's pad follows image plus references. Ring and
   hybrid topologies keep their existing order and get the same pad rows,
   which they cannot drop, so a padded render there refuses class K (the
   ring_pad waiver). Every pure-Ulysses render, padded or not, names an order, so
   it takes the full-axis call and never reaches xfuser's own. A shard also
   runs the text-stream Linears on half the text rows, and the BLAS can pick
   another kernel for another row count, so the bits can differ. Under pure
   Ulysses each double block's `add_q_proj`, `add_k_proj`, `add_v_proj`,
   `to_add_out` and both `txt_mlp` projections gather the text rows, run on
   all of them in stock's layout, and re-shard (the helper in
   `chroma_text.py`, shared with Chroma). `to_add_out` gets stock's joint
   batch stride. Only `torch.nn.Linear` modules are wrapped, so plain fp8 and
   bf16 weights are covered and checkpoints with quantization metadata are
   not. A block replaced through `patches_replace["dit"]` is wrapped too. The
   image-stream Linears stay sharded. The selector locates the six text
   Linears by attribute path. A missing path
   or a module that is neither a Linear nor a quantized Linear leaves that
   projection sharded and logs a warning once per process. The comfy-canary
   job checks those paths against ComfyUI master. The hardware
   rows measure all treatments together; they do not isolate which of the six
   projections changes bits at sharded row counts.

   Hardware results: under pure Ulysses the base 2512 FP8 file
   matched its dp2 reference exactly at 1328 and 1024 with odd and even
   image and text streams, and at batch 2 (VALIDATION.md); the 1328 shape with
   both streams odd read 1-step NRMS 0.047777 before the treatments
   ([VALIDATION.md](VALIDATION.md#ulysses-exactness-2026-10-06)), and the
   shipped 2512 FP8 template's uly2 one-step render read pixel-identical to
   one GPU on the template route. The tests
   pin the key set, key order, pad rows and Linear layout against stock's,
   but they run no CUDA kernel. The image-stream GEMMs (`to_q`, `to_k`,
   `to_v`, `to_out.0` and both `img_mlp` projections) still run on half the
   rows, an odd row count at the default 1328 canvas (6889 image tokens, 3445
   per rank), and the measured latents show they keep stock's bits there.
   Checkpoints with quantization metadata, whose text Linears stay sharded,
   and Edit-2511 have not been measured.

   Performance cost (not timed), pure Ulysses only. Per block per model
   call, with 60 blocks:
   six text `all_gather` calls (`add_q_proj`, `add_k_proj` and `add_v_proj` each
   gather the same activation, and the `txt_mlp` output projection gathers a
   four times wider input), each with a contiguous copy and a re-shard copy;
   `to_add_out` also fills a joint-stride buffer; the text GEMMs run on every
   row; the order treatment copies q, k, v and the output once each; and a
   stream with a pad row adds a row selection of q, k and v plus a zero-filled
   output and a scatter, which the default 1328 canvas triggers because 83 by
   83 is odd. That makes nine full-length copies per padded call. Pad rows
   cost no device to host sync: the order and keep indices come from the
   per-layout cache, and the pad-row remap reads its host copy of the
   inverse. None of these copies or gathers has a timing yet. Time a warm
   1328 render before and after on hardware. Candidate reductions meant to
   keep every bit, neither applied nor tested: one row selection that folds
   the order permutation into the keep index, five full-length copies instead
   of nine; and one gather of the q, k, v input with `txt_mlp` run whole on
   full rows, three gathers instead of six.

   **Ideogram4 pad row.** Ideogram4 packs `[text, image]` into one stream and
   shards it in contiguous chunks, so Ulysses' head all-to-all already hands
   the kernel stock's key order and the family needs no order descriptor. Its
   text projection runs on every text row before the shard, so it needs no
   full-row projection either. From ComfyUI 0.48.0 the stream is `[text,
   reference images, image]`: Ideogram 4.6's reference tokens sit between, are
   projected before the shard as the text is, and everything below holds for
   them. An odd packed total, which the shipped template
   makes (283 text rows plus 4096 image rows), adds one zero pad row at the
   tail. The family's modulation only scales and RMSNorm keeps a zero row at
   zero, so the row reaches the first block's attention as zeros. It is still
   a key there: its logit of 0 takes softmax weight, and its zero query takes
   the mean of the values, so from the second block on the row carries
   content. Under pure Ulysses the forward passes `padded_row_indices` for
   the stream as `drop_rows`, so the full-axis call drops that row and the
   kernel sees stock's key set. The unconditional model's image-only call
   takes the same path when its grid is odd. An even stream names an empty
   set and keeps xfuser's own call. A padded text mask adds the masked text
   rows to that set. Where the shared NVFP4 scale wraps a Linear of the model,
   they then attend each other in one more call per block (`segment_rows`),
   as stock's segment mask has them do, so the values they carry into the
   next Linear's statistic are stock's; with none wrapped no real row reads
   them and the call is skipped. Ring and hybrid name the pad row too and
   refuse (class K, `ring_pad` waiver) unless the waiver is granted; for
   Ideogram 4.6 with reference latents, the refusal names the trimmed text,
   reference and image row counts whose sum must be divisible by the SP degree.
   For this family ring2 stays an explicit diagnostic that auto never picks: the
   tested FP8 pair's ring2 one-step comparison read NRMS 0.102 against the 0.100
   limit (DESIGN.md Appendix A). FSDP shards weights, not the sequence, so
   uly2+fsdp is pure Ulysses and takes the same exclusion, while ring2+fsdp does
   not (and refuses at topology validation, DESIGN.md §5.4). A padded text mask
   on ring or hybrid refuses class P even under a `ring_pad` waiver, and a batch
   whose prompts mask different text positions refuses class P on every
   sequence-parallel topology.

   Hardware results: under pure Ulysses the fp8-scaled
   conditional model at CFG 1 matched its dp2 reference exactly at 1024
   and 1040 with 283 and 284 text rows, padded or not, and under `uly2+fsdp`
   at 1024; the padded 1040 shape read 1-step NRMS 0.087852
   before the fix ([VALIDATION.md](VALIDATION.md#ulysses-exactness-2026-10-06)). On the template route the shipped dual-model graph at
   CFG 7 rendered one uly2 step pixel-identical to one GPU on bf16, fp8 and
   int8; its unconditional image-only call is even at 1024, so a padded
   image-only call has not been measured. The tests pin the key set, key order and
   pad row against stock's with stub kernels, and one runs comfy's own model
   at toy size in float32 against the sharded forward, at batch 1 and 2: every
   kernel call gets stock's q, k and v and the latent equals stock's exactly,
   on a CPU whose GEMM gives a row the same bits at either row count. A rank
   runs each block Linear on half the rows, and on dense rows as stock does:
   the head gather returns a rank its rows in a tensor of their own, and the
   tests' stand-in for it does the same and is held to the library's layout
   (tests/test_gemm_layout_helpers.py). The test logs the layout of every
   Linear GEMM both forwards run and replays each block Linear at both; on a
   CPU where the bits differ it holds the operands and the latent within
   float rounding, and a masked prompt's latent within 1e-5 where it holds
   1e-6 on any other CPU
   (tests/test_ideogram4_stock_equivalence.py). On GB10 the block
   Linears still run on half the rows (2190 of 4379 at the template) and the
   head-split flash call runs at head dimension 256, and the measured latents
   show neither changes a bit at those shapes.

   Performance cost (not timed), pure Ulysses with an odd packed total. Per block per
   model call: a row selection of q, k and v, a zero-filled output and a
   scatter, about 100 MB of extra writes per block at the template's 4380 by
   9 by 256 bf16 rows. The query and key sides share one keep index from the
   per-layout cache, so the block waits on no device read. The all-to-all
   count is unchanged. Over the template's 34 blocks that is about 3.4 GB per
   conditional call, and a render makes 20 conditional calls; its
   unconditional calls are even at 1024 and pay nothing. Neither this path
   nor the forward of xfuser 0.7.0 or 0.8.0 itself passes `use_sync`
   to the all-to-all. Time a warm template render before and after on
   hardware.

   **Krea2 joint order and text rows.** Krea2 shards text and image apart and
   each rank joins `[text, image]` for its single-stream blocks, so Ulysses
   gathers `[text0, image0, text1, image1]` while stock attends all text then
   all image. Under pure Ulysses the joint blocks pass the same
   `RankMajorJointOrder`, so the kernel sees stock key order, and the descriptor
   remaps the pad rows Krea2 already drops. On a shard the text path
   (`txtfusion`: two layerwise blocks, the projector and two refiner blocks;
   then `txtmlp`) would run its Linears and norms on half the text rows. The
   conditioning is replicated on every rank, so under pure Ulysses each rank
   runs stock's text path on all rows, with native attention in the refiner as
   stock has, and shards only its output. Nothing is wrapped, so the
   fp8_scaled and int8 checkpoints, whose Linears load through
   `mixed_precision_ops` and fall outside the `chroma_text` selection, take the
   same path as bf16: unlike Chroma and Qwen-Image, their text Linears see all
   text rows under pure Ulysses. Ring and hybrid keep the shard-first text
   path with refiner USP attention and the rank-major joint order, and still
   name their drop rows, so a padded render there meets the ring pad refusal.

   Hardware results: on TORCH_FLASH under pure Ulysses every
   gate matched its dp2 reference exactly: RAW BF16 at 1536 and 1448
   with odd and even text and image streams, a 440-row prompt, and batch-2
   calls with and without a text pad, and the shipped template on RAW BF16,
   RAW INT8 ConvRot and Turbo FP8-scaled
   ([VALIDATION.md](VALIDATION.md#ulysses-exactness-2026-10-06)). Before the
   treatments the template read 1-step NRMS 0.015695 on INT8 and 0.034555 on
   FP8, and an odd-text BF16 gate 0.009848. Auto takes the SAGE route (row 11)
   for FP8 from 1.2 MP only where cfg2 on row 15 does not apply: above 2.36 MP,
   or at CFG 1 with no CFG++ sampler keeping the unconditional pass. Campaign K
   read that route on Turbo FP8 at 1152 to 1536 square at 1-step NRMS 0.030 to
   0.058 against one GPU, and its full-schedule latents did not equal the
   reference ([VALIDATION.md](VALIDATION.md#campaign-k-cfg2)).
   `tests/test_krea2_comfy_exactness.py` builds comfy's own `SingleStreamDiT`
   and shows that every joint and text attention and every text Linear gets
   stock's operands, and that each rank's output equals stock's, on any CPU:
   its Linears run without the CPU's GEMM, which on some x86 processors rounds
   a row differently at another row count.
   The joint blocks' Linears still run on local rows (4665 of 9329 per rank for
   the shipped 1536 canvas and 113-token prompt), and the measured latents show
   they keep stock's bits at those row counts. Under pure Ulysses the final layer
   runs on every text and image row, gathered without pads, as in stock; on ring
   and hybrid it runs on local rows.

   Performance cost (not timed), pure Ulysses only. Per joint block per model call, the
   order treatment copies q, k, v and the output once each, with its
   permutation and inverse from the per-layout cache, and every joint call
   takes the full-axis path even with no pad row. A padded call reads nothing
   back from the device. With `compile_dit` on, the full-axis call is compiler-disabled, so
   every joint attention breaks the compiled block there, padded or not. The text
   path costs each rank the whole text compute once per call instead of half,
   adds no gather, and drops the refiner's eight all-to-alls and their pad
   selections. Its Linears do about 4.6 GFLOP per text token per call (two
   layerwise blocks over 12 layer rows, two refiner blocks and `txtmlp`), and
   each rank does about 2.3 GFLOP more per text token than on a shard,
   so the cost grows with prompt length: about 0.26 TFLOP per call for the
   113-token prompt and 1.0 TFLOP for a 440-token one. The shipped 1536 graph
   makes 16 model calls per render (8 steps; its 113-token prompt and 5-token
   negative cannot batch), so 28 blocks give 448 joint reorders per rank.
   Before the final layer each rank gathers both streams at the model's width,
   where ring and hybrid gather only its narrow image output after it.
   Time a warm render at the 113-token and 440-token prompts, before and
   after, on hardware.

   **Hunyuan joint order, pad rows and text rows.** HunyuanImage 2.1 and
   HunyuanVideo 1.5 share one forward. Its double blocks join `[text, image]`
   from each stream's shard, so the all-to-all gathers `[text0, image0, text1,
   image1]` while stock attends `[all text, all image]`. Under pure Ulysses the
   double loop passes `RankMajorJointOrder`, as Chroma and Qwen-Image do, so the
   kernel sees stock key order. The text stream is everything that joins it
   before the shard: Qwen rows, byt5 glyph rows and Video 1.5's vision rows; the
   image stream counts reference rows. A render with no text rows names no
   order, since its gathered order is already stock's. The single loop shards
   one joined stream in contiguous chunks, which gather in stock order, so it
   takes options without the descriptor. Those are a copy of the double-loop
   options, as stock carries one dict through both loops. On every topology
   each loop also names its own pad rows as `drop_rows`: the double loop the
   pads of the text and image streams, the single loop the tail pad of the
   joined stream. Qwen text has no length floor, so about half of all prompts
   pad; the shipped image template's prompt is 169 text rows (149 Qwen and 20
   byt5, counted with comfy's tokenizer), which pads both loops
   at 2048 by 2048. Ring and hybrid topologies keep their existing order and
   refuse a padded render (class K), since they cannot drop the named rows. A
   shard also runs the four
   text-stream Linears of each double block (`txt_attn.qkv`, `txt_attn.proj`,
   `txt_mlp[0]` and `txt_mlp[2]`) on half the text rows, and a BLAS may pick
   another kernel for another row count. Under pure Ulysses each gathers the
   text rows, runs on all of them in stock's layout, and re-shards (the helper in `chroma_text.py`,
   with Hunyuan's own selector). `txt_attn.proj` gets stock's joint batch
   stride, which counts reference rows. Only `torch.nn.Linear` modules are
   wrapped, so the plain fp8 file and bf16 weights are covered and checkpoints
   with quantization metadata are not. A block replaced through
   `patches_replace["dit"]` is wrapped too.

   Hardware results: under pure Ulysses every gate matched
   its dp2 reference exactly: the FP8 HunyuanImage 2.1 file at 2048
   and 2080 with 52, 169 and 172 text rows, with the prompt as negative and
   with an empty one, and the FP16 720p HunyuanVideo 1.5 file at 1280x720,
   121 frames and 77 text rows
   ([VALIDATION.md](VALIDATION.md#ulysses-exactness-2026-10-06)). Before the treatments the 2048
   template shape read 1-step NRMS 0.013841 and the Video gate 0.055786. The
   refiner and SR checkpoints have not been measured. The tests
   pin the key set, key order, pad rows and text Linear layout against stock's,
   but they run no CUDA kernel. One of them builds comfy's own `HunyuanVideo`
   at toy sizes in both layouts and checks, against stock's own forward, every
   kernel's queries, keys and values, every text Linear's rows and strides, and
   the exact output. That holds only on a CPU whose GEMM gives a row the
   same bits at a shard's row count as at the full one, so each case checks
   its own row counts first and skips where they differ. The ordinary CI job
   has no ComfyUI and skips the file; the comfy-canary job runs it. The
   hardware rows measure the three treatments together, at Hunyuan's widths
   (3584 and MLP 14336 for HunyuanImage 2.1, 2048 and MLP 8192 for
   HunyuanVideo 1.5), so they do not show which one each shape needs. The
   image-stream Linears (`img_attn.qkv`, `img_attn.proj` and both `img_mlp`
   projections) and the single blocks' `linear1` and `linear2` still run on
   half the rows, and the measured latents show they keep stock's bits at
   those row counts.

   Performance cost (not timed), pure Ulysses only. HunyuanImage 2.1 has 20
   double and 40
   single blocks. Per double block per model call: four text `all_gather`
   calls, each with a contiguous copy and a re-shard copy, plus a joint-stride
   buffer for `txt_attn.proj`; the four text GEMMs run on every text row on
   both ranks; the order treatment takes its permutation and inverse from the
   per-layout cache and indexes q, k, v and the output once each. A padded
   stream adds, in each block of the loop it pads, a row selection of q, k
   and v, a zero-filled output and a scatter; neither the keep index nor the
   order remap reads the device. The template's canvas and prompt pad both
   loops. Time a warm 2048 render before and after on hardware. The
   HunyuanVideo 1.5 720p checkpoint has 54 double blocks and no single
   blocks. Its template's prompt is 77 text rows (counted with comfy's
   tokenizer) and its empty negative 6, so only the cond call's text stream
   pads.

   **Boogu joint order, pad rows and instruct rows.** Boogu shards five
   streams. The noise and reference refiners each shard their own stream, the
   double blocks shard the instruct stream and the `[reference, noise]` image
   stream apart, and the single blocks re-shard the joined `[instruct,
   reference, noise]` stream; the caption refiner stays replicated. Each
   double block makes two attention calls on one `transformer_options`: the
   joint `[instruct, image]` attention, which Ulysses gathers rank-major as it
   does Qwen-Image's, and the image self-attention, which it gathers in stock
   order. The double loop's override picks each call's options by its local
   query length (`adapters/boogu_ulysses.py`): the joint call gets both
   streams' pad rows, and under pure Ulysses a `RankMajorJointOrder`, and the
   image call gets the image stream's pad rows alone. The pad rows are named on
   every topology, so ring and hybrid refuse a padded render (class K). A joint pad coordinate can
   fall inside the image axis, where it would drop a real image row, so the
   two calls never share a set. The noise, reference and single loops name
   their own tail pad rows. The seven instruct Linears of each double block
   (`instruct_to_q`, `instruct_to_k`, `instruct_to_v`, `instruct_out` with
   stock's joint batch stride, and the three `instruct_feed_forward` Linears)
   run on every instruct row through the helper in `chroma_text.py`. The
   selection takes `torch.nn.Linear` and comfy's mixed-precision Linear with
   an fp8 layout, which the shipped fp8_scaled checkpoint loads through.
   ComfyUI quantizes that layer's input against the checkpoint's
   `input_scale`, or 1.0 when there is none as in that file, so a full-row
   call quantizes every row as stock does; layouts that scale from the input
   itself, NVFP4 and MXFP8 among them, keep the shard
   (tests/test_boogu_quant_projections.py).
   Ring and hybrid get none of this: they keep rank-major order, and a padded
   render there refuses (class K) unless the `ring_pad` waiver is granted.

   Hardware results: with the fp8 instruct Linears selected,
   every uly2 gate of the shipped fp8_scaled file matched its
   dp2 reference exactly at 1024 and 1040, odd and even streams, empty and long
   prompts; before that step six of the seven gates read 0.0116 to 0.0177 and
   the seventh was identical (2026-10-06,
   [VALIDATION.md](VALIDATION.md#ulysses-exactness-2026-10-06)). The shipped template's one-step render on the sweep route
   matched one GPU exactly on the same build. ComfyUI's own
   `BooguTransformer2DModel` at toy size in float32 runs two ranks equal to
   its stock forward, over odd and even row counts in every
   sharded stream, with and without reference latents, at batch 1 and 2
   (tests/test_boogu_comfy_exactness.py): exactly on a CPU whose GEMM gives a
   row the same bits at each layout the two forwards run a Linear at, and
   within float rounding on one that does not. The test logs the layout
   (shape and strides) of every Linear GEMM both forwards run, replays each
   Linear at stock's layout and at the rank's, and loosens only the
   comparisons behind a Linear whose bits differ on that host. The layouts
   matter because ComfyUI's double block slices the joint attention output
   into its instruct and image rows and runs a Linear on each slice, in stock
   and on a rank alike, so at batch 2 both run the image rows' Linear as one
   GEMM per batch item, stock at all the image rows and a rank at its share,
   where a probe of dense rows would try one GEMM over every row. Only at the
   test's smallest grid, where a rank's image share is one row, does a rank's
   slice fold into one GEMM while stock's does not; no render has that shape.
   The ranks' exchange itself hands a rank dense rows, in the library and in
   the tests' stand-ins (tests/test_gemm_layout_helpers.py). The kernel there
   is comfy's SDPA on
   both sides, so the test proves operands and order, not a GPU kernel. Two
   things stay untreated: the image-stream, `to_out.0` and single-block
   Linears run on half the rows, and the sharded kernel attends K and V
   expanded to 28 heads where stock passes 7 with `enable_gqa`. The latents
   show neither changes a bit at the measured shapes.

   Performance cost (not timed), pure Ulysses only. The template renders 25 steps at cfg
   4.0 as two model calls a step, because the 109-row cond and the 66-row
   uncond never batch, and each call runs 8 double, 32 single and 2 + 2
   refiner blocks. In every call each double block's joint attention takes the
   full-axis path, copies q, k, v and the output once each for the order, and
   reads the permutation and its inverse from the per-layout cache, which
   `restore` reuses. Every padded call selects the real rows of q, k and v,
   fills a zeroed output and scatters into it, and reads nothing back from
   the device. At 1024 the cond call pads the instruct stream, so each double
   block's joint call and each of the 32 single blocks over the 4205-row
   stream pay that; the uncond call pads nothing. At 1040 the template prompt
   pads both double streams, so each joint call, each image self-attention
   and each noise refiner block pay it, and the 4334-row single stream pads
   nothing. For
   selected Linears, including the shipped fp8_scaled checkpoint, the instruct
   wrapper adds seven `all_gather` calls per double block and runs those GEMMs
   on every row on both ranks. Three gathers duplicate earlier work because
   `instruct_to_q`, `instruct_to_k` and `instruct_to_v` read one tensor and
   `linear_1` and `linear_3` another, so a per-block gather cache in a new
   helper would cut them to four. At batch 1 neither `.contiguous()` call in
   the helper copies; `instruct_out` still copies into its joint-stride
   buffer, and an odd instruct stream adds a pad copy to each re-shard. Time a
   warm template render before and after on hardware.

   **Ernie-Image pad row and q/k branch.** Ernie shards one joint `[image,
   text]` stream as one chunk, so Ulysses' head all-to-all already hands the
   kernel stock's key order and the forward names no order. An odd joint
   length takes one zero pad row, and after modulation that row is a real key.
   At 1024 square the 4096 image rows plus the one-token empty negative make
   4097, so the template's uncond call meets it in all 36 blocks. Stock's
   block calls attention with no options, so under pure Ulysses the forward
   computes `padded_row_indices` for the joint stream before the layer loop
   and the bound attention passes it as `drop_rows`; an even length names no
   row and keeps xfuser's own call. Under pure Ulysses the bound attention
   also builds q and k on stock's own branch. At inference stock hands the
   cast norm weights to comfy-kitchen's fused `rms_rope_split_half`, while the
   unfused body runs RMSNorm then `apply_rope_split_half`, stock's training
   branch, and the fused kernel's own reduction can round differently on
   CUDA. The sharded rotary tensor is made contiguous there, as stock's is,
   and so are the token shard before the first block and the gathered rows
   before the final norm: at batch 2 the shard's chunk and an odd stream's trim
   are strided views where stock's norms read contiguous rows. On CPU the
   strided reads give the same bits; on CUDA nothing has measured them. Ring
   and hybrid keep the unfused branch and the strided views, and a padded
   render there refuses class K, since they cannot drop the named pad row. No Linear is wrapped: every block Linear runs
   on the joint shard, and none reads a short text stream.

   Hardware results: under pure Ulysses the BF16 file matched
   its dp2 reference exactly at 1024 and 1040 for the conditional
   call alone, the template pair and an equal-length pair in one batch-2 call,
   and under `uly2+fsdp` at 1024; the 1040 conditional call
   read 1-step NRMS 0.015621 before the treatments
   ([VALIDATION.md](VALIDATION.md#ulysses-exactness-2026-10-06)). A real-model test builds
   comfy's `ErnieImageModel` at toy size, shows every kernel gets stock's q, k
   and v and the output matches stock with max abs difference 0.0 on an
   aarch64 CPU, and shows each rank makes stock's fused call. The comfy canary
   runs it against comfy master on x86, where a value fed by a GEMM only has
   to agree to float32 rounding. On CPU the fused and unfused kernels agree
   exactly, so the CUDA rounding difference is inferred, not shown. The
   seven block Linears (`to_q`, `to_k`, `to_v`, `to_out.0`, `gate_proj`,
   `up_proj`, `linear_fc2`) run at 2049 to 2118 rows against stock's 4097 to
   4236 at widths 4096 and 12288, and the measured latents show they keep
   stock's bits there. The hardware rows measure all three treatments together
   and do not isolate which each shape needs.

   Performance cost (not timed), pure Ulysses only. An even joint stream
   adds nothing per
   block. An odd one adds, per block per call, a row selection of q, k and v,
   a zero-filled output and a scatter; its keep index comes from the
   per-layout cache and reads nothing back from the device. The fused branch
   runs one kernel where the unfused one ran three. The rotary and
   token-shard copies happen once per forward and the final-norm copy once
   per odd forward, all at batch 2 only.

   **Mage Flow joint order, pad rows and text rows.** Mage Flow runs
   Qwen-Image's double block, so the same three departures apply. Under pure
   Ulysses the forward passes `RankMajorJointOrder` and both streams'
   `padded_row_indices`, so the kernel sees stock's keys in stock's order with
   no pad row, and the image stream counts reference rows. Like Qwen-Image,
   Mage names its drop rows on every topology, so a ring or hybrid render that
   pads meets the ring pad refusal. Each double block's `add_q_proj`,
   `add_k_proj`, `add_v_proj`, `to_add_out` and both `txt_mlp` projections,
   the six Linears Qwen-Image wraps, gather the text rows, run on all of them
   in stock's layout, and re-shard through the helper in `chroma_text.py`;
   `to_add_out` gets stock's joint batch stride. The three `add_*`
   projections take one input, so the forward hands the helper a gather that
   gathers it once. Every text Linear with unquantized weights is wrapped:
   bf16, fp16 and plain fp8 weights, and the dense layers inside a quantized
   file, which comfy loads through its mixed-precision Linear with no
   `layout_type` (the BF16 `to_add_out` of the MXFP8 and NVFP4 native-view
   files, the BF16 layers of FP8 mixed and mixed NVFP4). A Linear with a
   quantized `layout_type` keeps its shard; for NVFP4 the row scope in
   `mage_nvfp4_scale.py` keeps pad rows out of its activation scale. A block
   replaced through `patches_replace["dit"]` is wrapped too. The image-stream
   Linears stay sharded.

   Hardware results for T2I: under pure Ulysses every gate
   matched its dp2 reference exactly: the BF16 file at 1024 and 1040
   with 27 and 28 text rows, an equal-length pair, a long prompt, batch 2,
   `uly2+fsdp` and a plain FP8 weight cast, and the Turbo INT8 ConvRot file
   at 1024; the BF16 1040 gate read 1-step NRMS 0.049301
   before the treatments ([VALIDATION.md](VALIDATION.md#ulysses-exactness-2026-10-06)). At 1024 the MXFP8 native-view and FP8 mixed files
   read 0.081165 and 0.028193 while their unquantized text Linears stayed
   sharded, and identical once those layers also ran on all text rows;
   the NVFP4 native-view and mixed NVFP4 files read identical both ways.
   A real-ComfyUI test runs the stock model and the two-rank forward and
   finds the kernel operands, the wrapped Linear operands and the output
   equal to stock's, on any CPU, with Linears as in Krea2's test above. On the
   GPU the image GEMMs at half rows keep stock's bits at the
   measured canvases; Edit graphs with reference latents have not been measured.

   Performance cost (not timed), pure Ulysses only. Per block per model call: four text
   `all_gather` calls (one for the `add_*` input, one for `to_add_out` and
   one for each `txt_mlp` projection, the `net[2]` input four times wider),
   six text GEMMs on every text row, and the joint-stride fill for
   `to_add_out`. Each gather takes up to one contiguous copy, and each GEMM
   output up to one pad copy and one re-shard copy; none of these copies
   happens at batch 1 with no text pad row. A quantized file does this work
   only for its unquantized text Linears. A render runs 12 blocks per model
   call and two calls per step when the two prompts differ in length, as the
   shipped T2I pair does.

   **FLUX.3 Klein two-phase shard, spans and early streams.** FLUX.3 runs
   five image blocks over the image rows, then 28 single blocks over the
   joint `[image, references, text]` stream, and modulates by span: each span
   is a `(start, end, modulation)` row range, the first modulates every row
   and each later one redoes its own rows. The sharded forward replaces
   `Flux3._forward` and calls stock's method for every computation of the
   prelude (the time, image, id and rope embeddings), so only the
   orchestration is the pack's. The image phase shards the image rows in
   contiguous chunks and gathers them after the five blocks; the joint phase
   rebuilds the stream and shards it again in contiguous chunks. Ulysses' head
   all-to-all then hands the kernel stock's key order with the pads at the
   tail, so no order descriptor is needed (the Ideogram4 and Boogu shapes).
   Each rank clips stock's spans to its own rows: the first span is kept
   even when it covers no local row, because the block reads its modulation
   for every row, and a later span with no local row is dropped rather than
   handed to comfy-kitchen's fused `adaln` as an empty launch. Up to
   comfy-kitchen 0.2.41 that norm picks its CUDA kernel by a call's kernel rows (batch times rows),
   so a rank's piece of a span normalized in a call sized to the piece can
   round differently from stock's call for the whole span. Each of the 33
   sharded blocks therefore gets a per-instance `forward`
   (`adapters/flux3_adaln_parity.py`) that runs stock's own `Block.forward`
   code with its `modulated_norm` global resolved to a wrapper: each call is
   filled with zero rows to stock's row count for its span (the whole stream
   for the first call, the stock span for each later one), runs once, and
   keeps the rank's rows. The op is row-local, so those rows are stock's bits
   whatever row count comfy-kitchen branches on. The class, its module and
   the early blocks are untouched. A stock block that stops reading that global
   is a block ComfyUI changed, and nobody has measured its sharded math, so a
   sharded render refuses class P at inject before any block binds, as
   MOSS-Image refuses a tree it does not recognize; the CPU exactness test
   names the change in CI. Every shard
   chunk is made contiguous, since the block writes its gated residual in
   place and stock's kernels read contiguous rows. Ids shard with the same pad
   and chunk as their tokens and embed locally through stock's `rope`. The
   final layer runs on the gathered joint stream's image rows, stock's call on
   stock's rows.

   Pad rows are named as `drop_rows` on every topology. A pad row takes the
   first span's shift, so it is a nonzero key after the first `adaln`; under
   pure Ulysses the full-axis call drops it, and a padded ring or hybrid
   render refuses once, before the first block, through the generic
   `assert_ulysses_only_padding`, whose `uly*` or `single` remedy FLUX.3 can
   run. ComfyUI pads the text stream to a multiple of 80 tokens with real
   tokens the model attends, so text never makes a stream odd at an even
   degree. An odd image grid pads the image phase, and at world 2 the joint
   phase pads when the joint total is odd: a text-to-image render on an odd
   grid, or an edit whose second or later references make the total odd. One
   reference doubles the image rows, so a one-reference edit pads only its
   image phase. An edit takes its grid from the first reference, so a 4:3
   source pads where a square one does not.

   The five text blocks and five reference blocks stay in stock's
   `preprocess_conds`, replicated on every rank: the text stream is short, and
   sharding it would add all-to-alls and run its Linears at half rows. ComfyUI
   calls those blocks without options, so under sequence parallelism the
   adapter binds each to comfy's default attention (the stock sites above);
   the INT8 files pin none of them. On every load `prepare_base_model` binds
   `Flux3.extra_conds` to run stock's method under `torch.inference_mode()`,
   as stock ComfyUI does when it executes a prompt.
   A Worker samples on its own thread, where inference mode is off, so without
   the bind the base model would rerun its early blocks on every step at the
   call's batch. Stock's own predicate still decides the branch: the base
   model computes its text and reference states once per conditioning, and
   the step-distilled flow map, whose early modulation depends on each step's
   target sigma, keeps stock's per-step path, as does any model with
   conditioning hooks. The bind clones every inference tensor it returns, so
   no later in-place write meets one. It reads the class function, so a
   repeat bind replaces rather than stacks, and it sits on the shared
   `BaseModel` instance, so LoRA clones and the baked hot-swap arm keep it;
   the worker installs it before any sample's first `extra_conds`. It caches
   nothing stock does not: no denoising state is reused across steps. On the
   step-distilled model every rank reads the whole sampler schedule from
   `transformer_options["sample_sigmas"]`, and a call without it refuses
   class P before the first block, where stock would raise `KeyError`. A
   Ulysses degree that does not divide the 24 heads refuses class P at
   injection. FSDP wraps the single blocks and `content_mode_blocks.image`
   per block and keeps the early streams whole through the class-scoped
   census (below).

   Hardware results (2026-10-15 and 2026-10-16): uly2 one-step latents
   equaled stock ComfyUI on one GPU at 1024 and 1536 square and on the odd
   1040 and 1552 grids, for both checkpoints. The five image blocks and the
   28 single blocks still run their Linears on a shard's rows, and the
   measured latents show they keep stock's bits at those row counts for text
   to image. One-reference edits read one-step NRMS 0.019 to 0.055 against
   stock, under the floor but not identical, while the two-reference edit,
   which pads both phases, was identical. A probe on 2026-10-16 traced the
   edits, and uly2 text to image at 704 square and below, to the fused
   `adaln` kernel switch above. With the parity route the five edit legs of
   2026-10-16 matched stock, and text to image at 512 and 704 square matched
   one GPU; those edit legs ran BF16 at one step, and an NVFP4 edit matched one
   GPU on 2026-12-27 ([VALIDATION](VALIDATION.md#evidence-flux-3-klein)). On the CPU,
   `tests/test_flux3_comfy_exactness.py` builds ComfyUI's own `Flux3` at toy
   size in float32 and shows every kernel call of the two-rank forward
   receiving stock's q, k and v for its heads in stock order with no pad row,
   and the output equal to stock's: an even grid, an odd grid that pads both
   phases, one and two references, batch 2, the flow map and the fused q, k
   and v layout the INT8 files use. That proves operands and order, not a GPU
   kernel.

   Performance cost, sequence parallelism only. Per model call:
   four all-to-alls in each of the five image blocks, one all-gather of the
   image rows (about 25 MB at 1 MP in bf16) and one final all-gather of the
   joint stream, beside the 28 times four joint all-to-alls every Ulysses
   family pays; a padded phase adds a row selection and a scatter per block.
   The fused-norm parity route gives each rank stock's full `adaln` work, the
   first call of every block over the whole stream: op-level timings put it
   at 1 to 31 ms per model call, about 2 to 4 percent of a measured uly2 step
   at 1024 square, pending the hardware walls.
   Every rank runs the replicated prelude whole. The step-distilled edit also
   runs the five reference blocks every step on every rank, about 14 percent
   of each rank's work with one 1 MP reference; the base model computes them
   once per conditioning. By block rows, an estimate and not a timing, uly2
   leaves each rank half of one GPU's work for text to image and the base edit
   and about 54 percent for the step-distilled edit. Measured on 2026-10-15 and
   2026-10-16, with the first Spark capped at 2100 MHz, uly2 sampler walls ran
   1.33x to 1.57x faster than one GPU on the base model, 1.41x to 1.55x on the
   step-distilled model and 1.50x on the step-distilled edit
   ([BENCHMARKS](BENCHMARKS.md#flux3-klein-one-gpu-uly2-and-cfg2-2026-10-15-to-2026-10-16-head-capped)).

   **MOSS-Image single stream, shared modulation and text embedder.**
   MOSS-Image runs 42 identical blocks over one joint `[image, text]` stream,
   the image rows first. One modulation per model call comes from the
   timestep: `shared_block_modulation` gives six chunks that every block reads
   for every row, and `video_head_modulation` gives the head's pair. The final
   RMSNorm, modulation and linear run on the image rows only. There are no
   spans, so FLUX.3's span clipping does not apply: every rank's block call
   reads the same `(B, 1, dim)` vectors. The sharded forward replaces
   `MOSSImage._forward` and calls stock's methods for the whole prelude, on
   stock's rows on every rank: the rotary table for all N rows, the time
   embedding, both modulations, the image embedding and the text embedder,
   whose two blocks run whole on the last T rows of the table, as stock runs
   them. The text stream is short, and sharding it would add all-to-alls.
   Under sequence parallelism those two blocks are a stock attention site
   (above), and the INT8 files pin neither of them.

   The joint stream and its rotary table then shard together, one contiguous
   window per rank (`adapters/moss_image_seams.py`), so Ulysses' head
   all-to-all hands the kernel stock's key order with the pads at the tail and
   no order descriptor is needed. Each block runs stock's own `Block.forward`
   code on its window, and the head runs after the gather, stock's call on
   stock's rows. MOSS-Image calls comfy-kitchen's fused `rms_adaln` twice per
   block and its fused q and k norm and RoPE, `rms_rope_split_half`, once in
   every block. Each block gets a per-instance `forward` that runs stock's code
   with `modulate`, the global it reaches the norm by, sent through FLUX.3's
   `at_stock_rows` (`adapters/flux3_adaln_parity.py`). It is stock's own function,
   which with no reference split makes one norm call with the block's scale and
   shift. The block's `residual`, which makes the gated-residual
   call, is row-local and not routed. Both norm calls are filled with zero
   rows to the stream's N rows, the rank's window at the front, run once, and
   keep the rank's rows, so each launch is stock's launch whatever row count
   comfy-kitchen branches on. The q and k call is not routed: on 2026-10-20,
   with comfy-kitchen 0.2.39, it returned stock's bits on every window with no
   fill ([VALIDATION](VALIDATION.md#evidence-moss-image-sft)). A fused-norm
   call stock's block does not make, another call count or a missing norm
   global refuses class P, and canary seam 43 names the change. The kept
   rows go on with a fresh tensor's strides, as stock's norm output does
   (`adapters/int8_linear_layout.py`): outside inference mode, where a
   Worker samples, ComfyUI picks a quantized linear's route by its input's
   strides, and rows that kept the filled call's stride sent `qkv` and
   `ffn_up_gate` on an INT8 file down a route that dequantizes the weight
   and skips activation quantization. On 2026-10-21 that read one-step NRMS
   0.027 to 0.036 against a pin-stripped one-GPU render; with fresh strides
   INT8 uly2 was bit-identical to it, and the INT8 linears run comfy-kitchen's
   INT8 GEMM as stock's do.

   An odd joint total pads at world 2, from an odd image grid or from a
   prompt length that makes N = HW + T odd. A pad row takes the shared shift,
   so it is a nonzero key after the first norm; pad rows are named as
   `drop_rows` on every topology, and a padded ring or hybrid render refuses
   class K once, before the first block, through FLUX.3's
   `refuse_padded_ring`. Under sequence parallelism the loop sets
   `block_index`, `total_blocks` and `block_type="single"` as stock does and
   honors a `patches_replace["dit"][("single_block", i)]` replacement only
   when it is exact on a window: an identity function, read from its
   bytecode, which is what ComfyUI's Skip Layer Guidance installs, or a
   callable marked `sequence_shard_local`. Any other replacement refuses
   class P before any compute, and so does a marked one that hands the block
   other rows than the rank's window or its rotary rows. The adapter declares
   `sp_honours_block_replace = True`, the attribute the Skip Layer Guidance
   carrier reads before it admits a skip under sequence parallelism
   ([TROUBLESHOOTING #126](TROUBLESHOOTING.md#126-skip-layer-guidance-dgx-monarch-refuses-on-cfg2-on-a-sequence-parallel-family-that-does-not-apply-block-replacement-or-with-a-two-checkpoint-guider)).
   The prefetch queue mirrors stock's, with its block-scope pops, and the
   malloc graph stock opens around its block loop is not opened, as in
   FLUX.3's sharded forward.

   Injection checks the live tree against stock's MOSS-Image on every path,
   the forced `family_adapter` path included, and refuses class P where it
   differs, as `matches()` refuses a `MOSSImage` subclass. It reads the
   signature of the loaded class's `rope` once and takes one form,
   `(h, w, text_len, device, transformer_options, ref_shapes, f_offset)`,
   called as stock calls it with no reference: an
   empty shape list and offset 0. Any other form refuses class P. A Ulysses degree that
   does not divide the 24 heads refuses class P at injection. Under sequence
   parallelism a latent wider than the checkpoint's, which only a color or
   depth control adapter feeds, refuses class P
   ([TROUBLESHOOTING #127](TROUBLESHOOTING.md#127-a-lora-that-changes-a-weights-shape-refuses-before-any-bake)),
   and so does a forward in which a block attended outside the sharded
   override. The sharded forward keeps FLUX.3's attention-hook and keyword
   guards. Since 60aade0bb `_forward` takes the reference images of edit
   LoRAs as three parameters of its own; the sharded forward names them, and
   non-empty reference latents or cached reference keys and values refuse
   class P on every rank before any exchange, as the driver refuses them on
   every topology but one GPU before dispatch
   ([TROUBLESHOOTING #130](TROUBLESHOOTING.md#130-a-moss-image-render-with-reference-images-refuses-on-every-topology-but-one-gpu)).
   Since 9fe7ef764 the sharded forward also names `context_attention_bias`,
   the logit bias on the text keys that the edit node's `image_strength` sets,
   which the sharded kernel cannot add: an effective bias refuses class P at
   the same point, as the driver refuses it under sequence parallelism before
   dispatch, and an all-zero one, which adds nothing in stock, runs without it
   ([TROUBLESHOOTING #135](TROUBLESHOOTING.md#135-a-moss-image-edit-with-an-image-strength-other-than-10-refuses-under-sequence-parallelism)).
   Before sampling, every Worker rank also reads both prompts of the whole
   request and refuses an effective bias under sequence parallelism, so
   uly2+cfg2 refuses on every rank alike when the driver cannot read the header.
   A block called with no row count, as stock's `preprocess_refs` calls each
   block, runs stock's own code with its reference arguments.
   single, cfg2 and dp2 bind no forward and run stock's. On every load
   `prepare_base_model` binds `MOSSImage.extra_conds` to run stock's method
   under `torch.inference_mode()`, as FLUX.3's does (its paragraph above).
   Stock computes the references' keys and values once per conditioning
   through `preprocess_refs` only in inference mode, with no hooks and a
   method other than `index` or `index_timestep_zero`; otherwise its forward
   recomputes them on every model call. Without the bind a one-GPU edit took
   that path on a Worker: on 2026-10-22 it matched stock's latent at 1.46
   times stock's time a step. Stock's predicate still picks the branch, the
   keys and values are stock's own, and every inference tensor in the output
   is cloned. Off one GPU, a Worker whose process group holds more than one
   rank, the bind refuses reference images class P before stock's method
   runs, so no rank runs a block over references its render refuses, and a
   driver that cannot read the header still refuses on cfg2 and dp2, with
   or without FSDP, where no sharded forward binds. The adapter declares
   `cfg_cond_padding = "none"`: every image row's rotary position depends on
   the prompt length and the joint attention has no padding mask, so no driver
   pad is exact, and a prompt pair of different lengths dispatches one
   condition per rank.
   On uly2, ring and cfg2 only BF16 and INT8 ConvRot run
   (`sp_validated_quants`); NVFP4 would reduce its shared activation scale
   over a rank's pad rows. FSDP needs no table row: `layers` is a standard
   block list, so the 42 blocks wrap one by one and the text embedder and
   every other module fall in the root group, and with no reference image
   `extra_conds` runs no diffusion-model module. Since 60aade0bb it runs
   `preprocess_refs`, every block, for reference images, and the bind
   refuses reference images off one GPU before that call, so the family's
   one outside-forward row is in the refused-call table, which replicates
   nothing. The block list is
   not named `blocks`, so `compile_dit` compiles nothing for this family and
   keeps requested slab residency.

   Hardware results (2026-10-21): uly2 one-step latents equaled stock
   ComfyUI on one GPU from 512 to 2048 square, on both joint parities where
   both ran, on the odd 1040 grid and at batch 2, for SFT, Base and Kromoss
   where each ran, and full 50-step renders equaled one GPU from 1024 to 2048
   square with the skip on, and at 1024 with it off. The 42 sharded blocks
   run their Linears on a window's rows, and the measured latents show they
   keep stock's bits at those row counts. INT8 ConvRot on uly2 equaled a
   one-GPU render of the pin-stripped copy after the stride fix above. ring2
   misses one GPU's bits with or without a pad, so it is measured, never
   granted: without a LoRA it read one-step NRMS 0.023 to 0.026 against
   stock on an even joint stream, which needs no pad, and 0.0025 to 0.031
   against one GPU on padded streams under the waiver, where the ring also
   attends the pad ([VALIDATION](VALIDATION.md#evidence-moss-image-sft)).
   On the CPU,
   `tests/test_moss_image_comfy_exactness.py` builds ComfyUI's own
   `MOSSImage` at toy size in float32 and shows every kernel call of the
   two-rank forward receiving stock's q, k and v for its heads in stock order
   with no pad row, and the output equal to stock's: an even stream, odd
   streams cut inside the image rows and inside the text rows, four ranks
   with a rank of pads only, batch 2, fused and separate q, k and v, both
   `rope` forms, ComfyUI's own Skip Layer Guidance skip and a marked
   row-local patch. That proves operands and order, not a GPU kernel; the
   kernel facts the route relies on are in the VALIDATION record.

   Performance cost, sequence parallelism only. Per model call: 42 times
   four joint all-to-alls and one final all-gather, the replicated prelude
   and text embedder on every rank, and the fused-norm route, which runs
   each block's two `rms_adaln` calls over all N rows on every rank. By
   block rows uly2 leaves each rank about half of one GPU's Linear and
   attention work. Measured on 2026-10-21 with the first Spark capped at
   2100 MHz, BF16 uly2 sampler walls ran 1.48x to 1.59x faster than one GPU
   from 1024 to 2048 square, and the 8-step Kromoss graph with its DMD2
   LoRA 1.51x ([BENCHMARKS](BENCHMARKS.md#moss-image-one-gpu-and-uly2-2026-10-21-to-2026-10-22-head-capped)).

   <a id="anima-frame-order"></a>
   **Anima frame order.** Anima shards its grid on the height, so with several
   frames each rank holds its picture rows of every frame, and Ulysses gathers
   the tokens rank by rank where stock attends frame by frame. Pure Ulysses
   puts them back in stock's order at its full-axis point
   (`adapters/usp_sequence_order.py`, `RankMajorFrameOrder`), because the flash
   kernel can round differently when the keys come in another order. One frame gathers in
   stock's order already. On two Sparks, on 2026-12-28, 9 frames at 1040 square read bytes
   equal to one GPU after one step ([VALIDATION](VALIDATION.md#evidence-anima)). Ring and
   hybrid keep the gathered order.

   **Anima text branch.** Stock `Anima.extra_conds` runs the Qwen3 rows
   through the `llm_adapter` and pads them to 512 rows once per
   conditioning, but only in inference mode. Outside it, the branch ComfyUI
   keeps for training, it hands the forward the raw rows with `t5xxl_ids`
   and `t5xxl_weights`, and the forward reruns the adapter and the pad on
   every model call. On every load `prepare_base_model` binds
   `Anima.extra_conds` to run stock's method under `torch.inference_mode()`,
   as FLUX.3's does (its paragraph above): stock's predicate picks the
   branch, and every inference tensor in the output is cloned. Without the
   bind the two branches batched differently. ComfyUI joins the prompt and
   the negative into one model call only at equal shapes, so a Worker ran a
   pair whose raw rows differ as two batch-1 calls a step, where stock, at
   512 rows on both sides, folds it into one batch-2 call. That is the
   cause of the one-step NRMS 0.028 the shipped graph's one-GPU
   Worker render read against stock on 2026-11-10: on 2026-11-11 the fixed
   Workers' one GPU matched stock exactly, with the first Spark capped
   at max 2100 MHz (reading 2067 to 2099 MHz under load) ([TROUBLESHOOTING #151](TROUBLESHOOTING.md#151-an-anima-render-on-the-workers-differs-from-stock-comfyui)).
   With the bind every topology folds as stock does: a pair of at most 512
   T5 ids makes one call on one GPU and takes the slice path on cfg2, whose
   two batch-1 calls are not that call, so `auto` never picks cfg2 for
   Anima. The `llm_adapter` stays replicated under FSDP, because
   `extra_conds` reaches it (`OUTSIDE_FORWARD_MODULE_ATTRS`). The
   `inference mode branches` seam in `tests/canary/comfy_seam_contracts.py`
   holds every place ComfyUI's source reads or sets inference mode, reads a
   tensor's inference flag, or reads grad mode, by file and function, alias
   and string forms included, and checks that each `model_base`
   branch has its adapter bind: on ComfyUI v0.45.0 and 8a98ecf58 those are
   `Flux3.extra_conds`, `Anima.extra_conds` and `MOSSImage.extra_conds`,
   and no other site changes a Worker's numbers.

   **LTX stock-row parity.** LTX shards each stream once, before the block
   loop, and runs stock's block code on the rank's rows. Two calls in an LTX
   block round a row by the call's row count: comfy-kitchen's fused
   `rms_adaln`, which takes its warp kernel at 1024 kernel rows or fewer up to 0.2.41, and
   the per-head gate projection `to_gate_logits`, a GEMM one column a head
   wide, which cuBLAS ran differently at every rank row count an op probe
   tried. While the sharded loop runs, `adapters/ltx_parity.py` launches both
   at the stream's stock row count. Each block gets a per-instance
   `forward`, and LTXAV's `_apply_text_cross_attention` one too, that runs
   stock's code with its `comfy` global read through an overlay whose
   `quant_ops.ck.rms_adaln` fills the call with zero rows to stock's count,
   the rank's rows at the front, as FLUX.3's `at_stock_rows` does; the text
   cross attention's `apply_cross_attention_adaln` names its stream by the
   attention it is handed. Each gate Linear gets a per-instance `forward` that
   sends its call through the same `at_stock_rows`, which keeps the op's own
   output width, one column a head. Outside the loop every bound call is
   stock's own. The patched self-attention pairs q and k through
   `apply_rotary_emb_qk` where stock does. At batch 2 a rank's shard of a
   stream is a strided view of the padded stream, and a padded attention's
   output a strided view too; LTXV's plain text cross attention and its
   ungated `to_out` would hand those straight to a Linear, and torch fuses the
   bias only for a contiguous input, so a strided one takes `matmul` and a
   separate bias add where stock's takes one `addmm`. The bound loop makes each
   shard contiguous and the patched attention returns a contiguous output,
   the layout stock's linears get. That costs one copy of the rank's stream a
   forward at batch 2, and a copy of the attention output only when a padded
   call returns it strided; at batch 1 both are no-ops. Where a stream pads,
   the rank's rows are copied out of the padded stream at any batch, so no rank
   holds a second copy of the whole stream through the loop. A stock block that
   stops reading those globals refuses a sharded render class P at inject
   before any block binds, a call of an unplanned row count refuses class P,
   and canary seam 51 names the change. A ComfyUI change the inject check
   cannot see, such as a gate computed without its module, runs those calls
   unfilled until canary seam 51 flags it. `tests/test_ltx_comfy_exactness.py`
   runs stock's toy LTXAV against two rank threads and checks every gate and
   norm call's rows and each rank's output.

   Hardware results: on 2026-11-07, before this route, LTX 2.3's one-step
   uly2 latents read NRMS 0.0116 to 0.0137 against one GPU at 1280x704x121,
   512x512x121 and 512x512x57. (Wan 2.1 read identical on the same build, which
   shows nothing: [one step of its sampler](VALIDATION.md#uni-pc-one-step)
   returns the starting noise.) An
   op probe at LTX 2.3's shapes the same day, on torch 2.15 and torch 2.12,
   found the gate projection rounding 21,000 to 101,000 of a rank's outputs
   differently from stock's call at 7040, 2048 and 1024 rows a rank (the
   worse of the two rank windows at each size), and the
   fused AdaLN at 1024 rows only; filled to stock's rows, either at the front
   or at the stock offset, both gave stock's bits, and the wide GEMMs, the q
   and k norm and RoPE kept a row's bits unfilled
   ([VALIDATION](VALIDATION.md#evidence-ltx-2-3-t2v)). On 2026-11-11, with
   the route, the one-step uly2 latents matched one GPU exactly at the
   three geometries, at batch 2 and on a padded stream, with the first Spark
   capped at max 2100 MHz (reading 2067 to 2099 MHz under load); the packed I2V/AV template did not, and identity
   is not claimed for it
   ([VALIDATION](VALIDATION.md#ltx-2-3-latent-reread)).

   **LTX per-frame timesteps.** Under a per-frame noise mask, as image to video
   and LTXVAddGuide set it, stock holds LTXAV's video modulation one row a
   latent frame (`CompressedTimestep`) and expands one parameter set at a time
   inside the block. A rank keeps those frame rows and an index from its own
   rows to the frames (`adapters/ltx_timestep.py`), because its share can begin
   and end inside a frame. Stock's own arithmetic runs on the frame rows and
   the index expands the result to the rank's rows. A spatial noise mask on
   LTXAV, or any noise mask on the video-only LTXV, gives stock itself one row
   a token. The block loop shards that tensor like any other, but every rank
   holds the whole clip's rows, 15 hidden widths a token on LTXAV, and the
   loader's price counts them (`ltx25_noise_mask.py`). Under a per-frame mask
   stock still makes 5 of those widths for every token of the clip before it
   keeps one row a frame, on every rank, and the price counts those too.

   Performance cost, sequence parallelism only. Per model call each rank runs
   every `rms_adaln` call and every gate projection over its stream's stock
   rows. At 1280x704x121 a fill copies the rank's 7040 rows (57.7 MB) into a
   stock-size call and zeroes the rest, and the op then reads the extra rows:
   about five such slabs of traffic for each of the 144 `rms_adaln` calls and
   four for each of the 96 gate calls, 64 GB a forward, about 0.23 s at GB10's
   273 GB/s. That is about 4 percent of the 5.55 s and 5.30 s the two ranks'
   one-step samplers took with the route in place on 2026-11-11
   ([VALIDATION](VALIDATION.md#ltx-2-3-latent-reread)).
   At batch 1 each filled `rms_adaln` result also keeps its stock-size output
   until the attention or feed-forward that reads it finishes, so a rank holds
   up to 2 x world - 1 more bf16 copies of its rows during a call and
   world - 1 after it. A per-frame timestep adds 2 x world copies during the
   call, for the filled scale and shift, and none after it. The LTX activation
   price (`ltx25_calibration.py`, block factor 27 against a fitted 21.5) covers
   that at world 2; a larger world needs a refit. The rows that a noise mask
   makes are terms of their own there, set from a CPU reading and checked on two
   DGX Sparks at world 2.
   Where the topology leaves data-parallel ranks and they divide a video-only
   batch, the loader prices the clips one rank samples, at that topology's
   sequence degree (`ltx25_degree.py`). Any other batch is priced whole: under
   `auto` at the whole world, the sequence degree `auto` runs for a batch it
   does not split. A video-only sampler whose negative shares the prompt's call
   is priced at two clips (`ltx25_cfg_pair.py`).

   **Wan per-frame timesteps.** Wan 2.2 TI2V with a start image, and any Wan or
   WanDancer call with one timestep a frame, gives stock a block modulation of
   one row a latent frame, and the block repeats one parameter at a time over
   its tokens (`repeat_e`). Each rank's blocks get those same frame rows
   (`adapters/wan_timestep.py`). They run a copy of stock's own block code over
   a copy of its module's names, in which `repeat_e` reads the frames the rank's
   rows belong to; stock's repeat over the whole stream names those frames
   before the shard. ComfyUI's module is not changed. A process makes that copy
   once, so under `compile_dit` every Wan model a Worker loads shares one
   compile. A block that does not repeat through `repeat_e` in its forward, or
   that also repeats in another method or in a module of its own, gets one row
   for each token of the rank's share instead: the same values, and more memory.
   SCAIL and SCAIL-2 still refuse more than one timestep row. ComfyUI's Wan
   blocks call comfy-kitchen's fused AdaLN for a stream of 16,777,216 values
   (batch x tokens x width) or more and plain torch below that, so where one
   GPU's stream is above the limit and a rank's share is below it, the two would run
   different kernels and could round differently. TI2V 5B at 1280x704 and 41 frames
   read one-step NRMS 0.0014 there on 2026-12-27
   ([VALIDATION](VALIDATION.md#wan-size-switch-2026-12-27)). In that range a rank
   now fills the call with zero rows to one GPU's count
   (`adapters/wan_norm_parity.py`), for Wan, SCAIL, WanDancer and Wan-Animate 2.
   With it, on 2026-12-30, those 41 frames and Wan 2.1 14B at 832x480 and 9 frames
   read bytes equal to one GPU. SCAIL, WanDancer and Wan-Animate 2 have no such
   reading at a length in that range.

   **MiniMax H3 output head and block loop.** The H3 adapter rebinds only
   `_forward`, so stock's `forward` still runs it inside ComfyUI's malloc
   graph under comfy-managed residency, and the sharded block loop pops the prefetch queue as stock does:
   every block with `malloc_scope="block"`, then one closing pop with the same
   scope, queue or not, so each block stays one scope of the recorded
   allocation plan. The output head runs once, on the gathered stream at
   stock's rows. Its last argument follows ComfyUI 0.45.0, one sigma grid per
   stream built with stock's `pdd_grid` arithmetic from the two flow shifts
   (`adapters/minimax_h3_packing.head_schedule`); injection reads the
   installed head's form once (`head_form`) and refuses class P where this
   build cannot drive it: a stacked PDD head on 0.44.x's form, or a name it
   does not know ([TROUBLESHOOTING #147](TROUBLESHOOTING.md#147-a-minimax-h3-render-refuses-or-fails-in-its-output-head-after-a-comfyui-update)).
   A one-block head on 0.44.x's form never reads that argument and goes on,
   as v1.4.0 rendered it. `tests/test_h3_head_form_comfy.py` holds the head,
   the grid and the pops to stock on the installed ComfyUI, and canary seam 25
   reads the three values the head is handed.

   **MiniMax-H3-Image.** `adapters/minimax_h3_image.py` registers ahead of
   H3's adapter, whose `matches()` raises on any `MiniMaxH3` subclass, and
   binds exactly `MiniMaxH3Image`. It rebinds `_forward` only. Every rank runs
   stock's `_embed_and_pack` and `_time_embedding`, so the stream and the
   timestep rows are stock's before the shard; the adapter numbers the
   modulation rows itself as stock does (`h3_image_modulation_plan`: a
   reference picture at ComfyUI's constant 0.999, never the payload's noise
   augmentation, and no audio time). The stream, the position ids and the rows
   shard alike, Ulysses drops the pad rows exactly, and the head takes the
   checkpoint's grid through `head_schedule(..., grid=pdd_sigmas)`. Both H3
   adapters set stock's `block_index` on the options each block takes.
   `tests/test_minimax_h3_image_comfy.py` holds the forward to stock at world 1
   and through the threaded two-rank harness, and canary seams 53 to 59 read
   what it relies on.

   Comfy model-option attention hooks are a separate contract. Stock patch
   nodes such as NAG consume `MODEL`, while DGX loaders publish `DGXM_MODEL`,
   so they cannot be wired into an ordinary DGX graph. If an out-of-tree
   carrier places those hooks on a resident worker model, the distributed
   adapters fail closed. Before sequence sharding these refuse the hooks their
   stock forward runs on the rows a rank holds, unless the hooks declare the
   shard-local capability: Flux, Flux 2, LongCat, Chroma, FLUX.3, MOSS-Image and
   Hunyuan refuse `attn1_patch` and `attn1_output_patch`; Wan, SCAIL and WanDancer
   `attn1_patch` and `attn2_patch`; Anima those two and `mlp_patch`; Wan-Animate 2
   `attn1_patch`, `attn1_output_patch` and `attn2_patch`; Qwen-Image and Mage-Flow
   `attn1_patch` and `double_block`; and Lens `double_block`. Krea2 refuses `attn1_patch` and
   `attn1_output_patch` under sequence parallelism whatever they declare. Some
   patches take the whole token stream in stock, and a sharded forward cannot run
   them on a part of it, so these refuse whatever the patch declares: a
   `double_block` patch on Wan, SCAIL, WanDancer, Wan-Animate 2 and Z-Image, and a
   `post_input` patch on Anima, Krea2 and Mage-Flow. Qwen Image 2.1
   rejects Comfy block and attention hooks outright because they can rewrite its
   replicated prefix. CFG parallel rejects an `attn1_output_patch` that does
   not declare `condition_shard_local`, since such a hook may compare both
   condition branches.
   Exact support needs an explicit shard/condition-local capability contract;
   preserving a Python callable while changing the tensor domain is not
   support. Adapter authors declare the applicable
   `sequence_shard_local`/`condition_shard_local` strings in a collection on
   the callable's private `_dgxm_attention_patch_capabilities` attribute; every
   installed hook must opt in. See [docs/TROUBLESHOOTING.md #72](TROUBLESHOOTING.md#72-a-distributed-render-refuses-a-comfy-attention-patch-or-nag-style-hook).
3. **Mask rules**: USP kernels honor no attention bias. If the family carries
   one (padding masks, guide attenuation), either warn-and-drop when the pad
   rows are already content-zeroed and that degradation is part of the
   measured adapter contract, or raise `UnsupportedModelError` naming the fix.
   The Flux family and Z-Image reject an effective mask before sharded work and
   accept a noop mask. A mask can sit on one prompt alone, and under a cfg
   split a refusal in the forward then stops one cfg group while the other
   waits at the cfg gather. So the Flux family's masks are read from both
   prompts of the whole request, by the driver before dispatch and by every
   Worker rank before sampling (`adapters/flux_shared.py`,
   `refuse_masked_request`), and the forward's guard is the backstop. A request
   that takes no step passes, since no rank calls the model. A tagged refusal
   that reads one prompt needs the same. Never change semantics without a
   signal.

Bindings go through `Adapter.bind` (idempotent instance-method replacement).
The worker calls `inject_usp` exactly once per fresh base load; clones made
for LoRA hot-swaps share the injected instance.

## Adapter-adjacent worker transforms

The worker applies two capacity and performance transforms in
`_inject_for_topology` after adapter injection. Adapters do not implement them:

* **Opt-in DiT block compile** (`actor/worker_compile.py:maybe_compile_dit`;
  the Init `compile_dit` widget). When enabled, the worker `torch.compile`s
  each block of `diffusion_model.blocks` in place with
  `max-autotune-no-cudagraphs`, which unlocks inductor's fp8 Triton GEMM;
  plain cudagraphs crash the dynamic-guidance layer on GB10. In-place
  `block.compile()` preserves state_dict keys for the LoRA hot-swap; it is
  idempotent. If one block cannot be wrapped, the wraps already made are undone,
  and every rank then runs every block eager, so a model is never compiled in
  part. Dynamo traces each
  block on its first forward, inside the render, so a trace failure fails
  that render. It applies to any topology, including world-1/local, whenever
  the model exposes a top-level `.blocks` list and the base is not
  slab-resident, and adds a one-time autotune warmup on the first render
  (docs/VALIDATION.md,
  [docs/TROUBLESHOOTING.md #14](TROUBLESHOOTING.md#14-first-render-pauses-9-s-with-compile_dit-on)).
  That is Krea2, MiniMax H3, MiniMax-H3-Image, the Wan family, CogVideoX and
  Anima. Every other family keeps its blocks under another name and stays
  eager; `compile_policy.KNOWN_COMPILE_NOOP_FAMILIES` lists them, so
  compile_dit does not take their slab residency away, and
  `tests/test_compile_surface.py` checks both sides against a ComfyUI
  checkout's source when one is present.
* **FSDP capacity mode** (`adapters/fsdp.py:apply_fsdp_capacity_mode`), when
  the topology carries `fsdp`. It shards the standard block-list attributes
  (`blocks`, `transformer_blocks`, `double_blocks`, `single_blocks`, `layers`,
  `double_stream_layers`, `single_stream_layers`, `context_refiner`,
  `noise_refiner`, `ref_image_refiner`, `pixel_blocks`, `visual_transformer_blocks`,
  `text_transformer_blocks`, `patch_blocks`, and `content_mode_blocks.image`, a
  dotted path the wrap resolves one attribute at a time, because iterating a
  `ModuleDict` yields its keys) plus the top-level module with
  `fully_shard`, so each rank holds ~1/world of the weights and all-gathers
  per block. This is a capacity tool and is slower: in the September 2026
  campaign `uly2+fsdp` took 0.97 to 2.05 times as long as `uly2`, 1.53 times in
  the middle, over 69 matching pairs of warm image renders of 20 s or more.
  Register every new
  family block-list attribute. No matching name raises `UnsupportedModelError`
  ("no shardable block lists found"). A partial match silently reduces capacity
  because an omitted list enters only the catch-all `fully_shard(dm)` wrapper
  instead of per-block sharding.

  It admits bf16 and fp16 cores, fp32 islands, and fp8 and int8 files
  (`adapters/fsdp_quant.py`). It also takes a LoRA stack, only under `lora_low_rss` (the shard-aware bake in
  `actor/fsdp_lora.py`). It leans on the
  worker's `NCCL_LAUNCH_ORDER_IMPLICIT` (NCCL >= 2.26; every worker setup sets
  it, since NCCL reads it once per process) to keep the world-group
  all-gather and the ulysses-group all-to-all from co-scheduling into a
  deadlock on world=2
  ([docs/TROUBLESHOOTING.md #13](TROUBLESHOOTING.md#13-uly2fsdp--ring2fsdp-render-deadlocks-hangs-no-error)).
  On more than two ranks the guard is not enough: the two groups differ there, and
  their traffic may overlap. `adapters/traffic_order.py` makes every exchange inside the
  sequence group wait, before and after, under FSDP on such a fleet alone. The
  dispatcher and `sp_gather` do it for a family; one that calls
  `get_sp_group()` itself calls `traffic_order.settle()` on both sides
  (`tests/test_traffic_order.py` checks it).
  At the default `fsdp_prefetch_depth` of 1 it pins FSDP2's explicit
  forward-prefetch list empty, where torch already starts it: a defensive pin,
  not the guard. A worker_args depth above 1 names that many blocks ahead
  instead. Never set NCCL_PROTO=LL: it can independently
  deadlock FSDP.

  Parameters that must not shard go to every `fully_shard()` call as
  `ignored_params` and stay replicated plain tensors
  (`adapters/fsdp_islands.py`): fp32 islands, zero-dimensional parameters, and
  the modules a family runs outside its diffusion forward, which
  `OUTSIDE_FORWARD_MODULE_ATTRS` names per ComfyUI class (Anima's
  `llm_adapter`, see `adapters/anima.py`; MiniMax H3's `condition_proj` and
  `token_refiner`; LTXAV's caption projections and connectors). ComfyUI calls
  those modules from `extra_conds` before any pre-forward hook gathers a
  weight, so a sharded one
  fails the render on its first matmul; kept out of
  the wrap, they can never deadlock an all-gather. A new family that runs a
  module from `extra_conds` adds it to that table, which the `outside forward
  modules` canary seam holds to the installed ComfyUI.

  A second table, keyed by comfy class, holds dotted paths for a class whose
  module names other families also build. FLUX.3's `txt_in`, `time_in`,
  `emb_in`, `early_stream_modulations`, `txt_mode_blocks` and
  `content_mode_blocks.image_cond` live there, because Flux, Chroma and others
  build `txt_in` and `time_in` and run them inside their forwards; a flat entry
  would replicate theirs too. Only the FLUX.3 base model reaches these modules
  from `extra_conds`; the step-distilled model runs them inside its forward,
  where replication is still correct but not needed. The same seam reads the
  class-scoped rows with a reader that follows subscripted attributes and
  checks them against forward hooks on a tiny real model.

  Two more tables name methods `extra_conds` reaches that replicate nothing.
  The refused-call table names one whose input every topology but one GPU
  refuses first (MOSS-Image's `preprocess_refs`). The module-free table names
  one that touches no module and no parameter: Flux's
  `preprocess_token_masks` (ComfyUI 0.45.0, UltraTex), which pads, tiles and
  builds position ids. The seam runs that call on a tiny real Flux with a
  forward hook on every module that owns a parameter and a torch function
  mode that records every call handed one, so the canary fails the day the
  method reaches either. Both tables are inert on a ComfyUI whose model lacks
  the method.

## Registration

Instantiate in `adapters/__init__.py:ADAPTERS`, most specific families first
(the first isinstance match wins). Subclasses of a supported base whose
forward contract differs (such as VACE, Camera, or S2V) must raise
`UnsupportedModelError` from `matches()`. Use exact-class allowlists so new
ComfyUI subclasses remain unsupported until reviewed. The LTX adapter
supports LTXV and LTXAV.

`matches()` also decides a forced `family_adapter`. The worker asks it about
the model's nearest ComfyUI class, so an allowlist holds under the override
as it holds under `auto`, and only a derivative class ComfyUI does not define
binds, through the class it extends
([TROUBLESHOOTING #154](TROUBLESHOOTING.md#154-a-forced-family_adapter-refuses-a-model-its-adapter-does-not-take-under-auto)).
For such a derivative `matches()` runs on a bare instance of the upstream
class that shares the model's attributes, so an instance test must read
attributes and nothing else, as Z-Image's reads the diffusion model's pad
tokens.

A new checkpoint generation is not automatically a new adapter. LTX 2.5 binds
the same two classes and sniffs as the same family, so it extends the LTX
adapter rather than registering beside it; a second adapter naming the same
exact classes would be shadowed by registry order and never dispatch. Its
three new surfaces each land on one side of the sharding boundary. The
spatio-temporal-guidance flag arrives in `transformer_options` and degrades a
flagged self-attention to its value projection, which is per token, so the
bound replacement honors it from local rows with no collective. The keyframe
position marker is applied in `_process_input`, ahead of the block loop the
adapter wraps, so it costs the workers nothing. The model geometry travels in
the checkpoint's `__metadata__`, not in the weight names, so every load path
that reaches a worker has to carry the header with the tensors.

## Acceptance gates (before HW promotion)

1. **Cross-rank latent identity**: every multi-rank render is gated in
   production. `run_render` (`nodes/common.py`) finishes in
   `nodes/render_result.py`, which calls
   `nodes/render_validation.py:verify_cross_rank_signatures`. It compares
   every rank's latent stats and raises on divergence, with a two-tier tolerance:
   identical, or <1e-3 relative for large models under comfy offload.
   Before comparison, every rank, including a singleton DP group, must
   provide the complete canonical shape/dtype/count/statistics/digest/projection
   signature, and its reported DP coordinate must match the pinned global-rank
   topology. Malformed signatures or incorrect topology grouping block output.
2. **Fidelity**: latents match the single-GPU reference within the campaign
   noise floor. Same-math comparisons (identical topology + kernels) use
   `gate_fidelity`; cross-topology comparisons use `gate_step_fidelity` at
   steps=1 (multi-step trajectories diverge across topologies;
   see `benchmark/gates.py:DEFAULT_STEP_NRMS` for the floor's provenance).
3. Every topology the auto table can emit is covered for its explicitly claimed
   input scope. A row either executes successfully for that scope or carries a
   documented typed capability refusal and remains `impl`; selecting an auto
   row does not promise that arbitrary prompt lengths or masks are runnable.
4. A LoRA-tweak re-render logs `hot-swap`, never `load`.
5. **Lazy-swap identity** (required for every family): a representative LoRA
   stack passes the identity gate. Run one render plus `dgxm gate`, or use the
   first-use auto-gate, and confirm that the ledger records `PASS`.

For campaign-level family promotion, gates 4 and 5 may be recorded explicitly
N/A, with a reason, when no compatible public LoRA exists for the exercised
model. That N/A records only the unavailable campaign leg: it claims no
hot-swap or lazy-swap proof and does not weaken the per-combination runtime
gate. Any requested model+LoRA combination must still earn
its own canonical identity-gate `PASS` before low-RSS or slab residency is
trusted.

## Family implementation order

Implement families in this order: the wan-family shape (proven end to end),
flux, a packed-sequence single stream (pixeldit- or lumina-like), then video
with per-token timesteps (ltx-like). Complete each family's acceptance gates
before starting the next.

Adapter hardware claims require the acceptance-gate evidence described above.
