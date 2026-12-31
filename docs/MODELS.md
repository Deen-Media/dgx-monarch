# Per-model guide

Choose a workflow, check its model details, and keep the listed constraints.
`auto` selects a topology from the model family, precision, resolution and
CFG, then logs its choice. [VALIDATION.md](VALIDATION.md) records what was
tested; [CONCEPTS.md](CONCEPTS.md) explains the parallel modes.

Status: **HW** means the distributed path ran on hardware and passed the
stated comparison, against DP or stock where one exists; a basic render test
may instead check identical latents across ranks. **impl** means the
code exists but its required comparison is missing or failed; a render that
completes without a comparison does not count. The Notes and model details
identify the tested configurations; `HW` does not mean every variant or mode was tested.
Identity Gate verdicts authorize residency optimizations separately, and
`INCONCLUSIVE/no_material` is not a failed fidelity comparison.

## Choose a workflow

Start with the supplied graph for your model. It includes the conditioning,
sampling and memory settings that model needs. Open **Workflow > Browse
Templates > dgx-monarch** in ComfyUI, or use the links below.

| Model | Workflows | Before you start |
|---|---|---|
| [Krea2 RAW and Turbo](#model-krea2-raw-turbo) | Text-to-image | Auto picks cfg2 for FP8 and BF16 from 1.2 to 2.36 MP, including the template's CFG++ sampler at CFG 1, and Ulysses elsewhere. Reference images require `single`; for a batch of one that is a one-GPU run, Init `mode=local` with `gpus_per_host=1`. |
| [Kroma](#model-kroma) | BF16, INT8 and two-pass 2x upscale | Uses the Krea2 loader and native shift. Start with 8 steps, CFG 1, Euler/simple. BF16, local INT8 and BF16 refinement matched their own stock references. See the [tested configurations](VALIDATION.md#evidence-kroma). |
| [FLUX.3 Klein](#model-flux-3-klein) | Step-distilled and base text-to-image and reference editing | Start with the BF16 workflows: the INT8 files pin an approximate attention kernel. BF16 and NVFP4 Ulysses text to image up to 1536 square matched one GPU exactly. After the fused-norm parity change the five edits tested on 2026-10-16 matched stock, and text to image at 512 and 704 square matched one GPU. Those edits ran BF16 at one step; on 2026-12-27 a step-distilled NVFP4 edit on Ulysses matched one GPU exactly at 2 steps. See the [tested configurations](VALIDATION.md#evidence-flux-3-klein). |
| [MOSS-Image SFT and Base](#model-moss-image-sft) | Text-to-image, and a JSON layout prompt on SFT | Start with the BF16 workflows: the INT8 files pin an approximate attention kernel. Keep the template's 50 Euler steps at CFG 3 on the `normal` scheduler and its Skip Layer Guidance (DGX Monarch) node, which skips layer 22 on the negative pass; cfg2 refuses while that skip is on. BF16 Ulysses matched one GPU exactly, up to 2048 square on SFT; see the [tested configurations](VALIDATION.md#evidence-moss-image-sft). |
| [Kromoss](#model-kromoss) | Text-to-image at 50 steps, and at 8 steps with a DMD LoRA | A MOSS-Image Base fine-tune on the same files and adapter. Pin the manifest's revision: the vendor replaces the files under the same names. Use the DMD LoRAs with the BF16 file: a LoRA on the INT8 file refuses, and so would one on a grouped INT8 or ConvRot W4A4 file. BF16 Ulysses at 1024 and 1536 square matched one GPU exactly; see the [tested configurations](VALIDATION.md#evidence-kromoss). |
| [p-h3-image](#model-p-h3-image) | Text to image at 8 MP in 8 steps, and edits with reference images | Needs ComfyUI 0.45.0 or newer, as this whole release does. A MiniMax H3 DiT on the H3 adapter. Keep the template's ModelSamplingMiniMaxH3 (DGX Monarch) at 1.0 and 1.0 and its prompt upsampler. On stock residency the BF16 DiT does not fit one Spark beside the BF16 upsampler: the loader refuses before anything loads, names the files that fit and offers the slab card, which renders it on one Spark. BF16, INT8 ConvRot and W4A8 matched stock on one rank, and uly2 matched one rank, on hardware on 2026-11-05. |
| [Ideogram4](#model-ideogram4) | Dual-model text-to-image | Explicit cfg2 puts the conditional and unconditional checkpoints on separate ranks. Use the supplied guider and sampler wiring. |
| [Ideogram 4.6](#model-ideogram46) | Text to image at 4 MP, and edits with reference pictures | One model and no CFG, unlike Ideogram4. Magic Prompt writes the caption. Needs ComfyUI 0.48.0 or newer. The weights are gated and under a non-commercial licence: accept it on Hugging Face first. |
| [Qwen Image 2.1](#model-qwen-image-2-1) | Text-to-image, RGBA and masked-reference editing, up to ten references in the shipped graph | Use Torch Flash. Reference masks condition generation; they do not lock output pixels. |
| [Mage Flow](#model-mage-flow-t2i-edit-quality-turbo) | Quality, Turbo, Edit and Edit Turbo | Each variant needs its own checkpoint and graph. |
| [MiniMax H3](#model-minimax-h3-t2va-fl2va-ref2va-av) | Video with audio, still and clip guides | Use batch one and the matching guide settings. Clip encoding needs additional memory. |
| [Wan-Animate 2](#model-wan-animate-2) | Driven animation with INT8, BF16, quality and distilled recipes | Start with the INT8 workflow for warm iteration. Supply a driving video, reference image and both prompts. |

See [BENCHMARKS.md](BENCHMARKS.md) for measured render times. A faster
render and a successful output comparison are separate results. In particular,
Qwen-Image 2512 timings do not describe Qwen Image 2.1.

## Support matrix

The matrix lists each family's parallel modes. `single` works unless the Notes
say otherwise; above world size 1 it becomes data parallelism, which
packed-latent families refuse. Under `auto`, the Init node picks among the
distributed modes.

Cell legend: **✓** supported · **★** selected by `auto` · **🔒** constrained
(see Notes) · **n/a** the mode runs but no `auto` row offers it and nothing
measured it · **✗** the runtime typed-refuses it for every artifact in this row
· **⚪** FSDP was not exercised because resident execution fits every validated
configuration; that is not a claim it would work. FSDP is a manual
capacity choice: `auto` never selects it.

**★** means `auto` can select that mode at the family's usual CFG and some
resolution; it does not mean every configuration passed a hardware test.
**★⏳** means the selected mode has no current passing comparison, either
because it has not been tested or because a previous result no longer applies.
The row's Notes explain which. The table is checked against runtime choices
and reviewed against the linked test results.

Chroma (Radiance included) and LongCat have cfg2 rows below 1.2 MP, and
Chroma has a second one from 1.2 to 1.64 MP. Krea 2 has a cfg2 row from 1.2
to 2.36 MP and Qwen-Image one from 1.2 to 1.77 MP. Boogu has a cfg2 row below
1.2 MP. Chroma's and Boogu's cfg2 rows take only a prompt and a negative that
encode to different text rows; an equal pair takes Ulysses, except on Chroma
FP8 from 1.2 to 1.64 MP and on an MXFP8, NVFP4 or cast file at the sizes these
rows cover, which keep every pair on cfg2. Krea 2 BF16 and Qwen-Image FP8
files follow the same rule at their sizes. OmniGen2 has a cfg2 row below 1.2 MP
for its FP16 file, which `auto` takes only where `ring2` would refuse the render:
the text, reference image and picture tokens of one of the two prompts add up to
an odd number, and the two encode to different text rows. On these five families `auto` counts
a pair as an equal one if a side has several prompts, or if a side carries a
ControlNet, an area, a mask set on the conditioning, a hook or a timestep range
other than 0 to 1, because cfg2 was measured there on plain pairs only. On
every family cfg2 runs such a pair without the log line and the browser notice
that a plain pair of equal text rows can get. With equal text rows it can still
differ from one GPU there, because one GPU joins the two sides in one model call
wherever ComfyUI allows it, and two Sparks split that call. At
1.64 MP and above on Chroma, and at 1.2 MP and above on Boogu, every pair takes
Ulysses. Radiance skips them for
a pair of different text rows, which
cfg2 cannot pad on its pixel-space latent; the sampler records every entry's
rows, so a pair of two entries, a ControlNet, a timestep range or an area is
read too. A pair of two entries, or with a timestep range, an area or the same
ControlNet on both sides, in which an entry ships a keep-mask cfg2 does not
pad, and runs each side on its own GPU, so it keeps cfg2; so does a pair of
combined prompts whose two sides hold the same rows.
Where a mask hides a row, combined prompts take Ulysses, and one prompt with
one negative keeps cfg2 only if both encode to the same number of text rows, or
if a timestep range, an area, or the same ControlNet on both sides, is set. On a
full-precision Radiance file loaded without a cast, on an INT8 one, and on an
FP8 one below 1.2 MP, `auto` takes Ulysses for every pair.
A list of prompts that two Sparks may not be able to share takes Ulysses on
every family, unless Ulysses refuses what the list carries, as references with
the `index_timestep_zero` method or, on Qwen-Image and Boogu, a text mask that
hides a row: two prompts and a negative that run in one model call, a hook LoRA
on the prompt alone, and on an NVFP4 file that takes its activation scales from
each call, two prompts of different length with a negative of one of their
lengths. A timestep range counts at each step it changes. One prompt with one
negative takes Ulysses too where a ControlNet, a hook, an area or a mask on one
side only could make cfg2 refuse. `auto` also takes
Ulysses for some lists that cfg2 would run, which costs speed, and on an MXFP8,
NVFP4 or cast file can give another picture: a default conditioning or gligen
boxes, with one prompt and one negative as well; among several prompts,
reference images on some of them only or of more than one size; and lists that
cfg2 refuses only when free memory is short. SAGE stays off for every list that
skips a cfg2 row.
On four Sparks with an odd batch, such as one picture, cfg2 would leave two
Sparks without work. There `auto` refuses each LongCat pair without a
ControlNet, and on the other families but OmniGen2 each plain pair of different text rows,
that takes cfg2 on two Sparks; the refusal names the presets to choose from. An
equal pair on those other families, one counted as equal, every Radiance pair
and a LongCat pair with the same ControlNet on both sides take
[`uly4`](#checking-the-four-spark-uly4-fold) where that fold covers the render, or
`uly2+ring2`, unless Ulysses refuses what they carry. From 1.2 MP they run
SAGE there on the FP8, MXFP8, NVFP4 and cast files of Chroma, Radiance and Krea
2, unless cfg2 might refuse the pair. This project has not run these routes on
four Sparks.
Only a conditioning that record cannot read at all keeps cfg2 where the rows
above keep an equal pair, and the Worker refuses it if its rows differ and no
entry ships a keep-mask. Anima's cfg2 row was withdrawn on 2026-11-10, so
`auto` keeps Ulysses for Anima at every size. Each family's Ulysses rows cover
the rest. Auto takes a cfg2 row at any CFG other than 1, and at CFG 1 under a
CFG++ sampler chosen on a DGX Monarch KSampler, KSampler Advanced or KSampler
Pipeline node, when its evidence covers the checkpoint's precision; otherwise
the Ulysses row applies. At CFG 1 Sampler Custom keeps the cfg2 skip even when a stock
sampler forces a negative call. On four Sparks MiniMax-H3-Image counts that
entry too, when it runs whole at every step.
Mage Flow, Qwen Image 2.1, FLUX.3 Klein and MOSS-Image have no row, and Flux, Flux 2, Krea 2,
Lens, Qwen-Image and Z-Image have no row below 1.2 MP. Chroma, Radiance and
LongCat have only a cfg2 row there, so a pair or a file that this row does not
take has none either. Those cases take the generic uly2 fallback (row 99).
Every other family has one full-range Ulysses
or ring row.

On more than one rank, the first `auto` render of each family in a process
logs a reminder that identifying a model from its file header does not verify
that workflow's output. Explicit presets log no reminder. A passing result
covers only its listed checkpoint, graph, LoRA, precision and topology.

Each row links to its model details and to a workflow in `example_workflows/`,
or says `no template yet`; a missing template does not mean
missing runtime support. In ComfyUI, open Workflow > Browse Templates >
dgx-monarch. Use each workflow's template settings, and choose artifacts
that match the tested configurations in its model details. See
[QUICKSTART.md](QUICKSTART.md) for first use.

### Image models

| Model | single | cfg2 | Ulysses | ring | FSDP | Status | Notes |
|---|:--:|:--:|:--:|:--:|:--:|:--:|---|
| Krea2 (RAW+Turbo) | ✓ | ★ | ★ | 🔒 | ✓ | **HW** | Auto cfg2 covers FP8 and BF16 from 1.2 to 2.36 MP; padded ring needs a waiver; reference-image graphs use single, on one GPU at batch 1. [Details](#model-krea2-raw-turbo) · [Workflow](../example_workflows/dgx-monarch-krea2-t2i.json) |
| Kroma | ✓ | 🔒 | ★ | 🔒 | ✓ | **HW** | BF16 and local INT8, pure Ulysses; BF16 2x refinement. Manual `uly2+fsdp`, batch 1; `dp2+fsdp` batch 2 **CHECK**. LoRA untested. cfg2 is measured, not the same math: on the shipped zeroed negative it read one-step NRMS 0.009 to 0.011 against one GPU at 1152 and 1536 and full renders diverged (2026-10-16), so `auto` keeps Ulysses. Padded ring needs a waiver. [Details](#model-kroma) · [Workflow](../example_workflows/dgx-monarch-kroma-t2i.json) |
| Chroma | ✓ | ★ | ★ | ✓ | ✓ | **HW** | NVFP4 is waiver-only; Ulysses rejects effective masks. Auto cfg2 covers a prompt and a negative of different text rows below 1.64 MP, as on the shipped graph; an equal pair is measured, not the same math (BF16 NRMS 0.034 on cfg2), so `auto` keeps Ulysses for it. Two kinds of pair stay on cfg2 below 1.64 MP: FP8 from 1.2 MP up, where Ulysses runs SAGE and is not bytes equal to one GPU, and an MXFP8, NVFP4 or cast file. At 1.64 MP and above every pair takes Ulysses. [Details](#model-chroma) · [Workflow](../example_workflows/dgx-monarch-chroma-t2i.json) |
| Radiance | ✓ | ★ | ★ | ✓ | ✓ | **HW** | cfg2 requires equal-length prompts, so `auto` skips Chroma's cfg2 rows for a Radiance pair of different text rows, a ControlNet, a timestep range or an area included: such a pair takes Ulysses. A pair of two entries, or with a timestep range, an area or the same ControlNet on both sides, in which an entry ships a keep-mask keeps cfg2, which runs it unpadded, and so does a pair of combined prompts whose two sides hold the same rows; where a mask hides a row, combined prompts take Ulysses. [Details](#model-radiance) · [Workflow](../example_workflows/dgx-monarch-radiance-t2i.json) |
| Ideogram4 | ✓ | ✓ | ★ | 🔒 | ✓ | **HW** | Explicit cfg2 splits the two checkpoints; sharded attention uses Torch Flash. The fp8_scaled pair is measured, not the same math as the BF16 pair: one-step NRMS 0.161 against it on one GPU, past the 0.10 floor, from the file's quantization, not the parallel method. [Details](#model-ideogram4) · [Workflow](../example_workflows/dgx-monarch-ideogram4-t2i.json) |
| Ideogram 4.6 | ✓ | 🔒 | ★ | 🔒 | ✓ | **HW** | One model without CFG on Ideogram4's adapter, with reference pictures; ComfyUI 0.48.0 or newer. BF16 with all 12 steps is bit-identical on uly2, on one GPU and with ComfyUI's own nodes from 1024 to 2048 square and with up to three references, and `uly2+fsdp` equals uly2. cfg2 has nothing to split and refuses; padded ring needs a waiver. The INT8 file pins an approximate attention kernel on 27 layers, which one GPU keeps and uly2 drops. Gated, non-commercial weights. [Details](#model-ideogram46) · [Workflow](../example_workflows/dgx-monarch-ideogram46-t2i.json) |
| Flux 1 Dev | ✓ | 🔒 | ★ | ✓ | ✓ | **HW** | Padded ring is guarded; distilled checkpoints use CFG 1. Use converted LoRAs. [Details](#model-flux-1-dev) · [Workflow](../example_workflows/dgx-monarch-flux1-t2i.json) |
| Flux 1 Schnell | ✓ | 🔒 | ★ | ✓ | ✓ | **HW** | CFG 1; Schnell-specific padded inputs remain unmeasured. [Details](#model-flux-1-schnell) · [Workflow](../example_workflows/dgx-monarch-flux1-t2i.json) |
| Flux2 | ✓ | 🔒 | ★ | ✓ | ✓ | **HW** | FP8-mixed Ulysses and BF16 `uly2+fsdp` were compared with references. LoRA/FSDP rendered, but its reference ran out of memory. [Details](#model-flux2) · [Workflow](../example_workflows/dgx-monarch-flux2-t2i.json) |
| FLUX.3 Klein | ✓ | 🔒 | ★ | 🔒 | ✓ | **HW** | Step-distilled; CFG 1, euler, 16 steps or fewer. BF16 and NVFP4 uly2 text to image up to 1536 square is bit-identical to one GPU, and at one step to stock. The NVFP4 files ship a static input scale on each of their 198 NVFP4 layers, so no shared activation scale is involved; uly2 read bytes equal to one GPU again at 1008, 1040 and 1024 square on 2026-11-24. ring2 is measured, one-step NRMS 0.026 to 0.183 against one GPU, so use uly2; padded ring needs a waiver. INT8 files pin an approximate attention kernel: a world of one GPU renders with it as stock does and asks nothing, cfg2 and, at a batch of 2, dp2 and a two-rank `single` (which resolves to dp2) ask for the Sol-Attn waiver, and uly2 drops the pin. Plain Euler at CFG 1 leaves cfg2 nothing to split. NVFP4 refuses FSDP. Before the fused-norm parity change, uly2 edits and uly2 text to image at 704 square or below differed from one GPU, up to one-step NRMS 0.117 for the NVFP4 edit; after it the edits tested on 2026-10-16 matched stock, and text to image at 512 and 704 square matched one GPU. Those edits ran BF16 at one step; an NVFP4 edit, 2 steps on uly2, read bytes equal to one GPU on 2026-12-27. Edits scale each reference to 1 MP. Public LoRA: none; mechanism tested with a synthetic LoRA. [Details](#model-flux-3-klein) · [Workflow](../example_workflows/dgx-monarch-flux3-klein-t2i.json) |
| FLUX.3 Klein Base | ✓ | 🔒 | ★ | 🔒 | ✓ | **HW** | CFG 3.5, 25 steps, euler. cfg2 is measured, not the same math: bit-identical when the prompt encodes past one 80-row block; on a shorter prompt it stays within the one-step floor but full renders diverge, and auto never picks it. ring2 is measured, one-step NRMS 0.011 to 0.057, and padded ring needs a waiver. Edits use uly2 or single in BF16 and NVFP4: the NVFP4 edit read one-step NRMS 0.019 on uly2 before the fused-norm parity change, and after it the edits tested on 2026-10-16 matched stock; those edits ran BF16 at one step, and this file's NVFP4 edit has not run since. Same uly2, INT8, FSDP and LoRA notes as FLUX.3 Klein. [Details](#model-flux-3-klein-base) · [Workflow](../example_workflows/dgx-monarch-flux3-klein-base-t2i.json) |
| MOSS-Image SFT | ✓ | 🔒 | ★ | 🔒 | ✓ | **HW** | CFG 3, 50 steps, euler on the `normal` scheduler, with Skip Layer Guidance (DGX Monarch) skipping layer 22 on the negative pass. BF16 uly2 is bit-identical to one GPU from 1024 to 2048 square, one step and full schedule, and at one step to stock from 512 to 2048 square. INT8 files pin an approximate attention kernel: a world of one GPU renders with it as stock does and asks nothing, cfg2 with the skip off and, at a batch of 2, dp2 and a two-rank `single` (which resolves to dp2) ask for the Sol-Attn waiver, and uly2 drops the pin; since the INT8 dispatch fix, confirmed on hardware on 2026-10-21, INT8 uly2 is bit-identical to a pin-stripped one-GPU render, where it read one-step NRMS 0.027 to 0.036 earlier that day. cfg2 refuses while the skip is on; with it off, a prompt and a negative of different lengths split on cfg2 bit-identical to one GPU, and an equal-length pair is measured, one-step NRMS 0.023 to 0.026, so auto never picks cfg2. ring2 is measured, one-step NRMS 0.0025 to 0.031 without a LoRA, so use uly2; padded ring needs a waiver, and ring2 with a LoRA is not supported. `uly2+fsdp` is bit-identical to resident uly2. NVFP4, an fp8 `weight_dtype` cast and a grouped INT8 (`w4a8`) or ConvRot W4A4 (`w4a4`) file refuse on uly2, ring and cfg2; no MOSS-Image file of the last two kinds is known. A LoRA on the INT8 files refuses class P on every topology, and so does one on a grouped INT8 or ConvRot W4A4 file, which no render has measured ([TROUBLESHOOTING #129](TROUBLESHOOTING.md#129-a-moss-image-int8-grouped-int8-or-convrot-w4a4-render-with-a-lora-refuses-on-every-topology)); BF16 with a LoRA renders. Reference-image edits for edit LoRAs run on one GPU only and refuse class P on every cluster topology ([TROUBLESHOOTING #130](TROUBLESHOOTING.md#130-a-moss-image-render-with-reference-images-refuses-on-every-topology-but-one-gpu)). An edit with `image_strength` other than 1.0 refuses class P under sequence parallelism, at the driver before dispatch, as a hardware run observed on uly2 and ring2 on 2026-10-27; on single, cfg2 and dp2 row 0 it was bit-identical to stock on one GPU ([TROUBLESHOOTING #135](TROUBLESHOOTING.md#135-a-moss-image-edit-with-an-image-strength-other-than-10-refuses-under-sequence-parallelism)). The loader preflight prices the 19.31 GB BF16 encoder beside the DiT. [Details](#model-moss-image-sft) · [Workflow](../example_workflows/dgx-monarch-moss-image-t2i.json) |
| MOSS-Image Base | ✓ | 🔒 | ★ | 🔒 | ✓ | **HW** | CFG 3, 50 steps, euler on the `normal` scheduler, with the same layer-22 skip. BF16 uly2 is bit-identical to one GPU at 1024 and 1536 square, one step and full schedule; its FSDP reading comes from the scoped sweep. Same cfg2, INT8, quantization, ring, LoRA, edit and driver notes as MOSS-Image SFT. An edit with `image_strength` other than 1.0 refuses class P under sequence parallelism, at the driver before dispatch; on 2026-10-27 a hardware run observed that refusal on uly2 and ring2 with MOSS-Image SFT, whose edits on single, cfg2 and dp2 row 0 were bit-identical to stock on one GPU ([TROUBLESHOOTING #135](TROUBLESHOOTING.md#135-a-moss-image-edit-with-an-image-strength-other-than-10-refuses-under-sequence-parallelism)). [Details](#model-moss-image-base) · [Workflow](../example_workflows/dgx-monarch-moss-image-base-t2i.json) |
| Kromoss | ✓ | 🔒 | ★ | 🔒 | ✓ | **HW** | MOSS-Image Base fine-tune; no header field tells it from Base or SFT. CFG 3, 50 steps, euler on the `normal` scheduler, with the layer-22 skip, or 8 Euler steps on `simple` at CFG 1 with a DMD LoRA, where cfg2 has nothing to split and refuses. BF16 uly2 is bit-identical to one GPU at 1024 and 1536 square, one step and full schedule. The DMD LoRAs render the same on uly2 and one GPU; with the classic bake of earlier releases they read one-step NRMS 0.0365 to 0.0635 against stock at strengths 0.8 and 1.0, because stock applies them at cast time, and this release bakes the weight that cast computes: on 2026-12-27 all 8 steps with the DMD2 LoRA at 1.0 were bytes equal to stock on uly2 and on one GPU ([TROUBLESHOOTING #145](TROUBLESHOOTING.md#145-a-lora-render-on-a-worker-differs-from-stock-comfyui)). Same cfg2, INT8, quantization, ring, LoRA, edit and driver notes as MOSS-Image SFT. An edit with `image_strength` other than 1.0 refuses class P under sequence parallelism, at the driver before dispatch; on 2026-10-27 a hardware run observed that refusal on uly2 and ring2 with MOSS-Image SFT, whose edits on single, cfg2 and dp2 row 0 were bit-identical to stock on one GPU ([TROUBLESHOOTING #135](TROUBLESHOOTING.md#135-a-moss-image-edit-with-an-image-strength-other-than-10-refuses-under-sequence-parallelism)). [Details](#model-kromoss) · [Workflow](../example_workflows/dgx-monarch-kromoss-t2i.json) |
| p-h3-image | 🔒 | ✗ | ★ | 🔒 | 🔒 | **HW** | A MiniMax H3 DiT with one video latent frame, on the H3 adapter: batch one, cfg2 and dp2 refuse, padded ring needs a waiver, and the W4A8 file refuses FSDP. Needs ModelSamplingMiniMaxH3 (DGX Monarch) at 1.0 and 1.0; without any H3 shift the image latent refuses class P ([TROUBLESHOOTING #144](TROUBLESHOOTING.md#144-a-p-h3-image-render-or-modelsamplingminimaxh3-dgx-monarch-refuses)). BF16, INT8 ConvRot and W4A8 on one rank are pixel-identical to stock and uly2 to one rank; the LoRA route on the pruned INT8 H3 file is pixel-identical to stock; BF16 on `uly2+fsdp` runs after the first-use gate's clean-reload proof on that preset. On four Sparks `auto` takes uly4: p-h3-image reads as `minimax_h3` and runs H3's DiT attention (56 heads of 128), so H3's fold applies to it, though no one has run p-h3-image there. On one Spark the BF16 DiT beside the BF16 prompt upsampler refuses at the loader, before any load, and the refusal names the INT8 ConvRot and W4A8 files ([TROUBLESHOOTING #52](TROUBLESHOOTING.md#52-driver-side-footprint-preflight-refused-a-render)). [Details](#model-p-h3-image) · [Workflow](../example_workflows/dgx-monarch-p-h3-image.json) |
| MiniMax-H3-Image | 🔒 | ✗ | ★ | 🔒 | ✓ | **HW** | Its own adapter, on ComfyUI 0.45.0 or newer. Batch one only. cfg2 and dp2 refuse. On four Sparks, `auto` chooses `uly4` for one model when the driver can count a stream and all head counts split four ways. Otherwise `uly2+ring2` can remain. Ring padding refuses without a waiver option. The driver checks known whole calls before sampler setup and Workers check actual packed rows. One GPU runs stock's forward with the header attention pins. Text to image and edit templates ship. On 2026-11-11, with the first Spark capped at max 2100 MHz (reading 2067 to 2099 MHz under load), uly2 matched stock ComfyUI exactly on a pin-stripped copy of the INT8 ConvRot and W4A8 files, one GPU with the pins matched stock with the pins, and `uly2+fsdp` matched uly2 exactly at 2048 square on the BF16 and INT8 ConvRot files. On 2026-12-30 all 6 steps of the BF16 file without its pins were bit-identical on uly2 and one GPU up to 4096 square, and so were both templates' INT8 file without its pins. As published, one GPU keeps the pins and a pair drops them, so the two give different pictures. [Details](#model-minimax-h3-image) · [Workflow](../example_workflows/dgx-monarch-minimax-h3-image-t2i.json) |
| LongCat-Image | ✓ | ★ | ★ | ✓ | ✓ | **HW** | Padded image streams use Ulysses; ring/hybrid padding is guarded. [Details](#model-longcat-image) · [Workflow](../example_workflows/dgx-monarch-longcat-t2i.json) |
| HunyuanImage 2.1 (+refiner) | ✓ | 🔒 | ★ | ✓ | ✓ | **HW** | cfg2 with a prompt and a negative of different length runs one on each rank and read bytes equal to one GPU on 2026-12-27 (FP8 base); refiner FSDP measured at FP8 only; SR FSDP unmeasured. [Details](#model-hunyuanimage-2-1-refiner) · [Workflow](../example_workflows/dgx-monarch-hunyuan-image.json) |
| Qwen-Image | ✓ | ★ | ★ | ✓ | ✓ | **HW** | Auto cfg2 covers base 2512 FP8 from 1.2 to 1.77 MP. Edit reference-method limits differ from base; sharded Edit can refuse. [Details](#model-qwen-image) · [Workflow](../example_workflows/dgx-monarch-qwen-image-t2i.json) |
| Mage-Flow (T2I/Edit, quality + Turbo) | ✓ | ✓ | ★ | 🔒 | ✓ | **HW** | T2I/Edit/Turbo Ulysses tested; FSDP tested only on Base BF16 without LoRA. [Details](#model-mage-flow-t2i-edit-quality-turbo) · [Workflow](../example_workflows/dgx-monarch-mage-flow-t2i.json) |
| Qwen Image 2.1 | ✓ | 🔒 | ★ | 🔒 | 🔒 | **HW** | Torch Flash only; Compressed caches were compared with the same cache settings in native ComfyUI, not with cache off. On ComfyUI 503d785f0 or later, cache device `auto` under dynamic VRAM refuses on Ulysses; use `gpu` or `cpu` ([TROUBLESHOOTING #134](TROUBLESHOOTING.md#134-a-qwen-image-21-ulysses-render-with-the-cache-device-auto-refuses-on-comfyui-503d785f0-or-later)). [Details](#model-qwen-image-2-1) · [Workflow](../example_workflows/dgx-monarch-qwen-image21-t2i.json) |
| Ernie-Image | ✓ | 🔒 | ★ | ✓ | ✓ | **HW** | cfg2 comparisons used equal-shaped prompts; unequal-prompt cfg2 has no reference comparison. [Details](#model-ernie-image) · [Workflow](../example_workflows/dgx-monarch-ernie-t2i.json) |
| Z-Image latent | ✓ | 🔒 | ★ | ✓ | ✓ | **HW** | cfg2 trims prompts of unequal token counts, but only equal-token prompts were compared; Ulysses degree must divide 30 heads. [Details](#model-z-image-latent) · [Workflow](../example_workflows/dgx-monarch-zimage-t2i.json) |
| Z-Image DCT PixelSpace | ✓ | 🔒 | ★ | ✓ | ✓ | **HW** | L2P is unsupported; DCT and latent checkpoints need different workflows. [Details](#model-z-image-dct-pixelspace) · [Workflow](../example_workflows/dgx-monarch-zimage-dct-t2i.json) |
| Lens | ✓ | 🔒 | ★ | ✓ | ✓ | **HW** | Asymmetric cfg2 is measured, an empty negative too; padded ring remains guarded. [Details](#model-lens) · [Workflow](../example_workflows/dgx-monarch-lens-t2i.json) |
| Omnigen2 | ✓ | ★ | ✗ | ★ | ✓ | **HW** | Ulysses is unsupported; ring+FSDP refuses. Auto cfg2 covers FP16 below 1.2 MP, and only a pair that ring2 would refuse. [Details](#model-omnigen2) · [Workflow](../example_workflows/dgx-monarch-omnigen2-t2i.json) |
| Anima | ✓ | 🔒 | ★⏳ | ✓ | 🔒 | **HW** | Use the supplied graph for cross-attention and masks. Since 2026-11-10 the Workers prepare the text as stock ComfyUI does, so one GPU folds the prompt and the negative into one call; cfg2 splits that call into two, one per rank, which is not the same math, so `auto` keeps Ulysses at every size. On 2026-11-11, with the first Spark capped at max 2100 MHz, one GPU, DP2, `auto` and Ulysses matched stock ComfyUI exactly and both FSDP presets matched their resident twins; ring2 and a trained LoRA have no record. The Ulysses mark's grant was withdrawn on 2026-11-10 to await a comparison against stock; that comparison is now recorded, and the mark stays as it is until the grant is restored. [Details](#model-anima) · [Workflow](../example_workflows/dgx-monarch-anima-t2i.json) |
| Boogu | ✓ | ★ | ★ | ✓ | ✓ | **HW** | Auto cfg2 covers FP8 below 1.2 MP when the prompt and the negative encode to different text rows, as on the shipped graph; such a pair uses per-conditioning cfg2 dispatch. An equal pair is measured, not the same math: one-step NRMS 0.014 to 0.025 against one GPU on cfg2 and full schedules diverging (2026-11-07), so `auto` keeps Ulysses for it, except on an MXFP8, NVFP4 or cast file, which stays on cfg2. [Details](#model-boogu) · [Workflow](../example_workflows/dgx-monarch-boogu-t2i.json) |
| PixelDiT / PiD | ✓ | ✗ | ★ | ✓ | ✓ | **HW** | Only BF16 was compared; quantized sequence sharding and cfg2 refuse. [Details](#model-pixeldit-pid) · [Workflow](../example_workflows/dgx-monarch-pixeldit-t2i.json) |
| Kandinsky5-Image | ✓ | 🔒 | ★ | ✓ | ✓ | **HW** | Use SD3 shift 3; preserve the native 16-channel latent. [Details](#model-kandinsky5-image) · [Workflow](../example_workflows/dgx-monarch-kandinsky5-image.json) |

### Video models

| Model | single | cfg2 | Ulysses | ring | FSDP | Status | Notes |
|---|:--:|:--:|:--:|:--:|:--:|:--:|---|
| LTX 2.3 (t2v) | ✓ | n/a | ★ | ✓ | ✓ | **HW** | Native RDMA remains NOT RUN / HOLD. uly2 at the shipped 1280x704x121 read one-step latent NRMS 0.0116 against one GPU on 2026-11-07 (0.012 to 0.014 over three geometries), traced to the per-head gate projection, which 1.5 runs at one GPU's rows. On 2026-11-11, with that change and the first Spark capped at max 2100 MHz, the same one-step latents matched one GPU exactly at the three geometries. [Details](#model-ltx-2-3-t2v) · [Workflow](../example_workflows/dgx-monarch-ltx-t2v.json) |
| LTX 2.3 (i2v/AV packed) | ✓ | ✗ | ★ | ✓ | ✓ | **HW** | Packed DP refuses; raw-latent acceptance excludes decoded quality. [Details](#model-ltx-2-3-i2v-av-packed) · [Workflow](../example_workflows/dgx-monarch-ltx-i2v-av.json) |
| LTX 2.5 (t2v/AV packed) | ✓ | ✗ | ★ | ✓ | 🔒 | **HW** | Packed DP/cfg2 refuse; FSDP and extended guide recipes lack passing output comparisons; see failed and incomplete tests below. [Details](#model-ltx-2-5-t2v-av-packed) · [Workflow](../example_workflows/dgx-monarch-ltx25-t2v.json) |
| Wan 2.1 (t2v) | ✓ | n/a | ★ | ✓ | ✓ | **HW** | The template rendered with all its steps, and after two of them at its full size uly2 was bytes equal to one GPU on 2026-12-31 ([record](VALIDATION.md#video-templates-2026-12-31)). [Details](#model-wan-2-1-t2v) · [Workflow](../example_workflows/dgx-monarch-wan-t2v.json) |
| Wan 2.2 (t2v, high/low) | ✓ | n/a | ★ | ✓ | ✓ | **HW** | BF16 and FP16 high/low were tested separately; FP8 T2V has not been compared. [Details](#model-wan-2-2-t2v-high-low) · [Workflow](../example_workflows/dgx-monarch-wan22-t2v.json) |
| Wan 2.2 (i2v) | ✓ | n/a | ★ | ✓ | ✓ | **HW** | The four-step LoRA test and no-LoRA FP8 test used different recipes. [Details](#model-wan-2-2-i2v) · [Workflow](../example_workflows/dgx-monarch-wan22-i2v.json) |
| Wan 2.2 TI2V 5B | ✓ | n/a | ★ | ✓ | ✓ | **HW** | One FP16 checkpoint, the only public file. At the shipped 20 steps one GPU is pixel-identical to stock for text to video, and uly2 to one GPU for text and image to video. Before 1.5.0 some clip lengths could differ a little between one Spark and two, by calculation 13, 17 and 21 frames at the template's size and CFG 5, not its 121 frames. With the correction 41 frames at CFG 1, such a length too, were bytes equal to one GPU on 2026-12-30. Ring, cfg2 and FSDP have not run on it. A start image keeps the first latent frame at its own timestep. [Details](#model-wan-2-2-ti2v-5b) · [Workflow](../example_workflows/dgx-monarch-wan22-ti2v.json) |
| Wan 2.1 (i2v) | ✓ | n/a | ★ | ✓ | ✓ | **HW** | The template rendered with all its steps, and after two of them at its full size uly2 was bytes equal to one GPU on 2026-12-31 ([record](VALIDATION.md#video-templates-2026-12-31)). The BF16/FSDP capacity alternative has no comparison. [Details](#model-wan-2-1-i2v) · [Workflow](../example_workflows/dgx-monarch-wan21-i2v.json) |
| Wan FlowRVS | ✓ | n/a | ★ | ✓ | ✓ | **HW** | Tested with synthetic clips. Use CFG 1 and no added noise for segmentation. [Details](#model-wan-flowrvs) · [Workflow](../example_workflows/dgx-monarch-wan-flowrvs.json) |
| Wan Bernini-R | ✓ | n/a | ★ | ✓ | ✓ | **HW** | FP8 high/low T2V only; fresh solver history per stage. [Details](#model-wan-bernini-r) · [Workflow](../example_workflows/dgx-monarch-wan-bernini.json) |
| Wan SCAIL Preview | ✓ | ✗ | ★ | ✓ | ✓ | **HW** | World-2 Ulysses only. The template rendered with all 40 steps, and after two of them at its full size uly2 was bytes equal to one GPU on 2026-12-31 ([record](VALIDATION.md#video-templates-2026-12-31)); ring and FSDP have not been tested on hardware. [Details](#model-wan-scail-preview) · [Workflow](../example_workflows/dgx-monarch-wan-scail.json) |
| Wan SCAIL2 | ✓ | ✗ | ★ | ✓ | ✓ | **HW** | Tested with synthetic conditioning. Supply both masks; the workflow produces one chunk. [Details](#model-wan-scail2) · [Workflow](../example_workflows/dgx-monarch-wan-scail2.json) |
| WanDancer | ✓ | n/a | ★ | ✓ | ✓ | **HW** | Two-pass FP8 tested; reference_latent is unsupported. [Details](#model-wandancer) · [Workflow](../example_workflows/dgx-monarch-wandancer.json) |
| Wan-Animate 2 | ✓ | n/a | ★ | 🔒 | 🔒 | **HW** | Warm INT8/BF16 workflows tested; FSDP, ring and cache have not been tested on hardware. [Details](#model-wan-animate-2) · [Workflow](../example_workflows/dgx-monarch-wan-animate2.json) |
| HunyuanVideo 1.5 (+SR) | ✓ | 🔒 | ★ | ✓ | 🔒 | **HW** | cfg2 with a prompt and a negative of different length runs one on each rank and read bytes equal to one GPU on 2026-12-27 (FP16 Video); SR uses explicit topology; FSDP unmeasured. [Details](#model-hunyuanvideo-1-5-sr) · [Workflow](../example_workflows/dgx-monarch-hunyuan-video.json) |
| CogVideoX 1.5 (t2v) | ✓ | ✓ | ★ | ✓ | ✓ | **HW** | Keep Model Sampling Discrete (DGX Monarch) in the graph; conditioning padded to at least 226 tokens; the tested 1.0-layout LoRA did not apply. The comparisons before 2026-12-27 ran without that node, and their pictures were noise. On that day the corrected template rendered as shipped on two Sparks, and its result is not noise. [Details](#model-cogvideox-1-5-t2v) · [Workflow](../example_workflows/dgx-monarch-cogvideox-t2v.json) |
| CogVideoX 1.5 (i2v) | ✓ | ✓ | ★ | ✓ | ✓ | **HW** | Keep Model Sampling Discrete (DGX Monarch) in the graph; use the ComfyUI BF16 I2V checkpoint; Diffusers loading and inpaint have not been compared. The comparisons before 2026-12-27 ran without that node, and their pictures were noise. On that day the corrected template rendered as shipped on two Sparks, and its result is not noise. [Details](#model-cogvideox-1-5-i2v) · [Workflow](../example_workflows/dgx-monarch-cogvideox-i2v.json) |
| CogVideoX 1.5 (inpaint) | ✓ | ✓ | ★ | ✓ | ✓ | impl | No inpaint comparison; no template yet. [Details](#model-cogvideox-1-5-inpaint) |
| Kandinsky5-Video Lite | ✓ | 🔒 | ★ | ✓ | ⚪ | **HW** | Use SD3 shift 5; FSDP unexercised. [Details](#model-kandinsky5-video-lite) · [Workflow](../example_workflows/dgx-monarch-kandinsky5-video-lite.json) |
| Kandinsky5-Video Pro | ✓ | 🔒 | ★ | ✓ | 🔒 | **HW** | FSDP validated for the 4096-dimension model; LoRA/FSDP unmeasured. [Details](#model-kandinsky5-video-pro) · [Workflow](../example_workflows/dgx-monarch-kandinsky5-video-pro.json) |
| MiniMax H3 (t2va/fl2va/ref2va AV) | 🔒 | ✗ | ★ | 🔒 | 🔒 | **HW** | Packed batch one; padded ring and Sol-Attn require waivers. On four Sparks `auto` takes uly4, on community runs not reproduced here. [Details](#model-minimax-h3-t2va-fl2va-ref2va-av) · [Workflow](../example_workflows/dgx-monarch-minimax-h3-t2va.json) |

## Image model details

<a id="model-krea2-raw-turbo"></a>

<a id="krea2-raw--turbo-wan-family-image-dit"></a>

### Krea2 (RAW+Turbo)

Detail status (`Krea2 (RAW+Turbo)`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-krea2-t2i.json).

**Tested configurations.** RAW/Turbo resident Ulysses, cfg2, and named BF16/FP8/INT8 paths, including blank-negative cfg2 and the FSDP comparisons linked below. Pure-Ulysses one-step renders on Torch Flash produced identical tensors to one GPU: RAW BF16 at 1536 and 1448 with odd and even text and image streams, at batch 2 and on the template, and the template on RAW INT8 ConvRot and Turbo FP8-scaled. Campaign K (2026-10-14) timed cfg2 on the template against one GPU and uly2: Turbo FP8-scaled at 1152, 1216, 1280, 1408 and 1536 square, plus a CFG 4.5 Euler control at 1536, RAW BF16 and RAW INT8 ConvRot at 1152, 1216, 1280 and 1536, and Turbo BF16 at 1536. Every cfg2 render read bit-identical to one GPU over the full schedule. The same campaign read the SAGE route at 1-step NRMS 0.030 to 0.058 against one GPU at 1152 to 1536. Auto now picks that route for FP8 above 2.36 MP, and from 1.2 MP at CFG 1 under a plain sampler.

**Known limitations.** Reference latents refuse cfg2 and sequence parallelism;
run reference-image renders on `single`. On two GPUs `single` is dp2, which
refuses a batch of one, so render one image on one GPU, with Init `mode=local`
and `gpus_per_host=1` ([TROUBLESHOOTING #16](TROUBLESHOOTING.md#16-single-preset-refuses-because-the-latent-batch-does-not-divide-dp)).
Padded ring needs a waiver and has no passing output comparison. Use NVFP4 only
with the checkpoint and settings listed in the test results.
LoRA on FSDP refuses class P: it needs `lora_low_rss` on, quantized shards
refuse by contract, and the RAW BF16 file's fp32-stored weights refuse because
they run as BF16. Run Krea2
LoRAs on a resident topology.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-krea2-raw-turbo).

**Workflow guidance.**

From 1.2 to 2.36 MP auto selects cfg2 for an FP8 or BF16 checkpoint at any
CFG other than 1, and at CFG 1 under a CFG++ sampler such as the template's
`euler_cfg_pp`, which keeps the unconditional pass, when a DGX Monarch
KSampler node names it. A prompt and a negative of equal text rows, a
ConditioningZeroOut of the positive included, fold into one call of two
entries on one GPU, which cfg2's two calls of one do not reproduce (one-step
NRMS 0.0104 to 0.040 on the pair, [equal pairs](VALIDATION.md#equal-pairs-krea2-qwen-2026-11-24)).
Since 2026-11-24 such a pair leaves cfg2 only where its fallback is bytes
equal to one GPU: on BF16 auto takes Ulysses (row 12, bytes equal), and on FP8
it stays on cfg2, because its fallback is the SAGE route (one-step NRMS 0.030
to 0.058); on four Sparks with an odd batch, where cfg2 cannot run, it takes
SAGE. A cfg2 render of a plain equal pair writes a log line; when cfg2 was
chosen by hand the browser also shows a notice, once per queued prompt. Nothing
marks the sampler node. [Support matrix](#support-matrix) names the pairs that
get neither. Only FP8-scaled was measured among the FP8 files;
MXFP8 and NVFP4 share its precision class. INT8 renders keep Ulysses: their
cfg2 read bit-identical but no faster than Ulysses below 1536 (0.97x to
1.03x) and 1.08x faster at 1536, so choose cfg2 explicitly only where a size
favours it. Below 1.2 MP no Krea2 row matches, so auto takes the
generic uly2 fallback; above 2.36 MP it selects Ulysses, with SAGE on an FP8
checkpoint, which needs sageattention on each worker. At CFG 1 a plain sampler
drops the unconditional pass, so cfg2 has nothing to split, and auto selects
Ulysses, with SAGE on FP8 from 1.2 MP. A Sampler Custom graph names no
sampler, so auto treats it the same way at CFG 1. On cfg2,
asymmetric prompts are padded automatically; combined Ulysses+cfg has no such
padding and refuses them. A zeroed negative is real conditioning and stays
unmasked: its own zero rows are never taken for padding. Correction
(2026-11-24): before 1.5.0, a zeroed negative shorter than the prompt (the
ConditioningZeroOut of an empty prompt) ran on cfg2 at the prompt's row count,
pad rows and all, where stock calls it at its own; on the pair that read
one-step NRMS 0.0358 against one GPU at 1280 square. The pad now stamps each
conditioning's own row count and the forward cuts to it. A zeroed negative as
long as the prompt is not padded; on the pair it read one-step NRMS 0.0104
against one GPU (2026-11-24). One GPU folds such a pair of equal text rows
into one batch-2 call where cfg2 makes two batch-1 calls, the difference the
[equal-pair records](VALIDATION.md#campaign-k-equal-pairs) show on other
families; each cfg2 rank's call is stock's own call for its conditioning
(bytes equal on CPU). So on BF16 auto takes Ulysses for an equal
pair, which read bytes equal to one GPU there.

<a id="model-kroma"></a>

### Kroma

Detail status (`Kroma`): **HW**.

Kroma is a Krea2 fine-tune. The v0.3.1 Turbo OPD release is a complete
checkpoint: it needs no separate Krea2 diffusion checkpoint or Kroma LoRA.
It uses the existing `krea2` adapter, model detection and quantized loader.
The similarly named Chroma uses a different architecture.

**Workflows.** [BF16 text-to-image](../example_workflows/dgx-monarch-kroma-t2i.json),
[INT8 text-to-image](../example_workflows/dgx-monarch-kroma-t2i-int8.json), and
[two-pass 2x upscale](../example_workflows/dgx-monarch-kroma-t2i-upscale.json).

**Required files.** Install the same files under each worker's ComfyUI model
directories and on the driver. The driver reads the diffusion checkpoint's
header and artifact identity even when its weights load on workers.

| File | ComfyUI directory | Purpose |
|---|---|---|
| `kroma-v0.3.1-turbo-opd.safetensors` | `models/diffusion_models` | Official unquantized checkpoint, 26.28 GB; BF16 weights with FP32 components |
| `kromaKrea2_opd.safetensors` | `models/diffusion_models` | Alternative INT8 workflow filename; select your own compatible Kroma conversion |
| `qwen3vl_4b_bf16.safetensors` | `models/text_encoders` | Qwen3-VL encoder; set CLIPLoader type to `krea2` |
| `qwen_image_vae.safetensors` | `models/vae` | Official sample VAE |

Download links, byte sizes and SHA-256 hashes are in
[the artifact manifest](../example_workflows/artifacts.toml). The INT8 row is a
placeholder for a conversion you supply, so it carries no link, size or hash;
[the test record](VALIDATION.md#evidence-kroma) lists the tested file's SHA-256.
Its source remains unverified: a filename does not establish its release or quantizer.
Preserve its embedded quantization metadata. INT8 ConvRot requires ComfyUI
and comfy-kitchen support for `int8_tensorwise` with rotation; changing the
UNET loader's weight dtype does not create that conversion. Leave weight dtype
at `default`. The shipped graph uses only core ComfyUI and DGX Monarch nodes.

**Starting settings.** The [pinned upstream model card](https://huggingface.co/lodestones/Kroma/blob/734ec29814972997fa29a1cd313863a2e5e9921c/README.md)
recommends 8-12 steps, CFG 1.0-1.5 and mu 1.15 for Turbo OPD. The templates
adapt the [official quantized sample graph](https://huggingface.co/lodestones/Kroma/blob/734ec29814972997fa29a1cd313863a2e5e9921c/samples/output_00001.png):
1024×1024, 8 steps, CFG 1, `euler`, `simple`, denoise 1, `EmptyLatentImage`
and `ConditioningZeroOut` for the negative input. Describe the subject, scene,
lighting and composition in the positive prompt. These are upstream starting
settings, not a measured optimum across all prompts or resolutions.

ComfyUI's Krea2 configuration already sets the Flux-style mu to 1.15.
Keep that native sampling configuration; the SD3 sampling-shift node changes
the sampling model and does not express the same parameter. The template
uses plain Euler, so CFG 1 omits the unconditional pass. Substituting a CFG++
sampler changes that behavior and requires reconsidering the negative input.

The upscale graph decodes the first result, scales pixels 2x with Lanczos,
re-encodes with the same VAE, and refines for 4 steps at denoise 0.2 with
Euler/simple and CFG 1. This reproduces the sample's processing stages;
it costs another sampling pass and can change details.

**Parallel modes and validation.** `auto` uses the Krea2 topology policy:
one local device without a cluster, or Ulysses on a configured pair for the
shipped graphs. BF16 and INT8 use Torch Flash. Plain Euler at CFG 1 has no
unconditional pass for cfg2 to split. At other CFG values, or under a CFG++
sampler, `auto` still keeps Ulysses: Krea2's cfg2 row 15 excludes Kroma. The
shipped negative zeroes the positive conditioning, so both have the same shape,
and one GPU evaluates them in one batch-2 call where cfg2 makes two batch-1
calls. On 2026-10-16 at CFG 1.5, 1152 and 1536 square, cfg2 read one-step NRMS
0.009 to 0.011 against one GPU and its full renders diverged. With an empty
text negative it matched one GPU exactly and ran 1.24x to 1.31x faster than
`uly2`, but the shipped graphs do not use that negative. `auto` recognizes
Kroma by the merge record in the BF16 release's header; a Kroma file saved
without that record reads as Krea2 and can take row 15, so select `uly2`
there. Explicit `cfg2` still runs. [The cfg2 comparison](VALIDATION.md#kroma-cfg2)
records the tested settings. Reference-image conditioning requires `single`
(for a batch of one, with `mode=local` and `gpus_per_host=1`); padded ring
retains the Krea2 waiver boundary. LoRA remains untested and retains the
[Krea2 restrictions](#model-krea2-raw-turbo). The full 8-step BF16 and local
INT8 graphs at 1024×1024 matched
their own stock one-GPU references exactly under pure Ulysses on two GPUs.
The BF16 upscale graph also matched through its 4-step 2048×2048 refinement
at denoise 0.2. Conditioning, latents and decoded pixels were identical;
[comparisons and limits](VALIDATION.md#evidence-kroma) record the tested
artifacts and settings. The INT8 comparison uses the same conversion on both
sides; it does not measure quantization error against BF16 or establish the
conversion's upstream version. The one-step 1040×1040 padding control and a
one-step Krea2 RAW control also matched stock exactly.

For manual FSDP, use `uly2+fsdp` with batch size 1 for BF16 or local INT8
text-to-image or the BF16 2x-refinement graph. All three full workflows matched
their own stock references exactly, including both stages of refinement.
This qualifies the tested manual FSDP mode; peak memory and speed benefits
were not measured. The shipped `auto` setting and resident policy are unchanged.
`dp2+fsdp` with batch size 2
is **CHECK**: both checkpoints passed the normal FSDP reload proof and returned
the expected batch, but their latents and decoded pixels differed from stock
batch 2. Cross-group rank identity is not applicable to those independent DP
images. See the [FSDP comparisons](VALIDATION.md#kroma-manual-fsdp) for scope,
metrics and batch-shape diagnostics.

The upscale graph is batch 1 only. On the tested ComfyUI revision, its native
`VAEEncode` treats an IMAGE batch as video frames for this VAE: two input images
become one latent batch item after temporal rounding. Both stock and candidate
therefore reach refinement with batch 1, and `dp2+fsdp` correctly refuses it.
Increasing the initial batch widget does not enable independent DP2 refinement.

**Upstream and license.** [Kroma repository](https://huggingface.co/lodestones/Kroma)
and [Krea 2 Community License](https://github.com/krea-ai/krea-2/blob/main/docs/KREA-2-COMMUNITY-LICENSE).
The repository metadata names that license; its older README footer says MIT.
The template does not relabel the model weights as MIT.

<a id="model-chroma"></a>

<a id="chroma-flux-family-dit"></a>

### Chroma

Detail status (`Chroma`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-chroma-t2i.json).

**Sampling.** The template sets shift 1 with Model Sampling AuraFlow (DGX Monarch), as the creator's ComfyUI workflow does. Without that node ComfyUI's default applies, about 3.16. The readings and times below were taken at that default. At shift 1 the template ran on two Sparks on 2026-12-27: the first 4 of its 26 steps on uly2 were bytes equal to ComfyUI's own nodes on one GPU, and all 26 steps gave the same latent on uly2 and on cfg2 ([VALIDATION](VALIDATION.md#evidence-chroma)).

**Tested configurations.** BF16 pure Ulysses at 1024 and 1536 and named multi-step controls; cfg2 through the mask-trim path; named FP8 and INT8 controls. Campaign K (2026-10-14) timed cfg2 on BF16, FP8-mixed and INT8 ConvRot at 1152, 1216 and 1280 square, bit-identical to one GPU. Those comparisons used the shipped pair, whose text rows differ; a BF16 pair of equal rows read NRMS 0.034 on cfg2. FSDP support is separate from these resident comparisons.

**Known limitations.** These comparisons do not cover ring, hybrid, effective masks, other precisions or NVFP4. NVFP4 needs its waiver even though one uneven cfg2 pair reads exact under it.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-chroma).

**Workflow guidance.**

Below 1.64 MP auto selects cfg2 for BF16, FP8 and INT8 checkpoints when the
prompt and the negative encode to different text rows, at any CFG other than
1 and at CFG 1 under a CFG++ sampler that a DGX Monarch KSampler node names.
An equal pair takes Ulysses on BF16 and INT8: the uly2 fallback below 1.2 MP
and row 22 from 1.2 MP. Row 22 read BF16 in exact decoded pixels against a
same-build one-GPU render at 1024 and 1536 on 2026-10-02, a pair of equal rows
included, and INT8 bit-identical in Campaign K against row 0 of a same-build
dp2 render, the one-GPU reference. On FP8 an equal pair takes the uly2
fallback below 1.2 MP and keeps cfg2 from 1.2 to 1.64 MP, where Ulysses would
run SAGE (one-step NRMS 0.057 to 0.078 against that reference). That is a rule,
not a ranking: the 0.034 reading of an equal pair on cfg2 is BF16, and no FP8
equal pair has been measured on both routes. An MXFP8, NVFP4 or cast file
keeps cfg2 on two Sparks at every size below 1.64 MP, which logs a notice. At
1.64 MP and above, such as 1296 square (1.68 MP), auto selects Ulysses for every format,
with SAGE on FP8, which needs sageattention on each worker. 1280 square is
1.638 MP, just below that size. The mask and NVFP4 guards still apply.

<a id="model-radiance"></a>

### Radiance

Detail status (`Radiance`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-radiance-t2i.json).

**Tested configurations.** FP32 at 1024x1024 on Ulysses, ring2 and cfg2, including a 30-step render; Ulysses with odd-length text; FSDP against ordinary residency with the BF16 core and two replicated FP32 parameters.

**Known limitations.** An explicit cfg2 preset refuses prompts of unequal lengths on the Worker, before its first model call, because the pad mask has no latent grid in pixel space, unless an entry ships its own keep-mask, or several combined prompts meet a negative of the same lengths, such as their Conditioning Zero Out copy: both leave the pair unpadded. Chroma's fixes and controls cover Radiance only on the paths tested on Radiance. Radiance shares Chroma's rows, but `auto` reads the pixel-space latent and skips the cfg2 rows for a prompt and a negative of different text rows, so such a pair takes Ulysses (uly2 on two GPUs). The sampler records every entry's rows and keep-masks, so a pair of two entries, a ControlNet, a timestep range or an area is read as the Worker reads it, and such a pair with a keep-mask, or with the same rows on both sides, keeps cfg2, but combined prompts take Ulysses where a mask hides a row, and so does a pair with a ControlNet on one side only. A full-precision file loaded without a cast, an INT8 file, and an FP8 file below 1.2 MP take Ulysses for every pair, the shipped template's included. Only a conditioning that record cannot read at all keeps cfg2 where Chroma's rows keep an equal pair, and the Worker refuses it if its rows differ and no entry ships a keep-mask (pick uly2 for such a graph). Radiance cfg2 was compared at 1024 only. Two Radiance checkpoints in the dual-model guider refuse on cfg2 (class P) before the first step, because only Ideogram4 gives each rank one of the two; this release keeps that refusal. No render of two Radiance checkpoints has been compared with one GPU on any layout.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-radiance).

<a id="model-ideogram4"></a>

<a id="ideogram4-pixeldit-head_dim-256"></a>

### Ideogram4

Detail status (`Ideogram4`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-ideogram4-t2i.json).

**Tested configurations.** Ulysses comparisons for the named FP8, BF16, INT8 ConvRot and MXFP8 pairs. Dual-model cfg2 has its own FP8 pair reference comparison and finite render, and explicit cfg2 was tested on the shipped graph for the BF16, INT8 ConvRot, MXFP8 and NVFP4-mixed pairs: one-step NRMS 0.0 against one GPU on Torch Flash, cuDNN and SAGE_AUTO. Other precisions do not inherit these cfg2 results. The NVFP4 limit below applies to the sequence-split presets, which read 0.10 to 0.13 on the shipped graph and 0.26 to 0.28 on the LoRA test graph in the same campaign. Pure-Ulysses one-step renders of the FP8-scaled conditional model at CFG 1 produced identical tensors to one GPU at 1024 and 1040 with 283 and 284 text rows, and with `uly2+fsdp` at 1024. A one-step uly2 probe of the shipped dual-model graph at CFG 7 produced identical tensors to one GPU on the BF16, FP8 and INT8 pairs. That graph also rendered on `uly2+fsdp` for the BF16, FP8 and INT8 pairs, one record each, identical to its resident twin. On 2026-11-03, on one GPU, the fp8_scaled pair read one-step NRMS 0.161 against the BF16 pair, past the 0.10 floor, and sampled 35 percent faster; `fp8_matrix_mult = "on"` left it identical, and the loader's `fp8_e4m3fn_fast` moved it to 0.178 ([VALIDATION](VALIDATION.md#fp8-compute-paths-the-other-cells-2026-11-03)). That gap is the file's quantization: the uly2 and cfg2 results above compare each pair with itself on one GPU.

**Known limitations.** NVFP4 is over the fidelity limit. Ring is not automatic.
Under the default `auto_gate=first_use`, FSDP refuses a dual-model request,
because the clean-reload proof reloads one model; `auto_gate=off` runs it under
FSDP with slab and low-RSS residency off. The first-use gate cannot run on
cfg2, where each rank holds one of the two models, so a cfg2 render uses stock
residency. On cfg2 both models must sample with the same settings, since each
rank steps by its own model's: with a model sampling node on one of them, or
two nodes that differ, the render refuses (class P), unless the node only
repeats the model's own values. Use `uly2`, which gives ComfyUI's picture. The
shipped workflows carry no such node. `cfg2+fsdp` refuses for this family on
every setting. A Ulysses degree that does not divide the 18 attention heads,
such as `uly4`, refuses after the load and before any forward binds
([docs/TROUBLESHOOTING.md
#137](TROUBLESHOOTING.md#137-an-ideogram4-render-on-a-ulysses-degree-that-does-not-divide-18-heads-refuses-after-the-load-and-before-any-forward-binds)).
No claim extends to other artifacts or kernels.

**ComfyUI 0.48.0.** ComfyUI 0.48.0 rebuilt how Ideogram
4's forward packs its rows (ComfyUI commit `7f20a415`): it projects the
prompt, [Ideogram 4.6](#model-ideogram46)'s reference images and the image apart and joins them,
and runs the final layer on the image rows alone. Older releases projected
one packed stream. The sharded forward reads which of the two the installed
ComfyUI has and builds it the same way; on a ComfyUI with neither, it refuses
at the first forward, before any collective
(class P, [DESIGN 5.9](DESIGN.md#59-refusal-taxonomy-what-a-typed-refusal-is-allowed-to-do)). A one-GPU
topology runs stock's own forward.

The same commit changed one of the 13 text encoder layers Ideogram 4 reads:
the last one now comes before the encoder's final norm. So an Ideogram 4
render on ComfyUI 0.48.0 or later does not match one made on an older
ComfyUI, stock or sharded, and a stock render kept from an older ComfyUI is
no longer the one to compare against. It also gave Ideogram4Scheduler an `alpha` widget,
the schedule's resolution shift. Its default, 0.5, is the value older
releases used, and the template holds it. ComfyUI 0.45 to 0.47 lack the
widget: Studio, the sweep converter and this pack's frontend extension skip
it there (`src/dgx_monarch/stock_widget_drift.py`).

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-ideogram4).

**Workflow guidance.**

For dm-cfg2, use the unconditional loader, dual-model guider and custom
sampler; leave the negative input unconnected for the text-free unconditional
pass. Connect both loaders to one DGX Monarch Init. Since 1.5.0 the dual-model
guider refuses two loaders whose Init nodes hold different settings; 1.4.0 used
the conditional model's Init and ignored the other. Each rank holds one
checkpoint; single/DP instead keeps both on each rank. Leave the
resident-adoption input unconnected under dm-cfg2. The shipped workflow leaves
`sync_ulysses` on, as every shipped workflow does. Until 1.5.0 it shipped with
the setting off. The setting changes nothing on xfuser 0.7.0 or 0.8.0, whose
Ulysses all-to-all never receives it
([Adapters](ADAPTERS.md#what-an-adapter-provides)), but it is part of a setup's
identity, so that one difference rebuilt the setup on every move between this
workflow and another on the same topology, and both models loaded from disk on
the way back ([TROUBLESHOOTING #33](TROUBLESHOOTING.md#33-a-live-topology-or-residency-policy-change-times-out-while-retiring-a-large-resident)).
A workflow saved from the older template keeps the old setting; turn it on in
the Init node to match. The first render after this change runs the identity
gate again, because a gate verdict covers one setting. The records under Test
results were taken with it off. With it on the shipped graph gave the same
latent on 2026-11-12 (dev `e77694c`, the first Spark under its stability clock
cap, max 2100 MHz, highest reading 2093 MHz), and its unconditional model
stayed loaded across a render of another template
([VALIDATION](VALIDATION.md#found-on-the-release-build)). The first render of
this dual-model graph runs the identity gate over both models, and its PASS
covers only that pair; on cfg2 the gate cannot run, so a cfg2 render uses stock
residency. Its JSON caption reaches CLIP Text Encode through a link from Text
(Multiline): typed into CLIP Text Encode's own box, the browser's dynamic
prompt pass would strip its braces. On a Ulysses or ring topology the worker
runs TORCH_FLASH in place of a cuDNN or sage kernel named on the Init node,
because neither carries head dimension 256.

<a id="model-ideogram46"></a>

### Ideogram 4.6

Detail status (`Ideogram 4.6`): **HW**.

**Recommended workflows.** [Text to image](../example_workflows/dgx-monarch-ideogram46-t2i.json)
and [image edit](../example_workflows/dgx-monarch-ideogram46-edit.json).

**Tested configurations.** The BF16 file with all its 12 steps, on 2026-12-30: ComfyUI's
own nodes, one GPU and `uly2` gave bit-identical latents at 1024, 1040 and 2048
square, at 1184x1760, and with one and three reference pictures; at 4096 square one GPU
equals `uly2`. The INT8 ConvRot file equals ComfyUI's own nodes on one GPU, and one GPU
equals `uly2` once the file's attention pins are emptied there. Both workflows as
shipped gave the same pictures on one GPU and on the pair. A further picture took 83 s
on one Spark and 51 s on two for text to image at 1664x2496, and 21 and 13 s for an
edit at 1024 square. At 4096 square the sampling alone took 618 and 409 s.
`uly2+fsdp` equals `uly2` at 1024 square.

**What differs from Ideogram4.** It is the same architecture, so the adapter is
Ideogram4's and the header reads as `ideogram4`, but it runs one model without
CFG: Basic Guider (DGX Monarch) in the place of the Dual Model Guider, and no
second, unconditional file. It also takes reference pictures. It needs ComfyUI
0.48.0 or newer on the driver and every Worker, which is newer than the 0.45.0
that this pack asks for.

**Settings.** The vendor publishes one preset, and both workflows carry it: 12
steps, `euler`, and Ideogram 4 Scheduler at mu 1.25, std 2.25 and alpha 0.25.
The defaults of that node are for Ideogram 4. Sides are multiples of 16, or of
32 for a reference picture, from 256 up, with at most 4096x4096 pixels in all
and a ratio of at most 6 to 1. References may hold 20,480 tokens in all, one for
each 32x32 pixels. The text to image workflow renders 1664x2496, about 4 MP,
from two number nodes that set the latent, the scheduler and Magic Prompt.

**Magic Prompt.** The model was trained on JSON captions. ComfyUI's Ideogram 4.6
Magic Prompt writes one from a plain request, with the vendor's LoRA on the
Qwen3-VL 8B text model, and the text model without the LoRA then encodes it. All
of that runs on the driver. The LoRA goes in through ComfyUI's Load LoRA (Text
Encoder), because Load LoRA (Model and CLIP) also needs a stock model. Its seed is
fixed, so a new picture seed keeps the caption and ComfyUI's cache answers it.
A new request costs time: it writes two answers for text to image, a brief and then
the caption, and one for an edit. On 2026-12-30 that took 71 and 19 s on a DGX
Spark with the FP8 text model that the workflows load, and 106 and 26 s with the
BF16 one, at about 15 and 11 tokens a second. The size goes into the
request, so a new size writes a new caption.
The If/Else Switch set to false sends the request as it is written, for a JSON
caption of your own.

**Edits.** Set Reference Multi Latent hands the pictures to the model. Keep its VAE
input wired: without it ComfyUI leaves the pictures out and says nothing. Ideogram
4.6 Snapback then puts back the pixels that the edit did not change; it needs the
edited picture as its reference. For more pictures, wire each to the next image
input of both Magic Prompt and Set Reference Multi Latent.

**The INT8 file.** `ideogram_4.6_int8_convrot.safetensors` pins ComfyUI's approximate
INT8 attention on 27 of its 34 layers. One GPU keeps the pins, as ComfyUI does,
and two Sparks drop them, so the two give different pictures: NRMS 0.11 to 0.23
apart without a reference picture and 0.02 to 0.05 with one. Without the pins they are
bit-identical. The INT8 file is the faster one, 38.5 s of sampling at 2048 square on two
Sparks against 49.5 for BF16. The workflows load the BF16 file, which pins nothing, so
one Spark and two give the same picture.

**Known limitations.** cfg2 refuses (class P): without CFG there is nothing to split. A
row count that two Sparks cannot share evenly, which depends on the caption and the
size, refuses on `ring2` (class K) unless waived; use `uly2`, which `auto` takes.
`uly2+fsdp` renders the same picture and left about 6 GiB more free on each Spark, but
took 21.7 s of sampling at 1024 square where `uly2` took 12.7.
As on Ideogram4, a Ulysses degree that does not divide the 18 heads refuses, and sharded
attention runs Torch Flash. A LoRA on the picture model, a batch above one and the
other files of the model have not been tested.

**Licence.** The weights are gated and under the Ideogram 4.6 Non-Commercial
licence, which allows commercial use only below US$1M of total annual revenue.
Accept it on the page of `ideogram-ai/Ideogram-4.6-dev-Comfy` before you download.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-ideogram46).

<a id="model-flux-1-dev"></a>

### Flux 1 Dev

Detail status (`Flux 1 Dev`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-flux1-t2i.json).

**Tested configurations.** BF16 Ulysses at 1024 and 1448, including odd image grids and 313/316 text rows; BF16 FSDP against ordinary residency; one two-LoRA FSDP stack using low-RSS baking.

**Known limitations.** XLabs-format LoRAs do not apply; use converted LoRAs. A padded ring or hybrid render refuses unless waived. Unlisted LoRA and artifact combinations are not covered.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-flux-1-dev).

<a id="model-flux-1-schnell"></a>

### Flux 1 Schnell

Detail status (`Flux 1 Schnell`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-flux1-t2i.json). Use the shared Flux graph with the Schnell checkpoint, CFG 1 and its four-step schedule.

**Tested configurations.** BF16 at 1024x1024 on Ulysses and ring2, with a completed four-step render; BF16 FSDP against ordinary residency.

**Known limitations.** The padded Schnell path is unmeasured. Keep CFG at 1.0: the checkpoint is guidance distilled.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-flux-1-schnell).

<a id="model-flux2"></a>

### Flux2

Detail status (`Flux2`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-flux2-t2i.json).

**Tested configurations.** FP8-mixed Ulysses at 1024 and padded 1040 square; BF16 Ulysses+FSDP against an independent stock reference. Three BF16 FSDP+LoRA cold/warm runs completed, but lack reference output.

**Known limitations.** The LoRA records lack a completed resident-reference
comparison, so output accuracy is unknown. Quantized-shard LoRA-on-FSDP and
fp32-island dtype mismatches refuse by contract. Padded ring and hybrid
renders are guarded. Large BF16 loads can also use the slab-resident route. In
the earlier campaign, on the capped head beside the driver's
text encoder, the resident fp8mixed Ulysses path that auto selects mostly
refused class C: all six explicit uly2 and ring2 records, and 5 of 6
lever-free auto records. The store now places stock weights at load time and checks memory against the
full placement peak. A hardware test of that path admitted the load and rendered.
UltraTex conditioning on FLUX.2 Klein Base 9B runs on one GPU, uly2 and
uly2+fsdp only ([UltraTex](#model-ultratex)).

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-flux2).

<a id="model-flux-3-klein"></a>

### FLUX.3 Klein

Detail status (`FLUX.3 Klein`): **HW**.

FLUX.3 Image Klein is Black Forest Labs' 5.6B-parameter image model with the
Qwen3-VL-4B text encoder and the Flux 2 autoencoder. Two checkpoints share the
`flux3` adapter: this step-distilled one, whose pinned file names carry `_sd_`,
and [FLUX.3 Klein Base](#model-flux-3-klein-base). Every ComfyUI this release
supports (0.45.0 or newer) loads both; their files are listed in
[INSTALL](INSTALL.md#model-files-required-by-each-template).

**Recommended workflow.** [Text to image](../example_workflows/dgx-monarch-flux3-klein-t2i.json)
and [image editing](../example_workflows/dgx-monarch-flux3-klein-edit.json):
16 steps, CFG 1, `euler`, `simple`, the settings of the model card and the
vendor's reference code, at 1024×1024 for text to image. The model was
distilled for 4 to 16 steps; keep to that range and to Euler, because it reads
its next sigma off the schedule. 16 divides the 10,000-row sigma table
ComfyUI builds, so the `simple` scheduler lands on the vendor's schedule.
ComfyUI's own templates for this model run 16 too. Plain Euler at CFG 1 never
evaluates the negative.

| File | ComfyUI directory | Purpose |
|---|---|---|
| `flux3_image_klein_sd_bf16.safetensors` | `models/diffusion_models` | Step-distilled BF16 DiT, 11.10 GB |
| `qwen3vl_4b_bf16.safetensors` | `models/text_encoders` | Qwen3-VL-4B encoder; set CLIPLoader type to `flux3` |
| `flux2-vae.safetensors` | `models/vae` | Flux 2 VAE |

The [artifact manifest](../example_workflows/artifacts.toml) lists the
download links, byte sizes and SHA-256 hashes, including the INT8 ConvRot and
NVFP4 files the testing graphs name. The DiT files come from the gated
`black-forest-labs/flux-3-image-klein-comfy` repository, which has renamed them
since: there this file is now `flux3-image-klein-bf16.safetensors`, and a name
with `-base-` is the base model ([both names of every
file](#flux3-image-klein-vendor-files)). The edit graphs scale
each reference to about 1 MP with stock nodes before encoding it; the render
takes its size from the first reference. Cite references in the prompt as
`<ref_image_0>`, `<ref_image_1>` in the order they are chained.

**Tested configurations.** On two GPUs with Torch Flash, uly2 one-step
latents were bit-identical to stock ComfyUI on one GPU at 1024 and 1536 square
in BF16 and NVFP4 and on the odd 1040 and 1552 grids in BF16. Full 16-step
renders were bit-identical to one GPU from 1024 to 1536 square, and the
shipped text-to-image graph matched stock exactly. On uly2 the INT8 ConvRot
file equaled stock running a copy with its pins removed. ring2 read one-step
NRMS 0.052 against one GPU on the ladder, under the 0.10 floor but not
identical, and 0.026 to 0.183 in the scoped sweep, over the floor for NVFP4
text to image, so use uly2. In that sweep the NVFP4 edit on uly2 read
one-step NRMS 0.117 against one GPU, over the floor. Those edit readings came
from one kernel switch in comfy-kitchen, which the fused-norm parity change
closes (Known limitations below): after it the five edits tested on 2026-10-16
matched stock, and uly2 text to image at 512 and 704 square matched one GPU.
Those edits ran BF16 at one step, four on uly2 and the base E1 on dp2. On
2026-12-27 an NVFP4 edit with this file, 2 steps on uly2, was bytes equal to one
GPU.
`uly2+fsdp` equaled resident uly2 in BF16 and INT8. A synthetic rank-4 LoRA
hot-swapped from 0.5 to 0.8 without a load and read NRMS 0.0499 at one step
against stock's LoRA loader. CPU tests compare the two-rank sharded forward
with stock ComfyUI's on tiny real models. The
[2026-10-15 and 2026-10-16 record](VALIDATION.md#evidence-flux-3-klein) lists
every comparison; [BENCHMARKS](BENCHMARKS.md#flux3-klein-one-gpu-uly2-and-cfg2-2026-10-15-to-2026-10-16-head-capped)
has the walls.

**Known limitations.** The INT8 ConvRot files pin comfy-kitchen's INT8
attention, an approximate kernel, on 33 blocks. In a world of one GPU the file renders
with that kernel, as stock ComfyUI does, and asks nothing; dp2, which needs a
batch of 2, asks for the Sol-Attn waiver, and cfg2 asks for it and then refuses at
CFG 1, as with any file ([TROUBLESHOOTING #117](TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel));
uly2 drops the pins and runs exact attention, which stock ComfyUI cannot do
with that file. The two differ a little, and the render record says which
ran: "kept" for the pins, "dropped" for exact attention. NVFP4 refuses FSDP, and
it is a capacity choice: uly2 NVFP4 equals one-GPU NVFP4, which is not a
fidelity claim against BF16. The diffusers-layout `variants/fp8r` file loads
in stock ComfyUI with its scales dropped and is refused
([TROUBLESHOOTING #120](TROUBLESHOOTING.md#120-a-render-refuses-because-comfyui-would-drop-the-checkpoints-weight-scales)).
No public LoRA existed at release; a synthetic rank-4 LoRA tested hot swap
and the Gate. Before the fused-norm parity change, BF16 one-reference edits
on uly2 passed the one-step floor but were not identical to stock, NVFP4 edits
read over it, and uly2 text to image at 704 square or below differed too. The
cause was comfy-kitchen's fused AdaLN, which picks its CUDA kernel by a call's
rows: a rank normalized its piece of a span in a smaller call than stock's
call for the whole span. Each such call now runs at stock's size. On hardware
on 2026-10-16 the five edit legs then matched stock, and text to image at 512
and 704 square matched one GPU; the edit legs ran BF16 at one step, and the
NVFP4 edit followed on 2026-12-27, bytes equal too. The change gives each rank stock's full normalization
work, about 2 to 4 percent of a uly2 step by an op-level estimate. The prompt
upsampler that the vendor's graphs run by default is a separate 9.7 GB model on
the driver that no shipped graph loads. A graph that runs it has its file in
the driver estimate like every text encoder it runs, at 1.15 times its size,
but not the room it takes while it writes the caption; a loader that feeds only
the side a switch does not select is not priced. In the 2026-10-15 test the
driver Spark's lowest sampled available memory was 44.6 GiB with it, still
falling when sampling stopped, and 54.9 GiB without it. The step-distilled
model reruns the five reference blocks every step on every rank, so
references cost more per step than on the base model. A grid with an odd row
count pads: uly2 and single render it, and padded ring or hybrid refuses
unless waived. An unscaled reference sets the render size from
the source file with no limit, so keep the scale node. The step-distilled
model reads the sampler's whole sigma schedule each step. Every stock
sampler node hands it over. A custom sampling path that does not fails in
stock ComfyUI with a `KeyError`, as it does on single, cfg2 and dp2; under
sequence parallelism dgx-monarch refuses it before the first block instead.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-flux-3-klein).

**Upstream and license.** [Model card](https://huggingface.co/black-forest-labs/flux-3-image-klein)
and [ComfyUI files](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy),
both gated. The weights are under the FLUX Kommunity License v1.0, which the
repositories carry; read it before commercial use. The Qwen3-VL encoder is
Apache-2.0.

<a id="model-flux-3-klein-base"></a>

### FLUX.3 Klein Base

Detail status (`FLUX.3 Klein Base`): **HW**.

The undistilled checkpoint of [FLUX.3 Klein](#model-flux-3-klein), on the
same adapter, encoder and VAE.

**Recommended workflow.** [Text to image](../example_workflows/dgx-monarch-flux3-klein-base-t2i.json)
and [image editing](../example_workflows/dgx-monarch-flux3-klein-base-edit.json):
25 steps, CFG 3.5, `euler`, `simple`, at 1024×1024 for text to image. 25 is the
step count tested here; the vendor's model card and ComfyUI's own text to image
template use 50 at the same CFG, for more detail in about twice the time. Both
counts divide ComfyUI's sigma table. The negative is the encoding
of an empty prompt, as the vendor's reference code uses; in the edit graph it
carries the same references as the positive.

| File | ComfyUI directory | Purpose |
|---|---|---|
| `flux3_image_klein_bf16.safetensors` | `models/diffusion_models` | Base BF16 DiT, 11.08 GB |
| `qwen3vl_4b_bf16.safetensors` | `models/text_encoders` | Qwen3-VL-4B encoder; set CLIPLoader type to `flux3` |
| `flux2-vae.safetensors` | `models/vae` | Flux 2 VAE |

In the vendor's repository this DiT is now `flux3-image-klein-base-bf16.safetensors`. The name nearest to the pinned one there, `flux3-image-klein-bf16.safetensors`, is the step-distilled model: nothing stops it on these graphs, and 25 steps at CFG 3.5 do not fit it ([both names of every file](#flux3-image-klein-vendor-files)).

**Tested configurations.** As [FLUX.3 Klein](#model-flux-3-klein), on the
same dates and kinds of test: uly2 one-step latents were bit-identical to
stock on one GPU, full 25-step renders to one GPU from 1024 to 1536 square on
a one-block prompt and a 355-word one, and the shipped text-to-image graph to
stock. ring2 read one-step NRMS 0.011 on the ladder and 0.015 to 0.057 in the
scoped sweep. The NVFP4 edit on uly2 read one-step NRMS 0.019 against one GPU
in that sweep, within the floor; after the fused-norm parity change, the edits
tested on hardware on 2026-10-16 matched stock; they ran BF16 at one step, and
the NVFP4 edit of this file has not run since. cfg2 is a measured topology: it matched one
GPU exactly on prompts that encode past one 80-row block. On prompts that fit
one it read one-step NRMS 0.009 to 0.031 and every full render diverged,
because one GPU batches the two calls there and cfg2 cannot. `uly2+fsdp`, `cfg2+fsdp` and `dp2+fsdp` equaled their
resident twins, and `mode=local` on one GPU equaled stock. On every Worker the
base model computes its text and reference streams once per conditioning, as
stock ComfyUI does ([VALIDATION](VALIDATION.md#evidence-flux-3-klein-base)).

**Known limitations.** As [FLUX.3 Klein](#model-flux-3-klein), except three
step-distilled points: the base model computes its reference streams once per
conditioning, it does not read the sampler's sigma schedule, and its NVFP4
edits stayed within the one-step floor on uly2 even before the fused-norm
parity change, so they can run on uly2 or, with `mode=local` and
`gpus_per_host=1`, on single. A prompt that encodes past one 80-row block does not batch with the
empty negative, so ComfyUI runs the two as separate calls and cfg2 gives each
rank one. A shorter prompt batches with the negative on one GPU, so cfg2
differs from it: within the one-step floor, while full renders diverge. Auto
has no cfg2 row for FLUX.3; cfg2 is an explicit, measured choice.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-flux-3-klein-base).

**Upstream and license.** [Model card](https://huggingface.co/black-forest-labs/flux-3-image-klein-base),
gated, under the FLUX Kommunity License v1.0.

<a id="model-moss-image-sft"></a>

### MOSS-Image SFT

Detail status (`MOSS-Image SFT`): **HW**.

MOSS-Image is the OpenMOSS team's 5B-parameter single-stream text-to-image
model, with the Qwen3.5-9B text encoder and the FLUX.2 small decoder as its
VAE. Three checkpoints share the `moss_image` adapter: this supervised
fine-tune, [MOSS-Image Base](#model-moss-image-base) and lodestones'
[Kromoss](#model-kromoss). Every ComfyUI this release supports (0.45.0 or
newer) loads them; their files are listed in
[INSTALL](INSTALL.md#model-files-required-by-each-template).

**Recommended workflow.** [Text to image](../example_workflows/dgx-monarch-moss-image-t2i.json)
and [layout text to image](../example_workflows/dgx-monarch-moss-image-layout-t2i.json):
`euler` and ComfyUI's `normal` scheduler at the vendor's 50 steps, CFG 3 and
shift 5, at 1024×1024. ComfyUI's `normal` schedule lands within 0.0005 of the
vendor pipeline's sigmas at 50 steps, where `simple` sits 0.069 off, and at
the same seed the two render different images of the same prompt. The
negative is the tag list the vendor's guide recommends; the model card's
default is an empty negative. A Skip Layer Guidance (DGX Monarch) node
skips layer 22 (zero-based) on the negative pass at every step, as the
vendor's pipeline does. The vendor reports that layers 24 and 26 can also
help, and that without the skip an image looks more realistic but can lose
fine detail; clear the node's `single_layers` to turn it off. ComfyUI's
MOSS-Image configuration sets the sampling shift to 5, the vendor's value, so
the graph has no shift node. Keep that native shift: Model Sampling SD3
(DGX Monarch) applies multiplier 1000, which renders noise on this model's
multiplier-1.0 configuration, so dgx-monarch refuses it
([TROUBLESHOOTING #128](TROUBLESHOOTING.md#128-model-sampling-sd3-dgx-monarch-refuses-on-a-family-whose-comfyui-sampling-multiplier-is-10)). The vendor recommends 1 to 2 MP with sides
that are multiples of 16, and reports that 0.25 to 4 MP works. English
prompts work best and Chinese is supported. Put text to render in double
quotes; a line break in the prompt sets a line break in the rendered text.
The layout graph's prompt is a JSON layout that reaches CLIP Text Encode
through a link from Text (Multiline): typed into CLIP Text Encode's
own box, the browser's dynamic prompt pass would strip its braces. The vendor
marks layout prompts experimental.

**Required files.** Install the same files under each Worker's ComfyUI model
directories and on the driver. The driver reads the diffusion checkpoint's
header and artifact identity even when its weights load on Workers.

| File | ComfyUI directory | Purpose |
|---|---|---|
| `moss_image_sft_bf16.safetensors` | `models/diffusion_models` | SFT BF16 DiT, 10.16 GB |
| `qwen3.5_9b_bf16.safetensors` | `models/text_encoders` | Qwen3.5-9B encoder, 19.31 GB; set CLIPLoader type to `moss_image` |
| `flux2-vae_small.safetensors` | `models/vae` | FLUX.2 small decoder; not the `flux2-vae.safetensors` the Flux 2 and FLUX.3 templates name |

The [artifact manifest](../example_workflows/artifacts.toml) lists the
download links, byte sizes and SHA-256 hashes, including the INT8 ConvRot DiT
files and the INT8 ConvRot encoder `qwen3.5_9b_int8_convrot.safetensors` that
the testing graphs name. The files come from the ungated `Comfy-Org/MOSS-Image`
repository. The encoder runs on the driver and is the largest file the graph
loads. The loader preflight prices it beside the DiT's load (a `moss_image`
row since 2026-11-05; before that this family had none). Comfy-Org also publishes the encoder as INT8 ConvRot
(9.75 GB) and W4A8 GPTQ (7.34 GB); Comfy-Org's own ComfyUI templates use the
W4A8 file, which no graph here names and no test here has loaded.

**Tested configurations.** On two GPUs with Torch Flash on 2026-10-21, uly2
one-step latents were bit-identical to stock ComfyUI on one GPU from 512 to
2048 square, on both joint parities where both ran, on the odd 1040 grid, at
batch 2 and with a 6,347-row prompt. Full 50-step renders were bit-identical
to one GPU from 1024 to 2048 square with the skip on, and at 1024 with it off,
and the shipped graphs, the layout graph included, matched stock exactly over
the full schedule. Those renders ran on the `simple` scheduler; on `normal`
the SFT graph's uly2 render again matched one GPU and stock. `uly2+fsdp` at
prefetch depths 1 and 2, `cfg2+fsdp` and `dp2+fsdp` equaled their resident
twins, and `mode=local` equaled stock. On the INT8 ConvRot files uly2 drops
the pins and, after the INT8 dispatch fix, was bit-identical to a copy with
the pins removed, on one GPU and on stock at one step at 1024 and 1536 square,
and on one GPU over the full schedule at 1024; before the fix, on the same
day, it read one-step NRMS 0.027 to 0.036. cfg2 with the skip off split a
prompt and a negative of different lengths bit-identical to one GPU, and an
equal-length pair read one-step NRMS 0.023 to 0.026. ring2 without a LoRA read
one-step NRMS 0.0025 to 0.031 against one GPU, and 0.023 to 0.026 against
stock on an even joint stream; with a LoRA it read 0.0034 to 0.045. The scoped
sweep of the 14 MOSS-Image graphs passed all 252 cells. CPU tests compare the
two-rank sharded forward with stock ComfyUI's on tiny real models, and kernel
tests on one GB10 GPU check comfy-kitchen's fused norm and INT8 linears on
every rank's window. The
[2026-10-21 record](VALIDATION.md#evidence-moss-image-sft) lists every
comparison;
[BENCHMARKS](BENCHMARKS.md#moss-image-one-gpu-and-uly2-2026-10-21-to-2026-10-22-head-capped)
has the walls.

**Known limitations.** The INT8 ConvRot files pin comfy-kitchen's INT8
attention, an approximate kernel, on all 42 blocks. In a world of one GPU the file
renders with that kernel, as stock ComfyUI does, and asks nothing; cfg2, which
refuses first while the template's skip is on, and dp2, which needs a batch of 2,
ask for the Sol-Attn waiver ([TROUBLESHOOTING #117](TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel));
uly2 drops the pins and runs exact attention, which stock ComfyUI cannot do
with that file, and matches a one-GPU render of a copy with the pins removed.
The two differ a little, and the render record says which ran: "kept" for
the pins, "dropped" for exact attention. On uly2, ring and cfg2 only BF16 and INT8 ConvRot
run: an NVFP4 file, and an fp8 `weight_dtype` cast on a BF16 file, refuse
class P there and run on single and dp2. The joint stream holds every image
row and every text row, so an odd total pads at world 2: uly2 and single
render it, and padded ring or hybrid refuses unless waived. ring2 on an
unpadded stream is measured, not the same math, so use uly2. ring2 with a
LoRA is not supported: on 2026-10-21 every first-use Gate ceremony of ring2
with a LoRA that reached a verdict failed, six in all, and each quarantined
the low-RSS LoRA residency for its pair until an explicit Gate retest of that
pair passes
([TROUBLESHOOTING #35](TROUBLESHOOTING.md#35-identity-gate-reports-errorinconclusive-after-a-prior-pass)).
On ring2 the first render of a process and a later one differed without a LoRA
too. 1.5.0 corrects that, as OmniGen2 showed on 2026-12-30; this model has not
run on ring2 since ([VALIDATION](VALIDATION.md#ring2-later-render)). Auto has no cfg2
row for MOSS-Image. The shipped graphs carry the layer-22 skip, and cfg2
refuses while it is on ([TROUBLESHOOTING #126](TROUBLESHOOTING.md#126-skip-layer-guidance-dgx-monarch-refuses-on-cfg2-on-a-sequence-parallel-family-that-does-not-apply-block-replacement-or-with-a-two-checkpoint-guider)): inside its window
ComfyUI runs the conditional and unconditional passes as two separate
calls, and cfg-parallel can split only a call that carries both. With the
skip off, MOSS-Image publishes its text as a regular condition, so ComfyUI
runs a prompt and a negative of different lengths as two calls and cfg2
gives each rank one, bit-identical to one GPU on hardware; a pair of equal
length batches into one call on one GPU, and cfg2 read one-step NRMS 0.023
to 0.026 against it, so cfg2 earns no automatic row
([DESIGN 5.4](DESIGN.md#54-topology--auto-mode)). On the Kromoss BF16 file,
with the classic bake of earlier releases, each Kromoss DMD LoRA baked to stock
ComfyUI's classic merge on every key, and against stock with the same LoRA a
render read one-step NRMS 0.0365 to 0.0635 at strengths 0.8 and 1.0, because
stock's default DynamicVRAM loader applies the LoRA at cast time. This release
bakes the weight that cast computes. On 2026-12-27 all 8 steps of the Kromoss BF16
file with the DMD2 LoRA at 1.0 were bytes equal to ComfyUI's own nodes, on uly2 and
on one GPU; the DMD LoRA and other strengths were not read again
([TROUBLESHOOTING #145](TROUBLESHOOTING.md#145-a-lora-render-on-a-worker-differs-from-stock-comfyui)).
SFT and Base with a LoRA rendered the same on uly2 and one GPU. An INT8 file
with a LoRA refuses class P on every topology, before any bake: stock
ComfyUI's own classic loader, with DynamicVRAM off, bakes the LoRA into the
INT8 weights and rendered the Kromoss INT8 file with its DMD2 LoRA about 1.0
NRMS from its default, the bake dgx-monarch ran until this release, and the
refusal stays until a hardware run measures the new one
([TROUBLESHOOTING #129](TROUBLESHOOTING.md#129-a-moss-image-int8-grouped-int8-or-convrot-w4a4-render-with-a-lora-refuses-on-every-topology)).
The slab rung with a LoRA has not run on hardware.
On 2026-10-20 ComfyUI's RoPE scaling options for MOSS-Image
(commit b9b290e43) and its color and depth control (commit e3bee7ffc, the
`MOSSImageControl` node) were on ComfyUI master only, in no release, and no
shipped graph uses either. The control LoRA widens the model's input, so
dgx-monarch refuses it before any bake ([TROUBLESHOOTING #127](TROUBLESHOOTING.md#127-a-lora-that-changes-a-weights-shape-refuses-before-any-bake)).
On 2026-10-22 ComfyUI master added edit LoRAs (commit 60aade0bb): the Text
Encode MOSS-Image Edit node attaches reference images to the conditioning,
and every image and text row attends to rows that come from them. No
hardware test has compared a cluster edit with stock, so a render with
reference images refuses class P on every topology but one GPU; run edits
with `mode=local`, `gpus_per_host=1` and topology `single`, which runs
ComfyUI's own forward ([TROUBLESHOOTING #130](TROUBLESHOOTING.md#130-a-moss-image-render-with-reference-images-refuses-on-every-topology-but-one-gpu)).
On 2026-10-23 ComfyUI added the node's `image_strength` (commit 9fe7ef764,
in v0.43.0): when the text encoder sees the images, a strength other than
1.0 adds a bias to their tokens' attention that the sharded kernel cannot
apply, so such an edit refuses class P under sequence parallelism
([TROUBLESHOOTING #135](TROUBLESHOOTING.md#135-a-moss-image-edit-with-an-image-strength-other-than-10-refuses-under-sequence-parallelism)). No shipped graph uses the edit node.
On 2026-10-22, on ComfyUI a071826fd, a one-GPU edit in each of the three
edit formats was bit-identical to stock, and with the reference cache it ran
2.119 s a step against stock's 2.142; no cluster edit with reference images
has run on hardware.
The same day the text-to-image sharded forward on that commit was
bit-identical on uly2, in BF16 and pin-stripped INT8, to one GPU at one step
and over 50 steps and to stock at one step
([VALIDATION](VALIDATION.md#moss-image-on-comfyui-a071826fd)).
On 2026-10-27, on ComfyUI 426f5eea, an SFT edit at strength 0.5 with no VAE,
which carries the bias and no reference images, refused class P at the
driver before dispatch on uly2 and ring2. On single and cfg2, and in row 0
of a dp2 batch of two, it was bit-identical to stock on one GPU at one step
and over 50 steps, and at one step it differed from the same edit at
strength 1.0, so the bias reached the forward. Text-to-image uly2 on that
commit stayed bit-identical to one GPU at one step and over 50 steps, and to
stock at one step
([VALIDATION](VALIDATION.md#moss-image-bias-on-comfyui-426f5eea)).
The same seed does not reproduce the vendor's diffusers pipeline image,
because that pipeline draws its own noise and rounds its sigmas to the 1000
training sigmas. Comfy-Org's
ComfyUI templates can rewrite the prompt with the encoder model itself; no
shipped graph does, and that generation's driver memory is outside the
driver estimate. Community reports describe faint vertical color stripes
across smooth areas in SFT output that Base does not show; ComfyUI has no
fix for them, and no test here has measured them.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-moss-image-sft).

**Upstream and license.** [Model card](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT),
[ComfyUI files](https://huggingface.co/Comfy-Org/MOSS-Image) and
[source](https://github.com/OpenMOSS/MOSS-Image). The weights and the vendor's
code are under the Apache License 2.0, as the repositories' metadata and model
cards state. The Qwen3.5-9B encoder is Apache-2.0. The VAE file holds the same
bytes as Black Forest Labs' [FLUX.2 Small Decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder),
which is Apache-2.0.

<a id="model-moss-image-base"></a>

### MOSS-Image Base

Detail status (`MOSS-Image Base`): **HW**.

The base checkpoint of [MOSS-Image SFT](#model-moss-image-sft), on the same
adapter, encoder and VAE. The vendor says it had no post-training or
distillation of inference settings such as CFG.

**Recommended workflow.** [Text to image](../example_workflows/dgx-monarch-moss-image-base-t2i.json):
`euler` and ComfyUI's `normal` scheduler at the vendor's 50 steps and CFG 3,
at 1024×1024, with the vendor's tag negative and the same layer-22 skip. The vendor finds
CFG 3 enough for long prompts and suggests raising it, up to 6, for short
ones.

| File | ComfyUI directory | Purpose |
|---|---|---|
| `moss_image_base_bf16.safetensors` | `models/diffusion_models` | Base BF16 DiT, 10.16 GB |
| `qwen3.5_9b_bf16.safetensors` | `models/text_encoders` | Qwen3.5-9B encoder; set CLIPLoader type to `moss_image` |
| `flux2-vae_small.safetensors` | `models/vae` | FLUX.2 small decoder |

**Tested configurations.** As [MOSS-Image SFT](#model-moss-image-sft), on the
same date and kinds of test: uly2 one-step latents were bit-identical to
stock on one GPU at 1024, 1040 and 1536 square, full 50-step renders to one
GPU at 1024 and 1536 square, and the shipped graph to stock over the full
schedule. FSDP rests on the scoped sweep, where BF16 and INT8 `uly2+fsdp`
equaled resident uly2; no other FSDP test ran Base. INT8 uly2 was
bit-identical to the pin-stripped copy after the INT8 dispatch fix. With the
Kromoss DMD2 LoRA at 8 steps Base rendered, and against stock with the same
LoRA it read NRMS 0.449, recorded. No test rendered Base on the `normal`
scheduler; the CPU and kernel tests listed for
[MOSS-Image SFT](#model-moss-image-sft) cover this checkpoint too.

**Known limitations.** As [MOSS-Image SFT](#model-moss-image-sft), apart from
the color stripes, which the reports do not find in Base.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-moss-image-base).

**Upstream and license.** [Model card](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base),
under the Apache License 2.0.

<a id="model-kromoss"></a>

### Kromoss

Detail status (`Kromoss`): **HW**.

Kromoss is lodestones' full fine-tune of
[MOSS-Image Base](#model-moss-image-base) at 1024 px. It keeps the
architecture, encoder and VAE, so it runs on the `moss_image` adapter and the
same files. The similarly named Kroma is a Krea2 fine-tune on a different
architecture ([Kroma](#model-kroma)).

**Workflows.** [Text to image at 50 steps](../example_workflows/dgx-monarch-kromoss-t2i.json)
and [8 steps with the DMD2 LoRA](../example_workflows/dgx-monarch-kromoss-t2i-turbo.json).
The full model takes the MOSS-Image settings: 50 steps, CFG 3, `euler`,
`normal`, the vendor's tag negative and the layer-22 skip. With either of the
repository's LoRAs, `kromoss_8-steps-dmd2-lora.safetensors` (the vendor's
recommendation) or `kromoss_8-steps-dmd-lora.safetensors`, use 8 steps,
CFG 1, `euler`, `simple`, strength 1 and one LoRA at a time; the vendor
reports that 4 steps also works. The repository names the two files
`8-steps-dmd2-lora.safetensors` and `8-steps-dmd-lora.safetensors`; save them
under the manifest's names. Plain Euler at CFG 1 never evaluates the
negative, so the 8-step graph zeroes it, carries no skip node, and leaves
cfg2 nothing to split.

| File | ComfyUI directory | Purpose |
|---|---|---|
| `kromoss_bf16.safetensors` | `models/diffusion_models` | Kromoss BF16 DiT, update 11000, 10.16 GB |
| `kromoss_8-steps-dmd2-lora.safetensors` | `models/loras` | 8-step DMD2 LoRA, 1.19 GB, for the 8-step workflow |
| `qwen3.5_9b_bf16.safetensors` | `models/text_encoders` | Qwen3.5-9B encoder; set CLIPLoader type to `moss_image` |
| `flux2-vae_small.safetensors` | `models/vae` | FLUX.2 small decoder |

The manifest pins `lodestones/Kromoss` at revision `7f9bb7b06d7b`, update
11000 of the fine-tune, published on 2026-10-20. The vendor has published new
weights under the same file names several times since 2026-10-18, so a file
from another revision has a different SHA-256, `check_artifacts.py --hash`
reports it, and no test record covers it. The repository's encoder and VAE
hold the same bytes as Comfy-Org's.

**Identity.** dgx-monarch reads Kromoss, MOSS-Image Base and MOSS-Image SFT as
one family, `moss_image`: their BF16 headers hold the same tensor names,
dtypes and shapes and no metadata, and their INT8 headers likewise, so no
header field tells them apart. The manifest and each test record name a file
by its SHA-256, and the first-use Gate binds a PASS to the file's name and a
sampled fingerprint of its bytes ([TRUST](TRUST.md)), so each checkpoint earns
its own PASS. A dated result for one checkpoint does not
cover another. Unlike Kroma, which auto recognizes by the merge record in its
header, Kromoss can take no checkpoint-specific auto rule.

**LoRA.** Both LoRAs were distilled from MOSS-Image Base and hold the same
bytes as lodestones' `MOSS-Image-Base-8-steps-dmd` release. Each is rank 128
in FP32 on every block's q, k, v, o and feed-forward projections, with
separate q, k and v keys that ComfyUI maps onto the fused `qkv` weight. The
vendor's diffusers recipe applies a LoRA unmerged and warns that merging it
into BF16 weights loses part of the delta to rounding. Stock ComfyUI applies
it to each weight when the layer casts it, and dgx-monarch bakes the weight
that cast computes ([TROUBLESHOOTING #145](TROUBLESHOOTING.md#145-a-lora-render-on-a-worker-differs-from-stock-comfyui)), so a render on the pair is compared with stock
ComfyUI, not with the unmerged pipeline. On 2026-10-21 dgx-monarch's bake of
either LoRA on the BF16 file, then ComfyUI's classic merge, equaled stock
ComfyUI's classic merge on every patched key, the FSDP bake and the hot swap
between them each gave the resident bake's render, and the un-bake gave the
render without the LoRA. The vendor's card says the INT8 file works with them,
and stock ComfyUI on one GPU runs that pair with its default DynamicVRAM
loader. With DynamicVRAM off, stock's classic bake rendered the INT8 file with
DMD2 about 1.0 NRMS from that default. dgx-monarch's bake was the classic one
then; no hardware run has measured the new bake on this file, so dgx-monarch
still refuses a LoRA on the INT8 file on every topology
([TROUBLESHOOTING #129](TROUBLESHOOTING.md#129-a-moss-image-int8-grouped-int8-or-convrot-w4a4-render-with-a-lora-refuses-on-every-topology)).
LoRA on FSDP keeps the [shared FSDP rules](#fsdp-precision-and-residency).

**Tested configurations.** As [MOSS-Image SFT](#model-moss-image-sft), on
2026-10-21: uly2 one-step latents were bit-identical to stock on one GPU at
1024, 1040 and 1536 square, full 50-step renders to one GPU at 1024 and 1536
square, and the shipped 50-step graph to stock over the full schedule.
`uly2+fsdp` equaled resident uly2, and ring2 on an even joint stream read
one-step NRMS 0.023 against stock. With the DMD2 and DMD LoRAs at 8 steps,
uly2 equaled one GPU inside dgx-monarch and ran 1.51x faster; against stock
with the same LoRA it read one-step NRMS 0.0365 to 0.0635 at strengths 0.8 and
1.0, and the 8-step graphs, shipped and testing, read 0.36 to 0.37 after 8
steps, recorded. cfg2 on the 8-step graph refused class P. No test rendered
the 50-step graph on the `normal` scheduler. The CPU and kernel tests listed
for [MOSS-Image SFT](#model-moss-image-sft) cover the architecture
([VALIDATION](VALIDATION.md#evidence-kromoss)).

**Known limitations.** As [MOSS-Image Base](#model-moss-image-base), ring2 with
a LoRA included. The INT8
ConvRot file `kromoss_int8_convrot.safetensors` pins comfy-kitchen's INT8
attention on all 42 blocks, as the Comfy-Org INT8 files do.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-kromoss).

**Upstream and license.** [Kromoss repository](https://huggingface.co/lodestones/Kromoss).
The weights, both LoRAs and the bundled pipeline code are under the Apache
License 2.0, which the repository's metadata, model card and LICENSE file
carry.

<a id="model-p-h3-image"></a>

### p-h3-image

Detail status (`p-h3-image`): **HW**.

p-h3-image is PrunaAI's image model on MiniMax H3: text to image at 8 MP in 8
steps without CFG, and edits with up to 8 input images. ComfyUI supports it
since 0.44.0 (#17506), with its own text encoder (a Qwen3-VL-4B fine-tune that
reads five
hidden layers through a text connector), its own VAE (the H3 encoder with a
one-frame decoder) and the conditioning node `PH3ImageConditioning`. The DiT
adds no class: ComfyUI builds it as `MiniMaxH3` from H3's keys, so this project
reads it as `minimax_h3` and runs it on the [MiniMax H3](#model-minimax-h3-t2va-fl2va-ref2va-av)
adapter, with the H3 rules for batch, cfg2, dp2, padded ring and FSDP. No
second adapter exists, because ComfyUI hands both checkpoints to one model
class and one forward.

**Workflow.** [Text to image](../example_workflows/dgx-monarch-p-h3-image.json)
follows the vendor's own text-to-image workflow on the BF16 DiT, text encoder
and VAE, with the W4A8 prompt upsampler, so that one Spark holds the set:
ModelSamplingMiniMaxH3 (DGX Monarch) at 1.0 and 1.0, the vendor's
8-step grid typed into ManualSigmas, `euler` through Basic Guider (DGX
Monarch) at CFG 1, and 2912 square. The request box feeds the prompt
upsampler, which runs on the driver through ComfyUI's Generate Text with
greedy decoding, and Preview as Text shows the prompt the model gets. The
vendor says the model renders full, specific prompts much better than short
ones, so keep the upsampler on. Keep the `Aspect ratio:` line equal to the
canvas. The box holds the upsampler's two-line input, as in ComfyUI's own
template, so the If/Else switch set to false sends both lines to the model.
The vendor's workflow sends only the request there: it keeps the box plain
and adds the `Aspect ratio:` line in a Format Text node on the upsampler's
branch. This template has no Format Text node, because Studio would read its
text as a second prompt, so with the switch false, delete the two labels and
keep only the request text in the box. Other
8 MP sizes are 3360x2496 (4:3), 3552x2368 (3:2) and 3872x2176 (16:9), with the
sides swapped for portrait. For an edit, wire images to p-h3-image
Conditioning: `image_1` is the image to edit, the rest are references, and the
VAE encodes each on the driver. Edits have no testing graph. On 2026-11-05 a
one-image edit on uly2 was pixel-identical to the same edit on one rank; no
edit has been compared with stock.

**The shift.** The vendor's workflows and ComfyUI's own set both MiniMax H3
flow shifts to 1.0 through ComfyUI's ModelSamplingMiniMaxH3 node, which
patches a stock MODEL and cannot connect to DGXM_MODEL.
ModelSamplingMiniMaxH3 (DGX Monarch) carries its two widgets, and every Worker
applies ComfyUI's own node to its render clone, so the paired video and audio
sampling and the two shift keys the H3 forward reads are stock's. Without it
the Workers would sample at H3's defaults, 12.0 and 3.0. The image latent is
one video latent frame beside two audio latent frames, and an H3 video latent
never has one frame, so the driver refuses that latent, class P, when no H3
shift reaches the model, Fleet KSampler (DGX Monarch) included, and every
Worker repeats the check from the loaded model. The driver logs
`minimax_h3: one-frame image latent (p-h3-image) at shifts 1.0 and 1.0` when
the shift is there ([TROUBLESHOOTING #144](TROUBLESHOOTING.md#144-a-p-h3-image-render-or-modelsamplingminimaxh3-dgx-monarch-refuses)).

**Sharding.** At 2912 square the image is 8,281 video rows, two audio rows
per audio frame and the prompt's text rows in one packed stream, which
Ulysses splits as it splits an H3 clip; an odd total pads one row that the
exact pad exclusion drops, and padded ring refuses class K. At world 1 the
Worker keeps the stock forward. On CPU, the H3 sharded forward at world 1
returned the stock forward's bits on the image graph: text to image, an odd
latent, and edits with one and two references, at shifts 1.0 and 1.0 and at
12.0 and 3.0 (`tests/test_p_h3_image_comfy_exactness.py`). That is not a
uly2 record; the hardware ladder in [VALIDATION](VALIDATION.md#evidence-p-h3-image)
is.

| File | ComfyUI directory | Purpose |
|---|---|---|
| `p-h3-image_bf16.safetensors` | `models/diffusion_models` | BF16 DiT, 40.5 GB, the template's default |
| `p-h3-image_int8_convrot.safetensors` | `models/diffusion_models` | INT8 ConvRot DiT, 21.2 GB |
| `p-h3-image_w4a8.safetensors` | `models/diffusion_models` | W4A8 DiT, 13.4 GB |
| `p-h3-image_text_encoder_bf16.safetensors` | `models/text_encoders` | BF16 text encoder, 9.1 GB; CLIPLoader type `minimax` |
| `p-h3-image_text_encoder_int8_convrot.safetensors` | `models/text_encoders` | INT8 ConvRot text encoder, 5.1 GB |
| `p-h3-image_text_encoder_w4a8.safetensors` | `models/text_encoders` | W4A8 text encoder, 3.6 GB |
| `p-h3-image_vae_bf16.safetensors` | `models/vae` | BF16 VAE, 5.6 GB, the template's default |
| `p-h3-image_vae_int8_convrot.safetensors` | `models/vae` | INT8 ConvRot VAE, 3.1 GB |
| `p-h3-image_prompt_upsampler_bf16.safetensors` | `models/text_encoders` | BF16 prompt upsampler, 19.3 GB; CLIPLoader type `minimax` |
| `p-h3-image_prompt_upsampler_int8_convrot.safetensors` | `models/text_encoders` | INT8 ConvRot prompt upsampler, 9.7 GB |
| `p-h3-image_prompt_upsampler_w4a8.safetensors` | `models/text_encoders` | W4A8 prompt upsampler, 6.7 GB, the template's default; CLIPLoader type `minimax` |
| `p-h3-image_lora_bf16.safetensors` | `models/loras` | The LoRA that turns MiniMax H3 FL2VA into p-h3-image, 2.0 GB |

Every file comes from `PrunaAI/P-H3-Image-Comfy`, which is not gated; the
[vendor files](#p-h3-image-vendor-files) section names the commit, the paths
and the checksums. The vendor says files of different precisions mix freely.

**Quantizations.** The INT8 ConvRot DiT reads as `int8` and stores
`int8_tensorwise` ConvRot layers, as the H3 INT8 files do. The W4A8 DiT
stores 4-bit weights with an FP8 scale per 16 inputs in 168 `asym_w4a8_int8`
layers and keeps 40 sensitive layers, the token refiner's among them,
`int8_tensorwise`; it reads as `w4a8`, both from its header and once loaded.
No p-h3-image file pins an attention kernel. On 2026-11-05, with comfy-kitchen
0.2.40, which carries the W4A8 layout and its CUDA kernels, the W4A8 file
rendered on GB10, pixel-identical to stock. No probe could attach
to the actor, so the record names the kernels by the file's layout and
comfy-kitchen's dispatch, not by a trace. The 168 `asym_w4a8_int8` layers run
comfy-kitchen's own W4A8 kernels, its codebook GEMV for a few rows and its
chunked GEMM otherwise, and reach the INT8 GEMM call only on the fallback
where a chunked kernel declines, which dequantizes the weights to INT8 first.
The [INT8 GEMM kernel](#int8-gemm-kernel) option therefore covers the 40
`int8_tensorwise` layers, and the W4A8 layers only on that fallback. FSDP
refuses the W4A8 file at launch, class P, because its grouped layers have no
shard layout. The prompt upsampler and the text encoder run on the driver in
stock ComfyUI, so their quantizations change no Worker path.

**Residency.** MiniMax H3 is outside the families automatic slab residency
vouches for, so under `auto` every p-h3-image file loads through the stock
path, as H3 does. A LoRA change on the BF16 or INT8 ConvRot DiT un-bakes
lazily; the W4A8 file's grouped layers are outside the formats the lazy
un-bake restores, so a LoRA change there reloads the file.

**LoRA.** `p-h3-image_lora_bf16.safetensors` holds rank 128 on the 50 blocks'
`out_proj`, `fc1` and `fc2` and rank 384 on their fused `qkv_proj`, and the
same on the token refiner's two blocks, for MiniMax H3's FL2VA DiT. ComfyUI's own p-h3-image templates load it at strength 1.0 on
`minimax_h3_fl2va_pruned_int8_convrot.safetensors` with the INT8 ConvRot text
encoder and VAE and the W4A8 upsampler, and the vendor's LoRA workflows load
it on the BF16 FL2VA file. Its shapes are the DiT's own, so the LoRA shape
guard admits it. Load LoRA (DGX Monarch) bakes each weight to the one
ComfyUI's template computes when it applies the LoRA at cast time
([TROUBLESHOOTING #145](TROUBLESHOOTING.md#145-a-lora-render-on-a-worker-differs-from-stock-comfyui)).
Before that fix the Workers baked it with ComfyUI's classic merge, and on
2026-11-05 the testing graph `dgx-monarch-test-p-h3-image-lora` on one rank
read NRMS 0.077 against ComfyUI's own `image_p_h3_t2i` recipe at one step and
0.257 at 8 steps. On the new bake the same render is pixel-identical to that
recipe at one step and at 8, and `auto` on the pair is pixel-identical to one
rank. Do not put the LoRA on a p-h3-image DiT: the release already carries it.

**Decode.** The p-h3-image VAE decodes one frame, so Worker-assisted VAE
decode leaves it on the driver with one line saying why
([TROUBLESHOOTING #140](TROUBLESHOOTING.md#140-a-vae-decode-did-not-split-over-the-workers)).

**Memory.** The driver holds the text encoder, the upsampler and the VAE beside
the DiT on the head: about 21 GB with the template's W4A8 upsampler, about 34
GB with all three in BF16. Under `auto` the DiT loads at
the first render, after the driver has loaded those three, and a stock load of
the 37.7 GiB BF16 DiT needs about 79 GiB more while it places the weights. With
the BF16 upsampler the loader preflight prices that sum at 119.8 GiB with the 5
GiB floor, so on one Spark with about 111 GiB free that set refuses before
anything loads.
The refusal names what would fit: `p-h3-image_int8_convrot.safetensors` or
`p-h3-image_w4a8.safetensors` in the UNET loader,
`p-h3-image_prompt_upsampler_int8_convrot.safetensors` or
`p-h3-image_prompt_upsampler_w4a8.safetensors` in the upsampler's CLIPLoader,
the If/Else switch set to false, or a pair with the Init node's topology set
to `uly2+fsdp`, which `auto` never picks, whose first render runs the gate's
clean-reload proof, where the head holds half the DiT. On the pair under `auto` the head's
Worker holds the whole DiT, as on one Spark, so the pair alone does not fit it.
The refusal also offers the Load with slab residency card: slab places no host
copy, so that load prices at 78.3 GiB, and at 90.9 GiB once the render's own
activations (12.6 GiB at one rank, for the 8,285 rows of its 2912x2912 frame)
are counted beside it, and fits. That card is the way to run the BF16 upsampler
on one Spark. On 2026-11-05 on one Spark, with the BF16 upsampler, the refusal
came 4.7 s after the queue with nothing loaded, 119.8 GiB against
109.6 GiB, 10.2 GiB short, and each way it names but the INT8 ConvRot DiT rendered:
the slab card, whose image was pixel-identical to the same graph on stock
residency; the W4A8 DiT; the W4A8 upsampler beside the BF16 DiT; and the
switch set to false. On the pair,
`uly2+fsdp` after its Identity Gate PASS rendered pixel-identical to one rank.
With the switch false the graph does not load the upsampler and the price
does not charge it.

**Known limitations.** No edit has been compared with stock; the uly2 edit
matched one rank. On stock residency the BF16 DiT
and the BF16 upsampler do not fit one Spark together. A re-queue in the same
driver whose loader ComfyUI kept is priced at the sampler, after the
upsampler has loaded, so a box short for the upsampler's own load beside a
held DiT is not caught
([TROUBLESHOOTING #52](TROUBLESHOOTING.md#52-driver-side-footprint-preflight-refused-a-render)). ComfyUI's MiniMax H3 Context Windows gain
nothing on one frame.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-p-h3-image).

**Upstream and license.** [P-H3-Image-Comfy](https://huggingface.co/PrunaAI/P-H3-Image-Comfy).
The weights are under the MiniMax H3 Community License, the same terms as the
H3 files. The Qwen3-VL-4B parts of the text encoder and the prompt upsampler,
based on Qwen3.5-9B, are under the Apache License 2.0.

**MiniMax-H3-Image is a different model.** MiniMax's own image release drops
H3's audio stream and carries six output heads on a sigma grid in the file's
`config` metadata; ComfyUI 0.45.0 builds it as `MiniMaxH3Image`, never as
`MiniMaxH3`, and this project runs it on its own adapter
([MiniMax-H3-Image](#model-minimax-h3-image)). No p-h3-image file changes.

<a id="model-minimax-h3-image"></a>

### MiniMax-H3-Image

Detail status (`MiniMax-H3-Image`): **HW**.

MiniMax-H3-Image needs text conditioning for an active negative pass.
On Dual Model Guider, connect the encoded negative prompt even if it is empty.

The CPU proof runs against ComfyUI 0.45.0. The first hardware record, of
2026-11-11 with the first Spark capped at max 2100 MHz (reading 2067 to 2099 MHz under load), holds identity for the INT8 ConvRot and W4A8 files on a pair and
in a world of one GPU, and dev `dcdbc26` timed 4096 on 2026-11-12. On 2026-12-27
the first render of the INT8 file at 2048 square took 38.2 GiB on the second Spark,
charged 47.0 ([VALIDATION](VALIDATION.md#candidate-runs-2026-12-27)). On 2026-12-30
two Sparks gave one GPU's latents over all 6 steps, on the BF16 file and in both
templates, once the files' attention pins were emptied on the one GPU. The
driver's memory is not recorded yet
([VALIDATION](VALIDATION.md#minimax-h3-image)).

**One Spark and two give different pictures from the published files.** Each file pins
an approximate attention kernel. One Spark keeps the pins, as ComfyUI does, and two
Sparks drop them and compute the attention in full. In text to image as shipped, the
latents were NRMS 0.378 and 0.151 apart at two seeds, and in the edit 0.052 and 0.047.
Pick one of the two layouts for a series that must match.

MiniMax-H3-Image is MiniMax's image model on the H3 DiT: text to image, and
edits with reference pictures. ComfyUI 0.45.0 builds it as `MiniMaxH3Image`
around `MiniMaxH3ImageModel`: H3's blocks with no audio stream and one latent
frame, packed as text, then the reference pictures, then the target, and a
stacked six-block output head sampled on the checkpoint's own `pdd_sigmas`
grid, which every published DiT file carries in its metadata. This project
reads the family as `minimax_h3_image` from the header and runs it on its own
adapter (`adapters/minimax_h3_image.py`), not on H3's.

**Workflows.** [Text to image](../example_workflows/dgx-monarch-minimax-h3-image-t2i.json)
and [edit](../example_workflows/dgx-monarch-minimax-h3-image-edit.json) follow
ComfyUI's own two templates for the family: the INT8 ConvRot DiT and text
encoder, the FP16 VAE, KSampler at 6 steps, CFG 1, `euler` and `simple` on a
zeroed negative, and ComfyUI's prompt expander chain behind an If/Else switch:
Replace Text puts the request into a task prompt where it says `{input text}`,
Generate Text runs the W4A8 expander on it, and
Extract Text reads the caption out of the answer under the key
`expanded_caption`. The
expander's task prompt and system prompt boxes hold this project's own texts,
and both templates ship the switch false, so as shipped each renders from the
request as written. Text to image renders 2048 square, and the edit scales its
picture to about 4 MP on a multiple of 32. The 4 MP are this project's choice:
ComfyUI's own templates render at 4 MP in ComfyUI 0.45.0 and at 16 MP in
ComfyUI 0.50.0. Their notes say the model works from about 4 MP to 20 MP and
best near 16 MP (4096 square, 4736x3552, 5024x3360, 5472x3072 or 6272x2688).
The edit sizes the render from its scaled picture and wires it to `image_1`,
which the conditioning node shows to the text encoder and hands to the DiT
through the VAE. More pictures wire to `image_2`, `image_3` and so on, and the
request cites them as `<Picture 1>`, `<Picture 2>`.

The edit's canvas nodes are ComfyUI's own: two Resize Image/Mask nodes, to
4 MP by area and then to a multiple of 32, and Get Image Size. The graphs
leave out ComfyUI's subgraph wrapper, its Markdown notes and its Image Compare
node, and set the switch on the If/Else node itself. Nine more things differ
from ComfyUI's graphs, each on purpose:

- Both graphs render at about 4 MP, where ComfyUI's render at 16 MP in ComfyUI
  0.50.0, four times the pixels. Times and memory of the two do not compare at
  the shipped sizes.
- The expander's task prompt and system prompt boxes hold this project's own
  texts. ComfyUI's templates carry MiniMax's text there, and this project
  does not ship it.
- Both templates ship the switch false, where ComfyUI's ship it true: the
  edit through a Boolean box, text to image through its subgraph's
  `enable_PE` input.
- Generate Text runs with this project's settings, not ComfyUI's: reasoning
  off (`thinking` false), `max_length` 1024, `mtp` off, temperature 0.7 and
  top_p 0.8. ComfyUI's templates reason, at `max_length` 8192 and 8196, `mtp`
  `auto`, temperature 1.0 and top_p 0.95. The node gives reasoning no budget
  of its own, so a run that reasons up to `max_length` returns no caption;
  the texts here ask for the answer at once.
- The caption is read by pattern, where ComfyUI's graphs read strict JSON.
  The texts here ask the expander to copy drawn words exactly, double quotes
  included, and a strict read is wrong for such an answer in three ways: a
  raw double quote inside the caption leaves no valid object, so the caption
  is lost; a copied object that itself holds the key `expanded_caption` is
  read in place of the answer; and a raw quote followed by a closing brace
  cuts the caption short. So Extract Text takes everything between the
  opening quote of `expanded_caption` and the quote that closes the value:
  the last quote a closing brace follows, or, when more keys with a string,
  a number, `true`, `false` or `null` stand after the caption, the quote
  before them. Replace
  Text (Regex) then turns a backslash before a double quote, a backslash or
  a slash into that mark, as a JSON read would. The texts
  expect this read: with a strict JSON read alone they would lose captions.
- A caption that cannot be read falls back to the request. When the read
  holds no caption (an answer cut short, plain prose, an empty value),
  ComfyUI's graphs would render from an empty prompt. Here
  Trim Text and Compare Text test the caption against the empty text, and an
  If/Else sends the request as written.
- An empty request skips the expander. The same Trim Text, Compare Text and
  If/Else pattern, keyed on the request, sends an empty request straight to
  the model, as with the switch false. The If/Else is lazy, so Generate Text
  never runs for it: no language-model time, and nothing invented.
- The text to image canvas is two numbers on the conditioning node, where
  ComfyUI wires a Resolution Selector, because the loader's price and the
  sweep read numbers.
- Preview as Text shows the switch's choice from beside the text path, where
  ComfyUI puts it on the path. It hands a string on unchanged, so the model
  gets the same text either way, and it shows the text that is rendered,
  a fallback included.

**The expander's texts.** The system prompt and the two task prompts are this
project's own, written from public research on the model. They are not
MiniMax's prompts. MiniMax publishes its own in its Hugging Face repository
[MiniMaxAI/MiniMax-H3-Image-PE](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE)
under its own licence, and nothing of those is in this repository. The texts
are tracked files, `tools/expander_prompts/minimax_h3_image/system_prompt.txt`,
`t2i_task_prompt.txt` and `edit_task_prompt.txt`; the generator writes each
into its Text (Multiline) box byte for byte, and a test holds the boxes to the
files. The testing graph keeps both boxes empty.

**Running the expander.** Set the switch titled
`If/Else Switch (expander on or off)` to true. The driver then loads the
7.3 GB expander beside the text encoder, and Generate Text writes its answer,
at most 1024 new tokens with reasoning off, before the render starts; the
edit also hands it the picture. In the second of three probes on a DGX Spark
([VALIDATION](VALIDATION.md#expander-text-probes)) that text
stage took about 7 seconds for text to image and about 13 seconds for the
edit, at the median over the probe's requests at one seed, and 16.6 seconds
for the longest counted request, of 426 words (2026-11-11; the Spark ran
under its stability clock cap, max 2100 MHz, reading 2067 to 2099 MHz under load, and the rig was not quiet). A
request long
enough to press against the 1024-token cap, of 912 words, took about 32
seconds and still gave a caption. The third probe, the
same day, ran the caption read that ships, and 125 of 125 counted runs gave
the image stage a caption. On dev `dcdbc26` (2026-11-11
and 12, under the same cap) the two deployed templates' text chains ran 44
requests at five expander seeds: 220 of 220 counted runs
gave a caption, at a median of 7.1 seconds for text to image and 12.9
seconds for the edit
([VALIDATION](VALIDATION.md#expander-shipped-graphs)). The expander's memory
has no hardware record yet. An empty
request skips the expander
and goes to the model as written. You may
replace either text with your own: keep `{input text}` in the task prompt
where the request belongs, and have the answer hold the caption under the key
`expanded_caption`. A graph whose expander is on with an empty task prompt, or
with one that lacks the marker, would render from a caption unrelated to the
request, or spend the expander's run and fall back to the request,
with no error from ComfyUI, so a DGX Monarch loader, sampler or
Identity Gate refuses it, class P
([#153](TROUBLESHOOTING.md#153-a-render-refuses-because-the-prompt-expander-is-on-with-an-empty-task-prompt)).
The empty-caption fallback does not quiet that refusal: ComfyUI must run the
expander to decide it, so with the switch true and a request to expand the
refusal still answers. An empty request runs no expander and refuses nothing.

**The expander and repeatability.** With the switch true the prompt is text a
language model sampled, and Preview as Text shows it. Generate Text has its
own seed, 0 as shipped, and the sampler's seed does not reach it. The
templates set `mtp` off, so Generate Text decodes in its plain loop with one
seeded generator. With `mtp` `auto` and this expander file the text could
change from run to run at a fixed seed: the file carries a
multi-token-prediction draft head, ComfyUI re-fits the draft tree from
measured step time, and every step draws one token a tree row from the
seeded generator (ComfyUI 0.45.0, `comfy/text_encoders/qwen35.py`). In the
second of those probes one seed gave one caption with `mtp` off in 5 of
5 repeats. Five repeats of one request are not a guarantee, so compare
renders and check identity with the switch false, as both
templates and the testing graph ship.

The testing graph `dgx-monarch-test-minimax-h3-image-grid` samples through
Sampler Custom (DGX Monarch) on the checkpoint's own grid, with the expander
off and its two prompt boxes empty, so no sweep or identity row of it can run
a language model.

**Files.** The templates load the first four rows; the sweep hands the text to
image graph the other two DiTs, since the three share one name stem.

| File | Folder under `models/` | Bytes | Loaded by |
|---|---|---:|---|
| `minimax_h3_image_pruned_int8_convrot.safetensors` | `diffusion_models` | 20,979,314,802 | both templates |
| `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | `text_encoders` | 27,141,342,152 | both templates |
| `qwen3.5_9b_w4a8_gptq.safetensors` | `text_encoders` | 7,343,591,088 | both templates, as the prompt expander |
| `minimax_h3_image_vae_fp16.safetensors` | `vae` | 1,168,505,312 | both templates |
| `minimax_h3_image_pruned_bf16.safetensors` | `diffusion_models` | 40,234,657,162 | no template |
| `minimax_h3_image_pruned_w4a8.safetensors` | `diffusion_models` | 12,549,794,530 | no template |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `text_encoders` | 15,687,142,551 | no template of this family |
| `qwen3vl_32b_minimax_h3_bf16.safetensors` | `text_encoders` | 51,506,295,256 | no template |

[Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image)
holds all but the BF16 text encoder, which is in
[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3). The byte
counts are the Hugging Face listing's
at commits `892de7cb` and `54472221`, and on 2026-11-10 each file on both
Sparks matched that listing by size and SHA-256. The
[artifact manifest](../example_workflows/artifacts.toml) carries the address,
size and SHA-256 of the four files the templates load.

**Licence.** The weights, MiniMax's prompt expander (MiniMax-H3-Image-PE) and
its prompt files are published under the MiniMax-H3-Image Community License
Agreement, which the
[model card](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) links. The
templates' expander file is a Qwen3.5 9B quantization that Comfy-Org also
publishes in Comfy-Org/Qwen3.5. The agreement sets where and how the files it
covers may be used. Read it before you download a file or render with it.

The BF16 DiT reads `bf16`, its 51 F16 adaLN linears counting as
islands, and the INT8 ConvRot and W4A8 DiTs read `int8` and `w4a8`. Every one
of them, BF16 included, pins comfy-kitchen's INT8 attention on all 50 blocks.
A file without its sigma grid refuses at the loader
([#149](TROUBLESHOOTING.md#149-a-minimax-h3-image-file-refuses-because-its-header-has-no-sigma-grid)),
and so does one whose quantization metadata cannot be read
([#150](TROUBLESHOOTING.md#150-a-minimax-h3-image-file-refuses-because-its-quantization-metadata-cannot-be-read)).
ComfyUI 0.44.0 cannot load the family at all.

**Topologies.** A world of one GPU runs stock ComfyUI's forward with the
checkpoint's header attention pins; on a pair, `single` derives dp and refuses.
On uly2 every rank packs the stream with
stock's own code, the blocks run on sequence shards with the divisibility pad
rows excluded exactly, and the gathered stream reaches the head at stock's
rows with the checkpoint's grid; the record says the pins are dropped. cfg2
and dp2 refuse on the driver: each conditioning publishes its own packed
layout, so ComfyUI never batches cond and uncond, and the DiT takes batch 1. A
padded ring refuses. `uly2+fsdp` keeps H3's replicated text projection and
refiner, and matched uly2 exactly at 2048 square on the BF16 and INT8
ConvRot files (2026-11-11, the first Spark capped at max 2100 MHz, reading 2067 to 2099 MHz under load). The
driver prices the packed rows with
H3's activation calibration until this family's own leg runs: before an explicit
preset loads, from the conditioning node's canvas (the target frame; text and
references are not in the graph), and before dispatch, from the text, the
reference pictures and the target. It prices the text encoder and the reference
pictures as a driver stack. ComfyUI runs each H3 conditioning in its own
call. The dispatch estimate uses the largest readable entry that may run.
A time-limited negative can set that estimate even if the schedule skips
it. At CFG 1 ordinary CFG can skip the negative, but some samplers force
that pass. The price conservatively includes Sampler Custom's negative
even when the driver cannot identify the sampling function.

**Sampling.** KSampler at 6 steps, CFG 1, `euler` and `simple` lands within a
thousandth of the head's grid (canary seam 57), close enough for the head to
pick its blocks as on the grid; Sampler Custom with the grid as ManualSigmas
walks it exactly. ModelSamplingMiniMaxH3 (DGX Monarch) refuses this family: it
would replace the sampling with MiniMax H3's paired video and audio schedule,
off the grid the head was distilled on, and the image forward reads neither
shift. MiniMax H3 Context Windows (DGX Monarch) refuses it too. Under sequence
parallelism a checkpoint whose head depth and grid length disagree refuses
when the Workers load it; stock ComfyUI, and so a world of one GPU, fails
inside the head on the same file.

**Decode.** The image VAE decodes on the driver: a Worker-assisted decode
declines it, since it decodes one frame and has nothing to split.

**Memory.** The driver holds the text encoder and the VAE, and the prompt
expander from the first render with the If/Else switch true: the switch is
lazy, so neither template as shipped loads it, and the loader preflight
charges it only when the switch is on. After such a render ComfyUI keeps the
expander loaded until it needs the memory, and a later queue with the switch
false is priced without it. Each Worker holds the DiT. Under `auto` the DiT
loads at the first render, after the driver's models. A reference picture of
the edit's size adds about as many rows as the target, so an edit needs more
Worker memory than text to image at the same size. The loader's price, which
runs before any load, reads the target canvas alone, so for the edit it
counts about half the rows; the price before dispatch counts the text, the
reference pictures and the target. No memory calibration of this
family has been measured: the activation price uses MiniMax H3's calibration,
and the driver's memory with each text encoder and with the expander loaded is
a NOT RUN row. One render's reading is recorded below.

**Measured on a pair of DGX Sparks (2026-11-11).** The first Spark ran under
its stability clock cap (max 2100 MHz, reading 2067 to 2099 MHz under load). On uly2 the INT8 ConvRot and W4A8
files matched stock ComfyUI on a pin-stripped copy exactly at 1024, 2048
and 4096 square, and the INT8 ConvRot edit did so with one and with three
reference pictures. In a world of one GPU, with the pins, the same files
matched stock with the pins. The INT8 ConvRot file on uly2 at 2048 square
sampled its 6 steps in 7.5 seconds a rank, 10.0 seconds wall, and left 51.5
GiB available on the first Spark and 82.0 GiB on the second. On dev
`dcdbc26` a day later, under the same cap, the same file sampled 4096 square in
39.2 seconds a rank, 42 seconds wall, and the same again on a warm repeat.
That day the BF16 file's load refused in a world of one GPU, 83.7 GiB needed against
68.0 GiB available. On 2026-12-30, with the text encoder unloaded first, it
loaded there and rendered up to 4096 square
([VALIDATION](VALIDATION.md#minimax-h3-image)).

**Measured on 2026-12-30, all 6 steps.** Text to image at 2048 square as shipped: a further
picture took 12 s on one Spark and 9 s on two. The edit as shipped: 27 and 20 s. The
BF16 file at 4096 square sampled in 82 s on one and 51 s on two.

**Known limitations.** The BF16 file has no identity record against stock: a
stock BF16 load on one GPU is priced at about 122 GiB, past a Spark. Its records are the
match of `uly2` with this pack's one GPU without the pins, the `uly2+fsdp` match and the
4096 row calls. No
activation calibration of this family's own and no driver memory figure is
recorded yet
([VALIDATION](VALIDATION.md#minimax-h3-image)). A pair under `auto` drops the
checkpoint's INT8 attention pins and a world of one GPU keeps them, so the two
renders are not identical: at one step uly2 read NRMS 0.023 to 0.034 against
stock with the pins on the INT8 ConvRot file and 0.015 to 0.038 on W4A8, and the
difference grows over the 6 steps.
The prompt expander ships off, with this project's own texts in its two
prompt boxes. Its text stage has a record on the shipped graphs at five
expander seeds a request
([VALIDATION](VALIDATION.md#expander-shipped-graphs)); a render with it on,
and the fallback to the request, have no hardware record with the shipped
texts. The caption read
has five limits. Text after the
answer that holds a double quote before a closing brace, such as a second
object, the answer's key written twice or a note that quotes the format, is
read into the caption. A second key whose value is a list or an object joins
the caption or loses it. A caption that ends on an unmatched double quote
after words shaped like a key and a value is cut before them. A `\u`
escape, and an escaped line break or tab, stay in the caption as typed. And a
backslash the request wants drawn before a double quote, a backslash or a
slash is read as an escape when the expander writes it unescaped; escaped, it
comes through.
The W4A8 DiT refuses FSDP.

<a id="model-longcat-image"></a>

### LongCat-Image

Detail status (`LongCat-Image`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-longcat-t2i.json).

**Tested configurations.** BF16 Ulysses at 1024 and padded 1448 square; cfg2 with prompts of its fixed text width; BF16 FSDP against ordinary residency.

**Known limitations.** Padded ring and hybrid renders are guarded; no claim covers unlisted artifacts, LoRAs or topologies. Below 1.2 MP auto selects cfg2 only for BF16, at any CFG other than 1 and at CFG 1 under a CFG++ sampler, because only BF16 cfg2 has been compared; other quantizations take uly2 there. From 1.2 MP auto keeps Ulysses: in Campaign K (2026-10-14) BF16 cfg2 at 1152 to 1280 ran 1.26x to 1.27x faster than uly2 but read 1-step NRMS 0.006 to 0.007 against one GPU, where uly2 read bit-identical.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-longcat-image).

<a id="model-hunyuanimage-2-1-refiner"></a>

### HunyuanImage 2.1 (+refiner)

Detail status (`HunyuanImage 2.1 (+refiner)`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-hunyuan-image.json).

**Tested configurations.** Base Image BF16/FP8 with ordinary residency and FSDP, including a 20-step BF16 FSDP render. Refiner tests with ordinary residency and FSDP used separate comparisons. The FP8 base plus FP8 refiner testing graph ran `uly2+fsdp` identical to its resident legs in 12 records with both checkpoints sharded. Pure-Ulysses one-step renders of the FP8 Image 2.1 base produced identical tensors to one GPU at 2048 with 52, 169 and 172 text rows and at 2080 with 169 and 172, with the prompt as negative and with an empty one; the refiner had no gate. From 1.5.0 on, each Spark runs the fused norm calls of the sharded blocks at one GPU's row count. That matters at small sizes on ComfyUI 0.45.0 and 0.46.0, where no render has measured it; on 0.50.0 `uly2` equalled one GPU to the bit without it on 2026-12-28 and with it on 2026-12-30, at 1024 square and two steps ([VALIDATION](VALIDATION.md#fused-adaln-switch-other-families)). A LoRA made only for a test gave the same bytes on one Spark and on `uly2+fsdp` with the FP8 base, and lay at NRMS 0.0137 from ComfyUI's own nodes ([VALIDATION](VALIDATION.md#hunyuanimage-lora-2026-12-30)); no trained LoRA has been compared.

**Known limitations.** SR FSDP is unmeasured, and refiner FSDP is measured
only on the FP8 pair. On that graph's tested resident
presets, Torch Flash and cuDNN warm legs refused class C on the capped head in
20 records, while all 12 SAGE_AUTO records passed. The tested public LoRA mapped no patches in
ComfyUI. No LoRA hot-swap comparison passed. Base Image tests do not cover the refiner or SR.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-hunyuanimage-2-1-refiner).

<a id="model-qwen-image"></a>

### Qwen-Image

Detail status (`Qwen-Image`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-qwen-image-t2i.json).

**Tested configurations.** Base 2512 FP8 Ulysses/cfg2 and the named FSDP presets; Edit-2511 FP8-mixed DP2/cfg2. The base-model FSDP tests do not cover Edit FSDP. Pure-Ulysses one-step renders of the base 2512 FP8 file produced identical tensors to one GPU at 1328 and 1024 with odd and even image and text streams, and at batch 2. Campaign K (2026-10-14) timed base 2512 FP8 cfg2 at 1152, 1216, 1280 and 1328 square, bit-identical to one GPU.

**Known limitations.** Default Edit `index_timestep_zero` refuses sequence sharding; under `auto` such an Edit 2511 render with a prompt and negative of equal text rows therefore keeps cfg2 from 1.2 to 1.77 MP, where row 68 runs it, rather than fall to Ulysses. At world 4 with an odd batch auto refuses it at once, since cfg2 leaves spare ranks there and every sequence route refuses those references; send a batch of 2 or render at world 2. A block-scaled or cast Qwen-Image file, whose equal pair otherwise stays on cfg2, takes row 71's Ulysses and ring route at world 4 with an odd batch. Batch-one DP FSDP is refused; base-model results do not establish accuracy for Edit or other reference methods. On Ulysses, auto keeps the Init node's attention kernel and does not switch base FP8 to SAGE, because SAGE on Ulysses or ring measured over the fidelity limit; an explicit SAGE choice still runs as selected. The LoRA test graph also exceeded the limit on Ulysses with Torch Flash and cuDNN. From 1.2 to 1.77 MP auto selects cfg2 for an FP8 checkpoint when the prompt and the negative encode to different text rows, and Ulysses for an equal pair (since 2026-11-24, [equal pairs](VALIDATION.md#equal-pairs-krea2-qwen-2026-11-24)); only base 2512 was timed, and an Edit-2511 FP8 file with the same header would take that row too. An MXFP8 or NVFP4 file reads as FP8 to auto but has no bytes-equal sharded route, so its equal pair stays on cfg2, which logs a notice; so does a BF16 file cast to fp8 by the loader's `weight_dtype`, which no record has measured.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-qwen-image).

<a id="model-mage-flow-t2i-edit-quality-turbo"></a>

### Mage-Flow (T2I/Edit, quality + Turbo)

Detail status (`Mage-Flow (T2I/Edit, quality + Turbo)`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-mage-flow-t2i.json).

**Tested configurations.** Twelve T2I precision rows, named quality/Edit/Turbo recipes, and Base T2I BF16 no-LoRA Ulysses+FSDP. Pure-Ulysses one-step T2I renders produced identical tensors to one GPU: the BF16 file at 1024 and 1040 with odd, even, equal and long prompts, at batch 2, under `uly2+fsdp` and cast to plain FP8; the Turbo INT8 ConvRot file at 1024; and, at 1024, the MXFP8 native-view, FP8 mixed, NVFP4 native-view and mixed NVFP4 files.

**Known limitations.** Ring has one reading, the BF16 control on ring2 at one-step NRMS 0.065302, inside the 0.10 limit; no other ring render, and no other reference input, Edit/Turbo or quantized FSDP, or LoRA-backed slab, has a passing reference comparison.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-mage-flow-t2i-edit-quality-turbo).

**Workflow guidance.**

The Mage graphs load their text encoder as `mage_qwen3vl_4b_bf16.safetensors`.
It is the same file, byte for byte, as the `qwen3vl_4b_bf16.safetensors` that
the Krea 2, Kroma and FLUX.3 Klein graphs load, so one download serves both:
link or copy it to the second name in `models/text_encoders`, or pick the name
you have in the graph's Load CLIP.

Use the separate [Edit](../example_workflows/dgx-monarch-mage-flow-edit.json),
[Turbo](../example_workflows/dgx-monarch-mage-flow-t2i-turbo.json) or
[Edit Turbo](../example_workflows/dgx-monarch-mage-flow-edit-turbo.json)
workflow and its matching checkpoint; the Base artifact does not replace
those variants.

<a id="model-qwen-image-2-1"></a>

<a id="qwen-image-21-native-comfy-conditioning-and-workflow-contract"></a>

### Qwen Image 2.1

Detail status (`Qwen Image 2.1`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-qwen-image21-t2i.json).

**Tested configurations.** Twelve DiT formats, named text/masked/ten-reference recipes, and cache-off/default/INT8/INT4 tests against native ComfyUI with the same cache settings. The named 25-step T2I, masked-edit and ten-reference controls produced identical complete latents and RGBA pixels to their native references.

**Known limitations.** Ulysses admits only TORCH_FLASH. A checkpoint that pins an attention kernel on its attention modules, such as comfy-kitchen Sol, still renders with the TORCH_FLASH path there, ComfyUI's default exact backend (torch scaled dot product attention when the worker cannot import xformers); the adapter logs the pin once at debug level and ignores it ([ADAPTERS.md](ADAPTERS.md)). Without sequence parallelism the pin runs as in stock ComfyUI, the render record names it, and in a world of one GPU the checkpoint's own pin runs as stock runs it and asks nothing; elsewhere a pinned approximate kernel asks for the Sol-Attn waiver first, and under FSDP a bf16 or fp16 checkpoint's pins drop in the shard build, recorded, with no card ([TROUBLESHOOTING #117](TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel)). Compressed caches matched native ComfyUI using the same cache settings. INT8 and INT4 caching are approximate; these tests do not show equality with cache off. No claim covers a DiT and cache quantization cross-product, FSDP, unlisted workflows, locked pixels, the prompt enhancer or FunControlNet. ComfyUI 503d785f0 (2026-10-22) gave the forward a writable prefix K/V cache, which stock uses for cache device `auto` under dynamic VRAM in place of the cache these tests measured. On such a ComfyUI a Ulysses render with `auto` and a dynamic patcher refuses class P on every rank before any exchange; `gpu`, `cpu` and `off` take stock's earlier branch and are not affected ([TROUBLESHOOTING #134](TROUBLESHOOTING.md#134-a-qwen-image-21-ulysses-render-with-the-cache-device-auto-refuses-on-comfyui-503d785f0-or-later)). In CPU tests on the rig the sharded forward stays bit-identical to stock on that commit and on a071826fd, with the cache off and on; it has not been re-run on hardware there. ComfyUI's main branch of 2026-12-23, not yet in a release, can make several images in one latent (`targets` in the text encode node). Ulysses splits one image, so it refuses such a latent class P; set `targets` to 1 and queue one prompt for each image, which Ulysses takes. At a CFG above 1, `cfg2` also takes several images in one latent: it splits the two sides of the guidance, not the images. At CFG 1 there is no pair to split. CPU tests compare every step on `cfg2` with one GPU; it has not been run on hardware.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-qwen-image-2-1).

**Workflow guidance.**

The [RGBA edit](../example_workflows/dgx-monarch-qwen-image21-edit-rgba.json)
and [masked-reference edit](../example_workflows/dgx-monarch-qwen-image21-edit-mask-rgba.json)
workflows are separate from T2I. The native conditioning node takes ordered
references `image_1` through `image_16`, and the shipped edit graph exposes up
to ten; the node returns positive and negative conditioning plus a batch-one
empty latent. The edit workflows rebuild RGBA with `JoinImageWithAlpha`,
because Load Image returns RGB plus an inverse-alpha mask. This is
alpha-conditioned reference editing, with no locked-pixel or denoise-mask
guarantee. The template is batch one, 1024 square, 25 Euler/simple steps at
CFG 1.

ComfyUI's main branch of 2026-12-23, in no release yet, gave the conditioning
node a last widget, `targets`, the number of pictures made together in one
latent. Its default, 1, is the one picture earlier versions make, and the three
templates hold it. ComfyUI 0.45.0 to 0.50.0 lack the widget: Studio, the sweep
converter and this pack's frontend extension skip it there, as for
Ideogram4Scheduler's `alpha` ([Ideogram4](#model-ideogram4)). A workflow saved
without it keeps its values on every one of these versions
(`src/dgx_monarch/stock_widget_drift.py`).

Keep the worker cache off unless you choose `DGXMonarchQwenImage21Cache`; the
stock MODEL cache node cannot connect to DGXM_MODEL. The cache is approximate
at every setting: at 25 steps two BF16 renders with it read NRMS 0.0200 and
0.0461 against the same renders without it
([VALIDATION](VALIDATION.md#evidence-qwen-image-2-1)). Default storage keeps
ComfyUI's own K/V values; INT8 and INT4 compress them and are approximate to
those.

<a id="model-ernie-image"></a>

### Ernie-Image

Detail status (`Ernie-Image`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-ernie-t2i.json).

**Tested configurations.** BF16 Ulysses, cfg2 with equal-shaped prompts, and BF16 FSDP against ordinary residency. Pure-Ulysses one-step renders of the BF16 file produced identical tensors to one GPU at 1024 and 1040: the conditional call alone, the template pair and an equal-length pair in one batch-2 call, with `uly2+fsdp` at 1024.

**Known limitations.** Unequal-prompt per-condition cfg2 dispatch has no comparison of its own, so its output accuracy has not been established. Effective masks and unlisted graphs are not covered either.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-ernie-image).

<a id="model-z-image-latent"></a>

<a id="z-image-latent-and-dct-pixelspace"></a>

### Z-Image latent

Detail status (`Z-Image latent`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-zimage-t2i.json).

**Tested configurations.** BF16/Turbo Ulysses; cfg2 with equal-token prompts; BF16 and Turbo BF16 FSDP against ordinary residency.

**Known limitations.** On pure cfg2 the runtime admits prompts of unequal token counts, but no Z-Image comparison covers them: the passing cfg2 test used equal-token prompts. L2P is a separate, unsupported model; its loader refusal is not base-latent evidence.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-z-image-latent).

<a id="model-z-image-dct-pixelspace"></a>

### Z-Image DCT PixelSpace

Detail status (`Z-Image DCT PixelSpace`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-zimage-dct-t2i.json).

**Tested configurations.** BF16 at 1536x1536 on Ulysses and ring2, cfg2 with equal-token prompts, and a completed 30-step render.

**Known limitations.** L2P refuses at load and on the worker until upstream model support and the adapter forward exist. DCT tests do not cover L2P.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-z-image-dct-pixelspace).

<a id="model-lens"></a>

### Lens

Detail status (`Lens`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-lens-t2i.json).

**Tested configurations.** Ulysses with BF16, MXFP8 and Turbo checkpoints; BF16 FSDP against ordinary residency; cfg2 with equal-shaped prompts; and the supplied Turbo BF16 cfg2/auto graph with unequal prompts. The shipped BF16 graph's pure-Ulysses one-step render produced identical tensors to one GPU. The campaign also tested the shipped graph's cfg2 with the MXFP8 artifact: one-step NRMS 0.0 against one GPU on Torch Flash, cuDNN and SAGE_AUTO. With an empty negative BF16 was bytes equal to one GPU on Ulysses and on cfg2, at 1024 square and two steps on 2026-12-30.

**Known limitations.** The asymmetric comparison passed within its stated tolerance and does not produce identical tensors; it is separate from the shape-equal result. Padded ring and hybrid renders stay waiver-only.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-lens).

<a id="model-omnigen2"></a>

### Omnigen2

Detail status (`Omnigen2`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-omnigen2-t2i.json).

**Tested configurations.** FP16 ring2 against a DP2 reference; cfg2 with unequal prompts against one GPU; and FP16 cfg2+FSDP against ordinary residency.

**Known limitations.** `auto` renders this model on `ring2`, which needs an even number of text, reference image and picture tokens for each prompt. Where one of two prompts of different length misses that, `auto` takes `cfg2` for an FP16 file below 1.2 MP, which runs each prompt whole on one Spark. In every other such case, a BF16 file included, the render refuses before or at its first step and names `cfg2`, or one GPU at CFG 1.0 ([TROUBLESHOOTING #77](TROUBLESHOOTING.md#77-a-chroma-omnigen2-or-z-image-usp-render-refuses-a-mask-or-sequence-length)). On four Sparks `cfg2` needs an even batch, and `auto` keeps `ring4` for a single picture, whose total must be a multiple of 4. Before 1.5.0, on `ring2` and Torch Flash, the kernel of the shipped workflow, the first render after ComfyUI starts could differ from later ones at the same seed: the largest latent difference read 0.141 in September 2026, 0.103 to 0.108 in November and 0.086 on 2026-12-28, where TORCH_CUDNN read 0.084. 1.5.0 corrects that: on 2026-12-30 two renders of a seed were bytes equal on either kernel. One GPU gives slightly other numbers than `ring2`: NRMS 0.0020 on Torch Flash and 0.0019 on TORCH_CUDNN after 4 steps, and 0.0043 after the template's 20 on Torch Flash ([VALIDATION](VALIDATION.md#ring2-later-render)). cfg2 has shown no such difference between renders. Ring+FSDP still refuses, because it has not been measured with the correction. Three FP16 `cfg2+fsdp` records matched their resident legs exactly. Equal-prompt cfg2 performance has not been remeasured after the dispatch change. Ulysses cannot split its 21 query and 7 KV heads. With `comfy_managed` on, the first-use Gate failed on Torch Flash and SAGE_AUTO ring2 in the campaign and the cell refused class P; cuDNN passed. See the linked results for each tested configuration.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-omnigen2).

<a id="model-anima"></a>

### Anima

Detail status (`Anima`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-anima-t2i.json).

**Tested configurations.** Ulysses against one GPU, DP2, and BF16 FSDP with the auxiliary adapter replicated. Explicit cfg2 on the shipped template's prompt pair read one-step NRMS 0.0 against one GPU in three records, and three `cfg2+fsdp` records matched their resident legs exactly (BF16, 1024 square). Campaign K (2026-10-14) timed cfg2 on that pair at 1024 square, bit-identical to one GPU over the full schedule. On 2026-11-07 that pair read bit-identical again, and two pairs of equal text rows read one-step NRMS 0.015 and 0.042 and full-schedule NRMS 0.0047 and 0.040 against one GPU ([equal pairs](VALIDATION.md#campaign-k-equal-pairs)). Every one of these compared the Workers with a Worker's one GPU. On 2026-11-10 that one GPU read one-step NRMS 0.028 against stock ComfyUI on the shipped pair. A Worker ran the text branch stock keeps for training, and so made two batch-1 calls a step where stock makes one batch-2 call, the cause. The Workers now run stock's branch ([TROUBLESHOOTING #151](TROUBLESHOOTING.md#151-an-anima-render-on-the-workers-differs-from-stock-comfyui)), which changed every Anima render on them. On 2026-11-11, with that fix, the Worker's one GPU, row 0 of a DP2 render, `auto` and explicit Ulysses each matched stock ComfyUI exactly at one step and over the full 30 steps, on the shipped pair and on a pair of equal text rows; `uly2+fsdp` and `cfg2+fsdp` matched their resident twins. At 1024 square on the shipped pair, with the first Spark under its clock cap (max 2100 MHz) and a 1-minute load of 1.6 to 2.1, the 30 steps sampled in 19.1 seconds on one GPU, 12.6 seconds on Ulysses and 9.6 seconds on cfg2 ([VALIDATION](VALIDATION.md#evidence-anima)).

**Known limitations.** Unlisted FSDP artifacts are not covered, and no trained LoRA has a record: none with `llm_adapter` units was on hand. One made only for a test, on the blocks of the diffusion model alone, was bytes equal to stock ComfyUI on `uly2+fsdp` on 2026-12-30. `auto` selects Ulysses at every size. ComfyUI pads the text to 512 rows before it decides whether the prompt and the negative share a model call, so one GPU folds a pair of at most 512 T5 tokens into one batch-2 call, and cfg2 runs two batch-1 calls, one per rank, which is not the same math. Against stock ComfyUI on 2026-11-11, with the first Spark capped at max 2100 MHz, explicit cfg2 read one-step NRMS 0.028 on the shipped pair and 0.015 on an equal pair, and 0.043 and 0.004 over the full schedule; on a pair whose positive passes 512 T5 tokens, which stock does not fold, cfg2 matched stock exactly. Explicit cfg2 still renders, and it is the fastest of the three.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-anima).

<a id="model-boogu"></a>

### Boogu

Detail status (`Boogu`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-boogu-t2i.json).

**Tested configurations.** FP8 Ulysses, FSDP without changing stored precision, and cfg2 with unequal prompts. Pure-Ulysses one-step renders of the fp8 file produced identical tensors to the dp2 reference at 1024 and 1040, odd and even streams. Campaign K (2026-10-14) timed cfg2 on the shipped unequal pair at 1024 square, bit-identical to one GPU. On 2026-11-07 that pair read bit-identical again, and two pairs of equal text rows read one-step NRMS 0.014 and 0.025 and full-schedule NRMS 0.279 and 0.077 against one GPU ([equal pairs](VALIDATION.md#campaign-k-equal-pairs)).

**Known limitations.** Below 1.2 MP auto selects cfg2 for FP8 when the prompt and the negative encode to different text rows, and Ulysses for an equal pair, which one GPU folds into one batch-2 call that explicit cfg2 does not reproduce; an MXFP8, NVFP4 or cast file keeps every pair on cfg2. Do not pad a dispatching conditioning pair.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-boogu).

<a id="model-pixeldit-pid"></a>

### PixelDiT / PiD

Detail status (`PixelDiT / PiD`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-pixeldit-t2i.json).

**Tested configurations.** PixelDiT BF16 Ulysses/ring; PiD BF16 Ulysses; named PiD BF16 Ulysses+FSDP resident comparisons.

**Known limitations.** Quantized sequence sharding and cfg2 are outside the fidelity limit. PiD 1.5, other checkpoints, larger world sizes and other shapes need separate comparisons. No LoRA render is on record for this family, on a resident layout, with `lora_low_rss` or under FSDP.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-pixeldit-pid).

<a id="model-kandinsky5-image"></a>

### Kandinsky5-Image

Detail status (`Kandinsky5-Image`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-kandinsky5-image.json).

**Tested configurations.** Ulysses and cfg2 against DP2, BF16 FSDP against ordinary residency, and the 50-step image recipe. Campaign K (2026-10-14) timed explicit cfg2 at 1024 square, bit-identical to one GPU. On ComfyUI 0.50.0 and later, where this model's norms are fused calls, each Spark runs them at one GPU's row count, the video variants too. It guards against a later change of the kernel: on 0.50.0 `uly2` equalled one GPU to the bit without it on 2026-12-28 and with it on 2026-12-30, at 704 square and two steps ([VALIDATION](VALIDATION.md#fused-adaln-switch-other-families)).

**Known limitations.** Do not apply the image shift to video variants. LoRA and unlisted variants are not covered. Auto keeps Ulysses: the image and video checkpoints share one family and precision, so a cfg2 row would move video renders too. Choose cfg2 explicitly for images.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-kandinsky5-image).

**Workflow guidance.**

Keep `DGXMonarchModelSamplingSD3` at shift 3. The image latent has
16 channels; the supplied latent node has the required shape. Changing the
sampling shift is per-render math and does not require a checkpoint reload.

## Video model details

<a id="model-ltx-2-3-t2v"></a>

<a id="ltx-23-and-25-t2v--i2v--av-video-dit"></a>

### LTX 2.3 (t2v)

Detail status (`LTX 2.3 (t2v)`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-ltx-t2v.json).

**Tested configurations.** 22B distilled Ulysses and LoRA hot-swap. On 2026-09-27 the dev FP8-scaled checkpoint's one-step uly2 probe decoded to frames identical to one GPU; on 2026-11-07 the distilled template's one-step uly2 latents read NRMS 0.0116 to 0.0137 against one GPU at three geometries, under the 0.10 floor but not identical. From 1.5 the fused AdaLN and the per-head gate projection run at one GPU's row count under sequence parallelism, and on 2026-11-11, with the first Spark capped at max 2100 MHz, the one-step uly2 latents matched one GPU exactly at the same three geometries, at batch 2 and on a padded stream; the packed I2V/AV template did not match (video NRMS 0.0235, audio 0.0148) and identity is not claimed for it ([VALIDATION](VALIDATION.md#ltx-2-3-latent-reread)).

**Known limitations.** Native latent RDMA remains NOT RUN / HOLD. Use actor messaging; other artifacts and graph settings need separate comparisons.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-ltx-2-3-t2v).

<a id="model-ltx-2-3-i2v-av-packed"></a>

### LTX 2.3 (i2v/AV packed)

Detail status (`LTX 2.3 (i2v/AV packed)`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-ltx-i2v-av.json).

**Tested configurations.** Packed video/audio raw-latent acceptance, including the named Ulysses/ring comparisons and BF16 low-RSS rank-384 LoRA workflow.

**Known limitations.** The tests compared sampler latents, not decoded video or audio quality. Packed data parallelism refuses. FP8 FSDP can pass the load checks but has no passing output comparison here.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-ltx-2-3-i2v-av-packed).

**Workflow guidance.**

Use strength-1, unmasked guides for the accepted packed graph. Its guide
attention-bias restrictions differ from the measured LTX 2.5 Ulysses path;
do not assume settings tested on 2.5 also work on 2.3.

A latent noise mask that varies inside a frame, such as a painted one, takes
memory for every video token of the clip on every Spark that runs a part of it.
For two Sparks that share a clip of 1280x704 and 121 frames the loader counts 2
GiB more on each. It does so where Set Latent Noise Mask sits between an empty LTX
latent and the sampler. A mask with one value in every frame costs less, 0.6 GiB
there and 5.5 GiB at 3840x2176. A start image, a guide or a frozen latent sets
such a mask. For a clip that comes from VAE Encode the graph states no
size, so the loader counts neither the clip nor its mask.

Without audio, a CFG other than 1.0 doubles what the clip takes on every Spark
that runs a part of it, because ComfyUI runs the prompt and the negative in one
call. The loader counts both clips where the graph shows the pair. A `cfg2`
layout gives each Spark one of them.

<a id="model-ltx-2-5-t2v-av-packed"></a>

### LTX 2.5 (t2v/AV packed)

Detail status (`LTX 2.5 (t2v/AV packed)`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-ltx25-t2v.json).

**Tested configurations.** Two-GPU text-to-video with audio on INT8 ConvRot and BF16 checkpoints. INT8 image guides were compared on Ulysses/ring2; attenuated guides were compared on pure Ulysses. See the linked results for each guide and LoRA recipe.

**Known limitations.** Packed DP, cfg2 and world-2 single refuse. FSDP tests refused before dispatch; BF16 plus LoRA could not complete the reload comparison, and BF16 image conditioning refused after partial loading. Multishot and two-stage tests remain CHECK; duration-head paths have no passing comparison.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-ltx-2-5-t2v-av-packed).

**Workflow guidance.**

Use ComfyUI 0.45.0 or newer and keep the checkpoint's `config` metadata intact; a forced family cannot
repair missing geometry. Strength-1 unmasked guides were compared on
Ulysses and ring; attenuated guides use pure Ulysses and remain refused
on ring/hybrid. Spatial masks, multishot and the two-stage graph have CHECK
results rather than complete passing comparisons. A latent noise mask, which a
start image or a guide sets too, costs memory on every Spark, as [LTX
2.3](#model-ltx-2-3-i2v-av-packed) says. For image to video at 3840x2176 and 121
frames on two Sparks, with the model and the text encoder both in BF16, the loader
asks for 113.4 GiB free, more than the Spark that runs ComfyUI had in our runs (110
to 112 GiB): use the INT8 file of either one.

Stock duration, per-modality CFG and guidance nodes take MODEL and cannot
be connected to DGXM_MODEL. Use the distributed workflows and their
serialized sampling settings. Use tiled decode for the diffusion video VAE.

<a id="model-wan-2-1-t2v"></a>

<a id="wan-21--22-t2v--i2v-video-dit-moe-14b5b"></a>

### Wan 2.1 (t2v)

Detail status (`Wan 2.1 (t2v)`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-wan-t2v.json).

**Tested configurations.** FP8 resident Ulysses: the template with all its 20 steps, and its first two steps at 832x480 and 81 frames, bytes equal to one GPU on 2026-12-31 ([VALIDATION](VALIDATION.md#video-templates-2026-12-31)).

**Known limitations.** The comparisons of two Sparks with one GPU cover two steps: `uni_pc` at the template's size and CFG 5, and `euler` at 9 frames and CFG 1 ([VALIDATION](VALIDATION.md#wan-2-1-two-steps)). An earlier decoded 81-frame probe that matched one GPU ran one step of `uni_pc`, which returns the scaled starting noise whatever the model computes, so it proves nothing about the split ([VALIDATION](VALIDATION.md#uni-pc-one-step)). The same sharded forward was compared on [Wan 2.2 TI2V 5B](#model-wan-2-2-ti2v-5b), on Wan 2.2 [text to video](#model-wan-2-2-t2v-high-low) and [image to video](#model-wan-2-2-i2v) with `euler`, and on [SCAIL Preview](#model-wan-scail-preview) in four steps. Other precision, topology, LoRA and FSDP combinations have no comparison either.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-wan-2-1-t2v).

<a id="model-wan-2-2-t2v-high-low"></a>

### Wan 2.2 (t2v, high/low)

Detail status (`Wan 2.2 (t2v, high/low)`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-wan22-t2v.json).

**Tested configurations.** BF16 Ulysses high-to-low handoff with rank identity; a separate FP16 high/low graph passed its decoded 81-frame local-reference probe. The template rendered with all its steps on two Sparks, and with one step of each model it was bytes equal to one GPU on 2026-12-31 ([VALIDATION](VALIDATION.md#video-templates-2026-12-31)).

**Known limitations.** FP8 T2V high/low has no reference comparison. Each stage has its own sampler history and swaps the resident checkpoint; a new artifact or schedule needs its own comparison.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-wan-2-2-t2v-high-low).

<a id="model-wan-2-2-i2v"></a>

### Wan 2.2 (i2v)

Detail status (`Wan 2.2 (i2v)`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-wan22-i2v.json).

**Tested configurations.** The named four-step FP8 high/low LightX2V workflow, LoRA hot-swap and 17-frame comparison; a separate no-LoRA FP8-scaled graph passed its decoded 81-frame local-reference probe. The template rendered with all its steps on two Sparks, and with one step of each model it was bytes equal to one GPU on 2026-12-31 ([VALIDATION](VALIDATION.md#video-templates-2026-12-31)).

**Known limitations.** The two recipes were tested separately. FSDP, general temporal consistency and subjective quality have not been established; a longer recipe does not inherit the four-step LoRA result.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-wan-2-2-i2v).

<a id="model-wan-2-2-ti2v-5b"></a>

### Wan 2.2 TI2V 5B

Detail status (`Wan 2.2 TI2V 5B`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-wan22-ti2v.json).
It keeps the settings of ComfyUI's own TI2V template, so a stock render of
that template is comparable: 1280x704, 121 frames at 24 fps, 20 uni_pc steps
on the simple schedule at cfg 5 and sampling shift 8, text to video as
shipped.

**Tested configurations.** On 2026-11-04, at the shipped 20 steps: one GPU
pixel-identical to ComfyUI's own TI2V template, all 121 frames, with the
stock reference rendered without `--use-sage-attention`; uly2 under `auto`
pixel-identical to one GPU on the same latent; and image to video on uly2
and one GPU, whose first frame follows the image and whose frames match. One
step cannot test this model, because ComfyUI's `uni_pc` at one step returns
the scaled starting noise. Under Worker-assisted VAE decode the Wan 2.2 VAE
split pixel-identical to the one-host tiled decode. The CPU tests check the
template against the stock node definitions, and the Wan adapter's
exact-class match and per-frame timestep sharding.

On 2026-12-27 one step of image to video on uly2 was bytes equal to one GPU at
1280x704 with 121 frames, and at 1248x672 with 17 frames, a size that pads.

**Known limitations.** Before 1.5.0, with some clip lengths the video from two Sparks
was not exactly the one from a single Spark. The difference was small, one-step NRMS
0.0014 at 41 frames and CFG 1, and most likely rounding: ComfyUI uses another kernel for
large model calls than for small ones, and at some lengths the whole clip counts as
large while each Spark's half counts as small. Each Spark now runs those calls at one
GPU's size, and on 2026-12-30 the 41 frames were bytes equal to one GPU. Above CFG 1 a call usually holds the
prompt and the negative, so it is twice as large and the lengths are shorter. By
calculation from ComfyUI's source:

| Model and size | CFG 1 | Above CFG 1 |
|---|---|---|
| Wan 2.2 TI2V 5B, 1280x704 | 25 to 45 frames | 13, 17 and 21 frames |
| 14B Wan models, 832x480 | 9 and 13 frames | 5 frames |
| 14B Wan models, 1280x720 | one picture | none |

The shipped template renders 121 frames at CFG 5, far above the limit. Of these lengths
41 frames of TI2V 5B and 9 of Wan 2.1 were measured, all at CFG 1
([VALIDATION](VALIDATION.md#wan-size-switch-2026-12-27)).

The model is one checkpoint, not a high/low pair, so
one sampler stage runs the whole schedule. One public file exists,
`wan2.2_ti2v_5B_fp16.safetensors`, so the rule to test every public
quantization covers that one file. Ulysses needs a degree that divides the
model's 24 heads; the shipped canvas is 27280 tokens, which halves at world 2
with no pad. cfg2 splits the conditional and unconditional batch over the
ranks, with each row's per-frame timesteps, as it does for the 14B files; no
cfg2 render of this model has been measured, and auto never offers it. FSDP
admits the uniform FP16 file and has not run; at 10.0 GB the file fits
resident on one Spark.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-wan-2-2-ti2v-5b).

**Workflow guidance.**

For image to video, add a Load Image node and wire it to `start_image` on
Wan22ImageToVideoLatent. That node encodes the image into the first
latent frame and adds a noise mask that keeps it, and the model runs that
frame at its own timestep; each rank keeps those per-frame timesteps as stock
does and reads its own tokens' frames from them. To split the
decode over the Workers, swap VAE Decode for VAE Decode (Tiled), which gives
different bytes from VAE Decode ([Worker-assisted VAE decode](#worker-assisted-vae-decode)).

<a id="model-wan-2-1-i2v"></a>

### Wan 2.1 (i2v)

Detail status (`Wan 2.1 (i2v)`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-wan21-i2v.json). Use the template settings and validated artifacts.

**Tested configurations.** FP8-scaled auto/Ulysses: the template with all its 20 steps, and its first two steps at 832x480 and 81 frames, bytes equal to one GPU on 2026-12-31 ([VALIDATION](VALIDATION.md#video-templates-2026-12-31)).

**Known limitations.** The comparisons of two Sparks with one GPU cover two steps: `uni_pc` at the template's size and CFG 6, and `euler` at 9 frames and CFG 1 ([VALIDATION](VALIDATION.md#wan-2-1-two-steps)). An earlier decoded 81-frame probe that matched one GPU ran one step of `uni_pc`, which returns the scaled starting noise whatever the model computes ([VALIDATION](VALIDATION.md#uni-pc-one-step)). FSDP, including the template's BF16 `uly2+fsdp` option, other precisions and other workflows have no passing reference comparison.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-wan-2-1-i2v).

<a id="model-wan-flowrvs"></a>

### Wan FlowRVS

Detail status (`Wan FlowRVS`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-wan-flowrvs.json). Use the template settings and validated artifacts.

**Tested configurations.** BF16 synthetic-clip Ulysses, including the decoded 17-frame one-step local-reference comparison and the earlier source-latent raw proof. Until 2026-12-01 the template left the loader's `weight_dtype` at its default, under which ComfyUI runs this family in fp16; it now loads the checkpoint as bf16, and on 2026-12-15, on dev `30937bf`, that graph's one-step uly2 latent was bytes equal to one GPU's.

**Known limitations.** Real-media segmentation quality, other recipes and FSDP have no passing reference comparison. This is referring-video segmentation, not video generation: use CFG 1, source latents and no added noise.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-wan-flowrvs).

<a id="model-wan-bernini-r"></a>

### Wan Bernini-R

Detail status (`Wan Bernini-R`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-wan-bernini.json). Use the template settings and validated artifacts.

**Prompt.** Keep the sentence "You are a helpful assistant specialized in text-to-video generation." at the start, with no space after it, as in ComfyUI's own Bernini graphs. The template had no such sentence when its readings and times were taken.

**Tested configurations.** FP8-scaled high/low text-to-video under Ulysses, with cold/warm completion and an exact decoded 81-frame one-step local-reference probe. The template rendered with all its steps, and with one step of each model it was bytes equal to one GPU on 2026-12-31 ([VALIDATION](VALIDATION.md#video-templates-2026-12-31)).

**Known limitations.** Start fresh solver history for each stage. In-context conditioning, other precisions, LoRA, FSDP and continuous solver history have no passing reference comparison.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-wan-bernini-r).

<a id="model-wan-scail-preview"></a>

### Wan SCAIL Preview

Detail status (`Wan SCAIL Preview`): **HW**.

**Workflow.** [Open workflow](../example_workflows/dgx-monarch-wan-scail.json). Its 81-frame recipe of 40 steps has completed renders. Its first two steps are compared with one GPU, the rest is not.

**Tested configurations.** The template rendered with all its steps on two Sparks, and its first two steps, at 512x896 and 81 frames, were bytes equal to one GPU on 2026-12-31 ([VALIDATION](VALIDATION.md#video-templates-2026-12-31)). Earlier, explicit `uly2` with Torch Flash matched native ComfyUI on one-step and four-step synthetic reference-image tests at 256x256, five frames. The BF16 checkpoint ran in FP16 on both paths. In both tests, raw latents, all five decoded RGB frames and cross-rank latents were equal. Only the four steps say something about the split, since one step of `uni_pc` returns the scaled starting noise ([VALIDATION](VALIDATION.md#uni-pc-one-step)); their equality sets no general threshold for video quality. The recipe used UniPC/simple, CFG 5 and shift 3, without pose input or LoRA.

**Known limitations.** The original 81-frame local reference refused for capacity and saved no frames, so that comparison remains CHECK. The passing tests do not cover BF16 execution, other precisions, pose-driven animation, LoRA, ring, FSDP, warm reuse or the rest of the 40-step recipe after its second step. The activation-footprint preflight can refuse a job ([docs/TROUBLESHOOTING.md #47](TROUBLESHOOTING.md#47-wan-scailscail-2-render-refused-activation-footprint-preflight)). cfg2 and every cfg composite refuse class P for the family, since SCAIL-2 measured over the fidelity floor on cfg2 and SCAIL Preview shares the forward with no cfg2 record of its own; ring refuses beyond world 2 ([docs/TROUBLESHOOTING.md #136](TROUBLESHOOTING.md#136-a-scail-or-scail-2-render-refuses-cfg2-and-ring-beyond-world-2)).

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-wan-scail-preview).

<a id="model-wan-scail2"></a>

### Wan SCAIL2

Detail status (`Wan SCAIL2`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-wan-scail2.json). Use the template settings and validated artifacts.

**Tested configurations.** Official ComfyUI settings with the DPO LoRA, comparing sampler latents; and FP8-scaled Ulysses with synthetic conditioning, comparing 81 decoded one-step frames.

**Known limitations.** Arbitrary driving media, Turbo, FSDP and other LoRA settings have no passing reference comparison. The shipped graph renders one 81-frame chunk. cfg2 and every cfg composite refuse class P: on 2026-10-28 one-step cfg2 probes of the fp8_scaled testing graph read NRMS 0.116 without a LoRA and 0.085 with the DPO LoRA against one GPU, never identical, while uly2 and ring2 were byte-identical ([VALIDATION](VALIDATION.md#wan-scail2-degree-2-probe-2026-10-28)). Ring refuses beyond world 2: a four-Spark owner reported ring4 and `auto`'s uly2+ring2 fold outside the 0.10 limit and uly4 correct, not reproduced here ([docs/TROUBLESHOOTING.md #136](TROUBLESHOOTING.md#136-a-scail-or-scail-2-render-refuses-cfg2-and-ring-beyond-world-2)). Since 1.5.0 `auto`'s ring layouts above world 2 refuse on the driver before the first-use check, setup and the load, and name `uly4` at four Sparks; `auto` does not take uly4 itself, because no report shows its latent identical to a validated layout's.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-wan-scail2).

**Workflow guidance.**

Supply a driving clip, its per-character mask, the reference image and
its mask; both modes need all four. Replacement mode uses a white
driving-mask background and a black reference-mask background; animation
mode reverses them. Every `replacement_mode` widget in the graph must match.
The template is the official Comfy base recipe, with
Turbo off, DPO strength 1, Euler/simple, 40 steps, shift 5 and CFG 5.

<a id="model-wandancer"></a>

<a id="wandancer-two-pass-contract-and-scoped-acceptance-2026-08-06"></a>

### WanDancer

Detail status (`WanDancer`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-wandancer.json). Use the template settings and validated artifacts.

**Tested configurations.** The named two-pass FP8 Ulysses graph with image/audio conditioning, decode/keyframe bridge and cross-rank identity. Since 2026-12-01 the template appends the frame-rate phrase WanDancerEncodeAudio writes to the global prompt, as ComfyUI's own graph does; on 2026-12-15, on dev `30937bf`, that graph rendered to the end on the pair, and at one step each stage's uly2 latent was bytes equal to one GPU's. Since 2026-12-22 the template gives CLIP Vision the whole reference picture (crop `none`), where it cut out the middle square before; the graph as it now ships has no hardware run. ComfyUI's own graph holds crop `none` too, but first cuts the picture to the canvas around its centre, so a picture of another shape than the canvas gives the two graphs different image embeddings.

**Known limitations.** No performance result or passing FSDP comparison is available. Other topologies and Wan variants are not covered; reference_latent is unsupported. With audio the picture must hold a multiple of 8 patches, width / 16 times height / 16: 480x832 and 480x896 work, and 480x848 refuses, as stock ComfyUI stops on it too ([TROUBLESHOOTING #162](TROUBLESHOOTING.md#162-a-wandancer-render-with-audio-refuses-the-picture-size)). A separate later sample capacity-refused its warm/probe legs and remains FINDING.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-wandancer).

**Workflow guidance.**

Keep the required image and CLIP-Vision conditioning on both stages.
The global model consumes the image/audio and produces a latent; stock
VAEDecode and WanDancerPadKeyframesList then form the local segment inputs.
Comfy list execution iterates the local refinement graph, with fresh audio
conditioning, the keyframe mask and the same CLIP-Vision reference. Leave
`reference_latent` unwired: the adapter refuses it, because that prepend would
misalign the per-frame audio residual.

ComfyUI's own graph also skips layer 9 of the global model on the negative
pass, and this template does not. Skip Layer Guidance (DGX Monarch) after the
shift node carries it, but only a render on one GPU (Init `mode=local`,
`gpus_per_host=1`) takes it: on a pair uly2 and cfg2 refuse the skip
([TROUBLESHOOTING #126](TROUBLESHOOTING.md#126-skip-layer-guidance-dgx-monarch-refuses-on-cfg2-on-a-sequence-parallel-family-that-does-not-apply-block-replacement-or-with-a-two-checkpoint-guider)),
and `single` and dp2 need an even latent batch, where this graph makes one
video. That route has no test here.

The API graph in `tests/fixtures/workflows/` is a structural fixture with
placeholder media. Its CPU tests check shape, not hardware acceptance; the
[two-pass test results](VALIDATION.md#evidence-wandancer) names what was measured.

<a id="model-wan-animate-2"></a>

<a id="wan-animate-2-contract-and-measured-scopes"></a>

### Wan-Animate 2

Detail status (`Wan-Animate 2`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-wan-animate2.json), the warm INT8 accelerated default. The BF16 warm, memory-saver, Quality Base and Distilled recipes are described below.

**Tested configurations.** Base twelve-format Ulysses probes, named Base/Distilled portrait recipes, official INT8 ConvRot acceleration and INT8/BF16 warm full-decode sequences. Only each cold leg matched its preserved baseline; changed-seed/prompt outputs were distinct. All five templates rendered with all their steps on two Sparks, and the first two steps of each were bytes equal to one GPU on 2026-12-31 ([VALIDATION](VALIDATION.md#video-templates-2026-12-31)).

**Known limitations.** Two Sparks need a picture whose width / 16 times height / 16 is even, so 720x720 refuses before the first step and the refusal names the nearest sizes that work; one GPU renders every size ([TROUBLESHOOTING #77](TROUBLESHOOTING.md#77-a-chroma-omnigen2-or-z-image-usp-render-refuses-a-mask-or-sequence-length)). Sharded renders need TORCH_FLASH; any other kernel refuses. On sharded renders, a checkpoint that pins a kernel on its attention modules, such as comfy-kitchen Sol, renders its self-attention with the TORCH_FLASH path, ComfyUI's default exact backend (torch scaled dot product attention when the worker cannot import xformers), and the adapter logs the pin once at debug level and ignores it. The stock cross-attention ignores the pin too and runs that default backend ([ADAPTERS.md](ADAPTERS.md)). Without sequence parallelism the pin runs as in stock ComfyUI, the render record names it, and in a world of one GPU the checkpoint's own pin runs as stock runs it and asks nothing; elsewhere a pinned approximate kernel asks for the Sol-Attn waiver first, and under FSDP a bf16 or fp16 checkpoint's pins drop in the shard build, recorded, with no card ([TROUBLESHOOTING #117](TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel)). The warm tests do not cover slab/low-RSS, first-use LoRA, FSDP, ring, cache, background replacement or other shapes. Every Wan-Animate 2 template ships `slab_weights=off` and `lora_low_rss=off`. Keep ordinary residency for the warm recipes; other shapes or background applications may need larger memory reserves, and how the model behaves close to the memory limit has not been measured. Explicit `lora_low_rss=off` refuses FSDP with a LoRA on these templates (class P, `validate_fsdp_launch_loras`), and the INT8 checkpoint refuses it whatever `lora_low_rss` is, because its shards are quantized (`refuse_fsdp_lora_checkpoint_property`). Run a LoRA recipe on a resident topology. On the BF16 warm and memory-saver templates the resident LoRA backup is about one BF16 model per rank: on 2026-11-05 each actor kept about 34 GiB after loading the BF16 base with its LoRA. Where the load left the sampler short, the Worker gives that backup up before the first step (below, under Workflow guidance), and the next LoRA change reloads the model. Where it is kept, a new strength, order or removal reuses that backup, and the price credits it, so such a change is admitted where it fits; a new LoRA on that held base is priced without the backup and can still refuse on the pair's head with Old model in the way, which Clear and retry, or Always clear and retry, then renders. On 2026-11-05, before that credit, a strength change from 1.0 to 0.8 refused 13.3 GiB short there and rendered after Clear and retry; the credited change has no hardware record yet. A change whose patched weights the backup does not hold drops the copy and loads base and LoRA fresh: on the memory-saver template that sampled in 41.4 s, where the in-place swap it replaces took 269.4 s ([VALIDATION](VALIDATION.md#evidence-wan-animate-2)).

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-wan-animate-2).

**Workflow guidance.**

For ordinary iteration, choose the
[INT8 accelerated workflow](../example_workflows/dgx-monarch-wan-animate2.json) or the
[BF16 warm workflow](../example_workflows/dgx-monarch-wan-animate2-bfloat16-warm.json).
The BF16 workflow runs a soft Clear VRAM before full decode. This releases
unused allocator buffers while keeping actors, weights and LoRA backups.
A load that left less room than the sampler is estimated to need (on a pair, on any rank)
has already given up its LoRA backup before the first step
([TROUBLESHOOTING #12](TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma));
the weights stay, an unchanged queue is as warm as before, and the next LoRA
change reloads the model from disk.
Keep `slab_weights` and `lora_low_rss` off for the tested warm workflow.
Changing either setting selects a configuration outside those tests.

With both settings off and no FSDP, `auto_gate=first_use` skips the first-use
check. The INT8 template was tested unchanged: no queue logged a gate check,
and its cold latent matched the earlier cold output. A separate cold queue
with both settings on `auto` passed the first-use check in 185.7 s and left
about 16 GiB more free on the driver host. That check runs once per model and
LoRA combination. The other four Wan-Animate 2 templates were tested only
with `auto_gate=off`, not with their supplied gate setting.

The warm-reuse tests set both the driver launch flag `--reserve-vram` and
Init `uma_reserve_gb` to 8 for BF16 warm and to 24 for INT8. The
as-shipped INT8 run used `--reserve-vram 2` and the
template's `uma_reserve_gb` of 0.0. A template cannot set the launch flag.
Every template ships the Init `uma_reserve_gb` and `reserve_vram_gb` at 0.0;
with `reserve_vram_gb` at 0.0, workers on unified memory reserve 8 GiB unless
`cluster.toml` `[worker_args]` sets another value. Keep a higher reserve when
other applications need the memory. If BF16 admission refuses, read the
refusal first: when it says an old model is still loaded, Clear and
retry on its Old model in the way card, or Reset attached
mesh, is the remedy. Otherwise choose INT8 or the
[memory-saver workflow](../example_workflows/dgx-monarch-wan-animate2-memory-saver.json),
which recycles actors before decode and reloads them on the next queue;
persistent Worker services keep running. Do not disable admission guards.

All variants require a driving video, reference image, generation prompt,
pose prompt and both CLIP-Vision encodes. The visible Upscale Image node sets
the canvas (portrait 480x832 by default) and crops a driving clip of another
shape from the centre, as ComfyUI's blueprint does; pose and first-frame
encodes use that same clip, and output keeps its FPS and audio. A second Upscale
Image cuts the reference image to the canvas in the same way for its CLIP-Vision
encode; the recorded renders gave that encode the whole picture. The graph as
shipped produces one 81-frame chunk. For a longer clip, copy
WanAnimate2ToVideo, the KSampler, Trim Video Latent and VAE Decode, carry the
first chunk's decoded frames into the copy's `continue_motion` and its
`video_frame_offset` output into the copy's input, take the doubled first frame
off the copy's frames with Get Image from Batch (`batch_index` 1, `length` 4096), and join the
parts with Batch Images before the one Create Video: one queue then renders 161
frames. On 2026-12-30 the Distilled template rendered two chunks of 41 frames this
way on two Sparks and gave 81 pictures
([VALIDATION](VALIDATION.md#evidence-wan-animate-2)).

[Quality Base](../example_workflows/dgx-monarch-wan-animate2-base-quality.json)
uses no LoRA, Euler/simple, 20 steps, CFG 1 and shift 5. Accelerated Base
uses official INT8 ConvRot plus LightX2V strength 1, LCM, six steps and CFG 1.
[Distilled](../example_workflows/dgx-monarch-wan-animate2-distilled.json)
uses its own checkpoint, no LoRA, LCM, ten steps, CFG 1 and shift 5. Comfy CFG
1 implements upstream's conditional-only path; CFG 0 would select the wrong
prediction. Stock MODEL cache/patch nodes cannot connect to DGXM_MODEL.

<a id="model-hunyuanvideo-1-5-sr"></a>

### HunyuanVideo 1.5 (+SR)

Detail status (`HunyuanVideo 1.5 (+SR)`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-hunyuan-video.json). Use the template settings and validated artifacts.

**Tested configurations.** Video 1.5 and 720p/1080p SR rank-identity checks, reference comparisons and completed renders; a separate FP16 Video decoded 121-frame probe read NRMS 0.049519 against its local reference, inside the 0.10 limit. A pure-Ulysses one-step render of the FP16 720p Video 1.5 file at 1280x720, 121 frames and 77 text rows produced identical tensors to one GPU; SR was not part of that reading. The Video 1.5 template rendered with all its 20 steps on two Sparks, and its first two steps were bytes equal to one GPU on 2026-12-31 ([VALIDATION](VALIDATION.md#video-templates-2026-12-31)). From 1.5.0 on, each Spark runs the fused norm calls of the sharded blocks at one GPU's row count. That matters at small sizes on ComfyUI 0.45.0 and 0.46.0, where no render has measured it; on 0.50.0 `uly2` equalled one GPU to the bit without it on 2026-12-28 and with it on 2026-12-30, at 512x320, 5 frames and two steps ([VALIDATION](VALIDATION.md#fused-adaln-switch-other-families)).

**Known limitations.** cfg2 with a prompt and a negative of different length was bytes equal to one GPU on 2026-12-27 with FP16 Video at 832x480 and 33 frames; SR was not part of that. Split-custom SR needs explicit topology. FP16 Video and FP8 SR FSDP are admitted but unmeasured. Video tests do not establish SR accuracy.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-hunyuanvideo-1-5-sr).

<a id="model-cogvideox-1-5-t2v"></a>

### CogVideoX 1.5 (t2v)

Detail status (`CogVideoX 1.5 (t2v)`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-cogvideox-t2v.json). Use the template settings and validated artifacts.

**Sampling.** Keep Model Sampling Discrete (DGX Monarch) between the loader and the sampler, at `v_prediction` with `zsnr` on. ComfyUI's own sampling for this family does not fit KSampler, on one GPU either, and the driver refuses the graph without the node, or with the node at another `sampling` ([TROUBLESHOOTING #160](TROUBLESHOOTING.md#160-a-cogvideox-render-is-noise-or-refuses-for-want-of-model-sampling-discrete-dgx-monarch)). The authors publish 50 steps, CFG 6, 81 frames at 16 fps and 1360x768 for this checkpoint ([model card](https://huggingface.co/zai-org/CogVideoX1.5-5B)). The template uses their steps, CFG and size, and renders 45 frames. Before 1.5.0 it rendered 720x480, which is outside what they support for text to video: their own script goes back to 1360x768. By our own comparison, Euler on the simple scheduler takes the same timesteps as the scheduler in their files.

**Tested configurations.** Ulysses against DP2, and a BF16 48-frame one-step decoded comparison against the local reference. Both ran without the sampling node, and their pictures were noise: they show that the split gives the same result, not that the video is good. On 2026-12-27 the corrected template rendered as shipped on two Sparks, on uly2 in about 11 minutes, and the result is not noise. After 4 of the 50 steps it was close to ComfyUI's own nodes on one GPU but not equal, NRMS 0.0016: a Worker computes the model's first two layers in float32, where ComfyUI with its dynamic memory on computes them in bfloat16.

**Known limitations.** Conditioning is padded to at least 226 tokens. ComfyUI does not cut a longer prompt, and the authors cut it at 226. Set a length of 45, 53, 61, 69, 77 or 85 frames: 1.5 needs an even latent frame count. The length box moves in steps of 4, and its steps between those, 49 and 81 among them, give an odd one, which ComfyUI pads by wrapping the first latent frame onto the end. The available 1.0-layout LoRA did not apply to 1.5. No other LoRA has a passing comparison here.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-cogvideox-1-5-t2v).

<a id="model-cogvideox-1-5-i2v"></a>

### CogVideoX 1.5 (i2v)

Detail status (`CogVideoX 1.5 (i2v)`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-cogvideox-i2v.json). Use the template settings and validated artifacts.

**Sampling.** Keep Model Sampling Discrete (DGX Monarch) between the loader and the sampler, at `v_prediction` with `zsnr` on ([TROUBLESHOOTING #160](TROUBLESHOOTING.md#160-a-cogvideox-render-is-noise-or-refuses-for-want-of-model-sampling-discrete-dgx-monarch)). The authors publish 50 steps, CFG 6, 81 frames at 16 fps, a short side of 768 and a long side of 768 to 1360 ([model card](https://huggingface.co/zai-org/CogVideoX1.5-5B-I2V)). The template keeps their steps, CFG and 1360x768, and renders 45 frames.

**Start image.** The 1.5 image to video weights expect the start image's latent divided by the VAE's scale factor of 0.7, and ComfyUI multiplies by it. So the template uses ComfyUI's VAE Encode, LatentMultiply at 2.04 and Hunyuan Latent Refiner. Keep 2.04 for these weights. The CogVideoX 1.0 image to video weights and the Fun 1.5 inpaint weights need 1.0 there, and nothing checks that. On 2026-12-27 the first picture of the decoded video was nearer to the start image than with the old strength: a mean difference of 9.0 of 255 against 16.5.

**Differences from the authors' pipeline.** The template has the authors' 1360x768, 50 steps and CFG 6. It differs in these points:

- Frames: 45, and they publish 81. At 81 the latent frame count is odd: the authors put the extra frame in front and drop it afterwards, and ComfyUI repeats the first one at the end. At 45 neither happens.
- CFG: constant, as in their diffusers example. In their own script it changes from step to step, between 1 and 7.
- Sampler: Euler on the simple scheduler. Their script samples with CogVideoX DPM.
- Prompts: ComfyUI does not cut a long prompt, and they cut it at 226 tokens. The template has a written negative prompt, and theirs is empty.
- Start image: ComfyUI takes the mean of the VAE's encoding, and they take a random sample of it. The template crops the image from the centre, and they resize it to the size.

**Tested configurations.** ComfyUI-layout BF16 I2V Ulysses: cold/warm completion and a decoded 45-frame one-step comparison within the stated local-reference limit. Both ran without the sampling node, and their pictures were noise: they show that the split gives the same result, not that the video is good. On 2026-12-27 the corrected template rendered as shipped on two Sparks, on uly2 in about 11 minutes, and the result is not noise. After 4 of the 50 steps it was close to ComfyUI's own nodes on one GPU but not equal, NRMS 0.0014, most likely for the reason given under text to video.

**Known limitations.** Diffusers-layout loading and inpaint are not covered. Use a valid I2V first-frame input and a length with an even latent frame count, 45, 53, 61, 69, 77 or 85 frames; cfg2 and LoRA do not inherit this Ulysses result.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-cogvideox-1-5-i2v).

<a id="model-cogvideox-1-5-inpaint"></a>

### CogVideoX 1.5 (inpaint)

Detail status (`CogVideoX 1.5 (inpaint)`): impl.

**Recommended workflow.** No template yet; the I2V workflow does not qualify inpaint.

**Tested configurations.** No separate checkpoint/workflow comparison.

**Known limitations.** Status stays impl. T2V and I2V results do not qualify inpaint. An inpaint graph needs Model Sampling Discrete (DGX Monarch) too.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-cogvideox-1-5-inpaint).

<a id="model-kandinsky5-video-lite"></a>

### Kandinsky5-Video Lite

Detail status (`Kandinsky5-Video Lite`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-kandinsky5-video-lite.json). Use the template settings and validated artifacts.

**Tested configurations.** The named Ulysses/ring/CFG controls, finite renders and public Lite LoRA hot-swap; the BF16 Ulysses decoded local-reference probe also passed. The template rendered with all its 50 steps on two Sparks, and its first two steps were bytes equal to one GPU on 2026-12-31 ([VALIDATION](VALIDATION.md#video-templates-2026-12-31)).

**Known limitations.** Use Model Sampling SD3 (DGX Monarch) at shift 5. FSDP was not exercised because the validated resident configurations fit; other LoRA or topology combinations have no passing comparison.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-kandinsky5-video-lite).

<a id="model-kandinsky5-video-pro"></a>

### Kandinsky5-Video Pro

Detail status (`Kandinsky5-Video Pro`): **HW**.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-kandinsky5-video-pro.json). Use the template settings and validated artifacts.

**Tested configurations.** FSDP validated for the 4096-dimension model, including its named finite render and reference comparison. The template, without FSDP, rendered with all its 50 steps on two Sparks, and its first two steps were bytes equal to one GPU on 2026-12-31 ([VALIDATION](VALIDATION.md#video-templates-2026-12-31)).

**Known limitations.** Use SD3 shift 5. LoRA on FSDP is unmeasured. The later resident sample has a missing-reference CHECK and provides no output-accuracy result.

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-kandinsky5-video-pro).

<a id="model-minimax-h3-t2va-fl2va-ref2va-av"></a>

### MiniMax H3 (t2va/fl2va/ref2va AV)

Detail status (`MiniMax H3 (t2va/fl2va/ref2va AV)`): **HW**.

If you use Dual Model Guider, connect negative text conditioning for any
active H3 negative pass. Encode an empty prompt if you want no negative
words. With one model, a sampler such as Euler CFG++ can still run the
negative pass at CFG 1.
With two models at CFG 1, use plain Euler if Sampler Custom reports that
the selected sampler needs a skipped prediction.

**Recommended workflow.** [Open workflow](../example_workflows/dgx-monarch-minimax-h3-t2va.json). Use the template settings and validated artifacts.

For a combined playable file, use [MP4 with sound](../example_workflows/dgx-monarch-minimax-h3-mp4.json).
It preserves the generation settings and joins the decoded video and audio
with native ComfyUI nodes at 24 fps. The original workflow retains separate
PNG/FLAC outputs. Export-format coverage does not extend the model's fidelity
evidence.

Its Create Video node, like the Wan-Animate 2 templates', keeps `codec` at
`none`, so Save Video encodes the picture and the sound, once.

**ComfyUI 0.44.0 additions.** p-h3-image (ComfyUI #17506) is a MiniMax H3
DiT and runs on this adapter; [its own section](#model-p-h3-image) covers its
files, its template and ModelSamplingMiniMaxH3 (DGX Monarch), which sets the
two H3 shifts on every Worker.

**ComfyUI 0.45.0.** This release needs ComfyUI 0.45.0 or newer (docs/INSTALL.md).
ComfyUI ede4e5f (#17655, in 0.45.0) changed the output head's last argument
from the two flow shifts to one sigma grid per stream, and moved a stacked
PDD head's block choice onto that grid. The sharded forward builds the grids
with stock's arithmetic and reads the installed head's form when it binds:
under sequence parallelism, a stacked head on an older ComfyUI, or a head
form this release does not know, refuses class P before the render starts
([TROUBLESHOOTING #147](TROUBLESHOOTING.md#147-a-minimax-h3-render-refuses-or-fails-in-its-output-head-after-a-comfyui-update)).
Every H3 and p-h3-image file listed here has a one-block head, which never
reads that argument, so each renders as it did on 0.44.0. On CPU the sharded
forward returns stock's bits at world 1 on 0.45.0 with one, two and four head
blocks, the sampler's table on the head grid, off it, and in steps that span
several head intervals (`tests/test_h3_head_form_comfy.py`). Stock's own stacked-head output differs
between 0.44.0 and 0.45.0 for a schedule off the head grid, so a pixel compare
across the two releases means nothing. The H3 records below ran on ComfyUI
`8a98ecf58` (v0.44.0 code), and the 0.45.0 rows are NOT RUN
([VALIDATION](VALIDATION.md#comfyui-0450)). On 2026-12-27 text to video with
sound ran on ComfyUI 0.50.0: uly2 was bytes equal to one GPU, up to a clip of 15
seconds at the full 20 steps ([VALIDATION](VALIDATION.md#h3-2026-12-27)).

**Sol-H3-VAE decoder.** Sol-H3-VAE (`Efficient-Large-Model/Sol-H3-VAE`, file
`sol_h3_vae.safetensors`) is H3's video decoder pruned to 24 layers and
distilled to decode the whole clip in one pass, with attention over local
windows, so it has no spatial tiles and no temporal overlap to recompute.
ComfyUI 0.44.0 loads it through Load VAE (#17411), and it can take the place
of `minimax_h3_video_vae_fp16.safetensors` on an H3 template's VAE Decode.
The vendor file is F32 and holds only the decoder, so it cannot encode: keep
the H3 video VAE on the conditioning node, which encodes keyframes and
references. Comfy-Org's repacks in `Comfy-Org/MiniMax-H3`,
`vae/minimax_h3_sol_vae_fp16.safetensors` and
`vae/minimax_h3_sol_vae_int8_convrot.safetensors`, add the H3 encoder, so one
file does both. Worker-assisted VAE decode leaves this decoder on the driver
with one line saying why: it decodes the whole clip in one pass and has no
chunks to split
([TROUBLESHOOTING #140](TROUBLESHOOTING.md#140-a-vae-decode-did-not-split-over-the-workers)).
No template names it. On 2026-11-05 at the H3 template's shipped size,
`sol_h3_vae.safetensors` and `minimax_h3_sol_vae_fp16.safetensors` each
decoded the 124 frames in a 20.0 s prompt with the driver's GPU memory
peaking at 28.4 and 31.5 GB, against 57.0 s and 19.9 GB for the H3 video VAE's
split decode, at NRMS 0.051 from its frames
([VALIDATION](VALIDATION.md#comfyui-0440-additions)).
ComfyUI's MiniMax H3 Context Windows node (#17425) patches a stock MODEL, so it
cannot connect to a DGX Monarch loader's DGXM_MODEL. Use MiniMax H3 Context
Windows (DGX Monarch) instead: it takes the stock node's five widgets, and
every Worker applies ComfyUI's own node to its render clone, so the windows
are stock's. With joint windows, sequence parallelism splits each shorter
call. When its packed total is not divisible by the product of the Ulysses
and ring degrees, Ulysses alone pads safely. A ring refuses unless the
operator waives the ring-pad guard outside proof. That waiver
permits known wrong attention. The node refuses on any other family and on a
two-checkpoint guider's negative model
([TROUBLESHOOTING #142](TROUBLESHOOTING.md#142-a-render-with-minimax-h3-context-windows-dgx-monarch-refuses)).
It also takes the two optional inputs ComfyUI master added on 2026-12-06,
`sequential_steps` and `carry_frames`, with stock's defaults. At 0 steps the
request is the same as without them. Above 0, stock samples the first steps
window by window and holds each window's carried frames with a latent noise
mask. The sharded H3 forward runs those masked rows at stock's times on
otherwise supported layouts. A Worker whose ComfyUI node lacks the input
refuses class P inside the sample load guard. With an explicit topology
the loader can load the models earlier. On 2026-12-27 a clip of 209 frames with
sequential steps on two Sparks was the same as on one, every frame and the sound,
at one step and at 8. The setting is for a smooth passage between windows; it
does not save memory.
When a clip spans multiple windows, use ordinary CFG with negative text
for sequential sampling. A second model would receive a short window with
the shapes of the whole clip. To keep two active models, set
`sequential_steps` to 0 and supply negative text. A clip that fits in one
window and a guider that skips the second model avoid this mismatch.
The sample deadline counts every window's rows. For joint sampling the
render check prices the largest window on the dispatched model. The
loader compares each canvas at its own window size and takes the largest
estimate only when it can trace every sampler to a known canvas and joint
settings. Otherwise it uses the largest whole canvas it can read. With
positive `sequential_steps` both checks use whole clips. That is a careful
estimate: at 1344x768 and 209 frames the peak was read once, on 2026-12-27, and
lay within 0.8 GiB of the same render without sequential steps.

The loader adds no activation charge if it cannot read any canvas or if
row extraction fails. The render check estimates activations separately
from the actual latent and conditioning. If it cannot resolve the latent
grid, it skips that estimate.

At the node's defaults the t2va template at 15 seconds (1344x768,
362 frames) prices 37,710 rows against 109,062 for the whole clip.
The CPU estimate falls from 25.0 to 15.9 GiB per rank under uly2 and from
31.6 to 18.1 GiB on one rank. The recorded joint runs tracked available
memory without isolating the activation peak. At the shipped 124 frames
one window is the whole clip and the
price stays the same. On 2026-11-04 the H3 template at 1344x768 and 362
frames with the node at its joint defaults rendered on one rank in 3990.7 s
and on the pair under uly2 in 2080.4 s, four windows on every step,
with the same latents and 362
of 362 frames identical; on ring2 its first window refused class K with the
ring-pad text in 30 s
([VALIDATION](VALIDATION.md#minimax-h3-context-windows)).

A latent noise mask runs sharded too. Set Latent Noise Mask on the H3 latent
masks the video. A nested mask can also mask audio. Sequential steps hold
the carried video frames and the whole audio overlap. The sharded forward
gives each masked row the time stock's
forward gives it, one moved time for a stream whose rows share one level and
stock's per-row times otherwise, and stock's outer forward still scales the
output by the mask. The two-block CPU tests cover six masks at one rank,
Ulysses 2 and ring 2. At Ulysses 3 and 4 and ring degree 2 over four ranks
they cover a user mask, a user mask with carry and an audio mask. Ulysses 3
uses a synthetic three-head model. The 56 heads of the released checkpoints
cannot split three ways. On 2026-12-27 a render with a user's mask on two Sparks
gave the same video and sound latents as on one. Its graph then stopped in
ComfyUI's own Separate AV Latent, which cannot split a latent that carries one
mask for both. What a user's mask adds to a rank's peak memory is not measured
([VALIDATION](VALIDATION.md#minimax-h3-masked-rows)).

**Tested configurations.** Ulysses/ring with audio and anchored guides at the sizes listed in the linked results. The FP8 xFuser compatibility test at 512x320x5 also reproduced both latent streams, five decoded frames and audio.

**Known limitations.** Batch one; packed DP/cfg2 and world-2 single refuse. Padded ring and Sol-Attn need explicit accuracy waivers. BF16 FSDP completed a render but has no reference comparison. Stacked PDD heads and other guide settings have no passing reference comparison. On four Sparks, `auto` at batch one takes `uly4` (since 1.5.0, issue #188). That choice rests on what community four-Spark users reported: one INT8 ConvRot ref2v graph whose latent on `uly4` was bit-identical to their pair's `uly2`, and three rows on `uly4` within the 0.10 one-step limit of one GPU, a closeness check rather than an identical latent ([community results](BENCHMARKS.md#community-four-node-results-2026-10-27)). This project has two Sparks and has not run `uly4`.

On a ring or hybrid layout, the driver checks the primary model's known
whole calls that run at every step. Unless a valid waiver covers the padding,
it refuses a padded call before the first-use check, sampler setup and the
`auto` load. An explicit preset can load the model earlier. Workers check
the actual packed rows, including partial or time-limited entries, calls the
driver cannot count, second-model calls and MiniMax H3 Context Windows.
The waiver never applies to the proof ([TROUBLESHOOTING #49](TROUBLESHOOTING.md#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence)).

**Test results.** [Comparisons and limits](VALIDATION.md#evidence-minimax-h3-t2va-fl2va-ref2va-av).

**Workflow guidance.**

Use Ulysses for the packed batch-one sequence; for a one-GPU reference, see
[How a family qualifies](#how-a-family-qualifies).
When both conditionings run, ComfyUI makes separate batch-one calls.
Ordinary CFG at 1 can skip the negative.
For unpadded ring, use only the tested sizes listed in the results; accepting a padding waiver does not establish output
accuracy. Sol-Attn is off by default and always requires an accuracy waiver;
its actual CuTe/Triton backend matters to any performance comparison. Install
`sol-attn` and `apache-tvm-ffi` on every worker; CuTe additionally requires
`nvidia-cutlass-dsl`. Without it, the package can fall back to Triton, so
verify the backend reported in the worker log.

Use the pruned Ref2VA artifacts when full BF16 plus the driver encoders does
not fit. Declare still-versus-clip guide shape correctly and respect guide
preflight: clip encoding has a separate large memory peak. For a still whose
file proves it and that encodes before every sampler, the loader charges the
encode or the render's activations, whichever is larger; a clip is charged
both ([TROUBLESHOOTING #82](TROUBLESHOOTING.md#82-a-minimax-h3-guide-refuses-at-the-loader-node-for-its-encode)). Unlisted/chained
guides, large clips and guide decode quality have no passing reference comparison. Fun ControlNet
takes a stock MODEL and cannot be wired into this distributed graph.

<a id="model-ultratex"></a>

## UltraTex texturing on FLUX.2 Klein 9B

UltraTex paints a reference image's look onto a 3D mesh as a grid of views,
which ComfyUI then bakes into the mesh's texture. It is not a checkpoint of
its own: it is two LoRAs (albedo, and metallic and roughness) for FLUX.2 Klein
Base 9B, a fine-tuned VAE, and ComfyUI's UltraTex Conditioning node, all from
ComfyUI 0.45.0 or newer. Klein Base 9B reads `flux2` from its header, so the
Flux2 adapter runs it. With the node's conditioning, stock's Flux forward
tiles each sample's views (6, or the 4 side views) into one image and drops
the background tokens before the blocks; the latent batch holds the views,
so an Empty Flux 2 Latent of batch 6 is one sample.

**Topologies.** One GPU, uly2 and uly2+fsdp. On CPU against ComfyUI 0.45.0
the uly2 forward returns stock's bits in the Flux 1, Flux 2 and LongCat
layouts, with the view grid alone, the token masks alone, a view reference on
a tile away from the front and all three together, at batch 1 and 2 and on odd
and even token counts, and under FSDP the token-mask
step runs on the wrapped model with nothing to gather
([Adapters](ADAPTERS.md#flux-family-view-conditioning-ultratex)). Once the kept
image rows and the text rows together pass 16,384, ComfyUI 0.47.0 and later run
layers of the FLUX blocks in pieces, and the ranks take the pieces of the whole
stream, so an NVFP4 file with no static input scale quantizes each against the
scale one GPU takes. That is proved on CPU at toy width; no NVFP4 file has been
compared on the pair with token masks. cfg2 and dp2
split the batch, which is a sample's views, ring is not stock's math, and no
Ulysses degree above 2 has been checked, so a Flux, Flux 2 or LongCat render whose
conditioning carries UltraTex inputs refuses there before dispatch
([TROUBLESHOOTING #148](TROUBLESHOOTING.md#148-a-render-with-ultratex-conditioning-refuses-on-cfg2-dp2-ring-or-a-wider-mesh)).
On two GPUs `auto` keeps uly2 for Flux 2 at every size and skips LongCat's
cfg2 row for such a render, saying so in its reason; on a wider mesh it
refuses, since no proven topology tiles the world.

**Measured on a pair of DGX Sparks (2026-11-11 and 12, dev `dcdbc26`).** The
first Spark ran under its stability clock cap (max 2100 MHz, highest reading
2093 MHz). With Klein Base
9B in BF16, the distill LoRA and an UltraTex LoRA, at 1024 and at 2048 a view,
uly2 gave the bits of one GPU, one GPU gave the bits of stock ComfyUI in the
same driver at six views, and `uly2+fsdp` gave the bits of uly2. `auto` on
the pair resolved uly2, and cfg2, dp2 and `single` refused before dispatch.
The full schedule sampled in 169.5 seconds a rank on uly2 against 306.2
seconds on one GPU at six views, 2048; 81.9 against 142.9 seconds at four
views, 2048; and 23.1 against 38.5 seconds at six views, 1024. At 2048 on
the pair each Worker peaked at 33.0 GiB on its GPU at six views, and the
first Spark kept 43.3 GiB available
([VALIDATION](VALIDATION.md#release-build-passes)).

**Memory.** ComfyUI prices a render before it samples, from the whole latent
and every reference, and keeps on the GPU only the weights that price leaves
room for. The token drop is not in that price: six views at 2048 a view count
212,992 latent cells, 81.1 GiB on Klein Base 9B in BF16, where the masked
call holds about 90,600 rows. A Worker prices the rows each prompt's call
holds and takes the largest: 34.5 GiB for that render when the negative
carries the same conditioning, and 37.4 GiB when the negative is wired from
the bare prompt, whose call holds the whole latent. So the model stays whole
where the box has room for the render
([TROUBLESHOOTING #79](TROUBLESHOOTING.md#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency)).
On dev `dcdbc26` (2026-11-11, the first Spark under its
clock cap, max 2100 MHz, highest reading 2093 MHz) a pair rendered six views at 2048 at that price,
where the build before it refused
([VALIDATION](VALIDATION.md#release-build-passes)).
There is nothing to set. A LoRA stack with `lora_low_rss` off still holds
ComfyUI's weight backup, about the checkpoint again on every box, wherever
the room left after the load covers what the sampler may ask; where it does
not, the Worker gives the backup up before the first step, on a pair every
rank together, and the next LoRA change reloads the model
([TROUBLESHOOTING #12](TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).

**Files.** The `Comfy-Org/UltraTex` repository on Hugging Face:

| File | Folder | Size |
|---|---|---|
| `flux-2-klein-base-9b_bf16.safetensors` | `models/diffusion_models` | 18.16 GB |
| `flux-2-klein-base-9b_int8_convrot.safetensors` | `models/diffusion_models` | 9.44 GB |
| `flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors` | `models/loras` | 1.96 GB |
| `ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors` | `models/loras` | 478 MB |
| `ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors` | `models/loras` | 478 MB |
| `ultratex_flux2_vae_fp32.safetensors` | `models/vae` | 336 MB |
| `flux-2-klein-9b_empty_prompt.safetensors` | `models/embeddings` | 25 MB |

**Graph.** ComfyUI's sample graph loads the DiT, the distill LoRA at 0.5 and
an UltraTex LoRA at 1.0, and samples at CFG 1 with euler. In a DGX Monarch
graph both LoRAs go on Load LoRA (DGX Monarch), and the UltraTex Conditioning
output feeds the DGX Monarch sampler's positive input. The sample graph's
Model Sparse Attention and Differential Diffusion nodes patch a stock MODEL
and do not wire to a DGX Monarch model. The LoRAs use PEFT key names, which
ComfyUI 0.45.0 maps for Flux on every Worker as stock does; older ComfyUI has
neither the node nor that key map.

<a id="int8-gemm-kernel"></a>

## INT8 GEMM kernel

INT8 ConvRot checkpoints run their linears through comfy-kitchen's INT8 GEMM,
which comfy-kitchen sends to one CUTLASS kernel on sm_80 and newer. DGX Monarch
runs that call as a Triton kernel instead: kan11's kernel from
[gb10-comfyui-tuning](https://github.com/kanthai/gb10-comfyui-tuning/tree/d68916bf06c7ab01e0c557c67c64a1a06eb0ceef),
vendored under the MIT license in `src/dgx_monarch/kernels/`. It applies the
row scale, the column scale and the bias in the same order as CUTLASS, so the
output is identical: 156 of 156 synthetic kernel cases and every rendered frame
of 28 cells matched, and the option's own GPU check matched
240 of 240 cases over 20 shapes. Of 24 sound tracks 19 matched to the sample; five
of MiniMax H3 did not, and why is not shown
([VALIDATION](VALIDATION.md#int8-gemm-kernel-comparison-2026-10-28-and-29)).
Its speed was measured against the stock kernel of comfy-kitchen 0.2.40. From
6144 rows up it held 165 to 186 TOPS on the wide linears, where CUTLASS fell to 40
to 70 percent of its peak, so MiniMax H3 and Wan Animate 2 renders ran 16 to 25
percent faster, LTX 2.5 5 to 9 percent faster, and the small stills did not
change ([BENCHMARKS](BENCHMARKS.md#int8-gemm-cutlass-against-the-triton-kernel)).
0.2.45 has another stock kernel, and that one is as fast: on two Sparks MiniMax
H3 took the same time with either.

The kernel is on by default in the ComfyUI process and in every actor. It
leaves on CUTLASS the fused-residual calls, rows under 128, calls with K not
a multiple of 16 or a strided tensor, and weights that a Worker keeps in its
slab (see Limits). Each process logs one line, starting
`INT8 GEMM:`, that names the kernel it runs: the driver log for ComfyUI, the
Worker journal for an actor.

**Turn it off.** The actors read `int8_gemm` from `[worker_args]` in
cluster.toml:

```toml
[worker_args]
int8_gemm = "cutlass"
```

The ComfyUI process reads `DGXM_INT8_GEMM` from its environment when it loads
the node pack, so start ComfyUI with `DGXM_INT8_GEMM=cutlass` to turn the
kernel off there. Both take `"triton"` or `"cutlass"`, and both default to
`"triton"`. Neither reads the other, so set both to turn the kernel off
everywhere. To keep the default, leave the `[worker_args]` key out: writing it,
with either value, changes the identity-gate context of every render, as any
`[worker_args]` key does ([CLUSTER](CLUSTER.md#worker_args-optional)).

**Limits.**

- The first INT8 calls in each process compile the kernel, which takes
  seconds. Triton keeps the compiled kernel in its cache, so later processes
  load it.
- The validated comfy-kitchen releases are 0.2.40, 0.2.41, 0.2.44 and 0.2.45.
  On any other release the kernel stays off, and the process runs stock
  CUTLASS and logs one WARNING. A release joins the set once the GPU check in
  `tests/test_int8_gemm_triton_equality.py` passes on it. A release that
  changes the INT8 path, meaning the quantizers that feed the GEMM, the CUTLASS
  kernel the Triton kernel stands in for or the Python that calls them, must
  also pass a render comparison like the recorded one. 0.2.41 changes none of
  them, and its INT8 and W4A8 machine code is byte-identical to that of 0.2.40.
  On 2026-11-05 the GPU check matched 240 of 240 cases on it, on the head under
  its 2100 MHz cap, and the render comparison was not rerun. For all 12 stock
  kernels that the Triton kernel stands in for, 0.2.44 has other code than
  0.2.41, and 0.2.45 has that of 0.2.44. The GPU check matched 240 of 240 cases
  on 0.2.45 (2026-12-26) and on 0.2.44 (2026-12-26), the layer shapes that
  the INT8 files on the test machines give the kernel matched on each, and the
  render comparison passed on 0.2.45. 0.2.44 had no renders of its own: the
  kernels, the quantizers and the Python functions that call them are the same
  in both
  ([VALIDATION](VALIDATION.md#int8-gemm-kernel-comparison-2026-10-28-and-29)).
  `tests/test_int8_gemm_kitchen_version.py` fails when ComfyUI's requirements
  or the installed package move past the set.
- Triton builds a small C launcher against `Python.h`, so each process needs
  the Python development headers for its interpreter
  ([INSTALL](INSTALL.md#install-the-node-pack)). Without them, or without
  Triton, the process runs stock CUTLASS and logs one WARNING
  ([TROUBLESHOOTING #138](TROUBLESHOOTING.md#138-the-log-shows-an-int8-gemm-warning-and-int8-renders-run-stock-cutlass)).
- A model whose weights the Worker keeps in its slab ([`slab_weights`](CONCEPTS.md))
  runs comfy-kitchen's own kernel, because Triton does not accept memory that
  CUDA has neither allocated nor registered. The picture is the same, and the
  render takes its CUTLASS time. The process says so in one INFO line that starts
  `INT8 GEMM: weights that DGX Monarch keeps in its shared memory block`. Other
  models in that process keep the Triton kernel.
- `compile_dit` was off in every comparison, so compiled DiTs have not run
  with the kernel.
- Two MiniMax H3 INT8 ConvRot files were not part of the comparison: the
  unpruned fl2va file and the ref2va file. They share the pruned file's GEMM
  shapes.
- The tile configuration was tuned and measured on GB10 only.

## FP8 compute paths

ComfyUI picks how a model's linears compute once, when it builds the model.
A checkpoint stored in FP8 takes one of three paths:

| The checkpoint | ComfyUI's operations class | What the matmuls do |
|---|---|---|
| Carries comfy-kitchen quantization metadata, as Comfy-Org's fp8_scaled and fp8mixed releases and the INT8 ConvRot, MXFP8 and NVFP4 exports do | `mixed_precision_ops` | comfy-kitchen's kernels run the quantized linears whatever any flag says. A layer whose record sets `full_precision_matrix_mult` dequantizes to BF16 first. |
| Plain FP8 weights, no flag | `manual_cast` | Every FP8 weight is dequantized to BF16 for every matmul: FP8 storage, BF16 compute. |
| Plain FP8 weights, with `--fast fp8_matrix_mult` or the loader's `fp8_e4m3fn_fast` | `fp8_ops` | `torch._scaled_mm` runs on the FP8 tensor cores. The activations are clamped to plus or minus 448 and cast to FP8 with a unit scale, so the output differs from the dequantized path. On GB10 this path renders noise ([measured on GB10](#fp8-on-gb10)). |

The flag and the loader option meet in one `or` inside ComfyUI, so either one
selects `fp8_ops`. On a BF16 or FP16 checkpoint the flag selects `fp8_ops` too,
but those linears keep the cast path and compute as before. The loader's
`fp8_e4m3fn_fast` instead casts such weights to FP8 at load with no scale,
which loses precision.

To see which path a file takes, read its header:

```bash
python tools/fp8_paths.py ~/ComfyUI/models/diffusion_models
```

The tool reads safetensors headers only and imports neither ComfyUI nor torch.
For each file it prints the quantization metadata it carries, its weight dtype
and the class ComfyUI picks in four settings: plain, `--fast fp8_matrix_mult`,
`weight_dtype=fp8_e4m3fn_fast`, and both. `--comfy-dir` checks that a ComfyUI
checkout still holds the rule the tool reproduces. A file or folder it cannot
read or find gets a row with the error and no prediction, and the tool then
exits 1. Inside a folder it passes over hidden folders and `lost+found` and
gives them no row; name one on the command line to read it. Among the FP8 files
the templates name, the Qwen-Image 2512 and HunyuanImage 2.1 files are plain
FP8. The Wan 2.1 T2V and I2V 14B fp8_scaled files and the LTX 2.3 distilled
fp8_scaled file mark every layer full precision, so they compute in BF16 under
every setting. The Krea2 fp8_scaled files mark 96 of their 256 quantized
layers: each block's attention gate, output projection and MLP down projection.

**ComfyUI's flags do not reach the actors.** Each actor starts ComfyUI with an
empty argument list, so `--fast fp8_matrix_mult` on the ComfyUI command line
changes only the models the driver builds itself, such as a stock graph's.
The actors take `fp8_matrix_mult` from `[worker_args]` in cluster.toml:

```toml
[worker_args]
fp8_matrix_mult = "off"
```

| Value | What the actors build |
|---|---|
| `"auto"` (the default) | What each loader's weight dtype asks for, as stock ComfyUI does without the flag: `fp8_ops` only under `fp8_e4m3fn_fast`. |
| `"on"` | Every model passes the loader option the flag stands in for, so plain FP8 checkpoints take `fp8_ops`, as the flag makes the driver's own loads do. Unsafe on GB10: Qwen-Image 2512's plain FP8 renders noise. |
| `"off"` | No model passes it: a loader's `fp8_e4m3fn_fast` builds as `fp8_e4m3fn` and takes `manual_cast`, so no actor build takes `fp8_ops`. |

A checkpoint with comfy-kitchen metadata takes `mixed_precision_ops` under all
three. Leave the key out for the default: writing it changes every render's
identity-gate context, as any `[worker_args]` key does
([CLUSTER](CLUSTER.md#worker_args-optional)). Because ComfyUI picks the class
when it builds a model, a changed value drops each actor's resident models, and
the next render loads them again. The `FP8 matmul (actors)` row of
`dgxm doctor` shows the value. For `"on"` it warns where a host reports a GB10
GPU, compute capability 12.1, and names those hosts; with no capability answer
it says unobserved. `dgxm status` prints the value when the file sets the key,
and `dgxm status --json` always carries it.

**Read the log.** Every model ComfyUI builds, in the driver and in each actor,
logs one INFO line that starts `FP8 compute:`. It names the class ComfyUI
picked, whether `fp8_optimizations` was set, whether the process runs with
`--fast fp8_matrix_mult`, and for an actor the `fp8_matrix_mult` value. The
driver's lines are in ComfyUI's log and an actor's in its Worker journal
([TROUBLESHOOTING #4](TROUBLESHOOTING.md#4-supervisionerror--process-exited-with-non-zero-code)):

```
FP8 compute: this actor picked manual_cast for weights stored as float8_e4m3fn, compute dtype bfloat16 (fp8_optimizations=False, --fast fp8_matrix_mult off, FP8 compute supported, fp8_matrix_mult=auto from the default); FP8 weights are dequantized to the compute dtype for every matmul
```

[TROUBLESHOOTING #141](TROUBLESHOOTING.md#141-fp8-renders-run-no-faster-than-bf16)
says what to do for each class a line names.

<a id="fp8-on-gb10"></a>

**Measured on GB10.** On 2026-10-31 the core of the FP8 leg ran on the pair,
in the actors and in the driver ([VALIDATION](VALIDATION.md#fp8-compute-paths)).
It decides what to use on this GPU and build:

- FP8 speed comes from comfy-kitchen files, not from ComfyUI's FP8 matmul.
  The one measured, the Krea2 Turbo fp8_scaled file, sampled in 65 s against
  73 s for BF16, at one-step NRMS 0.068 against BF16, inside the 0.10 floor.
  A kitchen file that marks every layer full precision, such as the Wan 2.1
  T2V 14B fp8_scaled file, dequantizes every layer and computes in BF16.
- The plain FP8 fast path, `fp8_ops`, rendered noise: Qwen-Image 2512 FP8 came
  out as a full-frame speckle field under `"on"` in the actors and under
  `--fast fp8_matrix_mult` in the driver alike, though it sampled 24 to 30
  percent faster. It is not a method here.
- `fp8_e4m3fn_fast` on a BF16 file renders a plausible image 18 percent
  faster but drifts past the floor, at one-step NRMS 0.19 against BF16. The
  plain `fp8_e4m3fn` cast stays inside it, at 0.055, and cuts the actor's
  GPU peak from 25.7 to 13.9 GiB, at 4 percent more sampling time.
- On 2026-11-03 the rest of the matrix ran on the pair on ComfyUI 0.44.0
  code. HunyuanImage 2.1, the other plain FP8 file, read one-step NRMS 0.057
  on `fp8_ops` against its dequantizing path, inside the floor, and sampled
  30 to 35 percent faster, so the noise is not every plain FP8 file's. Among
  the kitchen files, Chroma1-HD fp8mixed read 0.064 against its BF16 file and
  the Ideogram4 fp8_scaled pair 0.161 against the BF16 pair, past the floor.
- Keep `fp8_matrix_mult` at `"auto"` by leaving the key out. `"on"` is unsafe
  on GB10 until a later torch or ComfyUI build passes the leg again: it
  reaches every plain FP8 file, Qwen-Image 2512's included. `"off"`
  keeps a workflow's `fp8_e4m3fn_fast` loader off `fp8_ops` in the actors.

**Limits.**

- `fp8_ops` runs the FP8 matmul only for a weight stored as `float8_e4m3fn`;
  a `float8_e5m2` file keeps the cast path.
- A linear that carries a runtime weight patch, such as a LoRA ComfyUI applies
  on the fly rather than merging, keeps the cast path.
- `--fast` with no feature list turns on every ComfyUI performance feature,
  autotune and FP16 accumulation included, and autotune keeps ComfyUI's
  asynchronous allocator off. To measure the path, pass
  `--fast fp8_matrix_mult` alone.
- A launcher that passes `--bf16-unet` upcasts FP8 weights to BF16 at load, so
  no FP8 path runs. The maintained launcher does not pass it
  ([scripts/README.md](../scripts/README.md)).
- On a GPU without FP8 compute (below sm_89) no setting selects `fp8_ops`.
- No render has run `fp8_ops` under FSDP, slab residency or `comfy_managed`.

<a id="worker-assisted-vae-decode"></a>

## Worker-assisted VAE decode

A video decode runs in the ComfyUI driver and can take more than a minute on one
GB10 while the Workers sit idle. With `[worker_args] worker_vae_decode =
"auto"` in cluster.toml, ComfyUI's VAE Decode (Tiled) node, and on MiniMax H3
plain VAE Decode too, splits a decode's units over the Workers:
the driver decodes its own share and each Worker rank on another GPU decodes
the rest. The output is byte-identical to ComfyUI's one-host tiled decode for
that VAE, because ComfyUI's own loop runs once on the driver with only the
per-unit decode swapped (DESIGN.md section 5.6). It is off by default. On the
pair the compare passed for Wan 2.1, Wan 2.2 TI2V 5B, HunyuanVideo 1.0,
HunyuanVideo 1.5, LTX 2.5 and MiniMax H3 with the driver started with
`--bf16-vae` and `--bf16-text-enc`. These hardware compares ran on development
builds from 2026-10-31 to 2026-12-08. The split as this release has it passed on
2026-12-27 and 2026-12-30 for Wan 2.2 TI2V 5B, MiniMax H3, LTX 2.5 and HunyuanVideo 1.5: every
frame was the same as from one Spark. The compares up to 2026-11-04 ran with
`--use-sage-attention`, under which this release does not split MiniMax H3. On
2026-12-08 MiniMax H3, Wan 2.2 TI2V 5B and HunyuanVideo 1.5 passed with torch's
attention, which ComfyUI uses by default.
On 2026-12-27 ten VAE files passed on a development build, with LTX 2.3's and
LTX 2.5's convolutional VAE among them
([VALIDATION](VALIDATION.md#worker-assisted-vae-decode)).

| family | VAE files the templates load | splits under | unit | hardware byte compare |
|---|---|---|---|---|
| MiniMax H3 video | `minimax_h3_video_vae_fp16.safetensors` | VAE Decode and VAE Decode (Tiled), which run the same decode on this VAE | one temporal chunk, which the VAE tiles inside | passed 2026-12-08 on the development build `30937bf` with torch's attention: 124 of 124 frames at 1344x768, saved as PNG straight from the decoder, and on this release 2026-12-27 and 2026-12-30 with the same count. Passed 2026-11-01 on `4b71822` with `--use-sage-attention` too, under which this release does not split it |
| Wan 2.1 (also Wan 2.2 14B, FlowRVS, SCAIL, WanDancer and Wan-Animate 2; the stills of Qwen Image, Krea 2, Anima and Kroma are too small to split) | `wan_2.1_vae.safetensors`, `Wan2_1_VAE_bf16.safetensors`, `wan21_flow_rvs_mask_vae_bf16.safetensors`, `qwen_image_vae.safetensors` | VAE Decode (Tiled) | one tile of the tiled decode | passed 2026-10-31 with `wan_2.1_vae.safetensors`, 33 of 33 frames, and 2026-12-27 on a development build with that file, `qwen_image_vae.safetensors` and `wan21_flow_rvs_mask_vae_bf16.safetensors`. On this release `wan_2.1_vae.safetensors` passed on 2026-12-30, 9 of 9 frames at 2048x1344. `Wan2_1_VAE_bf16.safetensors` is unchecked. |
| Wan 2.2 TI2V 5B | `wan2.2_vae.safetensors` | VAE Decode (Tiled) | one tile of the tiled decode | passed 2026-11-04 and 2026-12-08, and on this release 2026-12-27 and 2026-12-30: 121 of 121 frames at 1280x704 |
| HunyuanVideo 1.0 (also Kandinsky5 Video) | `hunyuan_video_vae_bf16.safetensors` | VAE Decode (Tiled) | one tile | passed 2026-11-03 through Kandinsky5 Video Lite: 33 of 33 frames |
| HunyuanVideo 1.5 | `hunyuanvideo15_vae_fp16.safetensors` | VAE Decode (Tiled) | one tile | passed 2026-11-03 and 2026-12-08, and on this release 2026-12-27 and 2026-12-30: 33 of 33 frames |
| LTX 2.5, diffusion decoder | `ltx-2.5-video-vae-bf16.safetensors` | VAE Decode (Tiled) | one tile | passed 2026-10-31, and on this release 2026-12-27 and 2026-12-30: 121 of 121 frames at 1280x704 |
| LTX 2.3, and LTX 2.5's convolutional VAE | `LTX23_video_vae_bf16.safetensors`, `ltx-2.5-video-vae-conv-bf16.safetensors` | not split, since one Spark is as fast | none | passed 2026-12-27 on a development build that still split them: 49 of 49 frames with LTX 2.3 and 121 of 121 with LTX 2.5's convolutional VAE |

**Which node.** On every family but MiniMax H3, VAE Decode runs the whole
latent through the model at once, a different result from the tiled decode,
so it stays on the driver; to split, use VAE Decode (Tiled), as the LTX 2.5
templates already do. The Wan, HunyuanVideo and Kandinsky5 templates use VAE
Decode and so keep their one-host decode. The MiniMax H3 templates split as
shipped.

**Which size.** A small decode is at least as fast on one Spark: before a split
the two Sparks compare their decoders, and the first result has to travel. So a
decode splits only from a size on, and a smaller one stays on the driver. The
size is width x height x frames, in megapixels (MP), over all clips of a batch.
The first split decode of a session has the longest checks, and the sizes count
them in. They are worked out from the times of one clip for each VAE
([VALIDATION](VALIDATION.md#least-size-of-a-split-decode-2026-12-27)). The size
of the Wan 2.1 class is the largest of three, Qwen Image's, and a weak figure,
since it is carried over from a small still:

| decoder | splits from | the shortest such clip at a usual size |
|---|--:|---|
| Wan 2.1 | 24 MP | 61 frames at 832x480 |
| Wan 2.2 TI2V 5B | 37 MP | 45 frames at 1280x704 |
| HunyuanVideo 1.0 | 30 MP | 33 frames at 1280x720 |
| HunyuanVideo 1.5 | 30 MP | 33 frames at 1280x720 |
| LTX 2.5, diffusion decoder | 55 MP | 65 frames at 1280x704 |
| LTX 2.3, and LTX 2.5's convolutional VAE | never | one Spark was as fast at every size measured |
| MiniMax H3 | 121 MP | 124 frames at 1344x768 |

**Which Python.** A VAE decode splits on Python 3.11, 3.12, 3.13 and 3.14 only,
and on the same one of them on the driver and on every Worker host. The split
compares the code that Python compiled on each host, and this release has
proven that comparison on no other version.
On another Python every decode stays on the driver: the image is the same, and
the decode takes as long as without the split.

**What stays on the driver.** CogVideoX, whose tiles are not independent; an
LTX VAE whose decode draws unseeded noise (timestep conditioning or injected
noise), which has no reproducible reference; image VAEs of any class not in the
table; a decode under its decoder's size in the table above, which includes
every still of a usual size; a MiniMax H3 still, which is one chunk; a VAE that
came from a checkpoint rather than a VAE loader file, since no Worker can name
its bytes; and every encode. So do the Sol-H3-VAE decoder, which decodes the
whole clip in one pass, the p-h3-image and MiniMax-H3-Image VAEs, which decode
one frame each, and a VAE that went
through the VAE Compute Dtype node with a dtype other than `default`: that
node keeps the weights the loader built and changes only the compute dtype,
while a Worker builds its VAE in one dtype, so its decode may differ. So does
a VAE with quantized layers, which Load VAE builds to compute in a dtype of its
own (float16 unless it is given one) while a Worker builds them in the VAE
dtype, and any decode on a driver whose ComfyUI decodes on the CPU
(`--cpu-vae` or `--cpu`), since a Worker decodes on its GPU, and a MiniMax H3
VAE on which another extension replaced the model's own chunk decode, which
the split would decode past. The driver and each Worker compare the VAE's
code and decoder settings. A difference keeps that rank's units on the
driver. Replacing a method on the VAE object or one of its modules, adding
a forward hook or applying an object patch keeps the whole decode local.
Each decode logs whether it split and gives the reason when it stayed local
([TROUBLESHOOTING #140](TROUBLESHOOTING.md#140-a-vae-decode-did-not-split-over-the-workers)).

**Limits.**

- Each Worker needs the driver's VAE file under the same name in its own
  `models/vae` folder with the same artifact signature, and the same ComfyUI
  commit, torch and CUDA build, GPU model, NVIDIA driver version, cuDNN
  and cuBLAS libraries, einops release and comfy-kitchen release with
  the same backends enabled, so a driver started with
  `--enable-triton-backend` does not split. Nor does one that runs with one of
  the variables that change how torch or its libraries compute, such as
  `NVIDIA_TF32_OVERRIDE`; the log line names it (`TORCH_BLAS_PREFER_CUBLASLT`
  aside, whose choice a Worker takes over). Install the same release of
  `triton` on both machines, and of NVIDIA's CUTLASS package
  (`nvidia-cutlass-dsl`) if you use it, since torch builds some of its GPU
  kernels with them.
  While two machines have different NVIDIA driver versions, the ComfyUI
  machine decodes alone and the log line names both versions; bring both
  machines to the same driver version to split again.
  Update the driver and Workers together. A Worker missing the current
  decode checks cannot supply a unit. The commit is the
  one each process loaded, so restart ComfyUI after a pull on every host: its
  next load or render starts new Workers.
  The name is the one
  Load VAE lists, so a file or folder under `models/vae` that is a symlink to
  other storage splits under that name. A Worker adopts the
  driver's VAE dtype, attention functions and torch backend flags for the
  decode. Each attention function must also match the driver's code at that
  location. If the check fails, that rank declines and the driver decodes its
  units. Only ComfyUI's own attention can be shared. A function that a custom
  node put in its place, or one that calls an installed attention package,
  keeps the whole decode on the driver: with `--use-sage-attention` or
  `--use-flash-attention` that is MiniMax H3, and with xformers installed
  also Wan and HunyuanVideo. The other families do not use those packages in
  the VAE. The Worker also checks that the weights it
  loaded match a digest of the driver's, mapped onto the file's own entries
  at the VAE's compute dtype, which costs the driver one read of the whole
  VAE per split decode, from about 0.1 s for Wan 2.1's VAE to about 4.5 s for
  MiniMax H3 video's, measured on a GB10's CPU under load until hardware
  times it. A VAE file whose loader renames or converts its entries (FLUX.2's
  diffusers-layout VAE, Mage's, the LTX audio VAEs, none of them split
  families) would decline that check. The driver may load the VAE with
  either of ComfyUI's loaders: with DynamicVRAM, ComfyUI's default, the digest
  covers each weight as ComfyUI hands it to its layer. A VAE with weight patches or a
  function that changes a weight or bias at cast time stays on the driver.
  Such a function can change the result while leaving the file untouched.
- A Worker that took a unit keeps the decode VAE resident beside its DiT until
  `clear_vram`, `unload` or a teardown that releases models drops it: about
  5 GB for the MiniMax H3 video VAE in fp16 or bf16 (twice that in fp32) and
  0.25 to 2.5 GB for the others. The driver's free-before-refusing step drops
  it before a render-site capacity refusal.
- Decoded units a Worker finished wait on the driver until the decode reaches
  them, beside the decode's own output, within a 2 GiB budget. A Worker claims
  only units the budget can hold, near the driver's position, and pauses while
  it is full; the decode's line counts the pauses. The budget holds about
  twelve MiniMax H3 chunks at 1344x768 in fp16 or bf16, and a 362-frame clip
  leaves about ten on the Worker's side.
- MiniMax H3's decoder takes up to four spatial tiles per call by the free
  memory it reads, and Comfy's tiled loop casts and blends in the order of its
  own code. In fp16 the result can depend on the number of tiles in a call. So
  the driver splits only with enough free memory to take the largest number
  through the whole decode, and a Worker declines a chunk that it would decode
  in other numbers of tiles. The driver and the other Workers then decode the
  rest.
- On a Spark, where the GPU shares the host's memory, a MiniMax H3 split at
  1344x768 in fp16 needs about 9.5 GiB free on the driver for 124 frames and
  13.1 GiB for 362 frames, or 5.0 and 8.6 GiB once a decode has loaded the VAE.
  ComfyUI counts all but 7.6 GiB of the available memory as free there. So have
  about 17.1 GiB available for 124 frames and 20.7 GiB for 362 frames, or 12.6
  and 16.2 GiB once the VAE is loaded. With less the driver decodes alone. That
  is slower, and the log gives both amounts.
- A GPU with memory of its own needs less, about 6.9 GiB free for either length,
  or 2.4 GiB once the VAE is loaded. This has not been tested on hardware.
- If another program takes the driver's memory in the middle of a MiniMax H3
  decode, ComfyUI takes fewer tiles per call from there on, with a split or
  without one. A split already ends when the driver has less than about 1 GiB
  free before a chunk (954 MiB at 1344x768 in fp16), and the driver decodes the
  rest. On a Spark that is about 8.5 GiB available.
- ComfyUI alone rounds differently with little memory too: with less than about
  512 MiB free, a MiniMax H3 decode in fp16 can differ slightly from the same
  decode with more. From ComfyUI 0.50.0 on, the VAEs that decode a single H3
  frame directly, such as MiniMax-H3-Image's, can do so only below about 140 MiB
  for a row of seven tiles (1344 pixels) in fp16.
- SeedVR2's VAE, which no DGX Monarch adapter or template uses, also decides by
  the free memory ComfyUI reads: whether it decodes whole or in tiles, and how
  large the tiles are. The same decode with less memory free can therefore
  differ, with this pack or without it.
- At 1344x768, with memory to spare on both hosts, the hardware compares of two
  development builds matched, on 2026-11-01 with SageAttention and on
  2026-12-08 with torch's attention, and so did the split of this release on
  2026-12-27 and 2026-12-30. The check of the tiles in a call has been tested on the CPU only.
- With `--use-split-cross-attention` or `--use-quad-cross-attention` no VAE
  decode is split, and the log says so. The attention in the Wan, HunyuanVideo
  and MiniMax H3 VAEs then picks its steps from free memory, which differs
  between machines. On one GPU alone a decode can still round differently under
  these options when less memory is free, and no check sees that.
- On 2026-12-27 a 124-frame MiniMax H3 decode at 1344x768 took 33.7 s split
  against 38.4 s on one Spark in the first decode of a session, and 27.1 s
  against 38.2 s in the second ([VALIDATION](VALIDATION.md#split-decode-6f90cb91)).
  On 2026-12-30 it took 35.7 s against 40.5 s, and 32.4 s against 37.9 s
  ([VALIDATION](VALIDATION.md#split-decode-2026-12-30)).
  On a development build of 2026-12-27 a 362-frame one took 71.3 s against 118 s. These
  times include the checks of the code, the weights and a test piece. Both sides
  ran with torch's attention and the launcher's memory settings
  ([VALIDATION](VALIDATION.md#least-size-of-a-split-decode-2026-12-27) has the
  other VAEs, and how the times on one Spark were worked out).
- On a Spark whose memory is full of cached files, the first split decode of a
  session can lose 6 to 10 seconds, most likely while the kernel makes room. Near
  the least size it is then a little slower than one Spark; the next decodes are faster
  again.
- Older development builds gave other times, without these checks. They do not
  show what this release gains. On 2026-10-31, with SageAttention, the 124-frame
  decode took 39.3 s split against about 77 s in the driver alone, and a
  121-frame LTX 2.5 decode at 1280x704 took 18.8 s split, in a prompt that ran
  110.1 s against 120.1 s without the split. Both split figures include the
  sibling building its decode VAE, and each MiniMax H3 chunk carries about
  173 MB of pixels back to the driver
  ([BENCHMARKS](BENCHMARKS.md#worker-assisted-vae-decode)). On 2026-11-03 a
  second split decode in the same session, with the VAE already on the sibling,
  took 36.7 s against 40.9 s for the first.

## Model-adoption quant artifact catalog

This catalog names checkpoint files an operator can load through the DGX
loader. It changes no support status: each claim covers only its own
checkpoint, workflow, topology and dated validation record. Generated files are
local conversions, not upstream downloads.

The catalog format vocabulary is BF16, FP16, uniform plain FP8 E4M3 and E5M2,
scaled FP8 E4M3, FP8 mixed, INT8, official INT8 ConvRot, mixed INT8 ConvRot,
MXFP8, NVFP4, and mixed NVFP4. Use the filename that matches the loaded DiT;
do not treat a quantized text encoder, VAE, LoRA, or one model variant as a
successful test of another component or variant.

Each DiT format below has a dated one-step Ulysses comparison for Mage Flow,
Qwen Image 2.1 and Wan Animate 2 Base in VALIDATION.md. Those comparisons do not cover other
encoders, VAEs, graphs, topologies, LoRAs, cache settings or FSDP
combinations.

### Pinned source artifacts

Use these upstream revisions and download checksums to identify the original
files used for the comparisons. They are not hashes of private test outputs.

<details>
<summary>Source revisions and SHA-256 checksums</summary>


| Family and canonical source prefix | Pinned upstream source | Variant distinction |
|---|---|---|
| Mage Flow RL (`mage_flow_*`) | `Comfy-Org/Mage-Flow@6ff68fbf3c667325e961d551691b246791d5eec0`; `mage_flow_bf16.safetensors`, SHA-256 `04431abbc3acd1a5b86a7f77269f8e77e05a6cac3b21f35e1aef7493f6ab4934` | Upstream publishes distinct `mage_flow`, `mage_flow_turbo`, `mage_flow_edit`, and `mage_flow_edit_turbo` BF16/ConvRot artifacts. A locally generated `mage_flow_*` file below is derived from the listed primary source only. |
| Qwen Image 2.1 (`qwen_image_2.1_*`) | `Comfy-Org/Qwen-Image-2.1@cb504a4090723e43f17ad01cec0359490e2de613`; `qwen_image_2.1_bf16.safetensors`, SHA-256 `89f4158d066cc33906a199fca85634f766892dd78f49b6698dabf187ac86c4bc` | The DiT, Qwen3-VL encoder, and VAE are separate artifacts. This catalog concerns the DiT; its official DiT ConvRot file is `qwen_image_2.1_int8_convrot.safetensors`. |
| Wan Animate 2 Base (`wan_animate_2_*`) | `Comfy-Org/Wan-Animate-2@e7181fe1896b7f2ce34120d1a3663413548240d7`; `wan_animate_2_bf16.safetensors`, SHA-256 `642e906c7deaa27072a90ea433319b18f274da438ba75e350373467a0421f177` | Base and Distilled are separate sources. This catalog names Base artifacts only; do not substitute a Base conversion for `wan_animate_2_distill_*`. The official Base ConvRot file is `wan_animate_2_int8_convrot.safetensors`. |

</details>

### Local artifact names and native encodings

BF16 means the pinned source file. FP16 local baselines use the `_fp16`
suffix. "Uniform plain" is a raw floating-point conversion of every floating
tensor, including norms, biases, and heads; it is distinct from the older
core-only diagnostic files. Scaled and mixed FP8, INT8, ConvRot, MXFP8, and
NVFP4 artifacts use the stock-Comfy quantized-tensor encoding for their
format, with its descriptor and scale side tensors. The official
`*_int8_convrot.safetensors` files are upstream artifacts, not local
conversions.

| Format | Mage Flow RL local name | Qwen Image 2.1 local name | Wan Animate 2 Base local name |
|---|---|---|---|
| FP16 | `mage_flow_fp16.safetensors` | `qwen_image_2.1_fp16.safetensors` | `wan_animate_2_fp16.safetensors` |
| uniform plain FP8 E4M3 | `mage_flow_uniform_fp8_e4m3.safetensors` | `qwen_image_2.1_uniform_fp8_e4m3.safetensors` | `wan_animate_2_uniform_fp8_e4m3.safetensors` |
| uniform plain FP8 E5M2 | `mage_flow_uniform_fp8_e5m2.safetensors` | `qwen_image_2.1_uniform_fp8_e5m2.safetensors` | `wan_animate_2_uniform_fp8_e5m2.safetensors` |
| scaled FP8 E4M3 | `mage_flow_fp8_e4m3_scaled.safetensors` | `qwen_image_2.1_fp8_e4m3_scaled.safetensors` | `wan_animate_2_fp8_e4m3_scaled.safetensors` |
| FP8 mixed | `mage_flow_fp8mixed.safetensors` | `qwen_image_2.1_fp8mixed.safetensors` | `wan_animate_2_fp8mixed.safetensors` |
| INT8 | `mage_flow_int8.safetensors` | `qwen_image_2.1_int8.safetensors` | `wan_animate_2_int8.safetensors` |
| official INT8 ConvRot | `mage_flow_int8_convrot.safetensors` | `qwen_image_2.1_int8_convrot.safetensors` | `wan_animate_2_int8_convrot.safetensors` |
| mixed INT8 ConvRot | `mage_flow_int8_convrot_mixed.safetensors` | `qwen_image_2.1_int8_convrot_mixed.safetensors` | `wan_animate_2_int8_convrot_mixed.safetensors` |
| MXFP8 | `mage_flow_mxfp8_native_views.safetensors` | `qwen_image_2.1_mxfp8_native_views.safetensors` | `wan_animate_2_mxfp8_batch_general_native_views.safetensors` |
| NVFP4 | `mage_flow_nvfp4_native_views.safetensors` | `qwen_image_2.1_nvfp4_native_views.safetensors` | `wan_animate_2_nvfp4_batch_general_native_views.safetensors` |
| mixed NVFP4 | `mage_flow_nvfp4_mixed.safetensors` | `qwen_image_2.1_nvfp4_mixed.safetensors` | `wan_animate_2_nvfp4_mixed.safetensors` |

### Conversion recipe boundaries

The recorded local CTQ conversions use CTQ 1.3.4 with `--simple`, manual seed
`20261003`, `--low-memory`, `--comfy_quant`, and saved quantization metadata.
`--simple` disables learned rounding; it still uses CTQ's simulated calibration
and bias-correction paths. Reproduction also requires the same source file, converter build and
preserve/exclude list. These settings alone do not guarantee an identical
converted checkpoint.

The profile names describe the recorded conversion semantics: scaled FP8 is
E4M3 with native Comfy scale-bearing tensors; FP8 mixed preserves additional
first- and last-block sensitive weights in all three families; and INT8 row
quantizes eligible weights with per-row scales. The recorded mixed-NVFP4
recipes use E4M3 for attention projections, NVFP4 for feed-forward matrices,
and BF16 for profile-excluded residual weights. Wan's mixed-NVFP4 artifact uses
the original Base inventory: 400 E4M3, 80 NVFP4, and 296 BF16 retained tensors;
do not derive that profile from the v2 native-view inventory.

The native-view MXFP8/NVFP4 boundaries are family-specific:

* Mage Flow: 145 native-view weights are quantized; 107 tensors remain BF16,
  including `img_in` and all attention output views.
* Qwen Image 2.1: 195 native-view weights are quantized; `img_in.weight` is
  the additional preserved linear (there is no `img_in` bias exception).
* Wan Animate 2 Base: 321 native-view weights are quantized and 615 tensors
  remain BF16; the preserved set includes four cross-attention K/V weights and
  their biases in each of 40 blocks, plus `img_emb.proj.1` and
  `img_emb.proj.3` weights with their existing biases.

Mixed ConvRot quantizes the eligible groups selected by its family profile;
it does not inherit the mixed-FP8 first/last preservation rule. Mage records
169 ConvRot linears plus `img_in.weight` as a plain row-wise INT8 exception.
Qwen Image 2.1 records 195 ConvRot linears plus the K=64 `img_in.weight` plain
INT8 exception. Wan Animate 2 Base records 483 ConvRot linears and no plain
exceptions.

### FLUX.3 Image Klein vendor files

Black Forest Labs publishes FLUX.3 Image Klein in ComfyUI layout at
`black-forest-labs/flux-3-image-klein-comfy@3700a1012ec75ad50a54e92199f85ba7cba93c1e`,
a gated repository. These are vendor files, not local conversions. The
[2026-10-15 and 2026-10-16 tests](VALIDATION.md#evidence-flux-3-klein) cover
the BF16, INT8 ConvRot and NVFP4 files; the support matrix states what each
topology asks of each kind.

The vendor renamed the six DiT files after that revision. The bytes are the
same, but the plain name, which was the base model's, now belongs to the
step-distilled model. The graphs, the manifest and its links keep the pinned
names; a file under its new name works when you pick it in the loader.

| Model | Pinned name | Name on the vendor's main branch, read 2026-12-22 |
|---|---|---|
| Step-distilled | `flux3_image_klein_sd_bf16.safetensors` | `flux3-image-klein-bf16.safetensors` |
| Step-distilled | `flux3_image_klein_sd_int8_convrot.safetensors` | `flux3-image-klein-int8-convrot.safetensors` |
| Step-distilled | `flux3_image_klein_sd_nvfp4.safetensors` | `flux3-image-klein-nvfp4.safetensors` |
| Base | `flux3_image_klein_bf16.safetensors` | `flux3-image-klein-base-bf16.safetensors` |
| Base | `flux3_image_klein_int8_convrot.safetensors` | `flux3-image-klein-base-int8-convrot.safetensors` |
| Base | `flux3_image_klein_nvfp4.safetensors` | `flux3-image-klein-base-nvfp4.safetensors` |

<details>
<summary>FLUX.3 Image Klein files, layouts and checksums</summary>


| File | Bytes | SHA-256 (first 12) | Header kind | Layout | Pinned attention |
|---|--:|---|---|---|---|
| `flux3_image_klein_sd_bf16.safetensors` | 11,097,404,512 | `c3e9813cdd04` | bf16 | separate q, k and v; `ref_time_in` (step-distilled) | none |
| `flux3_image_klein_bf16.safetensors` | 11,076,957,072 | `5c921759dc03` | bf16 | separate q, k and v | none |
| `flux3_image_klein_sd_int8_convrot.safetensors` | 5,827,874,779 | `847d8933548a` | int8 | fused `qkv`; 172 tensorwise INT8 Linears with ConvRot | comfy-kitchen INT8 on 33 blocks |
| `flux3_image_klein_int8_convrot.safetensors` | 5,807,427,339 | `8949ecfc1bf3` | int8 | as above | as above |
| `flux3_image_klein_sd_nvfp4.safetensors` | 5,277,685,632 | `15d421e25584` | fp8 | separate; 198 NVFP4 layers, each with a static input scale; BF16 on the text blocks, the first image block and the last four joint blocks | none |
| `flux3_image_klein_nvfp4.safetensors` | 5,257,238,192 | `f99714a57ada` | fp8 | as above | none |

</details>

The diffusers repositories' root `model.safetensors` files hold the same
bytes as the two BF16 files above. Their `variants/fp8r/model.safetensors`
files carry per-row FP32 weight scales with no ComfyUI quantization record:
stock ComfyUI loads them without an error, drops the scales and computes
unscaled, so dgx-monarch refuses them and ships no template or manifest row
for them ([TROUBLESHOOTING #120](TROUBLESHOOTING.md#120-a-render-refuses-because-comfyui-would-drop-the-checkpoints-weight-scales)).
Their `variants/nvfp4/model.safetensors` files hold 557 of 953
(step-distilled) and 555 of 951 (base) tensors byte-identical to the
ComfyUI-layout NVFP4 files above and carry no ComfyUI quantization record.
In the 2026-10-15 test stock ComfyUI dropped their scales and failed at the
first step. dgx-monarch's header gate refuses them by the same rule, so no
template or manifest row names them.

### MOSS-Image vendor files

Comfy-Org publishes MOSS-Image in ComfyUI layout at
`Comfy-Org/MOSS-Image@3284a1dbb351e3396d70f39f2a71cbf6ed2ef1bb`, and lodestones
publishes Kromoss at `lodestones/Kromoss@7f9bb7b06d7b6c27d294b0bab5a2b3056c379279`.
Neither repository is gated. These are vendor files, not local conversions.
The [2026-10-21 tests](VALIDATION.md#evidence-moss-image-sft) cover the BF16
and INT8 ConvRot files; the support matrix states what each topology asks of
each kind.

<details>
<summary>MOSS-Image files, layouts and checksums</summary>


| File | Bytes | SHA-256 (first 12) | Header kind | Layout | Pinned attention |
|---|--:|---|---|---|---|
| `moss_image_sft_bf16.safetensors` | 10,164,655,808 | `f96738d8116d` | bf16 | fused `qkv`; 378 BF16 tensors and one F32 `rope.bands` that ComfyUI drops at load; no header metadata | none |
| `moss_image_base_bf16.safetensors` | 10,164,655,808 | `cacd158728a1` | bf16 | as above | none |
| `kromoss_bf16.safetensors` | 10,164,655,808 | `54c863b9392f` | bf16 | as above | none |
| `moss_image_sft_int8_convrot.safetensors` | 5,413,698,958 | `b4d1475bc7ee` | int8 | fused `qkv`; 168 INT8 ConvRot Linears, the q, k, v, o and feed-forward projections of 42 blocks | comfy-kitchen INT8 on 42 blocks |
| `moss_image_base_int8_convrot.safetensors` | 5,413,698,958 | `f601c1e11619` | int8 | as above | as above |
| `kromoss_int8_convrot.safetensors` | 5,413,698,958 | `cacff0dd25cd` | int8 | as above | as above |

</details>

The three BF16 files share one header layout, and so do the three INT8 files,
so nothing in a header tells the checkpoints apart. The encoder
`qwen3.5_9b_bf16.safetensors` (`7e6e9f08d598`) and the VAE
`flux2-vae_small.safetensors` (`d8d52ba03647`) are the same bytes in both
repositories, and the VAE is the same bytes as
`diffusion_pytorch_model.safetensors` in `black-forest-labs/FLUX.2-small-decoder`
at `a3efc24f613e`. Comfy-Org's `vae/flux2-vae.safetensors` (`868fe7b343cc`) is
the full Flux 2 VAE in Black Forest Labs' layout, not the file the manifest
pins for the Flux 2 and FLUX.3 templates, and no MOSS-Image graph names it.

<a id="p-h3-image-vendor-files"></a>

### p-h3-image vendor files

PrunaAI publishes p-h3-image in ComfyUI layout at
`PrunaAI/P-H3-Image-Comfy@44a0fb73f299da1bb715bdb5ff59ce3fd3c6f543`, which
is not gated; every file sits in the folder of its ComfyUI directory. These
are vendor files, not local conversions. The repository also ships four
workflows under `workflows/`: text to image and edit on the merged DiT, and
both again with the LoRA on MiniMax H3's FL2VA DiT.

<details>
<summary>p-h3-image files, layouts and checksums</summary>


| File | Bytes | SHA-256 (first 12) | Header kind | Layout |
|---|--:|---|---|---|
| `p-h3-image_bf16.safetensors` | 40,468,411,160 | `822f43d454a6` | bf16 | MiniMax H3 keys, 50 blocks, `adaln_t_table` [4097, 16]; BF16 linears, F32 projections and modulation |
| `p-h3-image_int8_convrot.safetensors` | 21,213,068,840 | `b156fd4fe9d1` | int8 | as above, `int8_tensorwise` ConvRot linears |
| `p-h3-image_w4a8.safetensors` | 13,362,068,864 | `12ea30d6fde7` | w4a8 | as above, 168 `asym_w4a8_int8` linears (group 16) and 40 `int8_tensorwise` |
| `p-h3-image_text_encoder_bf16.safetensors` | 9,138,027,824 | `ae0c83cb3520` | | Qwen3-VL-4B fine-tune and a six-tensor `text_connector` |
| `p-h3-image_text_encoder_int8_convrot.safetensors` | 5,120,870,504 | `fb42c9ff0597` | | as above, INT8 ConvRot |
| `p-h3-image_text_encoder_w4a8.safetensors` | 3,575,536,021 | `d4ae62d48e1d` | | as above, W4A8 |
| `p-h3-image_vae_bf16.safetensors` | 5,559,036,680 | `a1f2a7a98d0f` | | H3 encoder, one-frame decoder (`decoder.proj_out.weight` [768, 2048]) |
| `p-h3-image_vae_int8_convrot.safetensors` | 3,146,996,440 | `583e0d43354b` | | as above, INT8 ConvRot |
| `p-h3-image_prompt_upsampler_bf16.safetensors` | 19,306,305,552 | `122b4a8cc63a` | | Qwen3.5-9B prompt upsampler |
| `p-h3-image_prompt_upsampler_int8_convrot.safetensors` | 9,748,117,724 | `281f9c90230c` | | as above, INT8 ConvRot |
| `p-h3-image_prompt_upsampler_w4a8.safetensors` | 6,724,096,116 | `74b206c0e313` | | as above, W4A8 |
| `p-h3-image_lora_bf16.safetensors` | 1,956,195,360 | `0e9013ae2873` | | rank 128, 384 on the fused `qkv_proj`, on every block's and the token refiner's four linears |

</details>

The merged DiT's header differs from MiniMax H3's pruned files only in the
curve basis, 4097 by 16 where they hold 1025 by 8, and the full H3 BF16 file
holds none. That is too thin to build a family on, so nothing keys on it; the
one-frame latent is what the runtime reads. The text encoder shares 357 of its
713 tensors' bytes with `qwen3vl_4b_bf16.safetensors` and differs in 356, so
that file cannot stand in for it.

## Shared topology and memory guidance

### How a family qualifies

A supported checkpoint must load through stock ComfyUI and match the adapter
that owns its architecture. Ulysses degree must divide its attention heads;
ring has no head-count requirement but can have model-specific padding or
mask restrictions. CFG splitting depends on ComfyUI's conditioning batching:
matching token constants, masks and prompt shapes still matter. The mode
symbols describe implementation; HW refers only to the listed hardware tests.

Use `auto` for the supplied workflow's family/resolution/quantization policy.
Choose an explicit topology only within that model's constraints. A true
one-GPU reference uses `mode=local`, `gpus_per_host=1`; `single` at world size
two can derive data parallelism and is refused by packed-latent families.

A four-Spark owner has published a full four-node matrix, reported and not
reproduced here
([community results](BENCHMARKS.md#community-four-node-results-2026-10-27)).
In their runs uly2+cfg2 ran fastest for models that use CFG and uly4 for
MiniMax H3 and LTX, small or fast models gained nothing, and on Wan SCAIL2
every layout but uly4 failed the one-step check. At world 4, `auto` stays
conservative by design: a batch-1 render on a cfg row refuses class K rather
than build a cfg-plus-sequence layout no record has measured, since every cfg
row was measured at world 2 ([DESIGN.md](DESIGN.md#54-topology--auto-mode)).
An odd batch on a Ulysses row, which its two data-parallel ranks cannot
split, folds the spare ranks into `uly4` when the driver can count a sharded
stream, every head count in the file splits four ways and the request names one
model, and into ring (uly2+ring2) otherwise. Since 1.5.1 it does so whether or not a
stream would pad; 1.5.0 kept uly2+ring2 where none did. Ulysses gives one GPU's
latent exactly, and ring does not. A dual-model request keeps uly2+ring2 even when
CFG at 1 skips the negative. The driver does not read the second file's
heads and the proof covers one model's forward. The fold covers Flux, Flux 2, LongCat, Chroma (not Radiance), Qwen-Image, Lens, Mage
Flow, Krea2, Ernie-Image, FLUX.3, MOSS-Image, MiniMax-H3-Image, CogVideoX,
Wan text and image to video, Kandinsky 5 and Anima. A file in ComfyUI's older
scaled-fp8 layout (a `scaled_fp8` marker with each layer's input scale) folds
too: the driver reads its class from the header and leaves the input scales
out, since no head count or grid depends on them. Each of these world 4 rows is proved
on CPU against stock at four ranks. For Krea2 INT8 a community four-Spark user
also reported latents identical to one GPU, with and without padding
([report](BENCHMARKS.md#a-third-report-release-150-on-four-sparks)); this
project has not run any of them, and claims no speed or memory figure. A render
the driver cannot count keeps uly2+ring2 (see
[DESIGN.md](DESIGN.md#54-topology--auto-mode)). The other exception is
MiniMax H3, which since 1.5.0 folds into `uly4` at any odd batch whatever its length:
another community four-Spark user reported an H3 graph on `uly4` with a
latent identical to their pair's `uly2` (issue #188), and that, with the
matrix's passing one-step checks above, is the one fold `auto` takes on
community evidence alone, an exception to the rules in
[CONTRIBUTING](../CONTRIBUTING.md#reports-from-clusters-larger-than-ours) for
reports from clusters larger than ours.
The explicit presets that fill world 4, `uly4`, `ring4` and `uly2+cfg2`, are
the operator's choice there, within each model's constraints. This project
has verified none of them at world 4. In that report all three gave one GPU's
latent on Qwen-Image 2.1, which gathers its whole sequence, while `ring4` and
uly2+ring2 did not on Krea2 INT8.

#### Checking the four-Spark `uly4` fold

An owner of four Sparks can check the fold with the
[larger-cluster report form](../.github/ISSUE_TEMPLATE/larger-cluster-report.yml)
and the evidence [CONTRIBUTING](../CONTRIBUTING.md#reports-from-clusters-larger-than-ours)
asks for:

Krea2 INT8 is reported. A report on any other family above is welcome:

1. On `auto`, batch 1, render one of the families above from one model (not
   a dual-model guider, which keeps `uly2+ring2`) with a prompt or
   canvas whose rows do not divide four (for Qwen-Image, a short prompt at
   1328 by 1328). The driver's line reads
   `render topology: uly4 (auto: ... folded into ulysses4, not ring: a sharded stream of N rows pads ...)`.
   Record the latent's sha256 from the rank stats and the cross-rank identity
   line, then render the same graph and seed on a two-Spark pair on `auto`
   and on one GPU (`mode=local`, `gpus_per_host=1`), and send all three.
2. Render the same graph with a prompt and canvas that divide four. Since 1.5.1 the
   line reads `uly4` there too, with
   `not ring: ring attention does not give one GPU's latent exactly and Ulysses does`.
3. On a family whose heads do not split four ways (Ideogram4, 18 heads),
   render a padded prompt on `auto`: the ring_pad refusal names two Sparks
   with `uly2`, one GPU, and sizes that pad nothing.

### Padding rows on split layouts

When a sequence does not divide across the ranks, the pack pads it with zero
rows. After a block's norm and modulation a zero row is a real key, so since
1.5.0 every family that pads a sharded stream names those rows, and each
exclusion was proved exact on CPU against the family's own unsplit forward at
an odd length. On a pure Ulysses layout (uly2, uly4) the attention leaves them
out of every softmax exactly, and the shared NVFP4 activation scale leaves them
out of its maximum. Ring and hybrid layouts have no point where the whole
sequence meets, so they cannot leave them out: a padded render there refuses,
class K, unless you accept the `ring_pad` waiver, and a render under it is
stamped ([TROUBLESHOOTING #21](TROUBLESHOOTING.md#21-sequence-length-needs-divisibility-padding--ulysses-only-on-ringhybrid)). An unpadded render needs
neither. Before 1.5.0, CogVideoX, the Wan family (Wan 2.1 and 2.2, SCAIL,
SCAIL-2, WanDancer), Anima and Kandinsky5 attended the pad even on Ulysses, and
Qwen-Image, Hunyuan, Boogu, Ernie-Image and Ideogram4 attended it on ring, all
without a word; for the first group `auto` picks uly2 on a pair, so a Wan video
at 81 frames and 624 square or a CogVideoX one at 720x496 and 49 frames
rendered with a pad key in every softmax. On 2026-12-27 one step on uly2 at a size
that pads was bytes equal to one GPU for CogVideoX (720x496, 53 frames), Wan 2.2
TI2V 5B (1248x672, 17 frames), Anima (1040 square, one picture), Boogu and
Kandinsky 5 Image (1040 square). The other families have not been compared at such
a size since the change
([VALIDATION](VALIDATION.md#candidate-runs-2026-12-27)).

Wan and SCAIL-2 on ring2 refuse a padded render: the exclusion is not yet
wired there. Their TORCH_FLASH ring2 path gathers the whole K and V onto each
rank and makes one flash call, so the exclusion would be a narrowing of those
keys to the real rows; that path runs on CUDA only, with no CPU proof yet, so
it stays a refusal until it has one on the pair. The refusal names pure
Ulysses at the same world where the heads divide it (uly2 on two ranks, which
renders the same video exactly) and the nearest video frame counts whose whole
stream is a multiple of the ranks, reference and pose rows counted (77 or 85 frames for
Wan at 81 frames and 624 square on two ranks). For Ideogram 4.6 with reference
latents, an unmasked padded ring or hybrid render refuses class K (waivable
with `ring_pad`) and names the trimmed text, reference and image row counts
whose sum must be divisible by the SP degree alongside the head-divisible
Ulysses routes. Ideogram4's text mask cannot ride a ring layout at all, so a
nontrivial masked prompt on ring or hybrid refuses class P even under a
`ring_pad` waiver and names uly2. Omnigen2 refuses a joined text and image stream
that does not divide, and Wan-Animate 2 a frame whose patches do not; both refusals
name the way out
([TROUBLESHOOTING #77](TROUBLESHOOTING.md#77-a-chroma-omnigen2-or-z-image-usp-render-refuses-a-mask-or-sequence-length)).
Z-Image pads its own stream to multiples of 32, which two, four and eight ranks divide.

### FSDP, precision and residency

FSDP is a capacity preset, not a speed setting, and `auto` never selects it.
BF16/FP16 denoising cores, supported small FP32 islands and stored-byte
per-tensor FP8/INT8 layouts have distinct admission rules. MXFP8, NVFP4,
unproven pre-cast storage and unsupported live casts refuse.
A checkpoint whose `custom_operations` the pack does not
recognize reads as unknown precision and refuses; its parameter dtypes never
pass it as BF16. When ComfyUI would load a proven all-BF16 file as FP16,
select the UNET loader's explicit `bf16` weight dtype. A base FSDP admission
does not qualify a LoRA: LoRA requires low-RSS mode and refuses Comfy-kitchen
quantized shards or live/file dtype mismatches. Ring+FSDP refuses. See
[ADAPTERS.md](ADAPTERS.md) for the full contract.

A no-LoRA first-use FSDP proof compares independently loaded fresh shards on
every rank. An incomplete reload never returns PASS; failed cleanup requires
mesh recycle. The extra proof load can refuse for capacity even when a render
would fit ([docs/TROUBLESHOOTING.md #88](TROUBLESHOOTING.md#88-the-first-render-of-an-fsdp-topology-refuses-with-a-capacity-figure-and-no-proof)). Disabling the gate does not verify output accuracy: the memory settings
then run as configured, unproved ([TROUBLESHOOTING #67](TROUBLESHOOTING.md#67-what-auto_gateoff-costs-and-what-it-does-not)). Preserve the driver and
worker admission guards.

The default `slab_weights=auto` uses shared backing on unified memory for two
families, Krea 2 and FLUX.2. With the first-use check on, the default, they get
it only after the check has passed for the combination. Until then, and on every
other family, loads use stock residency; `slab_weights=on` asks for shared
backing on another family, after its own check. With `auto_gate=off` a render with
one model takes shared backing without any check, so set `slab_weights=off` too
where you want stock residency. Low-RSS
LoRA baking reclaims original-weight backups using verified checkpoint
references; otherwise a broad LoRA can add another model-sized host copy.
Use live memory telemetry rather than checkpoint size alone. A forced family
does not inherit those first-use results ([Running finetunes](#running-finetunes)).
Runtime Gate authorization and model fidelity are separate, as the status
legend explains.

The shared NVFP4 activation scale follows the conditioning calls stock
ComfyUI makes at each step, and it does not lift a family's accuracy refusal
([docs/TROUBLESHOOTING.md #95](TROUBLESHOOTING.md#95-a-sharded-nvfp4-render-refuses-with-a-waiver-card-about-activation-scales)).
On cfg2 a step refuses, class P, where ComfyUI joins a prompt and the negative in
one call and another prompt keeps the ranks from an even split of all calls, as
two prompts of different length do when the negative has the length of one of
them. Set `shared_act_scale` in cluster.toml
`[worker_args]` or on the Init node; every Worker reads it from the worker args
the driver sends, an absent key reading on, because it decides whether a rank
issues a collective, and since 1.5.0
only the real rows of a sharded stream enter the scale, never the rows padded
on to divide it. Each family names every Linear its sharded block loop runs,
either with the stream it reads or as one that reads a replicated or per-batch
input, under every layout ComfyUI's detection can build for the family (Flux's
gated Ovis MLP included), so a Linear the name list does not know refuses,
class P, naming its path, instead of taking its padded input into the scale;
`log_act_scale` only logs. Where ComfyUI runs a layer in pieces above 8,192
rows (Kandinsky 5's feed-forward and, in every release through 0.49.3, its
query and key; the MLP of a MiniMax H3 or MiniMax-H3-Image block on ComfyUI
0.48.0 and later) or above 16,384 (the projections and image MLP of the Flux 1,
Flux 2 and LongCat-Image blocks with UltraTex token masks, on ComfyUI 0.47.0
and later), the ranks take one scale for each of ComfyUI's pieces, as one GPU
does. What is proven, and where: on CPU, with ComfyUI's own model
classes, each family's test shows every rank's scale equals the amax a one-GPU
forward takes for the same layer; on the pair, on 2026-12-01, Krea2 RAW NVFP4
at 1536 square (CFG 1, euler_cfg_pp, one step) had the same reduced amax and
scale as one GPU on all 160 logged layers, and its uly2 latent was bytes equal
to one GPU's. The render can still differ from one GPU: Krea2 RAW NVFP4 on uly2
read one-step latent NRMS 0.025 to 0.034 against one GPU on 2026-11-24 at 1008,
1024 and 1040 square (CFG 3.5, euler), and 0.016 at 1024 square on 2026-12-27;
1024 pads nothing. That difference
is not explained yet. In September one GPU gave the same rows from the bf16,
fp8 and nvfp4 GEMMs in a full call and in a half call, which ruled out the
GEMM's row count on that build. A one-GPU render now logs comfy's own amax too
([TROUBLESHOOTING #95](TROUBLESHOOTING.md#95-a-sharded-nvfp4-render-refuses-with-a-waiver-card-about-activation-scales));
at the three sizes that differ, no run has compared it with the pair's. The
[quant catalog](#model-adoption-quant-artifact-catalog) identifies the
separately measured new-model encodings.

### Video workflow boundaries

Wan high/low stages use separate sampler histories and replace the checkpoint
in one resident slot. Only the listed variants bind: ordinary Wan 2.1/2.2,
Bernini-R, FlowRVS, SCAIL/SCAIL2, WanDancer and native Animate2. Other Wan
subclasses refuse; Animate2 needs its metadata discriminator and native
conditioning, not generic I2V wiring.

Kandinsky5 needs Model Sampling SD3 (DGX Monarch): shift 3 for Image, and
shift 5 for Video Lite and Pro, where ComfyUI's own default is 10. Keep
the workflows' native 16-channel image and video latent layouts.

The KSampler Pipeline can overlap control work for video seed sweeps when
`pipeline_depth` exceeds one. Image seed sweeps usually use Empty Latent batch
size instead. Native latent RDMA is off by default, and actor messaging is the
supported return path. [Selected-rail checks](VALIDATION.md#native-rdma) have
limited recorded coverage; native cancellation and fabric-failure recovery are
untested.

### Architectures with no shard path

| Model | Why | Fallback |
|---|---|---|
| HiDream-O1 | Stateful causal-prefix attention and cross-step KV cache | Stock ComfyUI on one GPU; capacity options belong to that path |
| Wan CausalAR | Autoregressive frame blocks and growing causal KV caches | Stock ComfyUI on one GPU |

## Custom sampler ecosystems (RES4LYF and others)

Both sampler routes work with third-party samplers, provided the pack
imports on every worker host:

* **Name path** (`DGXMonarchKSampler` / `DGXMonarchKSamplerAdvanced`
  `sampler_name` dropdown): the pack registers its names with
  `comfy.samplers.KSampler.SAMPLERS` at import time, and each worker preloads
  the pack too. RES4LYF `res_2s` runs two forwards per step through this path
  (measured on the pair).
* **Object path** (the SAMPLER input of `DGXMonarchSamplerCustom`, such as
  RES4LYF ClownSampler): the SAMPLER object is pickled by reference to its
  class, so the pack must import on each worker to unpickle it.

Every worker host needs the pack under `custom_nodes/` and its Python
requirements installed in the worker environment; a pack that fails to import
there produces a typed error rather than a silent euler render
([docs/TROUBLESHOOTING.md #11](TROUBLESHOOTING.md#11-custom-sampler-renders-as-euler--sampler--is-not-registered-on-this-worker)).

SDE-noise custom samplers (RES4LYF eta > 0): keep an explicit noise seed
wired (stock RandomNoise or the sampler's own seed widget). Seed -1 derives
from ambient torch RNG state, which the cross-rank identity gate flags if the
ranks diverge.

Under data parallelism each rank gives ComfyUI's own noise sources the shape
of the full batch and keeps its rows, so every latent gets the noise one GPU
would give it. The picture can still differ in its details from the same batch on
one GPU, most likely because each Spark computes its rows alone and a sampler that adds
noise at each step, such as `euler_ancestral` or an SDE sampler, makes small rounding
differences grow
([VALIDATION](VALIDATION.md#dp2-noise-2026-12-27)). A custom sampler that uses those sources
(`default_noise_sampler`, `BrownianTreeNoiseSampler`) is covered. One that
draws noise with its own code, as RES4LYF does, is not: it draws for the
latents of its rank only, so latents on different Sparks can share step noise
and the batch differs from one GPU's. Render such a sampler on a preset
without data parallelism, or at batch 1 with topology `auto`; a preset that
leaves data parallelism refuses batch 1. Where the render adds noise, data parallelism
also refuses a latent whose `batch_index` list does not have one entry for each latent
([TROUBLESHOOTING #16](TROUBLESHOOTING.md#16-single-preset-refuses-because-the-latent-batch-does-not-divide-dp),
[TROUBLESHOOTING #159](TROUBLESHOOTING.md#159-a-data-parallel-render-of-an-earlier-seed-gives-another-picture-after-the-update)).

## Running finetunes

ComfyUI may load a supported family's finetune while dgx-monarch refuses it
or selects the wrong topology. The driver identifies the family from the
checkpoint header; the worker identifies it from the loaded model.

Renamed tensor keys or unusual prefixes can prevent detection or select the
wrong family. The Init node's `family_adapter` override selects the family
for both header detection and the loaded-model adapter, including its topology
and capacity rules. Use the actual child family for a finetune: for example,
Chroma requires `chroma`, not its parent `flux`.

The adapter must match the module tree built by ComfyUI. A mismatch refuses
before a kernel runs and names both classes. The override does not widen what
an adapter takes: a forced family binds a model only when its adapter would
take the model's nearest ComfyUI class under `auto`. A class a custom node
derives from a supported one binds through that class. Another upstream model
refuses, such as a Wan VACE or Camera model under `wan`, HunyuanVideo 1.0
under `hunyuan`, or Lumina 2.0 or Ming-Image under `zimage`
([TROUBLESHOOTING #154](TROUBLESHOOTING.md#154-a-forced-family_adapter-refuses-a-model-its-adapter-does-not-take-under-auto)).
A forced `minimax_h3` also refuses a MiniMax-H3-Image model: ComfyUI builds it
as a subclass of MiniMax H3's class, but it is another model with its own
forward, which its own adapter owns. The override has its own
first-use context, so a forced run cannot reuse an `auto` result for the
same file. Leave the override at `auto` for normal detection.

What it cannot do:

* It cannot make ComfyUI load a checkpoint ComfyUI cannot detect. That failure
  happens inside the loader, before this project sees a model.
* It cannot correct a misread quantization. The header sniff also reports
  precision, and a nonstandard repack still misreads it and still picks the
  wrong table row. Use an explicit topology preset for that.
* It cannot supply an LTX header config. Without it ComfyUI's defaults build
  a structurally different model that still accepts most of the weights (see
  the LTX section above), so a forced `ltx` family on a checkpoint whose
  header lost its `config` metadata is refused rather than run: the adapter
  would be right and the architecture wrong. Re-export with the metadata kept.
* It does not verify the new checkpoint's output accuracy. A forced render logs the family
  it was given beside the family the header read, and the status in the support
  matrix belongs to the artifacts that were measured, not to a claim.

A family-mismatch refusal releases its sample lease, so correcting the
family and re-queuing needs no mesh reset. Tests using the detected family as
an explicit override produced the same output as `auto`.

A family override does not inherit saved family-level first-use results.
Selecting a name does not run a comparison, so `slab_weights=auto` uses stock
residency under an override and saves no family result. Zero-copy residency stays
available: set `slab_weights=on`, and that render gates as its own
combination with the cross-residency leg that proves slab against stock.

## Out of scope for the cluster path

The cluster path does not support SD, SDXL, the HunyuanVideo back-catalogue
or GGUF checkpoints. Generic stale-math accelerators such as TeaCache are
outside the exact-math policy. The named Qwen Image 2.1 worker cache is a
separate model feature. Its tests compare the same cache settings on native
and distributed paths; they do not compare compressed caches with cache off.
Chroma control tensors shard when present, but no cluster ControlNet loader is
provided. On cfg2 a prompt and a negative of different length that carry a
ControlNet run as ComfyUI's own two calls, one on each GPU, so the ControlNet
reads the text it reads on one GPU. That is proved on CPU at toy size only.
Where cfg2 also splits the batch, as on four Sparks, a ControlNet set on both
the prompt and the negative refuses, class P ([TROUBLESHOOTING #97](TROUBLESHOOTING.md#97-a-cfg2-render-refuses-saying-the-model-call-does-not-split)).


The tables on this page are maintained from the [test results](VALIDATION.md).
Passing results apply only to the configurations listed in each entry.
