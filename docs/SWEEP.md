# The sweep harness

The harness under `benchmark/sweep/` checks runtime behavior on hardware. It
derives a cell for each combination allowed by the templates and sweep config,
predicts the runtime's response, runs selected cells on a live pair, and compares
the results with those predictions. Use it to validate family additions,
ComfyUI upgrades and adapter changes.

## 1. Cells and expected results

A **cell** is one template crossed with one checkpoint quant, one topology
preset, one attention kernel, one memory or performance setting and one LoRA choice. The matrix
builds these combinations from the templates on disk, the checkpoint files in
ComfyUI's `models/diffusion_models`, and the sweep config. Add a template to the generator and the next matrix run derives its cells
automatically.

Every cell carries a **label** predicting the runtime's response.
Where a guard can be called, the label comes from calling it and reading the
class out of the message it raises, so the harness does not restate that rule.
The labels are `render`, `refuse:P`, `refuse:K`, `refuse:untyped`, and the
three skips: `skip:no-artifact`, `skip:unknown-family`, `skip:upstream-gated`.
The refusal classes are the ones in [DESIGN.md](DESIGN.md) section 5.9. Each
cell also records the **basis** for its label. A **leg** is one execution of
that cell, such as a cold load, warm render, or short comparison probe:

| basis | meaning |
|---|---|
| `disk` | the checkpoint is not on disk, or its header names no family |
| `name-token` | a block-scaled layout, whose kind lives in the loaded model rather than the header |
| `header` | a rule read from the checkpoint and LoRA headers: the fp32-weight LoRA rule, and the attention pin rule below, which reads checkpoint headers only |
| `config` | a template the sweep config gates |
| `token-count` | a rule that reads a prompt's encoded length |
| `token-count-unavailable` | the same rule when no tokenizer file can count the prompt |
| `per-cond-dispatch` | a cfg-parallel cell with two differing prompts on a family that publishes the real caption length as a constant, so the two can never fold into one model call |
| `cond-fold-unknown` | the same cell on a family with no such constant, so the matrix cannot say which cfg-parallel path it takes |
| `open-defect` | a known runtime defect the matrix carries until its fix lands; its cells read FINDING until then, so the defect stays visible. No current rule uses it |
| `guard` | every other cell |

The basis records the prediction's source; it does not affect the verdict.

An `auto` cell resolves its topology through the runtime's own
`topology.choose_auto_topology`, with the graph's family, quant, megapixels,
CFG and batch size. Like the runtime, it counts a CFG++ sampler as keeping the
unconditional pass only on the DGX Monarch sampler nodes that tag the latent
(`UNCOND_TAGGING_SAMPLERS` in `matrix.py`). An auto cell of a family with a
cfg row (Krea2, Chroma, LongCat, Qwen-Image and Boogu, and checkpoints that
share their families) can therefore resolve to cfg2. It then carries
the label and `cfg_path` the cfg2 preset would carry, and its warm leg meets
the "cfg2 did not split" check in section 5.

A checkpoint the loader's header gate refuses reads `refuse:P`, basis
`guard`, ahead of every topology rule. The gate refuses the
Z-Image L2P layout
([TROUBLESHOOTING #91](TROUBLESHOOTING.md#91-a-z-image-render-refuses-with-an-upstream-gate-or-takes-the-host-down)),
a checkpoint whose weight scales ComfyUI would drop
([#120](TROUBLESHOOTING.md#120-a-render-refuses-because-comfyui-would-drop-the-checkpoints-weight-scales)),
a MiniMax-H3-Image file without its sigma grid or with quantization metadata
ComfyUI cannot parse
([#149](TROUBLESHOOTING.md#149-a-minimax-h3-image-file-refuses-because-its-header-has-no-sigma-grid)
and [#150](TROUBLESHOOTING.md#150-a-minimax-h3-image-file-refuses-because-its-quantization-metadata-cannot-be-read))
and a header it could not read
([#152](TROUBLESHOOTING.md#152-a-render-refuses-because-the-header-gate-could-not-read-the-checkpoints-header)).
The matrix calls the gate itself (`upstream_gate.refusal_for`), so the label
and the runtime read the same header rule.

A cfg2 cell of a pixel-space graph, one with an
EmptyChromaRadianceLatentImage node, reads `refuse:P`, basis `guard`, where the Worker would refuse its two
prompts for their unequal lengths, and an `auto` cell of that graph passes over
the cfg rows as the runtime does. The matrix asks the runtime's own rule
(`auto_streams.cfg_pair_refused`).

Class C never appears as a label. A capacity check compares the required bytes with available
memory, which the matrix cannot predict, so a cell that may meet one is flagged
`capacity_risk`, and on it a class C answer or a message from either memory
check in `CAPACITY_WALLS` (`run.py`) scores PASS-capacity. A local cell's flag
also prices its resident CLIP/text-encoder loader beside its checkpoint: local mode runs the driver and the worker on one box, so the
loader's bytes are already spent when the stock load prices itself, while a
cluster cell puts that loader on the driver host. The 33.0 GiB Flux2 fp8mixed file has a measured capacity limit. Its two-host
cluster cells carry `capacity_risk` when `auto_gate=first_use` on auto, cfg2,
uly2, ring2 and `uly2+fsdp`. Tests also reached this limit on six uly2 and ring2
LoRA cells.

A LoRA cell on an FSDP preset is labelled by the checkpoint's own admission
property (`adapters/detect.fsdp_lora_admission_property`), not by the coarse
quant and `lora_low_rss` checks alone: a comfy-kitchen quantized checkpoint
(scaled fp8, fp8mixed, int8, with or without convrot) never bakes a LoRA stack
under FSDP, whatever `lora_low_rss` is set to.

The matrix distinguishes these FSDP refusal rules:

- **Block-scaled FSDP is class P.** An mxfp8, nvfp4 or nvfp4_mixed
  checkpoint on an FSDP preset reads `refuse:P`, basis `name-token`. The
  runtime refuses each with a class P card: a uniform file at the FSDP launch
  contract, and a mixed file at the shard-layout check.
- **The fp32-weight LoRA refusal under FSDP is class P.** A
  LoRA cell on an FSDP preset whose stack patches an fp32-stored base weight
  reads `refuse:P`, basis `header`. The worker's in-bake dtype check refuses
  it, and the matrix counts the patched keys from the checkpoint and LoRA
  headers.
- **That prediction covers only families tested for this cast.** Whether
  comfy casts a stored fp32 weight to BF16 at load is family code the header
  cannot show, so the rule applies only to `FSDP_LORA_LIVE_CAST_FAMILIES`,
  which contains Krea2. It reads after the low-RSS guard, so
  a cell with `lora_low_rss` off records that guard first.

A checkpoint can pin an attention kernel on its attention modules through
ComfyUI's `comfy_attention` config tensors. The matrix reads those tensors
from the header of every checkpoint the graph loads and hands them to the
runtime's own pin guard (`attention_pins.py`), so these labels read basis
`header`:

- **A pinned checkpoint refuses class K wherever its pins run off one GPU.**
  Without sequence parallelism ComfyUI runs each pinned kernel as it does on
  one GPU, and both kernels it binds are approximate. On cfg2 and dp2, and on
  cfg2+fsdp and dp2+fsdp for an fp8 or int8 file, the cell reads `refuse:K`
  under the guard `sol_attn:checkpoint_pin`. The one-GPU single cell renders:
  in a world of one GPU the checkpoint's own pins run as stock runs them and
  ask nothing. The matrix reads checkpoint pins only and drops a LoRA arm that
  ComfyUI reads a pin from, so no single cell meets a LoRA's pin.
- **The label is waivable only where a grant lets the cell render.** A grant
  clears this guard and no other, so the cell carries the waiver only where
  the same cell without the pins renders. Three cases carry none. On an FSDP
  preset at `auto_gate=first_use` the first-use ceremony that would earn the
  Gate PASS runs without the waiver and stops at this guard
  ([TROUBLESHOOTING #117](TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel)).
  On cfg2 or cfg2+fsdp at CFG 1.0 with a sampler that drops the uncond pass,
  the pin guard answers first at load, and a granted leg would then meet the
  cfg refusal. On cfg2 a pinned nvfp4 file of a family the sharded nvfp4 bar
  measures (Chroma today) meets that bar first, and it refuses class K under
  its own card. The runner grants one card per cell and retries once, so a
  granted leg would meet the pin guard, and that cell carries no waiver
  either. The runner dismisses the card such a refusal raises, so a
  later cell's grant still finds exactly one card of its kind. Both the grant
  and the dismissal read only cards that name a checkpoint the cell loads, so
  a card another tab, Studio or a script raised on the same driver is never
  granted or dismissed by the sweep. The whole name below the model folder
  must match: the same file name in another folder is another checkpoint,
  and a card that names only the file name of a checkpoint the cell loads
  from a folder is not taken, since any folder's copy could have raised it.
  A card also carries the id of the prompt that raised it. The grant takes
  only a card the cell's cold leg raised and the dismissal only a card the
  refused leg raised, and each sends that id with its request. A card that
  names another prompt, or none, is left where it is, and the grant's detail
  counts the cards it left. A dismissal counts as done only where the driver
  answers that it dismissed the card; an answer that dismissed nothing (the
  card was gone, or another prompt had taken it) is recorded as a failure
  with what the driver said.
- **A pinned bf16 or fp16 file under FSDP asks nothing at the pin guard.** The
  FSDP launch check does not count its uint8 config tensors, so it proves the
  file's precision, and the shard build clears the pins; the record says
  dropped (FSDP shard build). The matrix keys that build on the launch kind;
  the runtime keys it on whether ComfyUI loads the weights as quantized
  tensors, which no listed pinning file tells apart. A sol kernel without sequence parallelism refuses class P when the
  worker configures it, before any load.
- **A pinned checkpoint under sequence parallelism is measured, not
  scored.** uly2 and ring2 drop the pins and run the Init widget's kernel,
  while their single-GPU reference runs the pinned kernel, as stock does, with
  no card (`known_wrong_reference`). Every cell scored against that reference
  is scored at the `waived-nrms` bar: the difference is recorded and no floor
  applies. On uly2 and ring2 that is an exact cell against an approximate
  reference; cfg2 and dp2 run the pinned kernel under the waiver, the
  reference without one. An auto
  cell takes the label and bar of the preset it resolves to. uly2+fsdp and
  ring2+fsdp drop the pins too and keep the `bit-identical` bar against
  their resident twin. Exactness on uly2 and ring2 needs a reference rendered
  from a copy of the checkpoint with the pins removed, which the sweep cannot
  name because such a copy is local to one rig.
- **What the rule does not read.** It reads checkpoint headers only. A LoRA
  can pin or unpin a module through the same config keys, which the runtime
  guard reads, so the matrix drops the lora-on arm of a template whose
  configured LoRA carries one, with a pruned note. It asks the runtime which
  keys count: a config key that names no module path ComfyUI resolves pins
  nothing, as one without the `diffusion_model.` prefix does in most files, and
  that LoRA keeps its arm. A checkpoint config whose
  load the matrix cannot predict drops its artifact set with a note naming
  the file and key: one that is not the uint8 JSON ComfyUI writes, one past
  the read bound, one ComfyUI's own load fails on (not JSON, an entry that is
  not an object ahead of every kernel it binds, or on 0.48.0 and later a spark
  entry whose kept share is not a number between 0 and 100), and a spark entry
  when the configured `comfy_dir` does not establish whether the target ComfyUI
  supports spark. The matrix reads `comfy/ldm/modules/attention.py` in
  `comfy_dir` as the runtime reader reads the loaded ComfyUI module: on 0.45 to
  0.47 spark entries are skipped and loading falls through to none or the next
  supported kernel (such as Sol), while 0.48.0 and later reject out-of-range
  spark shares and bind valid spark pins.

**How a render is scored.** A two-rank cell is compared against the
single-GPU render of the same graph and seed, at a one-step probe. Full
trajectories can amplify numerical differences, so fidelity is scored on the
probe leg and full renders supply elapsed times. An FSDP cell is compared instead
against its resident twin, the same preset without the shards, and must match
exactly. A lever cell on a preset without FSDP is compared instead against the
auto cell of its row (same template, checkpoints, kernel and LoRA choice): an
exact match is required when its settings change only weight placement or
work scheduling, and otherwise at the probe, or at the full-render bar where it
has no probe leg. Section 5 gives the bars and what a cell records.

**CI and hardware validation.** The sweep needs an available pair, running
worker loops and a driver serving one transport; a full pass takes weeks.
CPU tests check logic in minutes. Both are required because CPU results do
not establish hardware behavior, and hardware runs do not replace CI.

## 2. The family acceptance gate

A new family PR is complete when the derived cells
of its template have run through the sweep on the pair, at every preset and
quant the matrix derives for it, scored against the single-GPU reference, with
the record attached to the PR: the cell ids, the verdicts and the cold and
warm render times. That is a scoped sweep of one template and costs about an
hour of pair time.

From the repository root, with the sweep config at `<cfg>`:

```bash
# 1. Convert the templates through the live driver, then derive the cells.
python -m benchmark.sweep.convert --config <cfg> --source driver
python -m benchmark.sweep.matrix  --config <cfg>

# 2. References first, on a driver started for the local transport.
python -m benchmark.sweep.run --config <cfg> --session local --cells <template>

# 3. Stop that driver after the run exits. Start a cluster driver.
python -m benchmark.sweep.run --config <cfg> --session cluster --cells <template>

# 4. The sanitized summary to paste on the PR.
python -m benchmark.sweep.report --config <cfg> --session cluster
```

`python -m benchmark.sweep.matrix --config <cfg> --convert` runs step 1 in the
same call, but falls back to the repository's widget map when the driver does
not answer, or answers without the pack's nodes. Both forms stop on a template
that does not convert: `convert` exits 1 and `--convert` derives no cells. The
graph of such a template goes, and so does one whose template left its folder,
so no cell is derived from a graph that is not today's template. A template
folder that is absent is a failure too, and leaves the graphs the run could not
renew. A run whose `cells.jsonl` still names a template whose graph is gone
stops before it touches the fleet and names the template: convert and derive
again. A template token in `--cells` keeps the template's waivable cells.
Without `--limit` a run takes every selected image cell but only the first
video cell, also when `--cells` names several, and `run_pruned_<session>.json`
lists the rest under `video_beyond_first`. To cover every cell of a video
family, select it with `--cells` and give a `--limit` of at least as many cells
as it has.

Every PR must pass the CPU and doctrine tests. Family PRs must also pass this
hardware gate.

A family added without sweep cells is a coverage gap to close, not an
exception to the rule. Mage Flow, Qwen
Image 2.1, Wan Animate 2 and MiniMax-H3-Image were tested with dedicated
hardware scripts, and no matrix-derived sweep cell of the four has run. Their
support in MODELS.md is limited to those tests, recorded in VALIDATION.md.
Their templates still need scoped sweeps.

The scoped sweep of FLUX.3 Klein's four public templates ran on 2026-10-16
at dgx-monarch `70fb8997e3ea`. The local session ran 36 single-GPU reference
cells, all PASS. The cluster record holds 228 cells. The 114 scoped cells
cover every preset and quant on Torch Flash with default levers: 109 PASS, 3
CHECK and 2 FINDING. The other 114 are cells a stopped full run had finished,
on cuDNN and Sage attention and with lever variants, and all of them passed.
Both FINDING rows were the label gap that pull request
[#53](https://github.com/Deen-Media/dgx-monarch/pull/53) closed: the matrix
predicted an untyped refusal for `cfg2+fsdp` on a CFG 1 graph, and the
runtime refused with class P. The three CHECK rows are step-distilled NVFP4
cells over the 0.10 floor: the edit on uly2 and on auto, which picks uly2,
read one-step NRMS 0.117 against one GPU, and text to image on ring2 read
0.183 ([VALIDATION](VALIDATION.md#evidence-flux-3-klein)). The edit reading
predates the fused-norm parity change, which VALIDATION describes.

The scoped sweep of MOSS-Image's 14 templates, the five public graphs and
nine testing graphs, ran on 2026-10-21 at dgx-monarch `ff8dab8300aa`, with
Torch Flash and the first Spark capped at 2100 MHz. The matrix gave 252
cells: 124 predicted to render, 81 to refuse class P and 47 to refuse class
K. The local session ran 28 cells and the cluster session 224, and every
cell read PASS with no finding and no CHECK. Eight ring2 cells met the
ring-pad card on a padded joint stream, where the matrix had predicted a
render, and rendered under the runner's grant, and seven cold legs rendered
under a grant an earlier cell had left live. BF16 uly2,
auto and `uly2+fsdp` were identical to their references in every template,
and INT8 `uly2+fsdp` in every template without a LoRA. On ring2, BF16
without a LoRA read one-step NRMS 0.0025 to 0.031 under the ring-pad waiver.
The graphs with a LoRA read 0.0034 to 0.0041 on the three unpadded 8-step
graphs and 0.045 on the SFT LoRA graph. In the cluster session every
first-use Gate ceremony of ring2 with a LoRA that reached a verdict failed,
six in all, which is why MOSS-Image does not support ring2 with a LoRA
([VALIDATION](VALIDATION.md#evidence-moss-image-sft)).
The sweep ran every graph on ComfyUI's `simple` scheduler. The four CFG 3
public graphs have since moved to `normal`, while the nine testing graphs
keep `simple`, so their cells still match the graphs that ran.

The matrix reads the widgets of each Skip Layer Guidance (DGX Monarch) node
on a sampler's or guider's model chain with the runtime's own test, so every
cfg cell of a graph whose skip on that chain names a layer is predicted
`refuse:P`. A node no sampler or guider reads its model from claims nothing.
A cell that puts a LoRA on a MOSS-Image INT8 file is predicted `refuse:P`
in both sessions ([TROUBLESHOOTING #129](TROUBLESHOOTING.md#129-a-moss-image-int8-grouped-int8-or-convrot-w4a4-render-with-a-lora-refuses-on-every-topology)),
except where a guard that answers first predicts its own class:
`ring2+fsdp` refuses class K. On 2026-10-21 at `9caa6aae660b`, the release
that added that label, 19 INT8 + LoRA cells moved to `refuse:P` across the
four LoRA templates. The 36 cells of two of them, the SFT LoRA graph and the
Kromoss DMD graph, ran again: all 36 read PASS, every INT8 + LoRA cell
refused as labelled and every BF16 + LoRA cell rendered with its earlier
reading. The other two templates' INT8 + LoRA cells, on the shipped Kromoss
Turbo graph and the Base DMD2 graph, carry the new label and have not run
again.

## 3. Adding a template

1. Add the spec to `tools/gen_templates.py` and regenerate. A shipped template
   goes in `example_workflows/`; a graph used only for a test goes in
   `tests/fixtures/workflows/generated/`. `python tools/gen_templates.py --check`
   is what CI runs.
2. Convert, then derive. The order matters: the matrix without `--convert`
   reads whatever graphs are on disk, so a template edited without a
   re-convert derives cells from the old graph. The converter reads a Reroute
   and a bypassed node the way Studio does: an edge through a Reroute reads
   its one input, an edge through a bypassed node reads that node's one
   linked input of the output's type, and a PrimitiveNode's value is folded
   into the widget it feeds. A PrimitiveNode may hold that value, its control word
   and, on a combo, the text that filters the choices; one that holds more, or a
   muted node that feeds a node which runs, fails conversion with the node named.
   So does a bypass whose input the page picks by the node's schema, which the
   sweep does not have: one with no such input or with several, an input that
   takes any type counted among them, one whose input has no wire, and one that
   feeds an input of any type from another place. A PrimitiveNode's value does not
   pass a bypassed node either.
3. Read the derived cells for the new template in `cells.jsonl` and the counts
   table in `cells_counts.md`. Every cut the derivation made is printed in the
   pruned block, so a template that derived nothing says why.
4. Check the labels against what the runtime would answer. A label that
   disagrees is a matrix gap, not a rig fault, and the fix is a label rule in
   `matrix.py` that calls the guard rather than restating it. Fix it in its own
   PR before the cells run.

**The probe rewrite.** A cell gets a probe leg only when the harness can cut
its schedule to one step. One table decides it: `STEP_WIDGETS` in `convert.py`
names the widget each node type keeps its step count in. The same table
decides which graphs get a probe leg and what the leg rewrites, so the matrix
and the runner cannot disagree. A node type that holds its count under a
widget name the table does not know is invisible: its graph reads as
probe-capable and renders its full schedule under a probe leg. Add each new
type to the table when introducing it. A known step widget on a type the table lacks, or
a count that arrives on a link, is caught: it drops the probe for the whole
graph and names the node type. Tests pin that every shipped and testing-only
template carries a step count the rewrite can set, so a template that loses its
probe leg fails on CPU before it reaches the rig.

One step of `uni_pc`, `uni_pc_bh2`, `dpm_fast` or `dpm_adaptive` returns the
starting noise whatever the model answers, so both legs of a compare would agree
however the model was split. A one-step probe of a graph with one of them samples
with `euler` in its place, in the cell and in its reference alike, and the pruned
block names the template.

A graph that saves only a video saves no frame to score. The runner puts a Save
Image node in the place of its Save Video node, on the frames wired into its
Create Video node, so it scores what the encoder would have been given and the
encoder does not run. A graph whose video does not come from a Create Video node
with wired frames is a rejected template, with the reason; the other templates
of the wave still run.

A staged graph takes the probe count in every stage, so a two-stage probe is
two sampler steps. The step-nrms floor is a one-step number. Re-run the null
A/B (section 4) on a staged template before reading a staged probe against it.

**Dynamic combos.** A ComfyUI dynamic combo reveals child widgets by the key
it holds, and the frontend stores them right after the combo. The converter
reads them under their dotted names, `resize_type.megapixels` for one, from
the driver's `/object_info` or, offline, from `DYNAMIC_WIDGETS` in
`tools/gen_templates.py`. That table lists only the keys committed graphs
hold, so a graph that picks another key stops the offline conversion and
names the key: add its children to the table. A child that shares a name with
a top-level input of its node stays with that input, which keeps Save Video's
`codec` where every committed MP4 graph has always had it. A combo fed by a
link selects no option, as in ComfyUI, so none of its children is set; the
frontend still stores the children its own value reveals, and the converter
passes over their slots so the widgets after them read their own.
`tests/test_sweep_convert_dynamic.py` holds every node that reveals no child
to the reading it had before.

**A graph whose prompt a language model writes.** The three MiniMax-H3-Image
graphs wire a prompt expander behind an If/Else switch and ship the switch
off, so each sends the request as written and its cells are identity rows
like any other. A cell whose graph has the switch on is not an identity row.
The text its DiT renders is then written at queue time by a language model on
the driver, sampled at Generate Text's own seed. Such a cell's number carries
whatever the expander wrote on each arm, so record its caption and score
identity on the graph as shipped. The two shipped templates carry this
project's expander texts in their task prompt and system prompt boxes, so
their switch is all that stands between a cell and a sampled language model:
leave it false in any graph a sweep scores. One shipped graph is an exception:
`dgx-monarch-p-h3-image` has the same kind of switch and ships it true. Its
Generate Text runs with sampling off, so one request should give both arms the
same caption, but its cells then measure that caption and not the request. Set
its switch to false in a copy, as the recorded runs of this graph did, before a
sweep scores it. The testing graph
`dgx-monarch-test-minimax-h3-image-grid` keeps both boxes empty as well as
its switch off, so with its switch on the loader refuses class P before the
DiT loads
([TROUBLESHOOTING #153](TROUBLESHOOTING.md#153-a-render-refuses-because-the-prompt-expander-is-on-with-an-empty-task-prompt)),
and the matrix, which labels a cell from its family, file and preset, does
not predict that refusal.

## 4. Running a scoped sweep

**The config.** Copy `benchmark/sweep/sweep.example.toml` somewhere rig-local
and edit it. It names the driver, the second box, the ComfyUI and output
directories, the world, the template directories, the presets, kernels and
levers to cross, the memory floor, the timeouts, the LoRA files per template,
the artifact groups for checkpoints the stem matcher misses, and the probe
steps and floor. Nothing in your copy is committed: real host names, real LoRA
names and real paths live there and only there.

**Sessions.** One driver process serves one transport, so `--session local` and
`--session cluster` are separate runs against separate drivers. The local
session renders the single-GPU references the cluster cells are scored
against, so it runs first. The runner opens a mesh at the session's transport
before it scores anything, and ends the session rather than filing a findings
list if the driver was started for the other one.

**Selecting cells.** `--cells` takes cell ids, labels or template names, comma
separated. A cell id or template token keeps every cell it names. Selecting a label skips cells that can render only after a waiver, unless
`--include-waivers` is also set. `--limit N` runs only the first N selected
cells; without it, every selected image cell runs and only the first video
cell. A stale reference that a selected cell reads runs as well, on top of
either count ("Isolating a crash-prone cell" below). A selected reference runs
before any selected cell that reads it, wherever the list puts it.
`run_pruned_<session>.json`
names the cells left out. `--cooldown-s` and `--timeout-s` override the config
for one run.

**Isolating a crash-prone cell.** A named run pulls in, ahead of each
dependent, any reference whose record would not resume ("What re-runs" below),
whatever it last answered. A caller that runs an OOM-prone cell alone in each
session, to contain a wedge, then meets the reference's crash again in every
dependent's session. `--skip-crashed-references` leaves such a reference alone
when its current record is a crash for this exact question (the same pin,
label, capacity-risk basis, reference plan and converted graph a resume would
ask for), the crash type is not in `RECOVERABLE_CRASHES` (`run.py`: a dirty
mesh an earlier cell left), and the record is not a wedge. Any other record
reads as an ordinary stale reference and is pulled in again. A dependent is
recorded blocked, naming the crashed reference, only when its label
can still reach a fidelity compare: `render`, or a refusal with a waiver guard
that can render on its waived leg. Any other dependent never reads the
reference, so it runs normally and nothing is pulled for it. Blocking carries
down the reference chain: a cell two or more links from the crash is blocked
too. The flag also lets an FSDP cell's resident twin crash stand on the same
terms, rather than run the cell again, when the twin is the cell's only
counted leg that gave no answer.

`--timeout-s`, or the config's image or video timeout, bounds each leg from
submission through the last history poll. Each HTTP request gets the time left
in that budget, so a long LoRA bake is not cut off by a fixed poll limit. A
poll failure after the driver returned a prompt ID is recorded and drained.
The drain touches only that prompt: it leaves the pending queue by its ID and
is interrupted by its ID, so work another tab, Studio or a script queued
stays. If that work is still on the queue when the drain's ten minutes end,
the session ends and says so; let the work finish, then resume. If
submission loses its response, the runner stops the session: the driver may
have queued the prompt, but no ID is available to settle it. Check the
driver's queue and settle that work before restarting the sweep. A wait on
the queue keeps its bound too: each queue request, and each pause between
two, takes no more than the time left in it.

**Launch it detached with a log.** A wave runs longer than a login shell:

```bash
setsid nohup python -m benchmark.sweep.run --config <cfg> --session cluster \
    --cells <template> > sweep-cluster.log 2>&1 &
```

Stop the driver only after the run exits. The runner recycles the fleet at
session close, because a driver killed with a live mesh strands its actors and
the next session's first render waits in a collective until the stall guard
evicts it. If that recycle does not answer `ok`, the session summary's
`close_recycle` names what it answered and the runner exits non-zero. A
response the runner cannot read, a body that is not JSON or one cut short,
is such an answer. The fleet may still be up, so restart the driver and the
worker loops before the next session. The cell records stand. A session that
ends while another client's work is queued leaves the fleet to that work: it
skips the recycle, `close_recycle` says so, and the runner exits 3. The runner
asks the driver for such work before the recycle, whether the session finished
its cells, stopped early or found a rejected template. A read of the queue that
fails is made once more after two seconds, so one lost answer does not count as
an empty queue; after two failed reads the runner goes on to the recycle. Only
a wedge (section 5) recycles without that question, because it asks for a
driver restart.

**To stop a run early**, send the runner a plain `kill`, or Ctrl-C where it
runs in the foreground: the launch above detaches it from the terminal. It
cancels the prompt of the leg that is running, and only that one, waits up to
two minutes for the queue to empty, recycles the fleet, writes the session
summary with the reason under `interrupted`, and exits 130. A second signal
cuts that wait short. A cell the signal cut short writes no record, so a resume
runs it. If another client's work is queued, the session leaves the fleet to
it and exits 3, as above, whenever the signal came. A signal while the closing
session asks for that work or during its recycle, also at the end of a session
that finished by itself, ends the runner at once, without the summary. So does
`kill -9` at any time, or closing the terminal of
a runner started in the foreground without `nohup`. The cell records already
written stand, but the fleet may still be up: once no other client's work is
queued, restart the driver and the worker loops before the next session. A
runner launched as above runs on when its terminal closes.

**What re-runs.** A resume keeps a record when all of these match: the ComfyUI
commit, the digest of the runtime source under `src/dgx_monarch`, torch, NCCL
and the world; the label and capacity-risk basis the cell was scored against;
the reference spec (its kind, the cell it names, the bar and the probe steps);
and the converted graph's own digest. The record must also have settled: the
cell rendered or refused, and so did its resident twin, warm, probe and
waived legs where it has them. A timeout, a crash or a transport error is the
rig saying it was unavailable, not the cell answering, so those re-run. The
cell's own timeout or crash always re-runs. The twin, warm, probe and waived
legs have one limit: when two attempts in a row on the same question each
leave one of those legs unanswered, whichever leg it is, the second settles as
a finding that names its legs and the count, which the record keeps under
`unanswered`. A record a wedged driver wrote always re-runs, whatever class it
carries and however many attempts came before it. One settled record runs again
too: a cell whose compare could not read its reference, once that reference has
a render on this build whose files its record names. An error of the compare
itself, such as unequal frame counts, would come back, so that record stands.
The resume reads the runner's own wedge signals (section 5) back off the
record, so the session that ends on one and the record that carries one cannot
disagree. The repository commit is not part of that identity, because a
harness-only commit would then re-run a whole wave. The NCCL stamp identifies
the library loaded by the harness process. Older records without that stamp
rerun on resume and count as another build for reference comparisons. Start a
new out directory for a new wave.

**Planning a full sweep.** About three weeks of pair time, video roughly two
thirds of it in the original planning estimate. It runs in waves: the contract
cells first, since they cost seconds each and prove the refusal table both ways
before any render is trusted; then a null comparison of one cell against itself
across two driver sessions, which must produce identical output before relying on later
measurements; then the local references; then image renders; then video;
then the levers and LoRA; then the waived kernels.

The recorded stable-source campaign selected 2,632 of 7,192 matrix cases
using fixed ComfyUI, torch and NCCL versions. It covered local references,
image renders on Torch Flash, cuDNN and SAGE_AUTO, LoRA image cells, and a
26-cell video sample. [VALIDATION.md](VALIDATION.md) records the results and
4,560 omitted cells, including every waiver and Sol cell.

## 5. Reading results

**Verdicts.**

| verdict | what it means |
|---|---|
| PASS | the observed class matched the label, and any bar the cell carries held |
| PASS-capacity | a memory-capacity check refused the run first on a cell flagged `capacity_risk`; that is not a fault of the cell |
| CHECK | a measured difference above its limit, a full-render difference, or a measurement the harness could not prove, on a cell that otherwise passed |
| FINDING | an expected refusal rendered, an expected render refused, a leg crashed or timed out, a warm leg, probe leg or waived leg did not render (except a warm or probe leg that refuses class K again after the cell's waiver was granted, which is a note: the record can stay PASS), a resident twin did not render for a reason other than capacity, a leg after the cold one rendered and saved no frame, or a `bit-identical` comparison differed |

A typed refusal the matrix predicted is a PASS. No PASS survives a finding
filed against the same cell: the findings list is the defect list. Two kinds
of line report something unproven rather than a fault, and those read CHECK: a
reference compare the harness could not make (no reference record, a reference
rendered on another build, reference files its record does not name, missing
or unequal frames, a frame mode it does not score, audio files that differ
in count, sample rate, channel count or length, an audio envelope it could not
correlate) and a warm leg the execution cache may have served. The records of the
sweep of 2026-09-01 to 2026-09-11 do not all follow these rules: 21 of its 2,560
PASS records hold a finding. In 20 the execution cache probably served the warm leg,
and in one the render crashed after its waiver was granted. The export keeps them as
they were written.

Every wave saves into ComfyUI's one output folder, and a cell has the same id
in every out directory, so another wave, or a later run of the reference,
replaces the files an older wave's record describes. Each leg that renders
records the name, size and SHA-256 of every file it saved, and a compare
against another cell reads its files only when they are the ones that cell's
record names. Files that differ, a reference leg that did not render in its
record, or a record written before the digests make the compare unproven,
with the reference named to re-render. The runner does that itself where it
can: when a selected cell reads a reference of its own session whose record
rendered but cannot vouch for its files, it renders that reference again
first, even though its record would resume, and runs the dependent again
too, even one whose record had settled, so it scores in the same session. A
reference in the other session cannot run there, so the dependent's CHECK line
names it; run it in its own session, then resume this one, and the dependent
runs again. A frame is scored by what it shows: a palette frame through its
palette, a 16-bit gray frame at full range. A 16-bit colour PNG (RGB, RGBA, or
gray with alpha) is not scored, since Pillow reads it at 8 bits and two frames
that differ in the low byte would read identical; such a compare reads CHECK,
as does a frame against one of another bit depth. A PNG's transparent colour
(its tRNS chunk) is scored as alpha in a gray or RGB frame of 8 bits or fewer,
and a 16-bit frame that carries one is not scored. The files a leg saved are
the ones its own prompt's history names as plain files at the top of the output
folder, frames and audio alike, which may be none: a name in a subfolder, of
type temp or missing from disk is not one, and does not let the leg take other
files. Only where the history names no file of a kind under the leg's prefix
does the leg take the files of that kind under its prefix. Each side of a
compare is read by the names its leg's record holds. Each file is read once,
checked against the recorded size and SHA-256, and decoded from those same
bytes, so a file replaced after the check is never scored: the compare reads
CHECK with `changed between check and decode`, or with `is not one its leg's
record names` for a file the record does not hold.

An FSDP cell whose resident twin meets a capacity wall (class C, or a
capacity wall's own refusal) keeps its verdict, with the reason in its notes
and no fidelity number: that wall is why the FSDP row exists. A twin that
refuses class K again after the cell's waiver was granted reads CHECK, as a
compare the harness could not make: the grant does not carry to the twin's
preset, so nothing was compared and nothing is known to be wrong. Any other
answer of the twin is a finding, also with no fidelity number, and a twin that
crashed, timed out or lost its poll leaves the cell unsettled, so a resume
runs it again, once ("What re-runs").

Every cell carries `cfg_path`, the cfg-parallel path its renders were expected
to take: `slice` cuts one batched cond and uncond call across the ranks,
`dispatch` gives each rank a whole conditioning where the two do not
concatenate, `either` is a cell the matrix cannot call, and `none` is every cell
whose topology resolves to no cfg split. The runtime decides per step, by
comfy's own concat rule over the cond list comfy built. The matrix holds two
facts: whether the prompt texts differ, and whether the family publishes the
caption length as a constant. Two prompts of one text fold on any family. Two
that differ dispatch on a family with the constant; without it they may still
fold, so the cell reads `either`. The record carries the expected path beside the render time used to detect
an ineffective split.

One more finding reads CHECK. A cfg cell whose warm leg takes at least nine
tenths of its single reference's warm render time probably did not split: two
ranks that each render the whole cond and uncond batch take as long as one GPU.
The pixels are right either way, so only the timing can show it, and it is a
hint, not proof, since a busy rank can reach the same ratio. The line reads
"cfg2 did not split" and names the reference cell it was read against. A cell
with no single reference, an FSDP cell among them, makes no claim: its
reference is the same render at another residency, which prices nothing about
one rank's work.

**Bars.**

| bar | what it compares | floor |
|---|---|---|
| `step-nrms` | the PNG frames this cell's one-step probe saved, against the reference's own | 0.10, over it reads CHECK |
| `bit-identical` | an FSDP cell against its resident twin, or a residency or inert lever against its auto cell, on the full warm render's frames | any frame difference is a FINDING; audio samples are reported, not scored (see Audio below) |
| `waived-nrms` | a render the runtime already knows to be wrong, against the reference: a kernel the matrix names as approximate, a reference that runs a checkpoint's pinned approximate kernel, or any leg that rendered under a granted class K card, whether this cell granted it or an earlier cell of the same shape left it live | none, the number is the deliverable |
| `full-render-nrms` | two full warm renders, where no probe leg is available | none; the number is reported, and the cell reads CHECK unless the two renders match to the pixel |

The `step-nrms` limit was calibrated on one step and cannot be applied to a
full render. Comparisons without a limit report the measured difference;
waived renders are already expected to differ. The report lists each floorless
bar under its own heading, apart from the findings, so its number is never
read as a fault. A cell whose batch size was toggled is compared against
nothing at all: no other cell renders the same frame count.

A cell labelled `render` can meet a class K guard only the driver sees, because
it reads token counts; the runner grants the card and queues the graph again.
That render moves to the `waived-nrms` bar only when the record holds a granted
consent, a waived leg that rendered, and a class K waiver `use` row in the gate
ledger naming a dispatch ID the leg's own sampler published in its ComfyUI
prompt history. A waiver stamp the input carried from an earlier render does
not count. A cold leg that rendered under a grant an earlier cell left live
moves on that `use` row alone. A cell labelled anything but `render` or
`refuse:K`, or lacking that evidence, keeps its ordinary bar; a
`bit-identical` bar never moves.

**Audio.** An audio cell's compare reads every audio file each leg saved, in
the order comfy numbered them, and keeps each file's sample rate, channel count
and length in the fidelity block. Two legs that differ in any of these, or in
file count, are not compared, and the line reads CHECK: a shorter exact prefix,
the same samples at another rate or a mix of channels would each correlate
perfectly against audio that differs. On equal shapes the compare correlates
the loudness envelope of each channel of each file on its own, keeps the
lowest, and says whether every sample matched. Envelope correlation is not a
calibrated fidelity threshold, and none is defined for audio yet, so the
number never changes a verdict. It rides in the record's notes and in the
report's audio section, apart from the pixel bars above, and when the samples
differ the line says so first ("samples differ"). The `bit-identical` bar
holds the frames only, and its note says so: MiniMax H3's audio decode gives
different samples from identical latents
([VALIDATION](VALIDATION.md#minimax-h3-context-windows) records 18 of 964,800
samples differing behind identical audio latents),
so a sample difference on that bar is not a fault the sweep can name. A cell
whose frames match and whose samples differ keeps its PASS, with the note.

**What a step-nrms number contains above cfg 1.0.** The probe scores the PNG
frames decoded from the latent one step produces. That latent is the cfg
combination of the cond legs, so the number carries each leg at its cfg weight.
At cfg 1.0 the combination is the positive leg exactly, and the negative leg is
not scored at all. At cfg 3.5 both enter,
weighted 3.5 and 2.5. That matters when comfy does not fold the two
conditionings into one model call: two calls round independently, and the
combine scales both roundings. Comfy's concat rule decides the fold, and it can
fold a cross-attention pair of unequal length too; see
[VALIDATION.md](VALIDATION.md). So one template's probes at
two cfg values are two different measurements, and a template whose prompts do
not fold is read against its own cfg gain rather than against a folding
template's number. Earlier Chroma tests illustrate the limit of this explanation:
the shipped BF16 uly2 template measured 0.150, while equal prompts measured
0.031 on the same build and kernels. Follow-up tests in
`benchmark/reports/chroma_cfg_amplification_matrix.toml` measured small
differences, so independent rounding and the short negative prompt did not
explain the original gap; the head of that file holds their four readings. After
the text projection fix, pure Ulysses BF16 matched one GPU exactly
([VALIDATION.md](VALIDATION.md#evidence-chroma)).
Compare probe results only with their prompt and CFG settings in mind.

**The record.** One JSON per cell under `cells/<id>.json` in the output
directory, named by the twelve-hex cell id. It carries the cell as derived, the
pin it ran on, every leg with its outcome, duration, message tail, frame count and
memory summary, the fidelity block, the gate ledger rows the cell wrote, the
worker journal lines from each box of its session, the findings and the notes,
and the verdict. The legs are `cold`, `warm` at a moved seed, `resident` for an
FSDP cell's twin, `probe` where the cell has one, and `waived`, the same graph
queued again after a waivable guard fired and the runner asked to grant its
card. An attempt that did not settle is kept beside it as
`<id>.attempt<N>.json`, because the crash a fresh fleet answers is how the
fleet is known to have been dirty. A record reaches the disk whole or not at
all: the runner writes a hidden sibling and renames it, so a kill or a power
cut leaves the old record or the new one. A record that does not read, cut
short before writes were whole or edited by hand, is unsettled: the next
resume keeps it as `<id>.json.unreadable<N>` and runs the cell again, a
dependent's compare names it, and the report lists it under its own heading.
The hidden sibling has a new name on every write and is made exclusively, so
two writers of one record never share it, and a record takes the mode a plain
open gives under your umask. A record also reads as unreadable when `cell`,
`pin`, `fidelity` or `legs` is not a table, a leg is not a table, or
`findings` or `notes` is not a list. A file kept aside takes the number after
the highest in use, so removing one never makes a later one replace another.
The eighteen /proc/meminfo fields, sampled at 1 Hz on both boxes across every
leg, live under `mem/<id>_<leg>.jsonl`. That file holds the latest attempt;
when a cell runs again, the samples of the attempt before it move to
`mem/<id>_<leg>.jsonl.earlier<N>`.

A cell `--skip-crashed-references` left without a reference carries no legs:
its record reads `observed: "blocked"`, verdict FINDING, and one finding
naming the crashed reference it was not run against. The runner never writes
it over a record that already resumes.

**The report.** `python -m benchmark.sweep.report --config <cfg> --session
<session>` writes `summary_<session>.md` and `.json` beside the records. One
row per cell with the cell id, template, preset, kernel, label, observed
answer, per-leg outcomes, cold and warm times, the fidelity numbers, the frame count and
the verdict, then the findings, then the floorless measurements under their own
headings, then each audio comparison under its own heading. Both files are
redacted the same way: private paths, this box's host name, the driver's and
the sibling's hosts as the config names them, the driver each record names,
and any private IPv4 address (10/8, 172.16/12, 192.168/16, 100.64/10,
169.254/16) or private IPv6 address (fc00::/7, fe80::/10, in either case)
become placeholders, while loopback stays. A LoRA that the config or a record
names reads `lora_1`, `lora_2` and so on, the same number in every file of one
sweep for those the config names. A host or LoRA name matches whole and in
any case, so one inside a longer name, such as a template's, stays. Both are checked before
either is written, and neither is written if a private value remains in
either. The counts table `cells_counts.md` passes the same redaction. The
per-cell records are not redacted: they carry the driver address and are
keyed by host name, so they stay rig-local. Each row of the JSON carries its
own record's `pin`. When the records share one pin the JSON's top `pin` is
that pin; when they do not, it is `mixed: true` with a `count`, the keys that
differ under `differs` and every pin under `pins`, and the Markdown gains a
"mixed build pins" heading that names those keys.

**Comparing two output directories.** Cell ids are a digest of the cell's own
definition, so the same cell has the same id in every output directory, and
that is the join key. Report both sessions and compare the `cold` and `warm`
columns row by row for speed. For memory, compare the per-leg summaries in the
two records, or read the raw samples with `python -m
benchmark.sweep.memsample --summary mem/<id>_<leg>.jsonl`, which prints the
minimum, maximum and last of available memory, shared memory, anonymous pages
and file pages per box. A row it cannot read, such as one a power cut left half
written, is passed over and counted as an unreadable row in the heading. Two
directories are only comparable when their pins agree, which is why every
record carries one.

**A fault of the runner.** Any other error in the runner itself still ends in the
session's close: it prints the traceback, recycles the fleet, writes the reason
under `failed` in the summary and exits 1. A frame comparison that breaks is no
such end: the cell keeps its record, with the error as a finding.

**Wedge signals.** A wedged driver answers every later cell in about two
seconds, so a runner that kept going would file findings against cells that
never ran. Two signals say the rig, not the cell, is the answer: a recycle the
driver refuses twice in a row (`http 503`), and a driver message naming a fleet
no attach can replace or a transport a partial bring-up poisoned. These end the
session too: a clear graph or leg, the waived retry among them, whose queue
will not drain, a cache reset before a waived, resident or probe leg that does
not leave the queue idle, a prompt submission whose response is lost, a
recycle still rate limited after three tries, and a transport probe that
cannot open the session's mesh. A clear graph that the driver rejects with an
HTTP error is not one of these: the runner replaces the fleet without it, and the
record's `clear_state` says so. The runner writes the reason into `run_summary_<session>.json`
beside the records and exits non-zero, so the shell around it can restart the
driver and the worker loops. Restarting both is what clears it. One answer of
the drain (after a leg, the clear graph or the transport probe) and of the
cache reset is not a wedge of the rig: "another client's work is still queued"
names work the sweep did not queue, which the next leg would wait behind.
The session ends on it too, but under its own key: the summary names it under
`other_work`, leaves `wedged` empty, and the runner exits 3 rather than 1, so
a shell that restarts on exit 1 leaves that work alone. Such a session skips
the close recycle too, since a render of that work holds the fleet's lease
and its queued work would lose the fleet, and the summary's `close_recycle`
says so. Exit 3 outranks every other ending of the session: a template
rejected earlier in it is still listed under `rejected_templates`, but the
runner exits 3, not 1. The remedy is to let that work finish and resume, not
to restart anything. A
session-close recycle that does not answer `ok` also exits non-zero, with its
answer in the summary's `close_recycle` beside the cell counts; no cell record
changes.

## 6. Rig rules

**Change runtime code only between waves, with the driver stopped.** Between waves:
pull on both boxes, finish or stop every other render on these Workers, run
`dgxm restart` and the doctor, relaunch the driver, then
regenerate the matrix. A resume re-runs every settled cell whose label or
reference moved, so a deployed label rule costs re-runs, never stale verdicts.
Never edit the checkout a live runner is reading. The runner stamps the digest
of the runtime source once, at session open, and every replacement fleet
imports the runtime fresh off the disk, so an edit mid-wave runs in the next
fleet while the records still name the old digest. The pin then names a
runtime that did not answer. The same holds for ComfyUI: the pin names the
commit its checkout holds at session open, so restart the driver after a pull
of ComfyUI and before the next session.

**The memory floor.** Before it queues anything, every cell waits within a
600-second window for available memory on every box of its own session to reach
the configured floor, and prints what it is waiting for. A floor that has not
moved for twelve polls (about three minutes) has always been a worker fleet
holding the previous checkpoint, never a box still releasing memory. The runner
then replaces the fleet once and reads again for what is left of the window, at
least 60 seconds, so a wait with a replacement can pass 600 seconds. A cell
still runs when the window ends under the floor; `memory_floor` in its record
says so.

**Fleet recycles.** The runner replaces the fleet at session open, on every
template change, whenever the comfy-managed lever moves, after any cell that
did not render, and at session close. A replacement before the close first
waits up to five minutes for another client's queued work, which would lose
the fleet; work still there then ends the session with exit 3, as in section 5.
The summary keeps the session-open
answer under `open_recycle`; one that is not `ok` goes on to the transport
probe, which decides whether the session runs. A cold leg that crashes with a type in
`RECOVERABLE_CRASHES` gets one retry on a new fleet. If that recycle does not
answer `ok`, the runner skips the retry and records why. Only a rendered cell
can leave its fleet standing: a refusal that arrives after the weights are on
the box leaves the fleet holding them, and the next cell then answers on the
residue instead of on its own guard. After a render on the same template the
residue reaches the next cell only through memory, because the guard prices the
checkpoint against MemAvailable. So the runner reads the box that cell handed
on, the lowest MemAvailable any host read on its last sampled leg, and keeps
the fleet only if that clears both the memory floor and this cell's own price:
what the runtime charges a stock load of the checkpoint
(`capacity_fit.stock_required_bytes`). The harness cannot know which residency
the load will take, so it charges stock, the dearest price it can compute; a
comfy-managed load under pinned staging costs more, but pinned staging is
driver state the harness cannot read. Under the floor, the replacement is the
one the floor wait would make about three minutes later. Under a price above
the floor, nothing else would catch it: the cell would clear the floor wait and
then refuse on the residue. The record states the reason, and a cell that kept
the fleet carries a `fleet_kept` stamp with the reading and the bar instead.
Read that stamp before interpreting the cell's cold render time: a kept fleet already holds the
model, so that leg is a first render, not a first load. A kept fleet also
carries every worker lever but the comfy-managed latch into the next cell; the
runtime makes that safe, because applying the new policy drops each resident
the new policy cannot serve.

**Use a fresh seed for every manual test.** ComfyUI serves an identical
prompt from its execution cache, so a leg re-queued unchanged measures the
cache. The runner moves the seed on the warm leg and flags a warm leg whose
seeded node the prompt history says the cache served. A record without that
signal falls back to the duration: a warm leg under a fifth of its resident leg, or
of its cold leg where it has none. Cold is the wrong baseline for an FSDP cell,
whose cold leg pays the first-use clean-reload check and whose warm leg
never does. Recycle the fleet before a manual test too, so the previous load does not affect the result.

**Video tests.** Run one cell per invocation, starting cold on an idle host.
Raise the memory floor for long sequences. This pacing does not enforce a
temperature limit.

**Capacity legs.** These run by hand between waves rather than as cells.
`python -m benchmark.sweep.memhog --target-gib N` holds this box's available
memory at a figure while one checkpoint loads, allocating and touching pages
until the kernel's own reading lands within half a GiB of the target, and frees
everything on a signal. A target under 8 GiB is refused, because a box held
that low stops answering and the leg could not be ended by hand.
`python -m benchmark.sweep.memsample` writes the runner's own record shape for
a leg it did not queue, so one reader answers for a swept cell and a
hand-driven leg alike.

## 7. Sharing results

Records stay in the configured output directory on the rig. They are private,
unsanitized and uncommitted. Share cell ids and the redacted report.

Cite a cell by its twelve-hex id, with the template, preset and kernel from the
report row, the label, the observed answer and the verdict. That is enough for
anyone with the output directory to open the record, and enough for a reader
without it to know what was run. Paste the report row rather than the record:
the report is redacted, the record is not. If a record has to travel, take the
lines you need through the report first.

Include the affected cell ids when filing an issue from a wave. Validate a fix
by rerunning those cells with `--cells <id>,<id>`.
