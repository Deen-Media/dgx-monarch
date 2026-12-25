# Changelog

## [Unreleased]

## [1.5.0] - 2026-11-13

**Upgrading from 1.4.0.** Follow [INSTALL](docs/INSTALL.md#upgrading-from-140). If a host's
Workers run from a release slot, use only `dgxm update --verify`
([TROUBLESHOOTING #118](docs/TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)).
The first update from 1.4.0 runs the 1.4.0 updater, so its checks govern that
update. It can stop with "foreign distribution inventory is ambiguous" when a
package that ships files in torchmonarch's directories was installed with
`PYTHONPYCACHEPREFIX` set to a writable directory, as an environment build
script can do; a reinstall of that package without the prefix clears it, and
this release's updater, run from a checkout of this release, accepts it
([TROUBLESHOOTING #155](docs/TROUBLESHOOTING.md#155-a-verified-update-refuses-foreign-distribution-inventory-is-ambiguous)).
The torchmonarch pin moves from 0.7.0 to 0.8.0, which requires two more
packages, `nvidia-ml-py` and `psutil`, on the driver and on every Worker
host. Before the update, install `nvidia-ml-py` into the driver's Python and
into the Python cluster.toml names on every Worker host: neither update mode
installs it, and an update to this pin stops before any change until every
Python holds it. The 1.4.0 updater names only the first Python that lacks
it, so install it on every one before you start; this release's updater names
each ([INSTALL](docs/INSTALL.md#upgrading-from-140)). Before the update, also
check that an installed `sageattention` imports and passes `dgxm doctor`, and
that no Worker unit has a drop-in or another file, such as a renamed copy, in
your account's drop-in folders for it: a broken `sageattention` makes a
verified update from 1.4.0 go back to 1.4.0 and name no cause, and such a file
stops a plain update at its Worker restart, half done
([INSTALL](docs/INSTALL.md#upgrading-from-140)). The xFuser requirement now
admits stock xFuser 0.8.0 beside the patched build 1.4.0 installed, so the
first update from 1.4.0 keeps the xFuser you have. Stock xFuser 0.8.0 goes in
after that update, never before it: the 1.4.0 updater's verified mode refuses
the `tests/conftest.py` it shares with torchmonarch ([TROUBLESHOOTING #104](docs/TROUBLESHOOTING.md#104-worker-setup-refuses-the-installed-xfuser-or-doctor-warns-about-it)).
Gate protocol 14 does not change, but a saved Gate grant names the package
version, and now the xFuser build too, so each model, residency and LoRA
combination runs its first-use Gate again, once, and once more after the move
to xFuser 0.8.0 ([TROUBLESHOOTING #114](docs/TROUBLESHOOTING.md#114-every-combination-runs-its-first-use-gate-again-after-an-update)).
This release needs ComfyUI 0.45.0 or newer on the driver and on every Worker,
at the same commit on each ([TROUBLESHOOTING #147](docs/TROUBLESHOOTING.md#147-a-minimax-h3-render-refuses-or-fails-in-its-output-head-after-a-comfyui-update)).
The INT8 GEMM kernel that is now the default needs the Python headers on the
driver and every Worker host ([TROUBLESHOOTING #138](docs/TROUBLESHOOTING.md#138-the-log-shows-an-int8-gemm-warning-and-int8-renders-run-stock-cutlass)).
The three lists below hold the changes an install on 1.4.0 meets first; the
sections after them list every change.

**Defaults that changed.**

- INT8 ConvRot linears now run a Triton GEMM kernel by default, with identical
  output. Without the Python headers a process runs stock CUTLASS and logs one
  WARNING. `[worker_args] int8_gemm = "cutlass"` and `DGXM_INT8_GEMM=cutlass`
  turn it off
  ([TROUBLESHOOTING #138](docs/TROUBLESHOOTING.md#138-the-log-shows-an-int8-gemm-warning-and-int8-renders-run-stock-cutlass)).
- The MiniMax H3 activation preflight now charges each rank an 11.0 GiB floor
  and 129,024 bytes per row on the rank, in place of 1,032,192 bytes per row,
  so one Spark admits the 15 second clip, 362 frames at 1344x768
  ([TROUBLESHOOTING #56](docs/TROUBLESHOOTING.md#56-minimax-h3-render-refused-activation-footprint-preflight)).
- Before a render-site capacity check refuses, the driver unloads the models
  ComfyUI holds on its host and asks the actors to release their allocator
  caches; `DGXM_DISABLE_DRIVER_UNLOAD=1` turns both off
  ([TROUBLESHOOTING #56](docs/TROUBLESHOOTING.md#56-minimax-h3-render-refused-activation-footprint-preflight)).
- The driver can free staged text models before the first-use check
  loads a deferred model, as it did for p-h3-image under an explicit
  `uly2` on 2026-11-14. Under `auto`, the template's own setting, the
  loader already charges those models and it still refuses there with its
  slab card. Once the render-site checks pass, the driver now
  prices a model load still to come at the Workers' own price, and where that
  reads short and the Worker on its box would stop the load, it unloads the
  models ComfyUI holds, which ComfyUI loads again when they are next used,
  and asks the actors to release their caches. It adds no refusal and
  changes no refusal's words, and `DGXM_DISABLE_DRIVER_UNLOAD=1` turns it off
  too
  ([TROUBLESHOOTING #93](docs/TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)).
- The deadline for a render's sample call grows with the work for MiniMax H3
  and Wan SCAIL, SCAIL-2 and Animate 2, up to six hours, and
  `DGXM_SAMPLE_TIMEOUT` stays the floor. Fleet KSampler jobs follow the same
  rule; on 1.4.0 they had 900 s or 120 s a step, whatever the setting
  ([TROUBLESHOOTING #139](docs/TROUBLESHOOTING.md#139-a-long-render-fails-with-timeouterror-when-the-sample-deadline-passes)).
- A capacity-rescue consent now keeps slab residency when stock residency
  cannot load the checkpoint, and `DGXM_ALLOW_SLAB_RESCUE=1`,
  `DGXM_AUTO_RESCUE=1` and the Auto-allow toggle each count as that consent
  ([TROUBLESHOOTING #5](docs/TROUBLESHOOTING.md#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc),
  [#53](docs/TROUBLESHOOTING.md#53-a-render-failed-and-the-panel-is-asking-for-one-click)).
- `compile_dit` no longer forces stock residency on the families it leaves
  eager, and Worker services keep torch inductor's compile cache under
  `~/.cache/dgx-monarch/inductor`
  ([TROUBLESHOOTING #14](docs/TROUBLESHOOTING.md#14-first-render-pauses-9-s-with-compile_dit-on)).
- The Init node says `sync_ulysses` has no effect on xfuser 0.7.0 or 0.8.0.
  The Ideogram 4 template now leaves `sync_ulysses` on, as every other shipped
  template does, so the first Ideogram 4 render after the update runs its
  identity gate once more. A workflow saved from the older template keeps the
  setting off until you turn it on in its Init node
  ([MODELS](docs/MODELS.md#model-ideogram4)).
- The Worker loop and `scripts/comfy-driver.sh` now set
  `MIMALLOC_PURGE_DELAY=0`, so a process on torch 2.15 gives freed host memory
  back at once. A driver you start by hand or from your own unit needs the
  variable too
  ([TROUBLESHOOTING #146](docs/TROUBLESHOOTING.md#146-a-worker-keeps-a-dropped-models-host-memory-and-the-next-load-is-priced-short)).
- On a DGX Spark the driver's ComfyUI now reads free memory as MemAvailable
  less a floor, 7.6 GiB there, where it read the device figure that follows
  MemFree; `DGXM_DISABLE_DRIVER_UMA_MEMORY=1` on the driver turns that off
  ([TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- On a DGX Spark the driver also encodes a batch of images one image a VAE
  call, so every conditioning of several images changes once against 1.4.0;
  `DGXM_DISABLE_VAE_ENCODE_ITEM=1` on the driver turns that off
  ([TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- Before a VAE decode that ComfyUI prices above its free memory, the driver on
  a DGX Spark frees the decode's price from the text encoders it holds and
  asks the Workers for the device memory they hold idle, and its line says
  whether they released it. An encoder that gave up memory loads it again
  when a prompt's text next changes; `DGXM_DISABLE_VAE_DECODE_RELIEF=1` on the
  driver turns that off
  ([TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- `dgxm doctor` has a new `driver memory reading` row for the three driver
  rules above.
- A Worker on a Spark that finds less than 16 GiB free while 21 GiB or more is
  available now makes room for its CUDA context before it creates one;
  `DGXM_DISABLE_CONTEXT_ROOM=1` in the Worker's `worker.env` (below) turns
  that off
  ([TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- With `lora_low_rss` off, a LoRA stack's load is now priced with its classic
  bake, by the checkpoint's format, so a load the earlier price admitted can
  refuse with the new figure. Where the classic bake does not fit and a bake
  in place would, the Worker bakes in place, but only when the identity gate
  holds a PASS for that combination's in-place bake, which a render of it with
  `lora_low_rss` on records. The default on a DGX Spark, `lora_low_rss` at
  `auto`, which turns it on there, is priced as before
  ([TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- With `lora_low_rss` off, as three Wan-Animate 2 templates ship it, a Worker
  that loads a model whole under a classic LoRA bake now frees ComfyUI's
  weight backup before the first step where the load leaves less room than
  the sampler is estimated to need, the room counting the device memory the
  Worker already holds idle from its last render. It logs a line that starts
  `LoRA bake: ComfyUI loaded this model whole`, and the next LoRA change on
  that model reloads it from disk. On a pair the ranks decide together: one
  rank short and every rank frees, and a rank that cannot free keeps the fleet
  as it is. Comfy-managed residency carries no LoRA, and neither one GPU nor
  a pair weighs its model's backup. On a Spark short enough to free, the
  first step can take up to about a minute longer while the kernel compacts
  the freed memory, and the latent is the same. `DGXM_DISABLE_BACKUP_FREE=1`
  in the Worker's `worker.env` turns the step off
  ([TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- On a pair, the room a rank needs to sample now also counts the shared
  memory a fresh Worker maps in its first forward, about 2.7 GiB on a fresh
  Worker and 0.1 on a warm one, and a refusal's figures name that term; one
  GPU is unchanged
  ([TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- A load that replaces a stock model in its own slot now counts the copy the
  Worker drops first, at the loader and at the render-site checks, and on
  unified memory that drop copies nothing to the host.
  `DGXM_DISABLE_SWAP_CREDIT=1` on the driver turns the count off, and
  `DGXM_DISABLE_COPY_FREE_DROP=1` in the Worker's `worker.env` turns the
  copy-free drop off
  ([TROUBLESHOOTING #53](docs/TROUBLESHOOTING.md#53-a-render-failed-and-the-panel-is-asking-for-one-click)).
- A MiniMax H3 graph whose guide file proves it a still, and whose guide
  encodes before every sampler, is now charged at the loader for the larger
  of the guide encode and the render activations, not both, since ComfyUI
  with DynamicVRAM returns the encode's memory before the Workers sample. A
  clip still pays both, as do the other cases its entry below lists
  ([TROUBLESHOOTING #82](docs/TROUBLESHOOTING.md#82-a-minimax-h3-guide-refuses-at-the-loader-node-for-its-encode)).
- The loader now charges a reference video's 40 GiB encode on a first queue
  where ComfyUI already holds models, which its held-model credit took
  before. It charges Load LTXV Audio Text Encoder (`LTXAVTextEncoderLoader`)
  for its text encoder file and the checkpoint's text projection, 28.3 GiB
  with Gemma 3 12B bf16 and 12.3 with its fp4 file for LTX 2.3, where it
  charged the whole checkpoint, 27.1 to 43.0 GiB; without DynamicVRAM it
  still charges the whole checkpoint. The shipped LTX templates load their
  encoder through Dual CLIP Loader and are unchanged
  ([DESIGN](docs/DESIGN.md#the-residency-ladder)).
- MiniMax H3 under `auto` at four Sparks now folds to `uly4`, where it took
  uly2+ring2 and refused about three prompts in four at the first sampler
  call, after setup and the load. The fold rests on reports from community
  four-Spark users; every other row, and every row at world 2, decides as
  before
  ([TROUBLESHOOTING #49](docs/TROUBLESHOOTING.md#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence),
  [BENCHMARKS](docs/BENCHMARKS.md#a-second-report-minimax-h3-on-uly4-issue-188)).
- Where the driver reads one model, no LoRA stack and no slab residency, with
  the other conditions its entry below lists, the first-use gate no longer
  renders twice before the first render: it unloads every rank, loads the
  file and lets the Workers' swap cycle decide, under the same all-rank
  attestation. On a pair those two
  proof renders took 585.8 s for a MiniMax H3 still guide at 896x1152 and 362
  frames. Slab residency engages under `auto` only on Krea 2 and Flux 2, so
  59 of the 75 shipped templates paid them on first use. The Identity Gate
  node always renders
  ([TROUBLESHOOTING #66](docs/TROUBLESHOOTING.md#66-the-gate-says-inconclusive-on-a-graph-with-no-lora)).
- A first-use check that compared nothing no longer blocks a later capacity
  rescue. The consent read now takes its INCONCLUSIVE row as clear for that
  model, so the loader's rescue card, the panel, the auto-rescue toggle and
  the rescue variables work again where they did nothing. An unproven
  INCONCLUSIVE that is the newest row of its context, and every FAIL, still
  deny
  ([TROUBLESHOOTING #66](docs/TROUBLESHOOTING.md#66-the-gate-says-inconclusive-on-a-graph-with-no-lora)).
- In a world of one GPU a checkpoint's own attention pins now run as stock
  ComfyUI runs them, with no Sol-Attn waiver card
  ([TROUBLESHOOTING #117](docs/TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel)).
- The Workers now prepare Anima's text as stock ComfyUI does, and Anima under
  `auto` renders on uly2 at every size, where it took cfg2 below 1.2 MP on
  BF16
  ([TROUBLESHOOTING #151](docs/TROUBLESHOOTING.md#151-an-anima-render-on-the-workers-differs-from-stock-comfyui)).
- `auto` takes cfg2 on Boogu FP8 below 1.2 MP and on Chroma below 1.64 MP only
  when the prompt and the negative encode to different text rows, and Ulysses
  for an equal pair, except on Chroma FP8 from 1.2 to 1.64 MP, where every
  pair keeps cfg2
  ([VALIDATION](docs/VALIDATION.md#campaign-k-equal-pairs)).
- uly2 renders of Flux 1, Flux 2, Chroma, LongCat and Qwen Image 2.1, and LTX
  renders under sequence parallelism, now run comfy-kitchen's fused AdaLN, and
  LTX's gate projection, at the row count one GPU uses, because those calls
  pick their kernel by row count. A render below about 1024 square, or of LTX,
  can differ from the same render on 1.4.0
  ([VALIDATION](docs/VALIDATION.md#fused-adaln-switch-other-families)).
- Under data parallelism (`dp2`, `dp2+fsdp`, or `single` on more than one
  Spark) a batch rendered with a sampler that adds noise while it runs, such as
  `euler_ancestral`, an SDE sampler or `lcm`, gives another picture once for
  the same seed, and so do the other cases that [TROUBLESHOOTING
  #159](docs/TROUBLESHOOTING.md#159-a-data-parallel-render-of-an-earlier-seed-gives-another-picture-after-the-update)
  lists. On cfg2, HunyuanImage 2.1, HunyuanVideo 1.5, Flux 1, Flux 2 and
  LongCat-Image give another picture once where the prompt and the negative
  encode to different text rows, because the Worker no longer pads the shorter
  one, and so do Chroma, Qwen-Image, Mage-Flow and Lens where such a pair
  carries a ControlNet. On cfg2, an NVFP4 file with no static input scale of
  Krea 2, Qwen-Image, Mage-Flow or Lens does so too where several combined
  prompts of different length meet a negative of the same lengths, such as
  their Conditioning Zero Out copy. So does such a file of these, of Z-Image or
  of Kandinsky 5 where one text of the pair is twice, three or four times as
  long as the other, or 3 to 2 or 4 to 3, where the texts that run change
  length between timestep ranges, and where as many negatives of other lengths
  meet several combined prompts. So does an NVFP4 Kandinsky 5 file, and on
  ComfyUI 0.48.0 and later an NVFP4 MiniMax H3 or MiniMax-H3-Image file, on a
  sequence-parallel topology with more than 8,192 rows in total and at most
  8,192 on each rank. On ComfyUI 0.47.0 and later, so does an NVFP4 FLUX file
  with no static input scale and UltraTex token masks on `uly2`, with more than
  16,384 kept image and text rows together and at most 16,384 on each rank. Any
  other FLUX file with those masks can too, on `uly2` or `uly2+fsdp`, once those
  rows pass 16,384 in total, whatever each rank holds, because ComfyUI
  normalizes and rotates q and k in one kernel there, and the fused norm picks
  its kernel by the rows of a piece.
- Sampler Custom renders and dual-model renders now run the first-use identity
  gate, so the first render of a new combination on the six LTX graphs, on
  p-h3-image and on Ideogram 4 runs its check first
  ([TROUBLESHOOTING #61](docs/TROUBLESHOOTING.md#61-the-first-render-took-minutes-and-the-next-one-took-seconds)).
- The pack now ships the demo images, clips and music its templates name and,
  at start, copies each one ComfyUI's input folder lacks, never replacing a
  file; `DGXM_DEMO_INPUTS=off` skips the copy
  ([INSTALL](docs/INSTALL.md#install-the-node-pack)).
- `dgxm doctor`'s Worker service row now reads unobserved, not FAIL, when a
  host answered but could not tell whether the loop runs or listens, so doctor
  exits 75 and `dgxm update --verify` keeps the new release instead of
  restoring the old one
  ([TROUBLESHOOTING #1](docs/TROUBLESHOOTING.md#1-attach-fails-with-mesh_attach_config_timeout)).
- Studio is a supported interface from this release. Generate now checks the
  draft and starts the job in one action, Grids, Fleet and Operations sit
  under Utilities, and the tester's fourth round renamed Operation to Job
  category and changed Send to edit, the viewer and the telemetry panel. The
  `studio` extra does not change ([Studio](docs/STUDIO.md)).
- The Wan FlowRVS template now runs its checkpoint in bf16, where ComfyUI's
  default picked fp16, so it computes another result than before; a workflow
  saved from the older template keeps the default until you set the loader's
  `weight_dtype` ([MODELS](docs/MODELS.md#model-wan-flowrvs)).
- The WanDancer template's global prompt now ends with the frame-rate phrase
  WanDancer Encode Audio writes, as ComfyUI's own graph does, so its global
  stage encodes another text than before. Its two CLIP Vision Encode nodes now
  take the whole picture (crop `none`), so both stages get another image
  embedding too. A workflow saved from the older template keeps its typed
  prompt and its crop ([MODELS](docs/MODELS.md#model-wandancer)).

**New, and what ships off.**

- A 1.4.0 checkout refuses a cluster.toml whose `[worker_args]` holds
  `int8_gemm`, `fp8_matrix_mult` or `worker_vae_decode`, so add those keys
  only after the driver and every checkout that reads the file run this
  release.
- Worker-assisted VAE decode is new and off by default, behind
  `[worker_args] worker_vae_decode`
  ([TROUBLESHOOTING #140](docs/TROUBLESHOOTING.md#140-a-vae-decode-did-not-split-over-the-workers)).
- `[worker_args] fp8_matrix_mult` is new, and every model build logs one
  `FP8 compute:` line. Never set it to `"on"` on GB10, where ComfyUI's FP8
  matmul renders plain FP8 files as noise
  ([TROUBLESHOOTING #141](docs/TROUBLESHOOTING.md#141-fp8-renders-run-no-faster-than-bf16)).
- MiniMax-H3-Image, which ComfyUI 0.45.0 added, is a new family on its own
  sharded adapter, with a text to image template and an edit template. `auto`
  takes uly2 for it, and cfg2, dp2, a padded ring and a batch above one
  refuse. Both templates wire ComfyUI's prompt expander behind a switch that
  ships off, with this project's own prompt texts in its boxes
  ([MODELS](docs/MODELS.md#model-minimax-h3-image)).
- UltraTex, the FLUX.2 Klein 9B LoRAs that ComfyUI 0.45.0 paints a mesh
  texture with, runs on one GPU, uly2 and uly2+fsdp, and refuses on cfg2, dp2,
  ring and any wider mesh before dispatch
  ([TROUBLESHOOTING #148](docs/TROUBLESHOOTING.md#148-a-render-with-ultratex-conditioning-refuses-on-cfg2-dp2-ring-or-a-wider-mesh)).
- `~/.config/dgx-monarch/worker.env` on a Worker's box sets that Worker's six
  diagnostic switches, as `NAME=value` lines and then a recycle, on any unit.
  The unit a verified update writes clears every variable a drop-in sets, so
  a drop-in never reached such a Worker. The file must belong to the Worker's
  user and be writable by no one else, and the Worker logs
  `Worker switches set on this box: ...` at each start
  ([CLUSTER](docs/CLUSTER.md#setting-a-worker-side-variable)).
- CONTRIBUTING says what a report from a cluster larger than two Sparks must
  carry and what the project does with it, and a second issue form asks for
  exactly that
  ([CONTRIBUTING](CONTRIBUTING.md#reports-from-clusters-larger-than-ours)).

**New refusals and what they ask for.**

- The driver refuses to attach, before it dials, when a Worker loop runs a
  torchmonarch other than the one the driver loaded, or comes from a release
  that does not report one. It names the host, both versions and what brings
  them to one release: `dgxm restart`, after installing the driver's
  torchmonarch, for Workers on plain source directories, or the forward repair
  in TROUBLESHOOTING #118 for release slots, when the driver is the newer side;
  the driver's release and a ComfyUI restart when the Workers are. In a
  loopback check on 2026-11-17 a 0.7.0 loop and a 0.8.0 client did not attach
  to each other, either way round: the attach waited out the config push
  budget twice and nothing named the cause. Until now a driver then also
  restarted the Worker services when `auto_heal` was on. When the reading
  after a failed first attempt finds such a loop, the attach refuses the same
  way, with no second attempt and no restart. The driver reads the version
  once, at its first mesh build after torchmonarch is loaded, and keeps it, so
  a pin installed under a running ComfyUI no longer admits it: the render
  refuses with "this process loaded torchmonarch" and asks for a ComfyUI
  restart. On Linux that first reading also checks that the native binding
  the process mapped is still the file on disk, so a reinstall before it
  refuses the same way; where `/proc` cannot tell, as while an install is
  under way, the reading is the installed version. `dgxm doctor`'s
  `listener generation` row now shows the
  torchmonarch each running loop imported and fails when it is not the pin
  ([TROUBLESHOOTING #8](docs/TROUBLESHOOTING.md#8-version-skew-between-hosts)).
- `dgxm up` and `dgxm restart` refuse a Worker unit that has a drop-in, or
  another file, such as a renamed copy, in your account's drop-in folders for
  it. 1.4.0 started such a unit on a plain source directory. The refusal names
  the files; remove or move them and run the command again. A plain `dgxm
  update` from 1.4.0 meets it at its restart, after it moved the driver and the
  pins: remove the files, then run `dgxm restart` ([TROUBLESHOOTING #90](docs/TROUBLESHOOTING.md#90-install-service-or-uninstall-refuses-an-existing-worker-unit)).
- A Sol-Attn waiver granted on 1.4.0, and any consent granted there for a
  render with a LoRA, are asked for once more, because a waiver now names the
  exact kernels with their parameters and a consent names each LoRA file.
  Accept the card again. An old consent for a LoRA render stays in the panel's
  list until you revoke it, and covers nothing
  ([INSTALL](docs/INSTALL.md#upgrading-from-140)).
- An `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT`, `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT`
  or `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` in ComfyUI's environment, harmless
  on 1.4.0, now stops every mesh build, because torchmonarch 0.8.0 exports
  that signal from the variable alone. It asks you to unset it and restart
  ComfyUI; `[monarch.diagnostics] otlp_endpoint` stays the only destination
  ([TROUBLESHOOTING #119](docs/TROUBLESHOOTING.md#119-a-mesh-build-or-worker-start-refuses-on-an-ambient-environment-variable)).
- A `HYPERACTOR_MESH_GET_PROC_STATE_MAX_IDLE` or
  `HYPERACTOR_MESH_PROC_STOP_MAX_IDLE` in ComfyUI's environment that makes
  Monarch's two stop limits add up to more than 90 s, or that Monarch reads
  back as something dgx-monarch cannot read, now stops every mesh build,
  because the teardown budgets cannot hold a longer stop. It names the
  variables that are set and asks you to unset them, or lower them to add up
  to 90 s or less, and restart ComfyUI
  ([TROUBLESHOOTING #119](docs/TROUBLESHOOTING.md#119-a-mesh-build-or-worker-start-refuses-on-an-ambient-environment-variable)).
- `HYPERACTOR_CHANNEL_RECONNECT_TIMEOUT` set where ComfyUI starts to any value
  but the policy's own `1day` refuses the mesh build and asks for it to be
  unset
  ([TROUBLESHOOTING #119](docs/TROUBLESHOOTING.md#119-a-mesh-build-or-worker-start-refuses-on-an-ambient-environment-variable)).
- On an older ComfyUI a MiniMax H3 file with a stacked output head refuses
  under sequence parallelism, and asks for ComfyUI 0.45.0
  ([TROUBLESHOOTING #147](docs/TROUBLESHOOTING.md#147-a-minimax-h3-render-refuses-or-fails-in-its-output-head-after-a-comfyui-update)).
- A Gate PASS now names the torch, CUDA and xFuser build it was proven under,
  so a pair whose boxes run two builds refuses a risky render until the builds
  match
  ([TROUBLESHOOTING #8](docs/TROUBLESHOOTING.md#8-version-skew-between-hosts)).
- Worker setup refuses an xFuser other than stock 0.8.0 or the patched
  `0.7.0+dgxm.npuimport1` 1.4.0 built, before it imports xFuser, and names the
  line that installs 0.8.0. Stock 0.7.0 used to fail later, deep in attention
  setup
  ([TROUBLESHOOTING #104](docs/TROUBLESHOOTING.md#104-worker-setup-refuses-the-installed-xfuser-or-doctor-warns-about-it)).
- A MiniMax-H3-Image graph that turns the prompt expander on with an empty
  task prompt, or with one that lacks the `{input text}` marker, refuses
  before the model loads
  ([MODELS](docs/MODELS.md#model-minimax-h3-image)).
- A forced `family_adapter` now binds a model only where its adapter would
  take it under `auto`, so `wan`, `hunyuan` and `zimage` refuse the variants
  they used to bind
  ([TROUBLESHOOTING #154](docs/TROUBLESHOOTING.md#154-a-forced-family_adapter-refuses-a-model-its-adapter-does-not-take-under-auto)).
- A Worker that still cannot make its CUDA context refuses in plain words,
  `this Worker could not start on its GPU`, with its box's free and available
  memory, where it showed a traceback. On a pair the words show after about
  ten minutes, naming the box whose Worker failed
  ([TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- A checkpoint whose safetensors header the gate reads with no verdict refuses
  before it loads, where it loaded as if the gate were not there, and a
  damaged header gets the refusal its intact header gets
  ([TROUBLESHOOTING #152](docs/TROUBLESHOOTING.md#152-a-render-refuses-because-the-header-gate-could-not-read-the-checkpoints-header)).
- With `lora_low_rss` off, a one-GPU Worker that ComfyUI loads only partly
  bakes a LoRA under a full load where it has room; an FP8, NVFP4 or MXFP8
  file that has no room stops before sampling and says what it tried.
- `dgxm setup`'s cleanup of a reserved release slot now refuses, and keeps the
  slot, when its site holds anything beside the package.
- A fleet whose Workers run two builds of dgx-monarch, such as one Worker
  still on 1.4.0 beside one on this release, refuses before its first load or
  render, class P, naming each Worker's build. It asks you to update each box,
  restart its Worker and reset the attached mesh
  ([DESIGN](docs/DESIGN.md#55-model-store-reuse--lora-hot-swap)).
- The driver log and the browser now warn, once an attach, when ComfyUI and the
  Workers run different builds of dgx-monarch, as after a `git pull` with no
  `dgxm update`, or one under a running ComfyUI. The warning refuses nothing;
  Workers that also differ from each other are refused, as above, except in a
  Fleet. The gate ledger's rows now carry the code ComfyUI loaded at its start
  ([TROUBLESHOOTING #8](docs/TROUBLESHOOTING.md#8-version-skew-between-hosts)).
- The check that ComfyUI and every Worker run one ComfyUI commit now compares
  the commit each process loaded, not the one its checkout is on. After a
  ComfyUI update on every host, restart ComfyUI: its next load or render starts
  new Workers, which load the new code too. A reset of the attached mesh alone
  renews only the Workers, and the next load or render then refuses. Where only
  another host was behind, the reset is enough once it has the commit. The
  check used to pass as soon as the checkouts matched, while a Worker or
  ComfyUI still ran the old code. A Gate PASS names the loaded commit too, so a
  check that ran between a pull and the restart no longer counts for the new
  ComfyUI, and renders after a pull keep the checks they had until the restart
  ([TROUBLESHOOTING #8](docs/TROUBLESHOOTING.md#8-version-skew-between-hosts)).
- Three refusals about a ComfyUI that is too old or half updated, for MiniMax
  H3's output head and its audio, and for Ideogram 4, now say to restart
  ComfyUI after the update. They said to reset the attached mesh, which leaves
  ComfyUI on the code it loaded, so the next load refused over the two commits.
  The entries for a VAE decode that did not split, the MiniMax H3 shift node,
  FLUX.3 and MOSS-Image on an older ComfyUI ask for that one restart too, where
  they also asked for the Workers' restart, which ends every other render
  ([TROUBLESHOOTING #8](docs/TROUBLESHOOTING.md#8-version-skew-between-hosts)).
- The driver now prices what a node spends on its box before the sampler
  where the loader did not price it: Add Guide (MiniMax H3), Reference to
  Video (MiniMax H3) with a reference video, and the stock loader nodes of a
  text encoder, a CLIP Vision file, a checkpoint or model. That covers a
  re-queue that changes only a guide's file, canvas or length, a reference
  video, or a text encoder or
  upsampler, and a first queue where ComfyUI runs those nodes before the
  loader. Where the spend would
  take the box under the loader's floor (5 GiB, or the Init node's
  `uma_reserve_gb` where larger) after the driver's unload and the Workers'
  release where they can run, it refuses before anything is spent, class C.
  That is a new
  refusal for a queue that renders today only by dipping under the floor. It
  asks for a shorter clip, a smaller canvas or file, or memory freed on the
  box; `DGXM_DISABLE_DRIVER_SPEND_PRICE=1` on the driver turns it off, for
  diagnosis
  ([TROUBLESHOOTING #82](docs/TROUBLESHOOTING.md#82-a-minimax-h3-guide-refuses-at-the-loader-node-for-its-encode),
  [#56](docs/TROUBLESHOOTING.md#56-minimax-h3-render-refused-activation-footprint-preflight)).
- Where MiniMax H3 or MiniMax-H3-Image lands on ring (an explicit ring
  preset, `auto` at an odd world, or at six or eight Sparks), a padded packed
  total now refuses on the driver at the sampler node or the Identity Gate
  node, before any proof render, setup and the `auto` load, naming the total,
  the pad rows and the Ulysses preset that fits. On a pair an explicit `ring2` on a padded sequence
  refuses there too, where it refused inside the first model call. Wan SCAIL's
  ring layouts above world 2 refuse at the same point and name `uly4` at four
  Sparks
  ([TROUBLESHOOTING #49](docs/TROUBLESHOOTING.md#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence)).
- The driver now stops a load if a Worker's price contradicts its verdict or the request. It checks that a proposed clear pays for the requested LoRA bake.
- Paired Workers now check room for a small sampling call even when the batch estimate fits beside a LoRA backup.
- On a pair, where a rank would still be short of what the sampler needs
  after the ranks freed their weight backups, the render refuses before its
  first step with `pair_backup_room`, in the words of the short rank and
  naming its box and figures. The same queue refuses again until memory is
  back: clear the Sparks and queue again, shorten the clip, or free memory on
  the box it names. Turning `lora_low_rss` on does not help a model whose
  stack is already baked in
  ([TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- `dpm_adaptive`, by name or as Sampler Custom's SAMPLER, refuses under an
  explicit `+fsdp` preset that leaves data parallelism: `dp2+fsdp` from two
  Sparks up, and `uly2+fsdp` or `cfg2+fsdp` from four Sparks up; `auto` never
  resolves FSDP and does not refuse. Every rank there shares each model call
  while each data-parallel group samples its own slice, so the groups must
  make the same number of calls, and `dpm_adaptive`'s count follows its
  slice. It refuses class P at the preset's UNET loader, before the loader's
  own setup step and before its model loads, where the graph names the
  sampler, and at the sampler otherwise. It asks for another sampler, a
  preset without data parallelism, or one without `+fsdp`; on more than two
  Sparks no preset keeps FSDP without data parallelism, so the presets
  without it serve only where the model fits resident, and a model that needs
  FSDP there needs another sampler
  ([TROUBLESHOOTING #156](docs/TROUBLESHOOTING.md#156-dpm_adaptive-refuses-under-a-data-parallel-layout-with-fsdp)).
  In the added cell of release test v5 on dev `07cc636`, on two Sparks under
  `dp2+fsdp`, a literal `dpm_adaptive` refused at the loader with no model
  loaded on either Worker; the other forms, and `dp2+fsdp`, `uly2+fsdp` and
  `cfg2+fsdp` on four Sparks or more, have not run on hardware
  ([VALIDATION](docs/VALIDATION.md#release-test-v5-07cc636)).
- Studio rechecks the queue immediately before stopping ComfyUI for a
  verified or legacy update. Both checks use the reviewed listener and
  refuse a name-only binding. Pause submissions during the update because
  another prompt can still arrive after the final check.
- A Studio update refuses, before it stops ComfyUI, while ComfyUI's queue
  holds a prompt or does not answer, and refuses a receipt path that is taken
  or cannot be written; each asks for a new review. `dgxm studio down` and
  `token --rotate` refuse when systemd runs `dgxm-studio.service` from
  another file than the one dgxm wrote, and name it. Studio's driver controls
  refuse a driver unit that another service's `PartOf=`, `BindsTo=`,
  `Requires=`, `Requisite=`, `Upholds=` or `Conflicts=` names, that a socket,
  timer or path unit triggers, or that another unit's `OnFailure=` or
  `OnSuccess=` names
  ([TROUBLESHOOTING #124](docs/TROUBLESHOOTING.md#124-studio-refuses-a-submission-retry-upload-cancellation-operation-or-update),
  [TROUBLESHOOTING #132](docs/TROUBLESHOOTING.md#132-dgxm-studio-up-refuses-or-the-always-on-studio-does-not-start)).
- `dgxm-studio --config` refuses to start on a cluster.toml that another
  account can write, or that is a symbolic link, as `dgxm studio` already did
  and as the threat model says. Correct the owner or the mode, for example with
  `chmod 600`, or name the file itself. A running Studio holds back the
  operations that read the file, `doctor.repair` included, while another
  account can write it ([TROUBLESHOOTING #123](docs/TROUBLESHOOTING.md#123-studio-refuses-to-start-or-refuses-the-browsers-host-origin-or-token)).

### Everyday use

- The loader withdraws a clear and retry offer if the Workers or the
  models they hold change while it prices the load or waits to post the
  card. A late refresh can no longer overwrite a newer offer or restore
  a dismissed card while it checks the figures.
- A ComfyUI that stays up reaches a Worker again after it was down for up to
  a day, a reboot included. torchmonarch stops reconnecting a quiet channel
  after 60 s and then never dials that address again, so a Worker down longer
  than a minute needed a ComfyUI restart; dgx-monarch now sets
  `channel_reconnect_timeout` to one day in the driver, each Worker and each
  actor, and reads it back. The cost falls on every one of those processes,
  once for each peer address that went away: that channel tries a TCP connect
  about once a second until the peer returns or the day runs out, so a Worker
  keeps retrying the address of every ComfyUI that ended without a clean stop;
  and a message sent to such an address in that time is neither delivered nor
  returned undeliverable until then, so only the caller's own timeout or
  Monarch's supervision ends that call
  ([TROUBLESHOOTING #2](docs/TROUBLESHOOTING.md#2-every-attach-times-out-after-one-failed-attach)).
- After the Worker loops restart under a live mesh, the render's price wait
  ends at its first poll, about half a second in, and no longer asks each rank
  a second time: torchmonarch 0.8.0 returns that first price to the old actors
  at once.
- When Monarch reports the old actors dead to the price before any delivery
  failure comes back, the render reads every loop's id before the fleet is
  evicted, with 3 s per host. When every loop serves a new id, a sampler
  render, the UNET Loader's eager load or Basic Scheduler (DGX Monarch) leaves
  the fleet unevicted for the heal, as after a delivery failure, attaches again
  at once and carries on, where it refused with "click Reset attached mesh"; a
  Pipeline or Identity Gate render retires it instead (next item). Anything else
  is evicted as before. These were checked on CPU only: in the restart and
  outage runs on two Sparks on dev `c5d9084` and `30937bf` every sampler and
  Pipeline price ended on a delivery failure
  ([VALIDATION](docs/VALIDATION.md#pair-runs-late-1-5-0)).
- A KSampler Pipeline or Identity Gate render, which cannot leave the mesh its
  session started on, now retires the stale mesh when every Worker loop
  restarted, with the same short stop and liveness proof, and refuses with
  "The Worker loops restarted; queue again"; queuing the workflow again
  attaches a fresh mesh. After a delivery failure every re-queue used to
  refuse until a KSampler render attached again, and after a SupervisionError
  the fleet was evicted first and the refusal waited for its stop. Loops
  that did not all restart, a teardown in progress, a prior stop with no
  known outcome, and an earlier pipelined render's result still in flight
  keep the old behaviour, except that while the driver's own cleanup is
  still stopping that fleet the refusal says so and to try again when it
  ends; the gate's quarantine on an aborted run is unchanged. On two Sparks on
  2026-11-24, on dev `c5d9084`, a KSampler Pipeline refused this way after a
  delivery failure and rendered on the next queue, 6 of 6
  ([VALIDATION](docs/VALIDATION.md#pair-runs-late-1-5-0)); the rest was checked
  on CPU only.
- A normal ComfyUI exit while a render attaches again after a Worker restart,
  or while a Pipeline or Gate render retires the stale mesh, ends that detour
  with no warning and no error after the exit's notice: the render's own stop
  of the stale mesh logs nothing, an id reading, probe or attach under way runs
  to its end (a reading of the Workers' ids over ssh that had started still
  asks each host it had yet to ask, up to 3 s per host or 10 s in a
  re-attach, and then the render stops), and the render ends with "the driver
  is exiting". Any attach the exit reaches, a first one included, now ends
  once its attempt fails, with no id reading, no second attempt, no transport
  poison and no restart of the Worker
  services, where with `auto_heal` on it used to restart them while ComfyUI
  was closing; only `auto_heal`'s check already under way before an attach
  runs to its end, and may still restart a Worker service it found dead
  ([TROUBLESHOOTING #2](docs/TROUBLESHOOTING.md#2-every-attach-times-out-after-one-failed-attach)).
- A ComfyUI that closes with prompts queued prints at most the cut render's
  own error, then nothing for the queue's DGX Monarch renders. The DGX Monarch
  nodes with no wrapper and no mesh call (Load LoRA, the Model Sampling nodes,
  the Qwen Image 2.1 Cache, Skip Layer Guidance, MiniMax H3 Context Windows and
  the guiders) still run and print their own refusals, as stock ComfyUI nodes
  do. A render, load or node that starts after the exit notice waits at the
  pack's entry until the process ends instead of reaching the Workers, and
  nothing new is sent to them from any thread; a call in flight, a stop under
  way, the cleanup of a fleet bring-up under way and the steps of an attach
  after its dial run to their end. Once the exit has begun, no DGX Monarch log
  line that carries the exit's refusal, as the error itself or as its text, is
  printed. The cut render leaves no verdict and no lever behind: a native
  latent read the exit refused or cut no longer latches native return off with
  a WARNING or reports its poisoned ownership at ERROR, and an identity gate
  ceremony the exit cut no longer turns residency settings off or logs its
  abort (it writes no verdict row, as before). Its open RETESTING row, and for
  an FSDP proof the INCONCLUSIVE row that closes it, stay in the ledger and
  change no decision. Before, each queued prompt that started priced on the
  closing Workers and printed its error, and from about 1 s after the notice
  Monarch panicked natively on the send. If the process is still alive 30 s after the waiting
  render started, because an exit hook hung, that render stops with "the
  driver is exiting, so this render, load or node did not start", and every
  render after it waits until the process ends, so that is the one error
  however long the hook hangs
  ([TROUBLESHOOTING #51](docs/TROUBLESHOOTING.md#51-a-worker-actor-outlives-its-client-and-holds-tens-of-gib)).
- A graph with no LoRA stack whose model takes no slab residency no longer
  pays two proof renders before its first render. The first-use gate could
  only record that there was nothing to compare there, and that verdict
  grants nothing: the render runs on stock residency either way. To reach it,
  the gate unloaded every rank, loaded the file and rendered twice at the
  graph's own shape, on every fresh ledger: 585.8 s on a pair for a MiniMax
  H3 still guide at 896x1152 and 362 frames (2026-11-13). Slab residency is
  `auto` by default and engages only on Krea 2 and Flux 2, so 59 of the 75
  shipped templates paid this on first use. Where the driver reads one
  model, no LoRA stack, `comfy_managed` off, no FSDP layout, no live
  capacity-rescue consent, and `slab_weights` off or `auto` on a family
  outside those two, the gate now runs without its renders: the capacity
  check, then every rank unloads and loads the file, and the Workers' swap
  cycle on the empty stack decides, under the same all-rank attestation as
  the full check. A no-material answer writes one ledger row, for the context
  the render uses, marked as rendered nothing; any other answer runs the full
  check. The Identity Gate node always renders. The 54 of those templates
  whose notes promised the proof renders now say none run. On 2026-11-13
  (dev `40af2d7`, the first Spark under its stability clock cap, max 2100
  MHz, highest reading 2093 MHz) four such graphs ran no proof render, wrote
  one ledger row each and gave their reference latents; the time from Queue
  to the render's start fell by 0.44 to 9.17 s, little where the fresh load
  dominates, and at that MiniMax H3 shape at one step the check took 9.6 s
  where it had taken 585.8. A fall-through after the path's load, where a
  Worker answers otherwise, was not staged: it needs a fault no switch
  offers, and CPU tests hold it
  ([VALIDATION](docs/VALIDATION.md#proof-block-40af2d7),
  [TROUBLESHOOTING #66](docs/TROUBLESHOOTING.md#66-the-gate-says-inconclusive-on-a-graph-with-no-lora)).

- Fix: a first-use check that compared nothing no longer blocks a later
  capacity rescue. Its INCONCLUSIVE row, and the Fleet and explicit-on rows a
  rendering check writes beside it, made the slab-residency rescue read as
  denied for that model: the loader offered no card, the panel refused one,
  and the auto-rescue toggle and the rescue variables did nothing, with "the
  identity gate was INCONCLUSIVE for these exact artifacts ... until a later
  explicit PASS". Running the Identity Gate node did not lift it, because the
  same row came back. A check that ran no LoRA stack and no slab residency
  holds nothing against slab residency, so the consent read now treats it as
  clear. The Fleet and explicit-on rows carry a `no_material_revocation`
  marker for that read and still grant no skip; an unproven INCONCLUSIVE that
  is the newest row of its context, and every FAIL, deny as before, in the
  same words. In one context a newer verdict that compared nothing supersedes
  an older unproven one; a FAIL is lifted only by a later bound PASS. An
  explicit-on row of such a check, of any build, speaks for a residency it
  never ran: it never decides there, and beneath it only a denial another
  check copied there goes, with a guard that a later terminal row of its own
  version closed there. An
  older unproven or cut-off verdict that a check run with `slab_weights` on
  left there still denies, also under another build's such row, which used
  to hide it; a PASS a check on the auto graph stamped there still clears;
  and a copy that reads clear on its own, or any other row of another build,
  stays as it read. CPU
  tests on the real ledger. On 2026-11-13 the rows such checks wrote on dev
  `40af2d7` read clear three ways, contextless, under their own context and
  as the loader reads them for a load, where the old reader denied the same
  kind of row; rows an older build wrote read unknown until the load's own
  scope clears them
  ([VALIDATION](docs/VALIDATION.md#proof-block-40af2d7),
  [TROUBLESHOOTING #66](docs/TROUBLESHOOTING.md#66-the-gate-says-inconclusive-on-a-graph-with-no-lora)).

- The driver can now free memory it holds before a deferred first load.
  On a pair with the Init node's topology set to `uly2`, p-h3-image
  loaded its text encoder and prompt
  upsampler (about 25 GiB) on the head before its 37.7 GiB file, because the
  first-use check defers an explicit preset's placement, and the head's Worker
  priced the stock load at 84.1 GiB against 74.0 available, so the ranks' load
  agreement offered the slab card. The check could not complete and the
  render was refused on dev `40af2d7` (2026-11-13). The same graph
  rendered when the model loaded first,
  before Sampler Custom graphs ran the first-use check. One Spark under
  `single` can meet the same kind of shortfall at the Worker's own load
  check, with no agreement to catch it (for p-h3-image, which has about
  10 GiB more there than on the pair's head, it is within a GiB), and so can
  any explicit preset after a reset, whose cached loader node does not place
  the model again. Under `auto`, the template's own setting, the loader
  already charges the text models beside the load, so p-h3-image as shipped
  still refuses there with its slab card, on one Spark and on the pair, as
  before. On `40af2d7` the driver treated a deferred load under an explicit
  preset as placed. The driver checks now charge the missing weights.
  In a synthetic BF16 case at 74.0 GiB, both estimates fit under automatic
  slab policy before relief. The stock load still needs 84.1 GiB. CPU
  tests check the slab offer, explicit stock refusal and simulated relief
  separately, stopping before dispatch. Once the checks pass, the render site
  prices a load still to come at the Workers' own price, with their inputs:
  a loader cast as the Worker maps it, a slab load's LoRA bake under
  `lora_low_rss`, and the stock price under `auto`, where the Worker prices a
  file stock until its family memo vouches it. A stock load's LoRA stack with
  `lora_low_rss` off, whose classic bake only the Worker can price, is always
  asked. A load is still to
  come after any unload of every rank until a load succeeds, so a failed one
  leaves the rescue for the next queue. Where that reads
  short and the Worker on the driver's box would stop the load (its read-only
  quote says so, or, before the fleet's setup, which `auto` makes at the
  first render, its status shows it holds no model and the driver's price,
  read whole, is short at the smallest price any fresh Worker could choose:
  slab wherever slab is possible), the driver unloads the
  models ComfyUI holds and then asks the actors to release their caches; the
  Workers then decide the load as before. This adds no refusal and changes
  no refusal's words. It covers one Spark, a local mesh and a pair, and runs
  again when the first-use check unloads every rank and loads the model
  back. A render whose model a load or an earlier render's dispatch put in
  its slot asks nothing. A retry after a failed or interrupted render, or a swap, where the
  load reads short, costs one quote or status read and frees nothing unless
  the Workers would stop the load; a read that
  fails or times out frees nothing. A short sibling gets no driver unload,
  and nothing is freed while another render runs. On 2026-11-14 (dev
  `f297c70`, the first Spark under its stability clock cap, max 2100 MHz,
  highest reading 2093 MHz) p-h3-image under `uly2` on the pair had its 2
  text models unloaded before the first-use check, MemAvailable 80.9 to
  106.3 GiB, and rendered with no card, as it did on one Spark under
  `single` from 76.2 to 101.6 GiB; under `auto` it still refuses with its
  slab card, as before. The refusals to free with no quote to ask are held
  by tests alone. A re-queue after a cancel was not read: the cancel took
  the abandoned-lease heal of TROUBLESHOOTING #87, and the step did not act
  ([VALIDATION](docs/VALIDATION.md#proof-block-f297c70),
  [TROUBLESHOOTING #93](docs/TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)).

- A re-queue in the same driver can no longer encode or load on the driver
  with nothing priced before it. ComfyUI keeps the UNET Loader's output while
  nothing upstream of it changes, so a queue that changed only a guide's file,
  its canvas or its length, a reference video, or a text encoder or upsampler
  ran no loader price, and its spend came before the sampler's re-queue price:
  a still swapped for a clip at 1344x768 encodes for 94 GiB or more, which takes
  the host down. The driver now prices such a spend where it happens, at Add
  Guide (MiniMax H3), at Reference to Video (MiniMax H3) for a reference video,
  and at the stock loader nodes of a text encoder, a CLIP Vision file, a
  checkpoint or model, at what the loader charges for it, and refuses before
  anything is spent where the spend would take the box under the loader's
  floor (5 GiB, or the Init node's `uma_reserve_gb` where larger) after
  ComfyUI's models are unloaded and the Workers' idle caches released, where
  the driver may do either; the refusal says which of them ran, and rounds the
  room down so it never prints as the need. That is a new refusal for a queue
  that today renders only by dipping under the floor. Nothing the loader
  charged at its size in the same prompt is priced again while no other prompt
  runs beside it, and nothing in a graph of a family
  the loader does not price, a family forced on the Init node counting as at
  the loader. The same holds where ComfyUI runs such a
  node before the loader on a first queue. On 2026-11-13 (dev `0f133d8`,
  the first Spark under its stability clock cap, max 2100 MHz, highest
  reading 2093 MHz), on a re-queue with the loader cached, a 39-frame clip
  at 448x256 was refused at Add Guide under a hold after the rescues, with
  nothing encoded; stills and clips were admitted where they ran, each with
  its line, the 39-frame clip's encode taking 0.68 GiB of the box against
  the 49.0 charged; and the Init node's 24 GiB floor was used. The refusal of a
  short clip and of a text encoder's load is held by CPU tests and canary
  seam 64 alone: no hold on these boxes could both draw the refusal and stay
  above 8 GiB if it were wrongly admitted. The step aside for a spend the
  loader already charged did not come on hardware: on each first queue the
  loader ran last, and on each re-queue it was cached
  ([VALIDATION](docs/VALIDATION.md#proof-block-0f133d8),
  [TROUBLESHOOTING #82](docs/TROUBLESHOOTING.md#82-a-minimax-h3-guide-refuses-at-the-loader-node-for-its-encode)).

- Fix: the driver's price of what a node spends before the sampler reads the
  floor and the forced family as the loader will. It took the configured
  policy from the one attached mesh, which keeps the configuration it was built
  from until the Init node runs again, so a `uma_reserve_gb` changed in the
  config file was not read by a spend ComfyUI ran first: a lowered reserve
  still refused at the old figure, a raised one let the spend go below it. It
  now reads the file the Init node names, as `get_mesh` does; where the Init
  node's `config_path` is a link, it reads the mesh the Init node's last run
  attached, or, with none or several, the Init node's own reserve. And it took
  the first DGX Monarch loader in the graph, even one behind a lazy switch's
  unselected branch or feeding nothing that runs, and missed an Init node
  whose mesh reached the loader through a switch, pricing at 5 GiB there; it
  now reads only the loaders ComfyUI will run, follows a mesh through the
  switches ComfyUI may run, and where two readings remain with different
  reserves, keeps the larger. CPU tests; not run on hardware
  ([TROUBLESHOOTING #82](docs/TROUBLESHOOTING.md#82-a-minimax-h3-guide-refuses-at-the-loader-node-for-its-encode)).

- The loader now charges a reference video's 40 GiB encode on a first queue
  where ComfyUI already holds models. Its held-model credit took that encode
  with the models, though the encode is a transient that has not run, as a
  guide's is; a first queue of a video-reference graph right after another
  graph was admitted without it. Not yet run on hardware.

- The loader no longer charges the whole LTX checkpoint for Load LTXV Audio
  Text Encoder (`LTXAVTextEncoderLoader`). That node keeps only the
  checkpoint's text projection (ComfyUI's `LTXAVTEModel.load_sd`), and with
  DynamicVRAM, ComfyUI's default, it maps the file and reads nothing else of
  it. The loader charged the whole checkpoint and no text encoder: 43.0 GiB
  with the LTX 2.3 bf16 checkpoint, 27.5 with the distilled fp8 and 27.1 with
  the dev fp8. It now charges the text encoder file at the text-encoder ratio
  and the projection read from the checkpoint's header, 2.2 GiB for LTX 2.3:
  28.3 GiB with Gemma 3 12B bf16 (22.7 on disk) and 12.3 with its fp4 file
  (8.8 on disk). Without DynamicVRAM, or where the header cannot be read, the
  whole checkpoint is still charged. The shipped LTX templates load their
  encoder through Dual CLIP Loader and are unchanged. On 2026-11-13 (dev
  `0f133d8`, one roomy load each, the first Spark under its stability clock
  cap, max 2100 MHz, highest reading 2093 MHz) ComfyUI staged the bf16 file
  at 25,440 MB and the box fell 26.1 GiB by the load's end against the 28.3
  charged, and the fp4 file at 11,200 MB and 12.5 against 12.3; a long
  prompt's encode then took about 3 GiB more (29.15 and 15.37 at the
  lowest), which no text encoder's charge covers and the 5 GiB floor absorbs
  ([VALIDATION](docs/VALIDATION.md#proof-block-0f133d8)).

- The decode relief now asks the Workers for the device memory they hold idle
  whenever it acts. It asked them only where freeing the driver's text
  encoders still left the decode priced above ComfyUI's free reading, and on
  two held pair renders on 2026-11-13 that free met the price on that reading
  (7.3 GiB free against 7.2 needed), so the Workers' idle pools (6.4 GiB on
  record) stayed and the first Spark read 10.3 GiB through the decode. Its
  line now always says whether the Workers released, were not asked and why,
  or had no fleet attached. The guards are as before: nothing while a
  sampler runs, never a reset fleet, and a claim that fails in seconds under
  a pipelined render. On dev `fd03947` (2026-11-13, the first Spark under its
  clock cap, max 2100 MHz, highest reading 2093 MHz), in Q1's held state, two
  Worker actors released their idle pools (MemAvailable 14.8 to 21.0 GiB),
  and the first Spark's decode low read 16.08 GiB where it had read 10.34
  ([VALIDATION](docs/VALIDATION.md#proof-block-fd03947)).

- On a pair, the room a rank needs to sample now counts the shared memory a
  fresh Worker maps in its first forward. Each rank of the proof block took
  9.4 to 10.1 GiB after the vote against a need of 8.1 (1.15 times ComfyUI's
  estimate plus 1 GiB): the device 6.5, shared memory 2.7 and 0.3 more. A
  Worker of a pair maps about 5.5 GiB of shared memory, half of it by its
  load's end and half in the first seconds of its first forward, and keeps it.
  So a rank that passed the check with room between 8.1 and about 10 GiB could
  sample down to 3 to 5 GiB where the free returns little. The need, and the
  room under which a rank counts as short, now add 5.6 GiB less what the
  Worker maps at the vote: about 2.7 GiB on a fresh Worker, about 0.1 on a warm
  one, nothing on one GPU, which maps 0.05 GiB of it. A refusal's figures name
  the term. On dev `fd03947` (2026-11-13) a fresh rank's line gave 2.8 GiB
  still to map within a need of 10.9, and its Worker's shared memory rose
  from 2.76 to 5.48 GiB seconds after; a warm rank's gave 0.1, with no rise
  ([VALIDATION](docs/VALIDATION.md#proof-block-fd03947),
  [TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).

- On a pair, a render that the ranks' weight-backup agreement refuses now says
  why in the words of the rank that caused it. The driver receives one rank's
  error for the fleet, and before this it was often the healthy rank's, which
  could only say "a peer rank could not load or verify the model", while the
  rank at fault logged nothing in its own journal. Now the ranks cross their
  own facts once more on that path, so every rank's refusal leads with the
  short or wrong rank's cause and figures, names its box, and gives the other
  ranks' figures after; that rank also logs the refusal at WARNING. The
  healthy rank's text then closes with that rank's remedy. A cause too long to
  cross whole is cut at a character and says so; its own journal has it whole.
  A render that samples makes no new collective. On dev `fd03947`
  (2026-11-13), with the acceptance fault on the second Spark, the refusal
  led with that box's own words and that box logged it at WARNING; nothing
  sampled and nothing stalled
  ([VALIDATION](docs/VALIDATION.md#proof-block-fd03947),
  [TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).

- A MiniMax H3 graph with a still guide no longer pays at the loader for its
  guide encode and its render activations at once, where the guide's file
  proves it a still and the graph shows the guide encodes before every sampler.
  ComfyUI with DynamicVRAM, its default, returns a node's memory when the node
  finishes, so the encode's memory is back before the Workers sample, and the
  loader's resident window now charges the larger of the two. On 2026-10-29 the
  shipped guide template, run through the driver, held no encode memory into
  the model load or into sampling. Both are still charged, and the refusal says
  why, for a clip and for a guide whose length no file proves (no reading yet
  backs a clip's charge on its own), where ComfyUI runs without DynamicVRAM,
  where a node that uses a model runs before a guide (a second pass, or a guide
  image decoded from a render), where a sampler can run before a guide, and
  with the pipeline or fleet sampler. A load that fits logs which rule ran and
  why. The graph of issue #187 (896x1152, 362
  frames, one reference image and a still guide on a pair) fits on this
  release either way: its activations are priced at 25.0 GiB here, where 1.3.0
  charged 59.9. On dev `fd03947` (2026-11-13, the first Spark under its
  clock cap, max 2100 MHz, highest reading 2093 MHz) the shipped guide graph
  with a still was admitted with the two as alternatives (14.0 and 15.9
  GiB), and the box fell 0.21 GiB across Add Guide. A clip was charged with
  both. Without DynamicVRAM both were charged, and the driver held the
  encode's 4.26 GiB to the decode. Issue #187's own shape was admitted as
  alternatives (14.0 and 25.0 GiB against 90.4) and rendered, low 38.63 GiB
  ([VALIDATION](docs/VALIDATION.md#proof-block-fd03947),
  [TROUBLESHOOTING #82](docs/TROUBLESHOOTING.md#82-a-minimax-h3-guide-refuses-at-the-loader-node-for-its-encode)).
- Changing model in one session no longer meets the Old model in the way card
  when the box has room. A Worker drops the model in a slot before it loads
  another into it, and the driver's own checks did not count that: flux1-dev
  and then the shipped LTX 2.3 template needed 80.8 GiB against 67.5 available
  with 22.2 GiB about to be dropped, and MiniMax-H3-Image INT8 after BF16
  needed 46.0 GiB against 34.1 with the 37.5 GiB BF16 file in the same slot.
  The loader's check and the render-site checks for a pending load now count
  the copy the load's own slot drops, as the cross-rank agreement already did:
  a stock model only, that slot only, at the size the Worker reports. On
  unified memory the Worker's drop of a stock model now copies nothing to the host: it detaches
  only the model it drops, whole or partly loaded, where ComfyUI's global
  unload copied a partly loaded model's weights, and a model held in the other
  slot, to the host first. A model in the other slot stays loaded, so its next
  render moves no weight. That holds within one setup: a graph that changes
  the topology, the attention kernel or `sync_ulysses` rebuilds the setup
  first, which unloads every model on every Worker
  ([TROUBLESHOOTING #33](docs/TROUBLESHOOTING.md#33-a-live-topology-or-residency-policy-change-times-out-while-retiring-a-large-resident)). Where a drop could still copy (a partly loaded or
  comfy-managed model in the other slot, or `DGXM_DISABLE_COPY_FREE_DROP=1`
  on the Worker) it is not counted. In a graph with two diffusion models the
  count leaves the room the other slot's load takes. Nothing to
  set, and nothing is cleared that was not dropped before. If that does not
  make room, the loader also unloads the models ComfyUI holds on the driver
  host, which ComfyUI reloads on demand, or the allocator cache it kept where
  it holds none, and prices the load again, as the render-time checks already
  did; never while a render is running. A load that
  still does not fit refuses as before and says what it counted and unloaded,
  and the card is offered only where a clear returns more than the drop.
  `DGXM_DISABLE_SWAP_CREDIT=1` on the driver turns the count off. On dev `dcdbc26` (2026-11-11 and 12, the first Spark under its stability clock cap, max 2100 MHz, highest reading 2093 MHz) both pairings rendered with no card, and a load that
  did not fit after the drop still refused and offered none. A model in the
  other slot stayed loaded and gave the same latent on dev `e77694c`,
  once the Ideogram 4 template kept one setup
  ([VALIDATION](docs/VALIDATION.md#release-build-passes),
  [TROUBLESHOOTING #53](docs/TROUBLESHOOTING.md#53-a-render-failed-and-the-panel-is-asking-for-one-click)).
- MiniMax-H3-Image (ComfyUI 0.45.0) runs on its own sharded adapter: stock's
  own packing on every rank, sequence shards with exact pad exclusion on
  Ulysses, and the stacked output head on the checkpoint's grid at stock's
  rows. cfg2, dp2, a padded ring, a batch above one and a head whose depth the
  grid does not match refuse with a plain sentence, as do the MiniMax H3
  sampling-shift and context-window nodes on this family. Both H3 adapters now
  set stock's `block_index` on each block's options. The header names the
  family, so auto takes uly2 for it and the driver prices its packed rows and
  its text encoder before dispatch. A row-check tool records the three
  row-keyed calls at a rank's rows for the hardware run. On a pair of DGX
  Sparks (2026-11-11, the first under its clock cap, max 2100 MHz, reading
  2067 to 2099 MHz under load) uly2
  matched stock ComfyUI on a pin-stripped copy bit
  for bit for the INT8 ConvRot and W4A8 files at 1024, 2048 and 4096 square
  and for edits with one and three pictures; a world of one GPU with the pins
  matched stock with the pins; and `uly2+fsdp` matched uly2. The BF16 file
  has no identity record against stock, which cannot load it on one Spark
  ([VALIDATION](docs/VALIDATION.md#minimax-h3-image)).
- MiniMax-H3-Image ships two templates, text to image and edit, on the files
  ComfyUI's own templates load: the INT8 ConvRot DiT and text encoder, the
  FP16 VAE and the W4A8 prompt expander, with KSampler at 6 steps, CFG 1,
  `euler` and `simple`. The edit scales its picture with ComfyUI's two Resize
  Image/Mask nodes. ComfyUI's prompt expander chain is wired as ComfyUI wires
  it, behind an If/Else switch that ships off in both templates. Its task
  prompt and system prompt boxes hold this project's own texts, written from
  public research on the model; the text ComfyUI's templates carry there is
  MiniMax's, and this project does not ship it. Turn the switch on to have
  the expander write the prompt, or replace the texts with your own. An
  answer that holds no caption falls back to the request as written, where
  ComfyUI's own graph would render from an empty prompt. A testing graph
  samples the
  checkpoint's own sigma grid through Sampler Custom (DGX Monarch). The sweep
  labels the family's cfg2 and dp2 cells from the driver's own preflight.
  [MODELS](docs/MODELS.md#model-minimax-h3-image) lists the eight published
  files with their sizes and names the licence MiniMax publishes them under.
  Release test v5 rendered both templates on the pair at one step on
  2026-11-14, and a proof run that day rendered the edit under `auto`;
  neither has a full 6-step render under `auto` on record, and the family's
  identity record is in the bullet above
  ([VALIDATION](docs/VALIDATION.md#minimax-h3-image)).
- A graph whose prompt expander is on with an empty task prompt, or with one
  that lacks the marker Replace Text fills, refuses class P at the UNET
  loader, the samplers and Identity Gate, before the DiT loads or a picture
  renders. ComfyUI raises no error there, and the render would follow a caption
  unrelated to the request, or spend the expander's run and fall back to the
  request
  ([TROUBLESHOOTING #153](docs/TROUBLESHOOTING.md#153-a-render-refuses-because-the-prompt-expander-is-on-with-an-empty-task-prompt)).
- The MiniMax-H3-Image templates' prompt expander now answers at once, and
  its answer is read with more care. Generate Text runs with reasoning off,
  at most 1024 new tokens and `mtp` off, at temperature 0.7 and top_p 0.8,
  and the expander's three texts are rewritten for it. Reasoning had no
  budget of its own in the node, so a run that reasoned up to `max_length`
  returned no caption. The caption is now read by pattern, not as strict
  JSON: a double quote or a JSON object inside the caption no longer loses
  it, cuts it short or is taken for the answer. A caption that still cannot
  be read falls back to the request as written. An empty
  request skips the expander: no language model runs for it. The switch still
  ships false in both templates. Three hardware probes ran its text stage
  while the texts and the read were settled, on a DGX Spark under its clock
  cap (max 2100 MHz): the last gave the image stage a
  caption on 125 of 125 counted runs at a median of 6.9 s, and a request long
  enough to press against the token cap took about 32 s. On dev `dcdbc26` (2026-11-11 and 12, the first Spark under its stability clock cap, max 2100 MHz, highest reading 2093 MHz) the text chains of the two shipped graphs ran 44 requests at
  five expander seeds: 220 of 220 counted runs gave the image stage a
  caption, at a median of 7.1 s for text to image and 12.9 s for the edit. A
  render with the expander on has no hardware record with the shipped texts
  ([MODELS](docs/MODELS.md#model-minimax-h3-image),
  [VALIDATION](docs/VALIDATION.md#expander-shipped-graphs)).
- The sweep converter, which the template release test shares, reads the
  child widgets a ComfyUI dynamic combo reveals, under their dotted names,
  from a driver's schema or from the template generator's table. Every
  committed graph converts as it did, except the nodes that hold such a
  widget, the first to do so: the new edit graph's two resize nodes and
  Generate Text in the three MiniMax-H3-Image graphs
  ([SWEEP](docs/SWEEP.md#3-adding-a-template)).
- Every image, clip and music track a shipped template's input nodes name now
  comes with the pack, in `example_workflows/input`. At start the pack copies
  each one ComfyUI's input folder lacks, and never replaces a file, link or
  folder already there, so a template such as the Qwen Image 2.1 masked edit
  no longer opens on a fresh install with a missing `qwen21_source.png`. They
  are drawn shapes, a stick figure and a synthetic music loop that show the
  graph runs; load your own for real work. The Wan SCAIL-2 template's two
  masks are drawn as its Replacement Mode reads them: the figure in blue, the
  first color Create SCAIL-2 Colored Mask gives a character, on white in the
  driving mask and on black in the reference mask, and the template's note
  names those colors. A demo file you delete comes back
  at the next start unless `DGXM_DEMO_INPUTS=off` is set, which skips the
  copy ([INSTALL.md](docs/INSTALL.md#install-from-source)), and
  `tools/gen_demo_inputs.py` draws the files again. A Ctrl+C during the copy
  waits until the file in hand is whole or gone, so it leaves no empty file
  that later starts would keep as yours, and a start removes the pack's own
  part files (`.dgxm-demo-*.tmp`) that a killed start left more than an hour
  ago. An input folder that takes
  no hard link, whichever error it gives, gets each file as a direct copy. At a
  first start on hardware (2026-11-11, a Spark under its clock cap, max 2100 MHz, reading 2067 to 2099 MHz under load) the pack
  placed the 10 files the input folder lacked, removed none, and left the 12
  files already there under demo names as they were
  ([VALIDATION](docs/VALIDATION.md#demo-inputs-first-start)).
- Every shipped template now opens with no node drawn over another. The
  generator put its rows a fixed 190 pixels apart, so the note that explains
  each graph sat on the Init node, and the frontend, which grows a node to
  fit its widgets and its title when a graph loads, drew more nodes over
  their neighbours. Each node is now saved at no less than the size the
  frontend draws it, with room for the picture or clip a loader shows on
  opening and a save node shows after a render (a video node, the room a
  portrait clip takes at the node's width; Generate Text, for the empty sockets
  the page adds to it), and each row and column of the graph
  starts past the largest node before it. The note now stands at the left of
  the graph, sized to show its whole text at the frontend's default text size
  with no scroll bar.
- The Wan FlowRVS template now runs its checkpoint in bf16, the precision
  every tensor in the file holds, where ComfyUI's default picked fp16; its
  note had asked you to set the loader by hand. Its default prompt now names
  the red box its stand-in clip draws, in place of a person the clip does
  not hold. On two Sparks on 2026-12-15 the bf16 graph's one-step latent was
  bytes equal to one GPU's ([MODELS](docs/MODELS.md#model-wan-flowrvs)).
- The WanDancer template's global prompt now carries the frame-rate phrase
  WanDancer Encode Audio writes from the track, joined after a space with
  Concatenate Text, as ComfyUI's own WanDancer graph does; it was missing,
  so the global stage encoded another text than the vendor's recipe. Type
  the global prompt in Concatenate Text's first box. On two Sparks on
  2026-12-15 this graph rendered to the end, and at one step each stage's
  latent was bytes equal to one GPU's ([MODELS](docs/MODELS.md#model-wandancer)).
- The notes of the two CogVideoX 1.5 templates list lengths that work: 45, 53,
  61, 69, 77 or 85 frames. They named 48, 56, 80 and 88, which ComfyUI's length
  box changes to 49, 57, 81 and 89; those give an odd latent count, and the
  model then wraps the first latent frame onto the end of the clip. The notes
  also give the clip time at the model's own 16 frames a second, about 2.8 s
  for 45 frames, where they gave 8 frames a second and 5.6 s. The graphs'
  settings are unchanged ([MODELS](docs/MODELS.md#model-cogvideox-1-5-t2v)).
- The WanDancer template gives CLIP Vision the whole reference picture, as
  ComfyUI's own WanDancer graph does. Both CLIP Vision Encode nodes held crop
  `center`, which keeps the middle square of a 480x832 picture, so an upright
  dancer's head and feet never reached the image embedding of either stage. In
  a saved copy set crop to `none` on both nodes. The changed graph has no
  hardware run ([VALIDATION](docs/VALIDATION.md#evidence-wandancer)).
- Several template notes said things that are not so. The four FLUX.3 Klein
  notes now give the vendor's present name for their file: the vendor renamed
  the files, and the name nearest to the base graph's file is now the
  step-distilled model. The base notes say that 25 steps is the count tested
  here and 50 the vendor's. The Boogu note says that an added Model Sampling
  SD3 (DGX Monarch) refuses, where it promised noise. The WanDancer note names
  Skip Layer Guidance (DGX Monarch) for the official skip of layer 9 and the
  one-GPU render that takes it. The SCAIL-2 note counts the Queue presses of a
  longer clip without one too many, and the FlowRVS note no longer says that
  VAE Decode (Tiled) cannot read its VAE. The three Kroma notes say that
  reference-image conditioning at a batch of one takes the one-GPU run
  ([MODELS](docs/MODELS.md#flux3-image-klein-vendor-files)).
- The notes of the Krea 2, Qwen Image 2.1 and LTX 2.3 and 2.5 templates whose
  ComfyUI counterparts can rewrite the request with a prompt enhancer now say
  that this graph leaves the enhancer out, so the prompt is written in full,
  as the Ernie, FLUX.3 Klein and MOSS-Image notes already said.
- Studio is a supported interface from this release, beside the CLI, the TUI
  and the ComfyUI panel. Its docs and the capability contract in Settings no
  longer call it a draft. The
  [acceptance record](docs/STUDIO_ACCEPTANCE.md), the
  [measurement record](docs/STUDIO_PERFORMANCE.md#runtime-acceptance) and the
  [interface QA record](docs/STUDIO_INTERFACE_QA.md#remaining-acceptance) still
  list every open item ([Studio](docs/STUDIO.md)).
- Studio's Workflow needs attention list follows the draft. The companion's
  inspection now checks the draft's edited values, not the saved template, and
  after a value edit Create inspects the draft again once the edits pause. A
  repaired value, such as a model file changed to one the driver has, leaves the
  list and the footer, and a problem that remains stays ([Studio](docs/STUDIO.md#working-with-workflows)).
- Create's footer names the field that keeps Generate off, by the name the
  field shows, and the problem, with its node only when another field shows the
  same name, and a Show field button that opens Inputs or All inputs, scrolls to
  the field and focuses it. With more than one issue, a list of them all, each
  with its own Show field, stays usable while Generate and Review settings are
  off ([Studio](docs/STUDIO.md#working-with-workflows)).
- Under the Random seed policy each seed field reads Random each run and takes
  no edits, with a line that says Fixed sets it, and Fixed makes it editable
  again. The seed under a result and Use this seed are unchanged ([Studio](docs/STUDIO.md#working-with-workflows)).
- Create's Operation select and the Gallery filter are now labelled Job
  category, with one line under the select: it labels the job in Queue, the
  gallery and its record, and the workflow decides what runs, so Image and
  Workflow run the same graph
  ([Studio](docs/STUDIO.md#working-with-workflows)).
- Studio's Send to edit puts the output into the image input of a workflow
  that edits images. It keeps the workflow in Create when that one supports
  Edit, loads the one editing workflow the driver runs, lists them when there
  are several, and says why and changes nothing when there is none. The
  companion copies the output into the driver's input store, so the 2 MiB
  upload limit does not apply, and Job category becomes Edit. Each output gets
  one copy, so pressing Send to edit again, after the browser stopped waiting
  for a slow copy or while it runs, binds that copy and makes no other, once
  the driver answers that it still serves the file; when the driver answers
  that the file is gone, the copy is made again in the same record. Under Edit,
  Generate stays off until the image input holds an image. Before, Send to
  edit reloaded the text to image graph as "Edit (not supported)" with only
  lineage attached and Generate on ([Studio](docs/STUDIO.md#working-with-workflows)).
- Loading another workflow in Studio, from the Workflow list, Send to edit or
  an edited workflow JSON, no longer keeps the previous workflow's prompt
  inputs for styles or its LoRA insertion targets. Before, an enabled style or
  an inserted LoRA stack could have Generate refused, because the old input or
  node did not exist in the new workflow. The notice line now names the
  control the load dropped; choose the new workflow's prompt input under
  Ordered prompt styles, and its insertion boundary on the LoRAs tab when it
  has no LoRA chain. Styles and the LoRA stack stay with the draft. When the
  loaded workflow has LoRA loaders of its own, the notice says a held boundary
  is cleared rather than asking for it again, and that a LoRA stack replaces
  those loaders by position at Generate, with those it does not reach running
  at strength 0. A LoRA stack on a workflow without a LoRA chain or
  boundary is now refused with "Choose an explicit LoRA loader type." and Open
  LoRAs, in place of "lora_insertion must be a JSON object."
  ([Studio](docs/STUDIO.md#working-with-workflows)).
- Over an image in Studio's output viewer, the mouse wheel zooms around the
  point under the pointer. Anywhere else the wheel still scrolls the page, and
  Fit, 1:1, the zoom buttons and drag to pan work as before, except that a
  zoomed image smaller than the frame now stays in its middle instead of at the
  left edge ([Studio](docs/STUDIO.md#workspace-controls-and-media)).
- Studio's telemetry panel keeps the jobs, one Readiness line and both hosts in
  view, and folds the readiness rows, metric history, sample inspection, export
  and raw sample into Detailed telemetry, which the browser keeps open or closed
  with the layout ([Studio](docs/STUDIO.md#workspace-controls-and-media)).
- Studio's video tiles in Recent Outputs, the Gallery and Queue show the
  video's first frame and its length instead of "Preview unavailable". A tile
  with no frame says No thumbnail, and only a video the browser cannot decode
  says Cannot play in this browser ([Studio](docs/STUDIO.md#workspace-controls-and-media)).
- Studio's Generate checks the draft and starts the job in one action, and the
  job keeps the same immutable submission record. Review settings shows that
  record first. The review dialog opens by itself only for a warning, which
  then has its own box, or for a refused draft, with a button to the Create tab
  that holds the cause. The general confirmation box is gone, the checks fit
  one line, and the expiry line says what expires and why. The companion's
  review no longer reports its dispatch checks as a warning. A brief line under
  Generate replaces the Submitted banner, and the submission record stays
  closed in a short scrolling box in the dialog and in Queue's job details ([Studio](docs/STUDIO.md#working-with-workflows)).
- The butterfly logo now shows in ComfyUI's sidebar button and panel. In every
  release so far the page asked for it beside the folder ComfyUI serves from
  the pack, got a 404 and showed the letters DGX in its place. The logo files
  moved from `web/brand` to `web/js/brand`, inside that folder.
- Studio's sidebar groups Grids, Fleet and Operations under Utilities, one
  page with a tab for each and a line on what each is for. The tabs keep their
  route ids, so Grant and retry still opens Operations, and the command palette
  lists each tab by name ([Studio](docs/STUDIO.md#workspace-controls-and-media)).
- Studio's telemetry panel shows the followed job's step and node, then every
  reporting host side by side with available memory, GPU memory, GPU
  utilization, power and temperature, then the driver's readiness rows for the
  Worker service, attached mesh and render session. When only the driver's host
  reports, as before the first Monarch render attaches a mesh, it says so, and
  readings kept after telemetry stops are labelled stale with their age. Its
  chart picks a host and a metric separately and shows a choice with one option
  as text instead of a one-item list ([Studio](docs/STUDIO.md#workspace-controls-and-media)).
- Studio's Grids page explains what a grid compares with a worked example and
  walks a first comparison, 20 steps against 40. The Fleet page says what Fleet
  does, when to use it and how to start. Its button, now Set up Fleet in
  Create, loads the packaged Fleet workflow with the Fleet label as one draft
  change, which one Undo takes back, and names the next step; before,
  Configure Fleet workflow only set the draft's Operation label and opened
  Create with nothing to act on ([Studio](docs/STUDIO.md#run-many-prompts-with-fleet)).
- Studio's viewer shows an image chosen after a video at once. Before, it could
  report "Selected media cannot be decoded by this browser" until another
  output was chosen ([Studio](docs/STUDIO.md#workspace-controls-and-media)).
- When a new generation starts, Studio's viewer stops showing the previous
  output and names the job's workflow and progress until the new output lands.
  Recent Outputs keeps the earlier outputs, and the snapshot's job rows now
  carry the draft's workflow name ([Studio](docs/STUDIO.md#workspace-controls-and-media)).
- Left and Right on a Studio Recent Outputs tile select the previous or next
  output and show it in the viewer ([Studio](docs/STUDIO.md#workspace-controls-and-media)).
- The Init node's tooltip and description say `sync_ulysses` has no effect on
  xfuser 0.7.0 or 0.8.0; changing it still reruns setup and the identity gate
  ([Adapters](docs/ADAPTERS.md#what-an-adapter-provides)).
- The Ideogram 4 template now leaves `sync_ulysses` on, as every other shipped
  template does. It was the one template with the setting off, and the setting
  is part of a setup's identity. So each move between Ideogram 4 and another
  template on the same topology rebuilt the setup, unloaded every model on
  every Worker, and loaded both Ideogram 4 models from disk on the way back:
  about 5 s of a 15 s render on the pair on 2026-11-12, read from 1 s journal
  stamps. The first Ideogram 4
  render after this update runs its identity gate once more, because a gate
  verdict covers one setting. A workflow saved from the older template keeps
  the old setting; turn `sync_ulysses` on in its Init node to match. With the
  setting on, the same day on the same pair (the first Spark under its clock
  cap, max 2100 MHz, highest reading 2093 MHz), the graph gave the latent it gave with it off, no setup
  was rebuilt, the unconditional model stayed loaded, and the render on the
  way back took 7 s
  ([MODELS](docs/MODELS.md#model-ideogram4),
  [VALIDATION](docs/VALIDATION.md#found-on-the-release-build)).
- Studio's Job category select lists only the operations the loaded workflow
  supports, read from its input, upscale and save nodes, so a text to image
  workflow no longer offers Edit. A draft that holds an unsupported operation
  says which input it needs, and loading a workflow picks one it supports ([Studio](docs/STUDIO.md#working-with-workflows)).
- Create says what a run saves, such as PNG frames plus separate FLAC audio or
  one MP4 video with sound, read from the graph's save nodes ([Studio](docs/STUDIO.md#working-with-workflows)).
- MiniMax H3 and LTX workflows get one Duration control per clip, in frames
  and seconds, that writes the clip's frame count to every node that holds it.
  Their frame count fields name their node, unit and relation ([Studio](docs/STUDIO.md#working-with-workflows)).
- The MiniMax H3 templates say what they save: "MiniMax H3 text to video, PNG
  frames plus separate FLAC audio", "MiniMax H3 text to video, one MP4 with
  sound" and "MiniMax H3 with a guide anchored mid video, PNG frames plus
  separate FLAC audio". File names and graph ids stay, so saved drafts and
  records keep their inputs.
- Studio's guide says which workflows Studio lists, what an imported workflow
  needs, and what an update does to bundled and saved copies ([Studio](docs/STUDIO.md#workflow-sources-and-updates)).
- Studio's Create pane no longer scrolls sideways at any pane width. Long
  lineage ids, file names and field names wrap, fields narrow to fit, and each
  lineage id has a Copy button that copies the whole id. On a short window the
  field list keeps a usable height and the pane scrolls instead, with Generate
  pinned at its foot ([Studio](docs/STUDIO.md#working-with-workflows)).
- Studio names the prompt boxes Prompt and Negative prompt, from the inputs
  chosen for prompt styles or else the sampler inputs their text reaches
  through encoders, switches and text nodes. A text node passes on the text
  it works on, not a pattern, a find or replacement string, a separator, a
  template or a key, and ComfyUI's text generators pass on nothing, so those
  boxes and what you ask a generator read as other text boxes do. The prompt
  box starts taller and grows with its text, an empty negative prompt waits
  behind Add negative prompt on Inputs, and raw types such as STRING show
  only on All inputs ([Studio](docs/STUDIO.md#working-with-workflows)).
- The UNET loader now prices every model the graph loads on the driver. Under
  `auto` the DiT loads at the first render, after the driver has loaded the
  text encoders, VAEs and any prompt upsampler, and the loader's load window
  used to charge the DiT alone: on 2026-11-05 the BF16 p-h3-image template
  passed it on one Spark, ran its 18 GB upsampler, and refused at the sampler
  2.0 GiB short. That window now charges those models too, so the template
  refuses before anything loads, and the refusal opens with one plain sentence
  ("p-h3-image_bf16.safetensors needs 119.8 GiB on this box and 110.8 GiB is
  available, 9.0 GiB short") and names what would fit: the same model in
  another precision on disk here (the INT8 ConvRot and W4A8 DiT and upsampler
  files), a switch whose other setting skips a model, and a pair with the Init
  node's topology set to `uly2+fsdp`, which `auto` never picks, whose first
  render runs the gate's clean-reload proof. It never names a file the graph would then refuse:
  no INT8 MOSS-Image file beside a LoRA, no W4A8 file on a `*+fsdp` preset, no
  file that pins an attention kernel off Ulysses and ring, no file at all
  there beside a LoRA that pins one, and no DiT file no graph here names. It also offers the Load with slab residency card, whose
  render of this graph has no hardware record yet. Models ComfyUI already
  holds are credited up to what they take, a text encoder at its measured
  resident size, where any one held model used to credit
  the whole stack, so a second graph's upsampler is priced too. On a fresh
  driver the price errs high: LTX 2.3 text to video now needs 80.9 GiB where
  it needed 65.8. A model only a fixed switch's other branch reaches, or no
  output node, is no longer charged, so the template with the upsampler
  switched off loads. MOSS-Image, MOSS-Image Base and Kromoss
  get the loader's price too, their 19.31 GB encoder included. A loader
  `weight_dtype` cast, which used to stand the loader's check down whole, is
  priced there at the copy the cast builds, the figure the Worker's stock
  price uses, where the load runs stock. A refusal a
  Worker raises at the sampler, the loader or Identity Gate now opens the prompt error, card
  sentence included, with the traceback in the log, where the error used to
  begin "Actor call dgxm_worker.sample failed.". With `slab_weights=on` and no
  Identity Gate PASS, after a failed authorization, for a second model or on
  Fleet KSampler, the refusal says the driver ran stock and why, and names the
  gate where a PASS would help, where it used to ask for `slab_weights=on`. The Old model in
  the way card's loader text keeps the sentence that turns the preflight off,
  and its no-room sentence quotes the same window and figure as the lead
  ([TROUBLESHOOTING #52](docs/TROUBLESHOOTING.md#52-driver-side-footprint-preflight-refused-a-render),
  [#53](docs/TROUBLESHOOTING.md#53-a-render-failed-and-the-panel-is-asking-for-one-click)).
- Fix: several refusals offered a setting or a step that changes nothing. A
  Fleet node on the Init defaults with no Identity Gate PASS refused for memory
  and asked for `slab_weights=on`, which Fleet turned off again on the next
  queue; it now names the missing PASS and the gate. A LoRA stack that ran with
  `lora_low_rss` off for want of a PASS, or after a recorded FAIL, was told
  only to turn the default back on; the refusal now also says why it was off
  and what gives it back. Under a SOL_ATTN kernel, where no identity check
  runs, both refusals name an exact kernel and not the gate. After an identity
  check that could not finish, both name that check and the ComfyUI restart
  that clears it, but not for a setting that cluster.toml holds off. With
  `lora_low_rss` off no Worker runs slab, so a memory refusal that asked for
  `slab_weights=on` now asks for `lora_low_rss=on` first, or for both where
  both are off. The render memory check no longer offers a lower-precision
  file, which does not lower its estimate. The Chroma NVFP4 refusal puts the
  options that work first and says that `shared_act_scale` does not clear it.
  The refusal of a guide encode on the driver no longer says that a queue after
  Reset attached mesh runs the loader, because ComfyUI keeps the loader's
  output. CPU tests; not run on hardware ([TROUBLESHOOTING #53](docs/TROUBLESHOOTING.md#53-a-render-failed-and-the-panel-is-asking-for-one-click),
  [#79](docs/TROUBLESHOOTING.md#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency),
  [#84](docs/TROUBLESHOOTING.md#84-a-sol-attn-render-refuses-with-a-waiver-card-or-stalls-on-its-first-call),
  [#95](docs/TROUBLESHOOTING.md#95-a-sharded-nvfp4-render-refuses-with-a-waiver-card-about-activation-scales)).
- A load that does not fit because a model loaded earlier is still
  held now says so: "the old model (`<name>`) is still loaded on `<box>`". When a
  clear of the attached mesh would make room on every short box, the panel
  raises an Old model in the way card whose Clear and retry runs the same reset
  as Reset attached mesh, then you queue again. Its Always clear and retry
  checkbox, the toggle of that name under Consents and waivers, or
  `DGXM_ALLOW_CLEAR_RETRY=1` on the driver lets the driver clear and retry by
  itself, once per load. The card writes no consent and no ledger row, and the
  load is priced again on the fresh Workers. Both the cross-rank agreement and
  the loader's own check raise it, and the agreement's slab rescue card now
  names a held model too. A one-GPU fleet or a Fleet job, whose Worker prices
  its own load, names the memory a model loaded earlier left behind and Reset
  attached mesh instead. On 2026-11-04, 19 of 20 template errors were this
  case ([TROUBLESHOOTING #53](docs/TROUBLESHOOTING.md#53-a-render-failed-and-the-panel-is-asking-for-one-click),
  [#93](docs/TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)).
- A load whose UNET loader casts the weight dtype is now priced before it
  loads. The capacity checks used to skip a cast, because file size does not
  say how big the cast copy is, and admit the load with no figure; on
  2026-11-05 `dgx-monarch-wan22-t2v`, which casts both DiTs to bf16, loaded its
  second DiT on a head with 12.2 GiB free and only a test watchdog stopped
  it. The price now reads the file's header for the size of the copy the cast
  builds and charges it in place of the file, beside the host copy and the
  floor, so a short box refuses before anything loads and says what would fit.
  For a cast that keeps the width, as wan22's fp16 to bf16 does, the figure is
  the one an uncast load gets (60.9 GiB for each wan22 DiT). A cast load offers
  no slab rescue, since a slab under a cast keeps the cast copy beside the
  file; `slab_weights=on` refuses a cast it cannot price, and the explicit
  stock refusal no longer suggests it. An old model held in the way still
  raises its card, which now credits a cast model the copy its cast built.
- A load that replaces the stock model in its own slot is now priced after
  the Worker drops that model, which it always does first. The agreement used
  to count both copies; with its cast priced, wan22-t2v's stage 2, a swap over
  stage 1's DiT, would then refuse at 58.7 GiB available on a fresh pair, and
  each stage of a warm re-queue would ask for a clear. A LoRA change on the
  same file is the same credit. A model in the other slot, a slab resident and
  the arena a stock load keeps still count
  ([TROUBLESHOOTING #5](docs/TROUBLESHOOTING.md#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc),
  [#93](docs/TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)).
- The capacity refusals, the Old model in the way card and the driver's
  capacity log line name a box as the head (where the driver runs) or the
  sibling, the way the docs do. Before, one refusal could name the same box by
  its host name, by the address cluster.toml gives it, and as "rank 0", so on a
  pair configured by address the card read "is still loaded on" and an
  address. Now it reads "The old model (flux1-dev) is still loaded on the head
  and qwen_image_2512_fp8_e4m3fn does not fit beside it. Clear the Sparks and
  run again?". With more than two boxes each other box is "the sibling at" its
  host name, and a fleet on the driver's box alone is "this box". The FSDP
  clean-reload refusal and the refusal for a Worker actor a restart left
  undeliverable name their boxes the same way, and the loader's charge note
  says "a Worker on this box" where it said "co-resident rank 0"
  ([TROUBLESHOOTING #93](docs/TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box),
  [Concepts](docs/CONCEPTS.md#the-machines-and-the-processes)).
- A Worker's own refusal names no host either. Its sentence says "here", and
  the driver opens it with the box that refused: "On the sibling, stock
  residency cannot load p-h3-image_bf16.safetensors here: the load needs ...".
  On one box, where the loader card says "this box", it reads "here" with
  nothing before it. The slab, comfy-managed, rescue and LoRA bake walls read
  the same way, and so do a model file missing on one box, whose error opens
  "On the sibling, actor call dgxm_worker.load_model failed." above "model ...
  was not found here", and a sampler or scheduler one box's ComfyUI lacks. A
  Fleet job takes the box of the actor it went to, and the Fleet timeline's
  rows read "the head" and "the sibling" where they read "box 1" and "box 2"
  ([TROUBLESHOOTING #93](docs/TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box),
  [Concepts](docs/CONCEPTS.md#the-machines-and-the-processes)).
- The error a sampler, Fleet KSampler, a UNET loader or Identity Gate raises for
  a refusal ends with its sentence and the card's plain words. It no longer
  ends with the measured numbers and the consent block as JSON: the card is
  already raised when the driver receives the refusal, and ComfyUI's log keeps
  both blocks. Studio's Queue row offers no Grant and retry for such a refusal;
  grant it from Operations, consent apply, which lists the driver's pending
  requests ([TROUBLESHOOTING #53](docs/TROUBLESHOOTING.md#53-a-render-failed-and-the-panel-is-asking-for-one-click),
  [Studio](docs/STUDIO.md#read-a-failure-and-grant-a-consent)).
- A LoRA change on a BF16 model the Workers already hold, with `lora_low_rss`
  off as the Wan-Animate 2 BF16 templates set it, no longer stalls, and no
  longer ends in a refusal with nothing to click. Adding a LoRA to a bare base
  loads base and LoRA fresh instead of copying the whole model off the GPU
  first, at the same price: on the memory-saver template that copy took 230 s,
  and a fresh load of base and LoRA 17 s. And a change refused because the host copy the held LoRA keeps holds the
  memory now offers the Old model in the way card, "The model loaded earlier
  (wan_animate_2_bf16) holds about 29.6 GiB on the head that this change needs.
  Clear the Sparks and run again?", when a cleared box would hold a fresh load,
  with `lora_low_rss` off the stack's bake included.
  This is the LoRA case of the credit for a load that replaces the stock model
  in its own slot
  ([TROUBLESHOOTING #18](docs/TROUBLESHOOTING.md#18-first-lora-change-on-a-quant-model-is-one-time-slow-historical),
  [#93](docs/TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)).
- A classic LoRA change checks room for every known file read while the old model is still loaded, even on one rank. The fleet names the affected slot.
- On two or more machines and with `lora_low_rss` on, a LoRA change on a model
  the Workers hold as slab or as FSDP shards is no longer priced as a second
  whole load. The Workers swap the stack in place, so the fleet now asks for
  the new LoRA files, room for one weight and the floor. A 60 GiB model with 47
  GiB available used to refuse every change of strength until the mesh was
  reset. A render with an unconditional model now names the box that did not
  answer in time, where it used to end in a plain timeout, and a refusal too
  long for the prompt is cut in the middle and logged whole, where it used to
  fail with a text length error and skip Always clear and retry. CPU tests; the
  memory figures have not been measured on hardware ([TROUBLESHOOTING
  #93](docs/TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)).
- A missing LoRA file size no longer hides the other reads when a Worker prices a fresh bake, an in-place bake or a reload after a clear.
- A Worker keeps known LoRA sizes through each slot's quote and checks them again before a swap.
- A fleet refusal identifies the unconditional slot when its placement needs more room.
- Clear and retry checks the fresh LoRA bake and the other slot's cost in load order. A managed refusal no longer reports a classic bake price.
- A new strength, a new order or a LoRA removed on a BF16 model the Workers
  hold with its LoRA, with `lora_low_rss` off, is admitted without a click
  where it fits. The change reuses ComfyUI's host copy of the patched weights,
  which the Workers now report, and the price counts it as held, while it
  still charges the LoRA files the change reads again: on the pair, the
  Wan-Animate 2 strength change from 1.0 to 0.8 needs about 8.7 GiB where it
  needed 38.6 GiB and raised Old model in the way. On one Spark the same change
  took 0.8 GiB, about the LoRA file it reads again, and rendered a fresh load's
  latent. A LoRA the held stack lacks keeps the old price and the card. And a
  re-queue whose UNET loader ComfyUI kept from an earlier queue is now priced
  at the sampler or at Identity Gate (DGX Monarch), by the loader's own price
  for what is not yet held, with the encoders whose encodes have run out of
  the load window, so a short box gets the loader's refusal and what
  would fit, where only the Worker's wall answered before ([TROUBLESHOOTING #52](docs/TROUBLESHOOTING.md#52-driver-side-footprint-preflight-refused-a-render),
  [#93](docs/TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)).
- With ComfyUI's `--max-concurrent-workflows` above 1, what the UNET Loader
  priced for a prompt no longer counts once another prompt has run beside it: its
  encodes and loads on the driver are checked against the memory free then, and,
  with the topology at `auto`, the sampler prices the graph again, where both
  were skipped however much the other prompt had loaded. At the default of 1
  nothing changes ([INSTALL](docs/INSTALL.md#upgrading-from-140)).
- The Ideogram 4 template keeps its JSON caption in a Text (Multiline) node
  wired to CLIP Text Encode. Typed into CLIP Text Encode's own box, the
  browser's dynamic prompt pass stripped every brace pair on Queue, so a
  browser render sent broken JSON while API submissions, the sweep and Studio
  sent the caption as written. App Mode and Studio show the caption as the
  prompt field ([MODELS](docs/MODELS.md#model-ideogram4)).
- Template Notes describe the identity gate as it runs: proof renders of at
  most two steps on the graph's own mesh and topology, before and after the
  swap or reload under test, plus one with slab off when slab is on, never a
  stock single-GPU load. The Identity Gate's Note and steps tooltip
  call a PASS a finite check instead of saying 2 steps prove as much as 20.
  Notes no longer say FSDP refuses fp8, int8 or fp16 files or that Anima's
  adapter makes it refuse; the Flux 2, Kandinsky 5 Pro and Anima Notes state
  the FSDP launch and LoRA rules, and each keeps its own hardware limits.
- Studio waits up to 280 s for actors recycle and consent apply, 20 s past the
  260 s the driver allows an attached-mesh reset, so a reset that takes longer
  than 20 s records the driver's receipt instead of unknown. Other driver
  requests still wait 20 s, and a lost answer still records unknown
  ([Studio](docs/STUDIO.md#install-and-start)).
- The ComfyUI panel rebuilds a consent card or an active grant that the driver
  replaced under the same key and count, so Accept, Dismiss and Revoke send the
  id the driver serves now, and the card shows the driver's current text.
  Before, after another tab dismissed a card and the render raised it again,
  the first Accept in the first tab was refused
  ([TROUBLESHOOTING #53](docs/TROUBLESHOOTING.md#53-a-render-failed-and-the-panel-is-asking-for-one-click)).
- A workflow or template that names a model, LoRA, sampler, scheduler or option
  this ComfyUI does not list opens in ComfyUI with that name kept on its DGX
  Monarch node, and ComfyUI refuses the prompt until you select one it has.
  Before, the node took the first file in the list, or the option's default,
  with no message: the render used another file, and the next save lost the
  name ([QUICKSTART](docs/QUICKSTART.md)).
- The ComfyUI panel says how a consent click ended. A click the driver refuses
  as it withdraws the card keeps its reason on screen until you queue again,
  the panel waits 30 s for an answer the driver can take 20 s to give (it
  waited 15 s), and "Queue this graph again" says "queued" only when ComfyUI
  accepted the prompt ([TROUBLESHOOTING
  #53](docs/TROUBLESHOOTING.md#53-a-render-failed-and-the-panel-is-asking-for-one-click)).
- The ComfyUI panel's "always" box belongs to one card: a card that replaces
  one dismissed here or answered in another tab, or one whose dismiss
  failed, starts unchecked, and the same card keeps its check across polls.
- A greyed row under Consents and waivers says that its checkpoint or a LoRA
  file is missing, changed or on a disk mounted again. It said the checkpoint
  had changed in every case ([TROUBLESHOOTING #53](docs/TROUBLESHOOTING.md#53-a-render-failed-and-the-panel-is-asking-for-one-click)).
- When Studio cannot cancel a running job because the driver has no
  prompt-specific route, every request that joined the cancellation stays
  unspent, as the first one did. Before, a second request that joined while the
  first waited for the driver replayed as not found
  ([TROUBLESHOOTING #124](docs/TROUBLESHOOTING.md#124-studio-refuses-a-submission-retry-upload-cancellation-operation-or-update)).
- Studio's grid cell Inspect full submission and Export cell, and the grid
  exports, keep every digit of a whole number above 9007199254740991, such as
  the third seed of an incrementing grid that starts at 9007199254740991. The
  parameter differences under a comparison tell two such seeds one apart, and
  compare a field nested deeper than 12 levels as one value and say so, where
  such a field used to drop out of the table
  ([Studio](docs/STUDIO.md#working-with-workflows)).
- Studio's Validate every cell stays off, and the line beside it says why,
  while a grid axis value is a whole number outside -9007199254740991 to
  9007199254740991, or the base seed of an incrementing grid is above
  9007199254740991. Beyond that safe range two different seeds can become
  the same number in the browser
  ([Studio](docs/STUDIO.md#working-with-workflows)). Reuse settings accepts
  a recorded float such as `1e22`. A grid axis accepts it when the browser's
  exponent form preserves the decimal value.
- Both grid axes now refuse overflowing exponents and decimals that would
  change during transfer, even inside a list or object. The preview sends
  the checked values. An overflow could previously become null.
- In `dgxm top`, a paused or scrubbed view shows the run story of its own tick
  once the one-hour history is full. Before, pausing again at the same place
  could show the story from the earlier pause ([TUI](docs/TUI.md#record-and-replay)).
- Studio's metric history leaves out a reading whose host or rail clock runs
  more than 5 s ahead of the companion's, as it already left out such a sample.
  Before, one Worker clock ahead of the driver put a future point in that
  host's chart and hid every corrected point until real time caught up
  ([Studio](docs/STUDIO.md#workspace-controls-and-media)).
- Returning to Operations, Library or Grids keeps the latest pending request.
  Late replies to a closed panel can no longer replace or erase its recovery
  details or start a download. Reconnect keeps Queue and Generate locked
  until the active request finishes.
- Studio keeps the companion's result visible when browser storage cannot
  clear a saved request. Before, a refused library import could still be
  sent again without a fresh review. Studio warns if reloading the page
  could bring back an old request.
- Studio's Operations panel applies only the plan reviewed for the action and
  values on screen. Studio checks the fields again when restoring a saved plan
  and blocks requests for actions no longer offered.
  Before, choosing a second action while the first review
  was still loading left the form on the second action and Apply on the first
  one's plan, so Apply could run an action other than the one shown
  ([Studio](docs/STUDIO.md#state-reconciliation-and-limits)).
- Studio's Operations panel frees itself after a definite refusal of an apply:
  a plan that is gone, already used, in need of a new review, or whose key
  belongs to another request. Before, those four answers left the panel locked
  until the tab closed. For a first attempt it says the request was not
  applied and points to the receipts. For a retry of a request whose outcome
  never arrived it says that the earlier attempt may have run and to check
  the host itself, since a companion on a new state folder holds no record of
  it. "Use its key and id" is off while an apply is in flight or pending. The
  panel no longer adds a second period to "Record not found." It preserves
  punctuation inside closing quotes and brackets and says when a failed
  request returned no error details.
- Studio keeps every digit of a whole number above 9007199254740991 in a
  library export and import, in a management plan and in a full operation
  receipt, on screen and in the file. Before, the browser read those numbers
  as doubles, so a seed a script recorded came back as another seed.
- Studio writes compact library exports and preserves floating-point values
  such as `1e+20` in their original form. The page checks that the initial
  import review fits in 4 MiB before writing a file and checks the complete
  request again with conflict choices. Expanding numbers or adding indentation
  used to make some exports too large to import
  ([Studio](docs/STUDIO.md#state-reconciliation-and-limits)).
- Studio lists every record it let you save. The companion counted a page's
  records with each non-ASCII character escaped, and the save check counted
  them as the browser does, so a catalog of accented or Chinese text could be
  saved and then not shown whole.
- Studio's preview ignores the old `mode` field of a saved style whatever it
  holds, as the guide says; it refused any value but `append` and `template`.
  A LoRA stack no longer fails a preview with HTTP 500 when the draft holds a
  same-named input of another node, and an API workflow whose node inputs are
  not an object is refused with the node's id, where it gave HTTP 500.
- Studio's library import drops the earlier plan and its confirmation as soon
  as another file is chosen or another review starts. Each new plan needs a
  fresh confirmation, even when only the repair list changes. A refused
  import takes its plan with it.
  Before, confirming one library and then choosing a file that could not be
  read left Import on and sent the first library. The same file can now be
  chosen again after a correction.
- Studio's Import JSON, Import draft and workflow text editor refuse a file
  whose whole number the browser would hold as another number. They name up to
  five examples and count any others. Before, the number loaded rounded with
  no word, and the draft sent and exported the rounded one
  ([Studio](docs/STUDIO.md#working-with-workflows)). A draft, workflow or
  library file that holds a float too large for a double, such as 1e400, is
  refused. Library transfers keep integer literals of up to 4,300 digits
  even when a double would overflow. Deep nesting no longer switches the
  reader to rounded numbers.
- Studio's grid cell list and cell detail show every digit of a cell's seed.
  Before, an incrementing grid whose seeds passed 9007199254740991 showed two
  cells with one seed.
- Studio's Validate every cell also stays off, and says why, while an
  incrementing grid has no seed input chosen or its base seed is not a whole
  number from 0 up, and the base seed box keeps its seed when it is emptied.
  Before, the companion refused such a grid only after the request. An
  excluded cell number the browser cannot hold exactly is refused, and a
  refused grid submission or retry reports its reason even when the browser's
  session store cannot be written. While the base seed box shows text that is
  not the grid's base seed, such as 1.5 typed over a seed, the line beside
  the button names the box and the seed in use, and the button stays off
  until the box is corrected or left. A box left that way shows the seed
  again, and a line says which text it did not take. Before, the box could
  show 1.5 while the grid held 1, and nothing said so. Studio checks the
  decimal digits of both seeds and exclusions before rounding can turn a
  fraction into a whole number.
- Studio's grid retry button reads "Retry N selected cells", and a selected
  lost cell gets a note that Studio cannot tell whether it ran. Before, the
  button called every selected cell failed or cancelled.
- Studio starts no download for a video tile that left the page before its
  turn, or as it got it. Before, such a tile still downloaded the whole video,
  up to 64 MiB.
- Studio's Disconnect and forget token also lets go of the job the viewer
  followed, the chosen result and comparison, the asset editor's upload
  receipt and the drawn video posters. Another owner token accepted in the
  token form, after the companion refused the held one, does the same; a
  reconnect to the same running companion with its valid token keeps them.
  Every companion restart issues a new token. When a session ends, Studio
  drops an asset still being prepared and ignores replies to uploads it
  already sent.
- Studio drops a reply, and a failure, that a newer request overtook in the
  Records project list, the Queue history search, the Queue row request and
  the asset editor's image decode. Before, the older one could write over the
  newer list or report an error that was not about it. The output library
  reads its list again after Reconnect.
- Studio follows a job the companion accepted even when the status read just
  after it fails. Before, that failure showed as an error, left the draft
  dirty and did not follow the job, so a second Generate rendered it twice.
- Studio's parameter differences no longer read two submissions of different
  shape as the same: an empty list against a missing field, a key that holds
  a dot against a nested key, or a list against a map keyed by its indices.
  A list item's path now reads `loras[0]` where it read `loras.0`
  ([Studio](docs/STUDIO.md#working-with-workflows)).
- A number box emptied in Studio's Create stays empty through the next
  inspection. Before, the workflow's own number came back on its own and
  lifted the "Enter a finite number." block.
- Studio's asset upload no longer sets an input again that was cleared, or
  edited, while the upload ran.
- If Studio refuses a replacement image, an earlier file still decoding
  can no longer replace the painted source or hide the refusal.
- Studio clears the previous mask when a replacement source image loads,
  even if you reopen Assets while it loads. When both images had the same
  dimensions, uploading a mask could previously send the old paint.
- Studio's Create bounds how far it opens nested reused subgraphs, at 10,000
  nodes in one workflow, and says when it stopped. Before, a workflow file
  under 3 KB whose definitions each held two instances of the next could ask
  for millions of nodes and hang the tab. The bound is the companion's own,
  and the note distinguishes the earlier check of stored nodes, which
  includes unused definitions, from the check after expansion.
  Create also reads a reused subgraph's links once, not once for each
  instance. It skips an instance that would take the root and open instances
  past 200,000 wired inputs. A smaller instance can still open later.
  Before, a file of about 400 KB with 1,000 instances of a definition that
  held 20,000 links kept the page busy for seconds, and a 1 MB one could
  exhaust the tab's memory. A wire's source is found once, however many
  inputs read it. Before, a 156 KB file under both bounds, with thousands of
  inputs at the end of a row of 250 reroutes, kept the page busy for about
  ten seconds. A workflow past both bounds now gets the note about nodes,
  which is the bound the companion refuses at.
- Studio's Undo on Create stays available after a render. Before, a render
  turned it off although the earlier draft was still held.
- A Studio dropdown whose saved value the driver no longer offers shows
  Choose an available value. Before, the box was blank. Choices with the
  same spelling now show their types so that selecting text such as "1"
  cannot select the number 1 instead. Studio distinguishes a literal label
  such as "1 (number)" from a generated one. Clearing the selection no longer
  substitutes an empty string when that string is an option.
- Studio distinguishes a leading empty key in a comparison from a missing key.
  Reused workflow definitions share socket lists. Studio indexes host inputs
  by name and bypass inputs by type to avoid scanning every input for each wire.
- Ctrl/Cmd+K no longer opens Studio's command palette on the Connect screen.
- Studio hands the page a media file's type only when it is a named raster
  image type or in the video or audio family; any other type, SVG included,
  arrives as plain bytes. No path opened such a file as a document before;
  the list is closed on purpose ([Studio README](studio/README.md)).
- Studio's grid tutorial no longer says that every difference between the two
  pictures comes from the steps: two runs of the same settings are not
  guaranteed to match pixel for pixel.
- Studio's page no longer loses or misstates what it holds. A reconnect keeps
  Undo, the Workflow choice, the tab you opened and JSON typed on Layout, and
  Undo brings back the Workflow choice; before, a reconnect replaced the draft
  Undo held with the current one. A sign-in link pasted over the open page
  signs it in; before, nothing happened. Zoom out and Zoom in start from the
  size Fit shows; before, they started from 100%, so Zoom out could make a
  large output larger. Operation receipts start with the newest. An experiment
  opened from Library loads when it belongs to another project. An appended
  style no longer resets Library's project filter, and Edit on a saved style
  opens its prompt. The telemetry sample you inspect stays the same reading.
  The LoRA list says when it shows only 100 entries, and Recent Outputs when it
  shows only the newest eight. Review settings names the
  seed inputs that another node feeds and the seed policy leaves as they are,
  and says when text with braces or comments goes out as typed, which ComfyUI's
  page would rewrite. The number of an Int node or a primitive that feeds only
  seed inputs reads Random each run under the Random policy. Use this seed
  fills an Int node's number, and a primitive's when it is the draft's only
  seed field and the output has one recorded seed. When the viewer shows no
  output of a job that ended, it says whether the job has one to choose, or
  that it finds no image or video, and names a saved file that Studio does not
  list. Reuse settings says when it loaded nothing because the workflow, its
  values or the connection changed, and an uploaded input says that it has no
  recorded settings ([Studio](docs/STUDIO.md#working-with-workflows)).
- Studio lists the saved images and videos of the formats
  [STUDIO](docs/STUDIO.md#workspace-controls-and-media) names, whatever key a node
  reports them under, and the job's record counts the other files, such as FLAC
  audio, and names the first 32. Outputs with a colon in the name or folder, as
  `%date:yyyy-MM-dd%` leaves it, and MKV, AVIF and EXR files no longer vanish.
  Queue's search and the Model
  filters find text outside ASCII and quoted phrases. A saved file opens in
  ComfyUI with the settings that ran, in the layout of the workflow, also when
  a subgraph shows the seed on its outside. When Studio cannot set a value in
  the workflow, as for a LoRA loader it added or for one outside seed that
  feeds two samplers under the Random seed policy, or when the job started from
  Reuse settings, the file carries only its prompt, and a custom node that
  needs the workflow while it runs fails in that job. The Random seed policy
  also changes a seed that ComfyUI's Int node feeds. A 16-bit grey upload keeps
  its shades instead of turning white, and an unreadable EXIF block no longer
  fails an upload ([Studio](docs/STUDIO.md#working-with-workflows)).
- Studio reads the widget values saved on a subgraph as ComfyUI does. A text,
  number, switch or choice input of a subgraph that feeds only a plain socket,
  ahead of the widgets, used to move each later value by one place, so a wrong
  prompt or size could go to the render with no message. Image, model and other
  such inputs never did this. Subgraphs with the older `proxyWidgets` list,
  which many stock ComfyUI templates and blueprints have, and a primitive node
  on a list of choices no longer stop the workflow. Values that do not fit
  still refuse, and the message names the subgraph node
  ([Studio](docs/STUDIO.md#working-with-workflows)).
- Studio lets you change a choice inside a subgraph, such as the resize type of
  Resize Image/Mask, when its width or height comes from the subgraph node or
  from another node, as in the stock Depth to Video and Motion Transfer
  blueprints. It refused every such change that drops one of those inputs
  ([Studio](docs/STUDIO.md#working-with-workflows)). The ComfyUI sidebar no
  longer shows `verify fails 0` for a Worker that holds no model, and a rail's
  rate goes once its box has stopped answering, as in `dgxm top`
  ([TUI](docs/TUI.md#what-it-shows)).
- Studio's Library has a Remove button on each record, which asks once more
  before it deletes. A kind that held 2,000 records or filled the 8 MiB window
  took no new record and told you to remove some, which nothing could do. A
  project that a record or an output still names is kept, and the refusal
  counts them. Generate and a grid review now refuse a project that is not in
  the library, such as one named by an old preset
  ([Studio](docs/STUDIO.md#state-reconciliation-and-limits), [TROUBLESHOOTING #124](docs/TROUBLESHOOTING.md#124-studio-refuses-a-submission-retry-upload-cancellation-operation-or-update)).
- A record that another tab removed while its form was open in Studio's Library
  can be saved again from that form. The refusal said to save it as a new
  record, but Save sent the old revision each time and was refused, and Cancel
  edit cleared the text. The first Save is still refused; the next one makes the
  record again, with the text, the projects and the content the form holds
  ([Studio](docs/STUDIO.md#state-reconciliation-and-limits)).
- Studio keeps a download ready for a minute after the click. It let the file go
  after one second, so a browser that reads it later, as when it first asks for
  a folder or a phone hands a video to an app, could save nothing. This covers
  the Gallery's download and every exported JSON file.
- Fix: a small Studio job no longer reaches ComfyUI's queue before a job with a
  very large prompt that was submitted first. Studio sent both at once, and
  ComfyUI numbers a prompt only when it has read all of it. Studio now sends
  one prompt at a time. A retry can still be passed by a new job.

### Compatibility and verification

- Kandinsky 5 image and video now follow ComfyUI's output size after CFG padding and use its query and key helper under sequence parallelism. Models with baked timesteps remain unsupported.

- torchmonarch moves from 0.7.0 to 0.8.0, and keeps its default of spawning
  actors directly. A GPUWorker that fails as it starts now fails the start-up
  wait itself, and the bring-up error opens with the Worker's own exception
  line ahead of Monarch's supervision text. Reset, Recycle, detach and a
  failed setup's rollback stop the Worker actors with their reason before the
  processes, so a call still in flight reads "stopped: dgx-monarch recycle"
  and the like, where 0.8.0's process stop alone gives "stopped: parent
  draining". The proc stop that can follow a lost Worker host now waits
  Monarch's two stop limits plus 10 s, 100 s at their defaults and never
  more: 0.8.0 holds it behind a status query of the dead host for up to 1
  minute, so the old 30 s wait timed out and, with the host unreachable, the
  next mesh refused until ComfyUI restarted. The group teardown before it
  keeps its old wait. The stop of a failed mesh creation's cleanup, and of a
  failed bring-up's rollback, waits Monarch's state limit plus 5 s, 65 s at
  its defaults. Over loopback, with a Worker loop killed on a single-host
  fleet, a stop sent more than about 8 s after the loss confirmed once
  Monarch's state query of the dead host ended, so that cleanup left no
  ComfyUI restart to do; one sent sooner still ends unknown. A powered-off
  box or a cut link was not measured. On two Sparks, with one whole Worker
  service killed during a fleet's bring-up (dev `7e0a3b0` on 2026-12-01 and
  `30937bf` on 2026-12-08), the render failed about 35 s after the kill, and the
  next one rendered with no ComfyUI restart in 7 of 8 runs; in the eighth two
  renders refused first
  ([VALIDATION](docs/VALIDATION.md#pair-runs-late-1-5-0)). Where
  the lost host sits beside a live one the stop does not confirm, and these two
  cleanups then wait up to 65 s for the same unknown outcome, where 0.7.0
  waited 30 s and 60 s. When the lost host's procs sit beside a live host's,
  0.8.0 ends the stop about 30 s after the stop starts (up to 90 s when the
  stop follows the loss within a minute) without confirming them, and never
  completes it. The pack spawns every proc mesh under a name of its own and
  registers every proc stop it issues, so Monarch's report on that stop, and
  no other, ends its wait at once, with the outcome a timed-out stop gives.
  On one machine over loopback, a render 40 s after a Worker loop died
  refuses in 57.5 s (0.7.0: 57.0 s; without that change, 124 s), and a call
  in flight when a Worker loop dies refuses in 97.5 s (0.7.0: 97.1 s), the
  stop then following within a minute of the loss. Late failures from a
  mesh the driver is stopping or has stopped, from Monarch's internal
  `log_level` and `setup` meshes, and Monarch's report on a proc stop of the
  pack, including one that arrives after that stop's wait gave up, as after a
  heal's 2 s stop, now log at INFO with no toast; a live Worker mesh's
  failure is still an error with a toast. Creating the Monarch
  client no longer changes ComfyUI's root log level, which 0.8.0 sets to
  INFO. 0.8.0 builds every rank's launch command before it starts any
  process, so a command that refuses now ends the bring-up with its rollback
  confirmed and nothing to stop. 0.8.0 starts OTLP export from
  `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT`, `..._METRICS_ENDPOINT` or
  `..._TRACES_ENDPOINT` alone and adds spans to every export, so the driver
  refuses those three variables, actors start without them and the Worker
  loop drops them; `otlp_logs = true` now acknowledges the spans too
  ([TROUBLESHOOTING #119](docs/TROUBLESHOOTING.md#119-a-mesh-build-or-worker-start-refuses-on-an-ambient-environment-variable)).
  The weekly torchmonarch canary watches `Handle`, which replaced
  `PythonTask` under every returned Future, and the Monarch names production
  code uses that it did not list before, among them those the teardown, the
  fault hook and the root log level guard rest on. Its CPU smoke now also
  checks a spawn with a bootstrap, the faults a dead proc of it raises, the
  two bring-up failures the factory reads and where the root log level
  changes, and Monarch's stop report for a lost rank beside a live one on two
  loopback Worker loops, and it records direct spawn and the two stop
  limits. It installs Torch 2.15.0, and its
  checked baseline comes from its own run. Local CPU checks and native loading
  pass on 0.8.0, and dev builds ran on it on two Sparks from 2026-11-24 to
  2026-12-15 ([VALIDATION](docs/VALIDATION.md#pair-runs-late-1-5-0)); the
  release candidate has not.
- Stock xFuser 0.8.0 from the package index replaces the local
  `0.7.0+dgxm.npuimport1` build: 0.8.0 guards the NPU ring import that stock
  0.7.0 made while it built CUDA attention, which closes issue 3.
  `tools/build_xfuser_compat_wheel.py`, its test, its CI steps and its INSTALL
  blocks are gone; `scripts/setup_env.sh`, INSTALL and CI install 0.8.0 under
  the torch constraint. The requirement reads `xfuser>=0.7.0,<=0.8.0`, since a
  local label never takes part in matching and no range names the patched
  build alone, and `src/dgx_monarch/xfuser_build.py` holds the exact list.
  `dgxm doctor` gains an `xfuser` row on the driver and on each Worker host,
  which fails on any other build and warns on the patched build with the line
  that moves it, and an `xfuser build match` row. The Gate's runtime identity
  now names the xFuser build beside torch and CUDA, read from package metadata.
  Gate protocol 14 does not change: the added field already makes every older
  row read stale through the existing context rule, as the torch build did, so
  a saved row never vouches across builds and nothing else is burned. Stock
  0.8.0 will not build the FA or FA3 attention without flash-attn 2.7.0 or
  FlashAttention-3, where 0.7.0 built it and failed only where it ran: the
  Worker holds that failure, so a cfg, dp or single render with FA chosen sets
  up and renders as before, and a sequence parallel one refuses class P at load
  in the pack's words, never with xFuser's ImportError at setup. That refusal
  names the package to install, then Reset attached mesh or a ComfyUI restart,
  because xFuser looks for the package once, when a process imports it. A
  reading of the modules the render path reaches finds no change to attention
  math, and `sync_ulysses` stays inert. The pair's fidelity controls that
  compare 0.8.0 with the patched build (a Ulysses, a cfg2, a ring and a
  compiled render, and FA on cfg2 and uly2) have not run yet
  ([TROUBLESHOOTING #104](docs/TROUBLESHOOTING.md#104-worker-setup-refuses-the-installed-xfuser-or-doctor-warns-about-it)).
- This release needs ComfyUI 0.45.0 or newer. ComfyUI 0.45.0 changed the
  MiniMax H3 output head to take one sigma grid per stream, and the sharded
  H3 forward now passes those grids, built as stock builds them. It reads the
  head's form when it binds: under sequence parallelism, a stacked PDD head on
  an older ComfyUI, or a head form it does not know, refuses class P before the
  render, where 1.4.0 failed inside the head. Every listed H3 and p-h3-image
  file has a one-block head and renders as before. The sharded block loop also
  pops the prefetch queue with stock's block scope, so ComfyUI's malloc graph
  under comfy-managed residency plans each block as stock's forward does ([TROUBLESHOOTING #147](docs/TROUBLESHOOTING.md#147-a-minimax-h3-render-refuses-or-fails-in-its-output-head-after-a-comfyui-update)).
- The comfy canary's outside forward modules seam passes on ComfyUI 0.45.0
  again. UltraTex made Flux's `extra_conds` call `preprocess_token_masks`, and
  the seam now holds a table of such calls that touch no module and no
  parameter: it runs the call on a tiny real Flux with every parameter watched,
  so the canary fails the day upstream makes it reach one. The conditioning
  wire seam also holds UltraTex's view grid, masks and view list
  ([ADAPTERS](docs/ADAPTERS.md#flux-family-view-conditioning-ultratex)).
- docs/CAMPAIGN_COLUMNS.md types `legs.probe.message` and
  `legs.resident.message` as text: their values open with a plain `[dgxm:...]`
  tag and are not JSON arrays. A column now types as JSON only when every value
  parses as one ([CAMPAIGN_COLUMNS](docs/CAMPAIGN_COLUMNS.md)).
- The hardware checks of 2026-11-03 to 05 are in the docs. p-h3-image and
  Wan 2.2 TI2V 5B are HW: all three p-h3-image DiT files on one rank match
  stock and on uly2 match one rank, its LoRA route matches stock, and the
  BF16 template refuses on one Spark before anything loads and renders each
  way the refusal names but the INT8 ConvRot DiT; at its 20 steps Wan 2.2
  TI2V on one GPU matches stock and on uly2 matches one GPU. VALIDATION gains
  the template release
  test of 2026-11-04 and what #139 fixed, the other 32 FP8 compute cells
  (HunyuanImage 2.1's plain FP8
  stays inside the floor on `fp8_ops` and the Ideogram4 fp8_scaled pair does
  not, against BF16; `fp8_matrix_mult = "on"` stays unsafe), Worker-assisted
  VAE decode on Wan 2.2 TI2V and both HunyuanVideo VAEs with its fail-open,
  warm, short-of-memory, 362-frame and Clear VRAM checks, the MiniMax H3
  context windows, the ComfyUI 0.44.0 rows, the BF16 rescue's other forms,
  the pipelined unload, the Old model in the way card, the cast and swap
  credits, and a LoRA change on a held base. The torch 2.15.0 ladder passed
  steps 1 to 10 on the pair on 2026-11-05 and 06, and this release ships on
  torch 2.15.0+cu132. Ideogram4's MODELS row now says its fp8_scaled pair
  reads 0.161 against the BF16 pair, from the file's quantization, and the
  p-h3-image template's note says what its edit's hardware record shows.
  The template release test on torch 2.15 ran whole on dev `07cc636`, an
  earlier build than the one this release ships, on 2026-11-15 and passed, as
  it had on dev `f297c70` on 2026-11-14: of 75 templates 73 rendered and 2 were
  skipped and rendered in a second leg with a public LoRA, with no reading under 8 GiB
  ([VALIDATION](docs/VALIDATION.md#release-test-v5-07cc636)). Still NOT RUN:
  LTX 2.3's decode split, a Worker on ComfyUI 0.43 with context windows,
  every layout at world 4 and the full sweep runbook
  ([VALIDATION](docs/VALIDATION.md#release-test-2026-11-04),
  [VALIDATION](docs/VALIDATION.md#torch-2-15),
  [MODELS](docs/MODELS.md#model-p-h3-image),
  [MODELS](docs/MODELS.md#model-wan-2-2-ti2v-5b)).
- comfy-kitchen 0.2.41, the release ComfyUI master now pins, joins the INT8
  GEMM kernel's validated set, so an install that follows that pin keeps the
  kernel on instead of running every INT8 linear on CUTLASS with a WARNING.
  0.2.41 changes no INT8 or W4A8 code, and the kernel's GPU check matched 240
  of 240 cases on it. The render comparison was not rerun: a release now needs
  one only when it changes the INT8 path. The comfy canary's comfy-kitchen check, red against ComfyUI
  master, passes again ([Models](docs/MODELS.md#int8-gemm-kernel),
  [VALIDATION](docs/VALIDATION.md#int8-gemm-kernel-comparison-2026-10-28-and-29)).
- ComfyUI master gained two grouped INT8 formats on 2026-11-23, `w3a8_int8`
  and `w5a8_int8`: 3 and 5 bit weights on the layout `asym_w4a8_int8` and
  `w6a8_int8` use (ComfyUI commit a88593173). The pack's list of the formats
  that quantize no activation lacked them, so it left a Linear of either
  unwrapped. Outside inference mode, where a Worker samples, a 3-D input whose
  strides do not chain then took the route that dequantizes the weight: on
  CPU about four in five outputs of such a Linear differed from stock's. Both
  formats are listed now, and each gives stock's bits through the wrapper.
  The comfy canary's weight-only linear dispatch seam, red against ComfyUI
  master since that day, passes again. It now runs a row for every format by
  name: comfy-kitchen packs the weight at the format's own width, ComfyUI's
  loader loads it under the format's name, and three views through the
  wrapper must equal stock's result bit for bit. The newest release, 0.46.3,
  lacks the two formats, and the same code passes there: every format ComfyUI
  lists must be in the pack's list with ComfyUI's layout, and a format the
  pack lists that a ComfyUI does not know must name the ComfyUI commit that
  adds it. That allowance ends by itself: the canary's release entry fails,
  naming the entry to drop, as soon as the newest release lists the format.
  The two new formats are proven on CPU against ComfyUI master only:
  no file in either format has rendered on hardware here. The canary's
  comfy-kitchen check is still red against master, which pins comfy-kitchen
  0.2.42: that release is outside the INT8 GEMM kernel's validated set, so an
  install on it runs every INT8 linear on CUTLASS with a WARNING until the
  kernel is checked on it ([CONCEPTS](docs/CONCEPTS.md#model-words),
  [Models](docs/MODELS.md#int8-gemm-kernel)).
- ComfyUI 0.47.0, tagged on 2026-11-30, lists `w3a8_int8` and `w5a8_int8`,
  so no format the pack wraps is ahead of a ComfyUI release any more. The
  comfy canary now holds the pack's list of weight-only formats equal to
  ComfyUI's on master and on the newest release alike, and runs each
  format's own row on both. On a ComfyUI that reports a version older than
  0.47.0, such as 0.45 or 0.46, the seam script lets the two formats be
  absent; a ComfyUI at 0.47.0 or later that lacks one fails, and so does one
  whose version cannot be read. ComfyUI 0.47.0 also pins comfy-kitchen 0.2.42,
  as master does: an install that follows its requirements runs every INT8
  linear on CUTLASS with a WARNING until the INT8 GEMM kernel is checked on
  that release, and until then the canary's comfy-kitchen check is red
  against the release as well as master (2026-12-01,
  [Models](docs/MODELS.md#int8-gemm-kernel)).
- The comfy canary passes again on ComfyUI master of 2026-12-08 for the cond
  dispatch, MiniMax H3 image layout, inference mode and driver spend wraps
  seams. Master now gives a cond with no output its zeros at the end of
  `_calc_cond_batch` rather than up front, renames H3's mask cond builder to
  `denoise_mask_conds`, and enters inference mode around the whole prompt loop
  in `main.prompt_worker` rather than in `PromptExecutor.execute_async`, so
  that several workflows can share one loop; that loop awaits `execute_async`
  for each prompt where 0.47 called `execute`. The pack's behaviour holds on
  both: a masked cond still comes back as exact zeros, every node still runs in
  inference mode, and the driver still reads the running prompt's id and task
  id on the same thread, after the queue files the prompt as running. Each seam
  now accepts the release's form or master's, and no third.
- On ComfyUI after 0.47 a Worker releases, after each sample, the model state
  stock's sampler loaded for that one run, as ComfyUI's own executor does when
  a node ends. Without it, each Qwen Image 2.1 render with the cache device
  `auto` under dynamic VRAM kept its writable K/V cache loaded, one more per
  render. The release touches no other model; on 0.47 it does nothing. When
  the release fails, the render fails, as the node does in stock: the error
  says the sample finished, that its result was dropped, that the Worker may
  still hold the state, and that `dgxm restart` clears it
  ([TROUBLESHOOTING #134](docs/TROUBLESHOOTING.md#134-a-qwen-image-21-ulysses-render-with-the-cache-device-auto-refuses-on-comfyui-503d785f0-or-later)).
  No render has measured it on hardware yet.
- Ideogram 4 renders sharded again on ComfyUI 0.48.0 and later, and Ideogram
  4.6 renders sharded too. ComfyUI 0.48.0 (commit `7f20a415`) rebuilt how the
  model packs its rows, and the sharded forward failed at import there. It now
  reads which of the two constructions the installed ComfyUI has and builds
  that one; on a ComfyUI with neither it refuses at its first forward, class
  P. On CPU at two ranks it is bit-identical to stock: Ideogram 4 on ComfyUI
  0.45.0, v0.49.1 and master, and Ideogram 4.6, with and without reference
  images, on v0.49.1 and master. No hardware row exists for 4.6 yet; the
  Identity Gate checks it against stock at first use. The comfy canary
  requires exactly one construction on a tree, whole
  ([Models](docs/MODELS.md#model-ideogram4)).
- The same ComfyUI commit changed one of the 13 text encoder layers Ideogram 4
  reads: the last now comes before the encoder's final norm. An Ideogram 4
  render on ComfyUI 0.48.0 or later does not match one made on an older
  ComfyUI, stock or sharded.
- The Ideogram 4 template holds Ideogram4Scheduler's new `alpha` widget
  (ComfyUI 0.48.0), the schedule's resolution shift, at its default 0.5, the
  value older releases used. On ComfyUI 0.45 to 0.47, which lack the widget,
  Studio, the sweep converter and the frontend extension skip it, as they
  skip Create Video's `chroma_subsampling` on 0.43.
- The three Qwen Image 2.1 templates hold the new `targets` widget of Text
  Encode Qwen Image 2.1, the number of pictures made together in one latent, at
  its default 1, the one picture earlier versions make. ComfyUI's main branch of
  2026-12-23 added it after `resolution`; no release has it yet. On ComfyUI
  0.45.0 to 0.50.0, which lack the widget, Studio, the sweep converter and the
  frontend extension skip it. A workflow saved without it keeps its values on
  every one of these versions.
- A Qwen Image 2.1 latent with more than one target is refused on Ulysses, which
  splits the rows of one image. The refusal comes on every rank before the first
  exchange, keeps the fleet, and says to use one target and one prompt for each
  image, or topology `cfg2` at a CFG above 1, which takes such a latent. Such a
  latent ended in a Python error before.
- A checkpoint or LoRA that pins ComfyUI 0.48.0's third attention kernel,
  comfy-kitchen's spark, which attends only a share of key blocks, is now
  named for what it is. The render record read it as `comfy_kitchen_sol` with
  no tau, because ComfyUI binds it through Sol's function; it now reads
  `comfy_kitchen_spark keep=20%`, the share read at the pin. Where the pin
  would run it refuses class K with no waiver card: no card, stamp or audit row
  is built for it yet, and a grant made for another kernel does not cover it.
  Sequence-parallel topologies drop the pin as before, and on one GPU the
  checkpoint's own pin runs as stock runs it; the refusal names both. The sweep
  matrix reads spark support from `comfy/ldm/modules/attention.py` under
  `comfy_dir`. On ComfyUI 0.45 to 0.47 it skips spark and falls through to the
  next kernel or none. On 0.48.0 and later it binds valid shares and drops a
  set whose kept share is not between 0 and 100. Where `comfy_dir` does not
  establish spark support, it drops a set whose pin reaches spark rather than
  assuming modern support, while resolving non-spark sets normally
  ([TROUBLESHOOTING #117](docs/TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel)).
- The sweep workflow converter (`benchmark/sweep/convert.py`) now refuses
  malformed workflow roots, `nodes` or `links` lists, node objects, sockets,
  and widget lists by name. Before, most of them stopped the whole conversion,
  and its cleanup of stale graphs with it.
- A Worker now reads the right kind off a loaded file of four formats it took
  for another. A file of ComfyUI's 3, 5 or 6 bit grouped formats
  (`w3a8_int8`, `w5a8_int8`, `w6a8_int8`) reads `w4a8` once loaded, as its
  header already did and as a 4-bit file does. A `convrot_w4a4` file reads a
  kind of its own, `w4a4`; its header still reads `int8`, because no header
  key tells it from an INT8 file. Until now the loaded reading, which a
  Worker puts before the header's, was `fp8` with an "unknown quant_format"
  warning when such a layer came first, and `int8` with no warning when an
  `int8_tensorwise` layer did. So on a Worker such a file could pass for an
  INT8 file where MOSS-Image admits INT8 to sequence parallelism and cfg2,
  and for an FP8 or INT8 file in the model key, the status row and the load
  record. Now MOSS-Image refuses both kinds on a sharded layout, class P, as
  it does a 4-bit grouped file. That refusal now opens with the kind that was
  read and where ("the loaded file reads as quant=w4a4"), for every kind and
  family it refuses, and the driver makes it before dispatch wherever it can
  name the kind without a load: `w4a8` off the header, an fp8
  `weight_dtype` cast off the loader, and the rest off the file's own layer
  records, a few dozen bytes a layer (3.7 ms for the 168 records of a 5 GiB
  MOSS-Image INT8 file, read warm). The records name `w4a4` behind an `int8`
  header, and `fp8`, `mxfp8` or `nvfp4` behind an `fp8` header, which all
  three kinds share; where they do not name one kind, the refusal says the
  header reads `fp8` as all three do. Before, every rank loaded the whole
  file and then refused. The Worker's check stays, for a file the driver
  cannot read. A LoRA on a MOSS-Image file of either kind
  refuses on every topology, one GPU included, as it did whenever such a file
  read `int8`; the refusal now says that no render has measured the pair and
  that the family's INT8 file with a LoRA rendered wrong, and it covers a
  4-bit grouped file too. The driver's words for it follow the file: the INT8
  words for an INT8 file, the W4A4 words for a ConvRot W4A4 file by its layer
  records, and for an int8 header with no readable record words that describe
  both
  ([TROUBLESHOOTING #129](docs/TROUBLESHOOTING.md#129-a-moss-image-int8-grouped-int8-or-convrot-w4a4-render-with-a-lora-refuses-on-every-topology)).
  FSDP refused all of them before and refuses them now. A grouped file is
  refused at launch, off its header, as before. A ConvRot W4A4 file was
  refused in one of two places: read as `fp8`, at the check of the loaded
  model, as a precision mismatch; read as `int8`, behind an
  `int8_tensorwise` layer, it passed both checks and was refused when its
  layers were wrapped, for having no registered shard layout. Now it is
  refused by kind, before any layer is wrapped, in words that name the
  grouped INT8 layouts and ConvRot W4A4. A LoRA change still reloads
  such a file, the driver's header reading, prices and automatic layout do
  not change, and no warning is logged. The driver therefore still lays a
  `convrot_w4a4` file out and prices it as INT8, and then refuses a sharded
  layout for it on MOSS-Image by its layer records; one GPU is not refused.
  On other
  families a LoRA on a layer of these formats bakes as it does on an INT8
  ConvRot layer: the bake-equivalence canary now holds the bake of each
  grouped width and of ConvRot W4A4 bit-equal to stock's cast-time weight on
  five paths, and stock's own choice of path on both sides of its 16 KiB
  cut-off. No file of any of the four formats is on the rig, so this is held
  by CPU tests only ([CONCEPTS](docs/CONCEPTS.md#model-words)).
- The `int8_linear` wrapper the INT8 GEMM kernel puts in place now hands on
  any keyword a newer comfy-kitchen release passes; it changes nothing on the
  validated releases ([Models](docs/MODELS.md#int8-gemm-kernel)).
- The video templates follow ComfyUI 0.44.0's Create Video, which gained
  `chroma_subsampling` before `codec` (ComfyUI #17463); they hold its default,
  `auto`. On ComfyUI 0.43 and older, which lack the widget, this pack's
  frontend extension restores Create Video by name, and Studio and the sweep
  converter skip the slot, so `codec` stays `none` there. The comfy canary's
  template step, red against ComfyUI master since 2026-11-01, passes again,
  and it now checks Save Video's format and codec against the options the
  running ComfyUI offers ([MODELS](docs/MODELS.md#model-minimax-h3-t2va-fl2va-ref2va-av)).
- Every actor starts with `TORCH_DIST_USE_NCCL2=0`, so torch 2.15 keeps its
  legacy NCCL backend, the one torch 2.12 ships. torch 2.15's new `nccl`
  backend takes an allocator snapshot that ComfyUI's cudaMallocAsync allocator
  refuses, which ended each actor at its first process group; torch 2.12
  ignores the setting. `dgxm doctor` gains an `actor NCCL backend` row that
  names the torch doctor's own Python imports and checks the actor start
  setting. On a cluster each host's env row and the `torch version match` row
  say which torch its actors import. Each Gate PASS now
  also names the driver's torch and CUDA build, so a torch change runs the gate
  again on each gated combination's first render, and the notice names both
  builds when only the build moved. A row written before this change carries
  no build and reads stale. INSTALL now says what the ComfyUI guide's torch
  2.15.0 changes, gives the import check its commands and notes the torchaudio
  builds that no longer load against torch 2.12.0+cu132. On 2026-11-05 and 06
  the torch 2.15 ladder passed on the pair with the setting
  ([TROUBLESHOOTING #143](docs/TROUBLESHOOTING.md#143-under-torch-215-an-actor-dies-when-it-builds-its-first-process-group),
  [VALIDATION](docs/VALIDATION.md#torch-2-15),
  [INSTALL](docs/INSTALL.md#install-from-source)).
- The docs now say what the code does where an outside review of 2026-11-05
  found them wrong. The support matrix marks cfg2 refused for PixelDiT / PiD,
  Wan SCAIL Preview and Wan SCAIL2, whose adapters refuse it class P for every
  file, and says Z-Image's cfg2 trims unequal prompts though only equal-token
  prompts were compared. DESIGN says a supervision failure retires the whole
  fleet, as the runtime does. INSTALL, Studio and
  [TROUBLESHOOTING #132](docs/TROUBLESHOOTING.md#132-dgxm-studio-up-refuses-or-the-always-on-studio-does-not-start)
  name 1.3.0 as the first release that reads `[studio]`. The INT8 GEMM records
  give the measured 0.92 to 1.20 range at 1024 rows and call the H3 audio
  difference a likely decode effect, not a finding; the SCAIL-2 cfg2 record
  drops its claim that every other family's cfg2 is bit-identical; INSTALL
  names the specifier that admits safetensors `0.8.0rc0`; and THREAT_MODEL
  says how reviewed timings reach the benchmark records while a gate
  conclusion carries none ([MODELS](docs/MODELS.md#support-matrix),
  [DESIGN](docs/DESIGN.md#11-release-quality-bar)).
- The torchmonarch canary blocks each snapshot whose private ownership probe
  fails, so a pin and a latest stable that fail it the same way no longer
  compare clean ([TROUBLESHOOTING #27](docs/TROUBLESHOOTING.md#27-torchmonarch-canary-reports-compatibility-or-semantic-drift)).
  The comfy canary's template widget check also fails a template whose
  dynamicPrompts widget holds text the browser would rewrite on Queue.
- README, STUDIO, STUDIO_ACCEPTANCE and DESIGN give the inventory's current
  counts, 73 workflows, 21 nodes and 143 declared inputs, and a test ties them
  to the generated inventory. The acceptance record adds the browser round of
  2026-11-03 and keeps the gaps it did not repeat.
- The upstream gate now replays the checkpoint prefix rule of the ComfyUI it
  answers for. ComfyUI master stopped keeping whole a file with SenseNova's two
  top-level backbone keys on 2026-11-17 (ComfyUI #17790), while the newest
  release still keeps it whole, and the gate kept the release rule on master.
  The two rules hand the model different keys only when such a file also holds
  keys under the prefix master picks; the two public SenseNova checkpoints
  whose headers were read for this change hold every key at the top level.
  On master, a file of that mixed shape could meet a #120 refusal
  that master's own load does not warrant, or, with one extra tensor, pass
  where it should meet the #91 or #149 refusal. The driver takes the rule from
  ComfyUI's own loaded function, a Worker before its first load from the source
  it is about to import, and the sweep matrix and `tools/fp8_paths.py
  --comfy-dir` from the checkout they name. Where the rule cannot be read, the
  gate refuses a file that either rule refuses. The comfy canary's
  dropped-scale gate step, red against master, passes again
  ([TROUBLESHOOTING #120](docs/TROUBLESHOOTING.md#120-a-render-refuses-because-comfyui-would-drop-the-checkpoints-weight-scales)).
- The guides now name more of what this release has not run or measured: a
  graphics card with its own memory, a fresh ARM64 pair, four machines and
  memory exhausted on purpose ([VALIDATION](docs/VALIDATION.md)); the matmul
  precision of a split VAE decode on torch 2.13 and 2.14; and Wan-Animate 2
  close to the memory limit. Two Radiance checkpoints stay refused on cfg2
  ([MODELS](docs/MODELS.md#model-radiance)).
- Slab residency works on a Python built without `os.memfd_create`, as uv's
  builds are. There the first load into a slab failed with "module 'os' has no
  attribute 'memfd_create'", and each later load on that Worker asked for a mesh
  reset, which could not help. The default, `slab_weights` at `auto`, was enough
  to meet it on a DGX Spark, with a Krea 2 or Flux 2 file. The Worker now calls
  the C library's own `memfd_create`. Where that is missing too, the load
  refuses, class P: it names the Python build and says that `slab_weights` off
  loads the model. 1.4.0 has the same fault. Where the system forbids the call,
  as a sandbox can, the errors now say to turn `slab_weights` off before the
  reset; they asked for the reset alone.

### Rendering

- On cfg2, a zeroed negative shorter than the prompt (the ConditioningZeroOut
  of an empty prompt) now runs at its own text rows, as stock ComfyUI runs it.
  To batch the pair the Worker pads the shorter conditioning with zero rows,
  and the forward of Krea2, Qwen-Image, Mage-Flow, Z-Image, Kandinsky5 and
  Lens cut those rows off again by looking for trailing zero rows, which a
  zeroed negative is made of. It kept them: on the pair a Krea2 render read
  one-step NRMS 0.0357 against one GPU. The pad now stamps each conditioning
  with its own row count, and the forward cuts to that count; a call with no
  stamp reaches stock as it came, so a prompt that ends in zero rows of its
  own keeps them. No cfg2 forward infers anything from zero rows any more:
  Boogu's cfg forward, which the Worker never pads, no longer trims a call
  that ships no mask. A stamped call whose forward would not read the stamp
  refuses, class P, naming the family, and so does a call of a stamped render
  that arrives with text but no count. Lens's cfg2 forward now cuts the pad
  and its keep-mask back too, shown equal to stock Lens's own call bit for
  bit. A zeroed negative as long as the prompt (the shipped graphs' form) was
  never padded; on cfg2 it still reads apart from one GPU (NRMS 0.0104 on the
  pair), because one GPU folds an equal pair into one batch-2 call where cfg2
  makes two batch-1 calls ([MODELS](docs/MODELS.md#model-krea2-raw-turbo)).
- `auto` no longer picks cfg2 for a prompt and a negative of equal text rows on
  Krea2 BF16 (1.2 to 2.36 MP) or Qwen-Image FP8 (1.2 to 1.77 MP), as it already
  did not on Chroma and Boogu: it takes the family's Ulysses row, bytes equal to
  one GPU there. One GPU folds such a pair into one call of two entries, and
  cfg2's two calls of one equal stock's own separate calls and read apart from
  its batched call, one-step NRMS 0.0104 to 0.040 on Krea2 with a zeroed or a
  real negative ([equal pairs](docs/VALIDATION.md#equal-pairs-krea2-qwen-2026-11-24)).
  Those renders run about 1.25 times slower than they did on cfg2. Krea2 FP8
  keeps every pair on cfg2, since its other route is the approximate SAGE one,
  and on every row that takes only a differing pair (Krea2, Qwen-Image, Chroma
  and Boogu) so does, at the sizes that row covers, an MXFP8 or NVFP4 file,
  which reads as FP8 and has no bytes-equal record on the route such a pair
  would take (Krea2 NVFP4 on uly2 read 0.025 to 0.034 at 1008 to 1040 square,
  and bytes equal at 1536 square on Torch Flash, not on row 11's SAGE route;
  FLUX.3 Klein's NVFP4 file did match one GPU on uly2 at 1008, 1024 and 1040
  square, so this says nothing of another family), and a full-precision file cast to fp8 at load, which no
  record has measured. So does an equal pair whose Ulysses route
  would refuse what it carries, which cfg2 runs: a Qwen-Image text mask or
  index_timestep_zero references (a Qwen-Image-Edit 2511 file's default), and
  a Chroma regional mask that hides a key, or a Boogu caption mask that
  masks a row; a Chroma text keep-mask, which ComfyUI never hands the
  forward, leaves the pair on Ulysses. At world 4 with an odd batch, where
  auto refuses a cfg2 row for its spare ranks, a file's kind no longer keeps
  an equal pair on that row: the pair takes the Ulysses and ring row, so
  Chroma and Boogu equal pairs render there as before, and Krea2 FP8 and
  Qwen-Image block-scaled or cast files, refused there before, render on rows
  11 and 71. A pair whose mask or references the sequence forward refuses
  has no route there: it meets that refusal at once, where its Ulysses and
  ring route used to load the model and refuse in the forward, and the
  refusal names what runs it (a batch of 2, world 2, one GPU) rather than
  presets that split the sequence. Every cfg2 render of an equal pair now says
  so, from the KSampler nodes and from Sampler Custom behind a CFG guider: a log
  line for every render, and a browser notice once per queued prompt when cfg2
  was chosen by hand (a Pipeline sweep is one prompt).
- Every split layout is now exact about padding rows, or refuses. When a
  sequence does not divide across the ranks the pack pads it with zero rows,
  and after a block's norm a zero row is a real key. CogVideoX, the Wan family
  (Wan 2.1 and 2.2, SCAIL, SCAIL-2, WanDancer), Anima and Kandinsky5 now name
  those rows, so pure Ulysses leaves them out of every softmax exactly; before,
  they were attended with no notice on the uly2 that `auto` picks on a pair (a
  Wan video at 81 frames and 624 square, a CogVideoX one at 720x496 and 49
  frames). Qwen-Image, Hunyuan, Boogu, Ernie-Image and Ideogram4 now name them
  on ring and hybrid too, where they cannot be left out, so a padded render
  there refuses class K with the `ring_pad` waiver as every other family's
  does, where before ring attended them silently. A padded Wan-family video on
  ring2 refuses before its block loop and names the nearest frame counts that
  divide. CogVideoX on pure Ulysses now also restores stock's key order at the
  full-axis point, so every uly2 render of it changes, an even-length one too:
  before, its attention ran xfuser's own call with the keys in rank-major
  order. Ideogram4 no longer drops a padded text mask with a log line: pure
  Ulysses leaves the masked text rows out of the real rows' attention, and where
  the shared NVFP4 scale wraps a Linear it runs them as a segment of their own,
  as stock does, in one more attention call per block, so their values in that
  scale are stock's too; ring,
  hybrid or a batch whose prompts mask different positions refuses class P
  naming uly2. Lens on ring or hybrid, which trims a trailing text pad stock
  computes, refuses class P naming uly2 when NVFP4 Linears share one
  activation scale, since those rows belong in it. Each exclusion
  is proved on CPU against the family's own unsplit forward at an odd length;
  none of the newly wired families has been compared on the pair yet.
- The shared NVFP4 activation scale now counts only real rows. Each rank's pad
  rows could raise the maximum the group quantizes against after a block's norm
  made them nonzero; every sharded forward now names which of its Linears read
  which stream and how many of the rows are real, and the scale takes the
  maximum over those alone. Every Worker now sets `DGXM_SHARED_ACT_SCALE` from
  the worker_args the driver sent it, an absent key reading on, so a variable
  exported by hand on one Worker host no longer has any effect; before, a
  Worker kept its own variable when the key was absent, which could make one rank
  issue a collective its peer never issued and stall the render for ten
  minutes. The readiness exchange before sampling also checks that every rank
  wrapped the same number of layers and refuses, class P, if not.
- WanDancer refuses, class P, a video whose image tokens the audio
  conditioning's frame groups do not divide, as stock ComfyUI does; before,
  the sharded forward clamped the group size and rendered.
- cfg2 with fsdp now refuses, class P, a step whose conditionings carry
  different conditioning hook groups (a hook LoRA, say) and run on different
  ranks: the ranks share one set of weight shards, so each patching its own
  group would have mixed both groups' patches into every rank's weights.
- The per-cond cfg dispatch now refuses a condition-comparing attention output
  hook (NAG without `condition_shard_local`) when a slot holds several
  conditionings, as the batch split already did; with one conditioning a slot
  each rank runs one of stock's own calls and the hook passes.
- MiniMax H3 on four Sparks renders on `auto` (issue #188). At world 4 and
  batch 1, `auto` folded the spare ranks into uly2+ring2, where the H3
  adapter refuses every packed total four does not divide, about three
  prompts in four, at the first sampler call, after setup and the model load.
  `auto` now folds them into `uly4`, which drops the pad rows exactly. That
  fold rests on what community four-Spark users reported: in one report, an
  INT8 ConvRot ref2v graph whose latent on `uly4` was bit-identical to their
  pair's `uly2` latent, sampling 1.93 times faster; in another, three H3 rows
  on `uly4` within the 0.10 one-step limit of one GPU, a closeness check
  rather than an identical latent. This project has two Sparks and has not run
  `uly4`; the auto table, the docs and the four-Spark log line say so, and a
  pair's log line still speaks only of the pair. Every other row at every
  world, and every row at world 2, decides as before. The adapter now reads
  the checkpoint's own head count at injection and refuses in words a Ulysses
  degree that does not divide it. Where H3 or MiniMax-H3-Image still lands on ring
  (an explicit ring preset, `auto` at an odd world, or at six or eight
  Sparks), the driver now counts each model call's packed total and refuses a
  padded one at the sampler node, or at the Identity Gate node, before any
  proof render, setup and the `auto` load, with the Worker's own card and
  waiver, naming the total, the pad rows and the Ulysses preset that fits.
  That holds on a pair as well: an explicit `ring2` on a padded H3 or
  MiniMax-H3-Image sequence now refuses on the driver at the sampler, before
  the gate, where it used to refuse inside the first model call or the gate's
  proof render. Under MiniMax H3 Context Windows, and for a conditioning
  entry ComfyUI may skip at some steps or call on part of the latent (a step
  window, a default entry, an area, or a mask set to its bounds), the Workers'
  guard still decides. Wan SCAIL's ring layouts above world 2,
  which its adapter refuses whatever the sequence, now refuse on the driver at
  the same point, naming `uly4` at four Sparks, where `auto`'s fold used to
  reach the refusal after setup and the load. DESIGN section 5.9 now says
  which refusal classes a script or API client should retry, and after what.
  On a pair (dev `fd03947`, 2026-11-13), an explicit `ring2` on a padded H3
  sequence refused at the sampler 23.9 s after Queue, class K, 4959 rows
  with 1 pad row, naming uly2, before any load, and the Identity Gate node
  refused the same before its proof render. The uly4 fold, the head-count
  refusal and Wan SCAIL's early refusal are not run here, because a pair
  cannot make those layouts
  ([VALIDATION](docs/VALIDATION.md#proof-block-fd03947),
  [TROUBLESHOOTING #49](docs/TROUBLESHOOTING.md#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence),
  [BENCHMARKS](docs/BENCHMARKS.md#a-second-report-minimax-h3-on-uly4-issue-188)).
- An UltraTex render is priced at the rows its forward holds. ComfyUI's
  sample-time estimate counts every token of every view, of the normal atlas
  and of the reference, while its Flux forward drops the background tokens:
  six views at 2048 a view on FLUX.2 Klein Base 9B were priced at 81.1 GiB
  for a masked call that held 90,597 rows, 34.5 GiB at the same factor. At six views, on two
  Sparks with 75 and 81 GiB available each rank offloaded most of the 17 GiB
  model and the render refused class C at `partial_load_divergence`; on one
  GPU ComfyUI offloaded the whole model and streamed it. A Worker now hands
  ComfyUI's estimate the kept counts for the length of ComfyUI's own
  `prepare_sampling` call, at every world size, so the model stays whole
  where the box has room for the render. Each prompt is priced as its own
  call and the largest decides: a negative with no masks holds the whole
  latent, so that render is priced at 37.4 GiB, and at 34.5 GiB where the
  negative carries the masks too. Nothing to set. The factor, the
  reserve and the load decision stay ComfyUI's, the price is never above
  stock's, and a pair whose rank cannot hold the model still refuses. On dev `dcdbc26` (2026-11-11 and 12, the first Spark under its stability clock cap, max 2100 MHz, highest reading 2093 MHz) a pair rendered six views at 2048 at that price, in
  169.5 s of sampling a rank against 306.2 s on one GPU, with the same
  latent; one GPU matched stock ComfyUI exactly; and a true shortage
  still refused
  ([VALIDATION](docs/VALIDATION.md#release-build-passes),
  [TROUBLESHOOTING #79](docs/TROUBLESHOOTING.md#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency),
  [MODELS](docs/MODELS.md#model-ultratex)).
- A LoRA that patches a weight ComfyUI renames at load now bakes under FSDP.
  A FLUX checkpoint stores a q/k norm weight as `<...>_norm.scale` and the
  model holds it as `<...>_norm.weight`; a LoRA with diffs for those weights
  (the FLUX.2 Klein 9B distill LoRA carries 27) stopped a `*+fsdp` render in
  the Worker with a bare `no checkpoint tensor for key` error on 2026-11-11.
  The shard bake now finds the tensor under the file's name, from ComfyUI's
  own rename, and verifies its bytes as for any key. That holds for a family
  whose config also builds weights as it renames (PixelDiT strips `net.` and
  splits a modulation weight in two): the keys it only moves are found, and a
  weight it builds from part of a tensor is not in the file. A patched key the
  file holds under no name refuses with a class P sentence before any shard is
  written. With `lora_low_rss` on and no FSDP the same keys used to stay as
  host copies behind a warning that they "did not verify against the
  checkpoint"; they are now restored from the file like every other key, and
  the warning is gone. On dev `dcdbc26` (2026-11-11 and 12, the first Spark under its stability clock cap, max 2100 MHz, highest reading 2093 MHz) `uly2+fsdp` rendered the
  UltraTex stack at 1024 and at 2048 a view and matched uly2 exactly
  ([VALIDATION](docs/VALIDATION.md#release-build-passes)).
- A Worker that ComfyUI loads only partly now computes a LoRA's patched weights
  as its full load does. ComfyUI's classic patcher gives every patched module
  it leaves off the device a cast-time patch, and that patch is the full
  load's weight only for a plain weight above 16 KiB stored in the forward's
  dtype. Every other patched key (a module of 16 KiB or less such as a norm
  weight, a weight stored in another dtype than the forward such as a plain
  FP8 file, a quantized Linear) now takes the weight the full load bakes when
  its layer casts. On GB10 the old patch rounded a BF16 norm weight with a
  diff apart on about 7 percent of its values, and a patched INT8 ConvRot
  layer's output landed about 0.01 NRMS from the full load's. Computing that
  weight on every cast is slower a step, and on an FP8, NVFP4 or MXFP8 file
  the weight is not enough: ComfyUI's classic forward leaves a patched layer's
  input unquantized in that state, so the render differed from a full load and
  said nothing. So with `lora_low_rss` off a one-GPU Worker now makes such a
  load whole before sampling where it can: it bakes the stack under a full
  load and frees ComfyUI's backup, the route `lora_low_rss` takes, and logs
  one line. It needs room for the backup of the patched layers still off the
  device while it bakes, and for the bake itself, asked by each layer's own
  format (on dev `48e0509`, the first Spark under its stability clock cap,
  max 2100 MHz, highest reading 2093 MHz, every layer was asked the scaled
  FP8 share, and 371 INT8 ConvRot layers were declined 0.3 GiB short), and a later stack
  change on that model reloads it from disk. Where there is no room, BF16 and INT8 files render from the
  cast-time weights, and an FP8-family file with a LoRA stops before sampling
  with a class C message that says what was tried. `lora_low_rss` on, the
  Spark default, was never affected. Found by reading and held by CPU tests
  against ComfyUI's own patcher. On hardware the route ran on a BF16 file
  (FLUX.2 Klein Base 9B with a LoRA stack; dev `dcdbc26`, 2026-11-11 and 12, the first Spark under its stability clock cap, max 2100 MHz, highest reading 2093 MHz) and on an INT8 ConvRot file
  (Wan-Animate 2; dev `e77694c`, 2026-11-12, the first Spark under its stability clock cap, max 2100 MHz, highest reading 2093 MHz), and each render gave the latent of the same render
  loaded whole. A plain FP8 file took the route twice with two stacks (Qwen
  Image; dev `2864a7b`, 2026-11-12, the first Spark under its stability
  clock cap, max 2100 MHz, highest reading 2099 MHz), with the whole load's
  latent each time. A scaled FP8 file and a second INT8 ConvRot
  file never loaded partly under the test's memory holds, so those formats
  and the class C stop have no hardware row
  ([VALIDATION](docs/VALIDATION.md#release-build-not-run)).
- On a DGX Spark the driver's ComfyUI now reads free memory as MemAvailable
  less a 7.6 GiB floor, not the device figure that follows MemFree. ComfyUI
  sizes VAE batches and batches cond with uncond from that reading, so a few
  minutes into a session, once the page cache had filled, it encoded images
  one or two at a time, and the same graph gave different conditioning from
  run to run: on 2026-11-11 six UltraTex views encoded in other VAE batch
  splits came out 56 to 64 percent of their values apart, which read as two
  identity misses. With DynamicVRAM on, ComfyUI's default where comfy-aimdo is
  installed, weights were never affected: comfy-aimdo already reads
  MemAvailable on an integrated GPU. With it off (`--disable-dynamic-vram`,
  `--highvram`, `--gpu-only`, `--novram`), ComfyUI's classic loader reads this
  figure to choose which models to unload, and under `--disable-dynamic-vram`
  how much of a model to load, so a model that streamed there now loads whole
  and fewer models are unloaded. Every caller of the function in the process
  follows the reading, third-party node packs included. The reading is installed at node import on an
  integrated CUDA device only; `DGXM_DISABLE_DRIVER_UMA_MEMORY=1` turns it
  off, and `dgxm doctor` has a `driver memory reading` row that says which
  reading the running driver has. A stock render recorded with little MemFree
  can change once, since its batches no longer split. On dev `dcdbc26` (2026-11-11 and 12, the first Spark under its stability clock cap, max 2100 MHz, highest reading 2093 MHz) every identity control kept its latent; with the reading
  switched off the UltraTex and Anima latents and their stock twins were the
  same bits; and a one-GPU video render took the box as low either way (11.6
  and 11.4 GiB available)
  ([VALIDATION](docs/VALIDATION.md#release-build-passes),
  [TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- On the same GPUs the driver's ComfyUI now encodes a batch of images one
  image a call, so a graph's conditioning is the same bits at every size and
  in every memory state. The reading alone left a batch priced at most of the
  box (six 2048 UltraTex views, 82.8 GiB) to split by what the session had.
  Each image's latent is ComfyUI's own encode of that image alone. Measured
  on a Spark with FLUX.2's VAE, it took 0.86 to 1.0 of the whole batch's time
  at 1024 and 2048 a view and peaked at 2.28 GiB where six 2048 views in one
  batch took 12.41 GiB. A batch of many small images can take about twice as
  long: 32 images at 256 square encoded in 0.8 s, against 0.4 s as one batch
  (one run each).
  Decode, video VAEs and tiled encodes are not changed. What changes for you:
  every conditioning of several images changes once against an earlier build,
  and it does not match the same batch encoded at once by a stock ComfyUI on
  a box with room, which gets other bits (a single image matches). A stock
  render and a DGX Monarch render in the same driver share its conditioning
  and compare as before. `DGXM_DISABLE_VAE_ENCODE_ITEM=1` on the driver turns
  it off, it steps aside with one WARNING if ComfyUI's encode call changes,
  and `dgxm doctor`'s `driver memory reading` row says whether it is on. The
  trial switch `DGXM_VAE_ITEM_BATCHES` of an earlier build of this release,
  which also wrapped decode, is gone. On dev `dcdbc26` (2026-11-11 and 12, the first Spark under its stability clock cap, max 2100 MHz, highest reading 2093 MHz) each
  UltraTex graph gave one latent at 1024 and at 2048 a view on uly2,
  `uly2+fsdp` and one GPU, against stock in the same driver and under memory
  holds, and with the rule switched off the earlier latents came back
  ([VALIDATION](docs/VALIDATION.md#release-build-passes),
  [TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- The one image a call VAE encode passes on an out-of-memory error raised
  while it joins the per-image latents, as it passes on one raised on an
  image, and stays on for the next batch. Before, it took that error for a
  change in ComfyUI's encode: it encoded the whole batch again at once and
  left ComfyUI's own batches in place for the rest of the process.
- On a DGX Spark, before a VAE decode that ComfyUI prices above its free
  memory, the driver frees what the decode needs and then runs ComfyUI's
  decode unchanged. With DynamicVRAM on, ComfyUI unloads no model for a VAE,
  logs `0 models unloaded.` and decodes whole whatever its free memory reads,
  and on unified memory no out-of-memory error stops it: on 2026-11-12, with
  the Spark under its clock cap (max 2100 MHz, highest reading 2093 MHz), a one-GPU video render's
  decode took the box to 6.7 GiB available while the driver held 32 GiB of
  text encoders no later node needed. The driver now has ComfyUI free the
  decode's price from the text encoders it holds, through ComfyUI's own call.
  Whenever it acts it also asks the Workers to release the device memory
  their last sampler left reserved and idle, and the line says what that
  gave back. Every other model stays loaded, on the driver and on the Workers,
  and a decode made while a sampler runs (a preview at every step) frees
  nothing. Nothing to set.
  The decode is ComfyUI's own call with the same arguments, and a video or a
  single image decodes to the same bits as before; a decode of several images
  takes as many a batch as ComfyUI's free memory allows, as it always did.
  What it costs when it acts: a text encoder that gave up memory loads it
  again when a prompt's text next changes. It adds room and does not bound a
  decode: with nothing idle the decode runs as before and one `decode relief:`
  line says so. It keeps everything under `DGXM_DISABLE_DRIVER_UNLOAD=1`.
  `DGXM_DISABLE_VAE_DECODE_RELIEF=1` on the driver turns it off for
  diagnosis, it steps aside with one WARNING if a call it makes fails, and
  `dgxm doctor`'s `driver memory reading` row says so when it is not working.
  On hardware with the relief (dev `e77694c`, 2026-11-12, the first Spark under its stability clock cap, max 2100 MHz, highest reading 2093 MHz) the render above kept 13.0 GiB
  available, and 6.2 GiB with the relief switched off; a second video render
  under a test hold kept 10.6 GiB where it had read 7.8. Both gave the
  latents they gave before. The Workers' part came later. On dev `45e07cc`
  it asked them only where the decode was still short, and in its proof
  block the two decodes read on a pair each fitted once the driver's text
  encoder had given up memory, so the Workers were not asked and the first
  Spark (under its stability clock cap, max 2100 MHz, highest reading 2093
  MHz) read 10.34 and 9.99 GiB through them. Dev `fd03947` asks them
  whenever the relief acts: in the same state on 2026-11-13 two Worker
  actors released their idle pools and the first Spark (the same cap and
  reading) read 16.08 GiB through the decode
  ([VALIDATION](docs/VALIDATION.md#proof-block-fd03947),
  [VALIDATION](docs/VALIDATION.md#found-on-dev-45e07cc),
  [VALIDATION](docs/VALIDATION.md#release-build-passes),
  [TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- On a DGX Spark a Worker now makes room for its GPU context before it
  creates one. A Worker makes its CUDA context at its setup (the first
  render, or the UNET loader under an explicit topology), and the NVIDIA
  driver needs free memory for it, which the page cache does not count as:
  on 2026-11-12 three Worker starts with 1.52, 4.61 and 8.85 GiB free and
  44.7, 47.4 and 50.8 GiB available ended in a raw `CUDA error: out of
  memory` from `cuDevicePrimaryCtxRetain`, each while a test held tens of
  GiB; other starts worked with as little, so it did not happen every time.
  Before its first CUDA call a Worker now reads the box's
  memory. If less than 16 GiB is free while 21 GiB or more is available, it
  writes to up to 16 GiB of memory in steps of 1 GiB and
  releases it at once, so that the system gives that much page cache back,
  never leaving under 5 GiB available, then makes its context straight away
  and logs one line. A start with 16 GiB free does nothing. If the context
  still cannot be made, the render refuses in plain words (class C) with
  the box it came from, that box's free and available memory, what the
  Worker did first and what to do, where it used to show a traceback. On a
  pair it shows only after about ten minutes, while the other Worker gives
  up waiting for the one that failed; where the sibling's failed, the
  driver's log says so at once. Any other error a
  Worker raises at its setup and the driver reads now opens with its box as
  well ("On the head, ..."), as a load error does. Nothing to set.
  `DGXM_DISABLE_CONTEXT_ROOM=1` on the Worker (in its `worker.env`, then a
  recycle) turns the make-room step off for diagnosis, a fault in the step leaves
  the start as it was, and the Worker's status says what the step did.
  Under comfy-managed residency the Worker leaves the context to ComfyUI's
  own start, a moment after the room is made. On hardware (dev `48e0509`, 2026-11-12 and 13, the first Spark under its stability clock cap, max 2100 MHz, highest reading 2093 MHz) every Worker start with under 16 GiB free, eighteen in all on one GPU
  and on the pair, made room in about 4 s and made its context. Each load that
  followed went on or was refused at its price, except under comfy-managed
  residency, where one render was refused for a LoRA the test graph carried
  and two stalled for a separate cause, which dev `45e07cc` answers
  ([VALIDATION](docs/VALIDATION.md#found-on-dev-48e0509),
  [TROUBLESHOOTING #62](docs/TROUBLESHOOTING.md#62-comfy-managed-residency-what-the-comfy_managed-widget-does-and-everything-it-refuses)). With the step
  switched off the failure did not come back in four tries, so the refusal's
  text was not seen on hardware
  ([VALIDATION](docs/VALIDATION.md#worker-context-starts),
  [TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- Fix: on a pair, a setup error the sibling's Worker raises while the head's
  Worker still waits for it now reaches the prompt in its own words, named
  "On the sibling, ...", where the driver, awaiting the head first, ended in
  a bare timeout and never read it. The driver reads the later rank between
  slices of its wait and logs at once that the rollback waits; the rollback
  keeps the setup's unspent wait, so it ends when it did before. Not run on
  a pair
  ([TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- On a DGX Spark, a LoRA stack loaded with `lora_low_rss` off is now priced
  at what its bake takes, and where that does not fit the Worker bakes the
  stack in place when the identity gate has passed the combination. This
  changes which loads with `lora_low_rss` off are admitted. With the switch
  off a Worker bakes ComfyUI's classic way, and the price had no term for
  the stack: on 2026-11-12, with the Spark under its clock cap (max 2100
  MHz), a 7.1 GiB stack on an LTX 2.3 scaled FP8 file took its load 8.7 GiB
  past the price, and the Worker's GPU figure ended 12.3 GiB above the same
  model's load with no stack (5.0 GiB for a 0.3 GiB stack on the same file,
  1.2 GiB on an INT8 file, 0.8 GiB on a plain FP8 file). The price now adds
  a charge sized by format from what each measured load took: for scaled
  FP8, BF16 and FP16, 2 GiB plus 7.5 MiB for each weight the stack patches;
  for INT8 ConvRot, 2 GiB plus 4 MiB a patched weight, with one recorded
  exception: the shipped Wan-Animate 2 template's INT8 file is charged the
  2 GiB alone while the Worker's reserve (the Init node's
  `reserve_vram_gb`) is the default 8 GiB or more, because on that model at
  that reserve ComfyUI's own rule for placing a model whole was measured to
  keep the floor under the load on one GPU at the shipped 81 frames; under 8, and for every other INT8 ConvRot
  model, the price covers the whole load itself; for plain FP8, 2 GiB. The
  stack's own LoRA files
  are added, each as often as the stack lists it, when the price is read
  before the Worker has read them (a load into a Worker that holds no model,
  and every fleet quote), and not when it is read after (a LoRA change on a
  held model). CPU tests compare the price with the readings for each
  recorded load. One BF16 Wan-Animate 2 load on the pair took about
  1.35 GiB more than the price allows above the 5 GiB floor. The cause
  remains open. The full BF16 template on the pair at 81 frames and six
  steps near 82 GiB available still needs measurement. For Wan-Animate 2
  INT8 on one GPU at 81 frames, ComfyUI's whole-load rule leaves the floor
  at the default reserve and the price covers it at a lowered reserve.
  On a pair that rule did not leave the floor with
  ComfyUI's backup held: the first Spark read 4.29 GiB on dev `48e0509`
  (under its stability clock cap, max 2100 MHz, highest reading 2093 MHz).
  On one GPU at 241 frames the same edge projects under it, a projection and
  not a reading. The price is unchanged for both; the
  Worker now gives the backup up before the first step where the room left
  is short of what the sampler may ask, on a pair every rank together
  ([TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
  A load that fitted the old price and does not fit the
  new one is refused with the new figure, where before it was admitted and
  took the box under its floor. Where the classic bake does not fit and
  baking in place on the loaded model would, the Worker bakes in place, as
  the default does, keeps no weight backup, and logs one line that starts
  `LoRA bake: the classic bake of this stack needs`. It does that only when
  the identity gate holds a PASS for the combination's in-place bake, which a
  render of it with `lora_low_rss` on records; with no PASS the refusal says
  so and names both prices. Where dropping the slot's model copies weights
  to the host first (a model held only partly, or a model held in the other
  slot, wherever the Worker's own drop cannot avoid the copy), neither bake
  is chosen or priced with what that drop returns, as the swap credit counts
  nothing for it. The
  default (`lora_low_rss` on) is priced as
  before. Nothing to set. Run on hardware on 2026-11-12 with every format on
  the one line and its files; the charge by format rests on that day's loads.
  On that build (dev `45ffb36`, the first Spark under its stability clock
  cap, max 2100 MHz, highest reading 2093 MHz) a load with no PASS refused
  and said so; after one render with the switch on had recorded the PASS,
  the Worker baked the same stack in place in about 6 s on one GPU and gave
  the classic bake's latent, there and on the pair; and with room it took
  the classic bake. The measurements behind the price are in
  [VALIDATION](docs/VALIDATION.md#classic-bake-memory)
  ([TROUBLESHOOTING #12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- A forced `family_adapter` no longer binds a model its adapter refuses under
  `auto`. This changes what a forced family does. Before, forcing bound by
  class ancestry alone: `wan` took the Wan VACE, Camera, HuMo, S2V, Animate,
  RelayVSR and CausalAR models, `hunyuan` took HunyuanVideo 1.0 and its two
  image-to-video models, and `zimage` took Lumina 2.0 and Ming-Image. Under
  sequence parallelism the family's sharded forward then replaced the
  variant's own and dropped the inputs it did not know, so a render could be
  wrong with no error. A forced family now binds a model exactly when its
  adapter would take the model's nearest ComfyUI class under `auto`. A class a
  custom node derives from a supported one still binds; the models above
  refuse class P, as they do under `auto`
  ([TROUBLESHOOTING #154](docs/TROUBLESHOOTING.md#154-a-forced-family_adapter-refuses-a-model-its-adapter-does-not-take-under-auto)).
- An extra tensor in a checkpoint no longer moves the loader's header
  refusals. Before, one tensor named like another family's key
  (`aux.dec_net.x.weight` in a Z-Image L2P file, `aux.audio_patch_proj.weight`
  in a MiniMax-H3-Image file with no sigma grid, or a key of any earlier row of
  the detector's table) made the header detector read another family, and the
  file passed the gate while ComfyUI still built the same model from it. The
  gate now names both families by the exact keys ComfyUI's own detection tests
  ([TROUBLESHOOTING #91](docs/TROUBLESHOOTING.md#91-a-z-image-render-refuses-with-an-upstream-gate-or-takes-the-host-down)).
- A damaged safetensors header no longer turns the loader's header refusals
  off. Before, a header the strict reader refused (a tensor entry or metadata
  key written twice, an empty tensor name, tensors sharing bytes, metadata
  that is not all strings) got no verdict, so a Z-Image L2P file, a file whose
  weight scales ComfyUI drops or a MiniMax-H3-Image file loaded as if the gate
  were not there, while stock ComfyUI still read it. The gate now reads such a
  header again as ComfyUI's own reader does, and the driver and every Worker
  refuse it with the class and sentence its intact header gets. A
  MiniMax-H3-Image `config` nested past the JSON parser's limit, which also
  got no verdict, now counts as no sigma grid, and a `_quantization_metadata`
  of JSON `null`, which ComfyUI reads as a table that names no layer, no
  longer turns the dropped-scale refusal off. A file no stock reader can read
  keeps ComfyUI's own load error, and a header read that ends with no verdict
  on the file refuses class P
  ([TROUBLESHOOTING #152](docs/TROUBLESHOOTING.md#152-a-render-refuses-because-the-header-gate-could-not-read-the-checkpoints-header)).
  A forced `family_adapter=minimax_h3` no longer binds the MiniMax H3 video
  adapter to a MiniMax-H3-Image model
  ([MODELS](docs/MODELS.md#running-finetunes)).
- UltraTex, the FLUX.2 Klein 9B LoRAs that ComfyUI 0.45.0 paints a mesh
  texture with, runs on one GPU, uly2 and uly2+fsdp. Its conditioning tiles a
  sample's views into one image and drops background tokens inside stock's
  Flux forward, and on CPU against ComfyUI 0.45.0 the uly2 forward returns
  stock's bits in the Flux 1, Flux 2 and LongCat layouts: with the view grid
  alone, the token masks alone, a view reference on a tile away from the front
  and all three together, batch 1 and 2. The FSDP wrap runs the token-mask step
  with nothing to gather. cfg2, dp2, ring
  and any degree above uly2 split a sample's views or are not stock's math, so
  a Flux, Flux 2 or LongCat render with UltraTex conditioning refuses there
  before dispatch, and auto skips the cfg rows for it. On dev `dcdbc26` (2026-11-11 and 12, the first Spark under its stability clock cap, max 2100 MHz, highest reading 2093 MHz) uly2 matched one GPU, one GPU matched stock ComfyUI in the same
  driver, and `uly2+fsdp` matched uly2, all exactly, at 1024 and at 2048 a
  view ([VALIDATION](docs/VALIDATION.md#release-build-passes), [MODELS](docs/MODELS.md#model-ultratex),
  [TROUBLESHOOTING #148](docs/TROUBLESHOOTING.md#148-a-render-with-ultratex-conditioning-refuses-on-cfg2-dp2-ring-or-a-wider-mesh)).
- MiniMax-H3-Image, which ComfyUI 0.45.0 added, is detected from its header
  as `minimax_h3_image` and runs on its own sharded adapter. A file
  of the family whose quantization metadata cannot be read refuses class P at
  the loader, before any load
  ([TROUBLESHOOTING #150](docs/TROUBLESHOOTING.md#150-a-minimax-h3-image-file-refuses-because-its-quantization-metadata-cannot-be-read)).
  A file of the family whose config metadata has no sigma grid
  (`transformer.pdd_sigmas`), which stock ComfyUI fails to build, refuses
  first ([TROUBLESHOOTING #149](docs/TROUBLESHOOTING.md#149-a-minimax-h3-image-file-refuses-because-its-header-has-no-sigma-grid)).
  The family's BF16 file reads `bf16` (its 51 F16 adaLN linears are islands),
  and its INT8 ConvRot and W4A8 files read `int8` and `w4a8`. MiniMax H3 video
  and p-h3-image files read and render as before. For every family, the FSDP
  launch check no longer counts a checkpoint's uint8 attention pins
  (`<block>.comfy_attention.config`), so a bf16 or fp16 file that pins proves
  its precision where it refused class P. On every `+fsdp` preset the shard
  build then clears those pins: the Init widget's kernel runs, no card asks,
  and the record says dropped, as ADAPTERS describes. No listed bf16 or fp16
  file pins except MiniMax-H3-Image's, which the loader refuses first.
- A change in behaviour in a world of one GPU (one Spark by itself, or
  `mode=local` with one GPU): a checkpoint's own attention pins now run as
  stock ComfyUI runs them, with no Sol-Attn waiver card, no stamp and no
  ledger row, and the first-use ceremony runs every leg with them, slab
  residency included. The FLUX.3 Klein and MOSS-Image INT8 ConvRot files (the
  SFT, Base and Kromoss checkpoints) render there with their publisher's INT8
  attention as stock does; on uly2 they render with exact attention, which
  stock cannot do with those files. The two differ a little, and the render
  record says which ran. A pin a LoRA sets, restates or changes still asks in
  a world of one GPU, as does a live attention module that differs from the
  checkpoint's. A `single` preset on a two-rank mesh resolves to dp2 on the
  Worker and keeps the card. cfg2, dp2 and their `+fsdp` forms still ask for
  the waiver wherever the pins run; a bf16 or fp16 file under `+fsdp` renders
  with its pins dropped and recorded, with no card. On hardware (2026-11-11,
  the first Spark under its clock cap, max 2100 MHz, reading 2067 to 2099 MHz under load)
  the pinned FLUX.3 Klein and MOSS-Image SFT INT8 ConvRot test graphs matched
  stock ComfyUI exactly in a world of one GPU, under the first-use gate
  and with slab residency, with no card; on the pair a `single` preset
  raised the class K card for both, and explicit cfg2 for MOSS-Image, the
  one file it ran on without a waiver ([TROUBLESHOOTING
  #117](docs/TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel),
  [VALIDATION](docs/VALIDATION.md#own-pins-one-gpu)).
- The render record's pin line says "kept" where it said "ran": the record
  reads the pins from the load and the topology and does not count attention
  calls. The field names are unchanged.
- Fix: the Workers prepare Anima's text as stock ComfyUI does, so a Worker's
  one-GPU Anima render equals stock's. Stock runs a prompt in
  inference mode, where Anima's `extra_conds` runs the text adapter and pads
  the text to 512 rows once per conditioning. A Worker samples outside it, so
  it took the branch ComfyUI keeps for training: it ran the adapter on every
  model call and split a prompt pair whose rows differ into two batch-1 calls
  where stock makes one batch-2 call. On 2026-11-10 the shipped graph's
  one-GPU Worker render read one-step NRMS 0.028 against stock, which this
  difference explains. The adapter now runs stock's method in
  inference mode on every load, as FLUX.3's and MOSS-Image's do, and on the
  CPU the Worker's model calls now equal stock's; a canary seam lists every
  inference-mode branch in ComfyUI's source. On hardware (2026-11-11, the
  first Spark under its clock cap, max 2100 MHz, reading 2067 to 2099 MHz under load) the
  Worker's one GPU, row 0 of a dp2 render, `auto` and explicit uly2 each
  matched stock ComfyUI exactly, at one step and over the full 30 steps
  ([TROUBLESHOOTING #151](docs/TROUBLESHOOTING.md#151-an-anima-render-on-the-workers-differs-from-stock-comfyui),
  [VALIDATION](docs/VALIDATION.md#evidence-anima)).
- Change: Anima under `auto` renders on uly2 at every size, where it took cfg2
  below 1.2 MP on BF16. With the fix one GPU folds the prompt and the negative
  into one batch-2 call, as stock does, and cfg2's two batch-1 calls are not
  that call, so `auto` table row 47 is withdrawn; explicit cfg2 still renders
  and is not the same math. The shipped Anima template sets `auto`, so it
  now renders on uly2. At 1024 square on a pair with the first Spark under
  its clock cap (max 2100 MHz, reading 2067 to 2099 MHz under load), the 30 steps sampled in 12.6 s on uly2
  against 9.6 s on cfg2 and 19.1 s on one GPU (2026-11-11).
- uly2 renders of Flux 1, Flux 2, Chroma, LongCat and Qwen Image 2.1 fill each
  fused-norm call of their sharded blocks to the rows one GPU normalizes, as
  FLUX.3 and MOSS-Image already did. comfy-kitchen's fused AdaLN picks its
  kernel by a call's rows, and at 512 square a rank's call fell on the other
  side of that switch: on 2026-11-07 uly2 there read one-step NRMS 0.006 to
  0.062 against one GPU, while the shipped 1024 square stayed bit-identical.
  On 2026-11-11, with the fill and the first Spark under its clock cap (max
  2100 MHz, reading 2067 to 2099 MHz under load), the four 512-square cells matched one GPU bit
  for bit, as did LongCat and Radiance at 512 and 1024 square and the Qwen
  Image 2.1 edit template at 1024
  ([fused AdaLN switch](docs/VALIDATION.md#fused-norm-fill-reread)).
- LTX under sequence parallelism runs the two row-count-keyed calls in each
  block, comfy-kitchen's fused AdaLN and the per-head gate projection, at one
  GPU's row count, and the sharded self-attention applies RoPE through the call
  stock makes. On 2026-11-07 LTX 2.3 on uly2 read one-step latent NRMS 0.012 to
  0.014 against one GPU at every geometry tried, under the 0.10 floor but not
  identical, where Wan 2.1 on the same build was identical; an op probe traced
  it to the gate projection at every geometry and the fused AdaLN at 1024 rows
  a rank, on torch 2.15 and 2.12 alike. Each rank now does
  stock's row count of work for those two calls. At batch 2 each rank's share
  of a stream, and a padded attention's output, now reach the next linear
  contiguous, as stock's do, so its bias is added in the same fused call. A ComfyUI whose LTX blocks no
  longer read the globals this binds refuses a sharded render at load, class P,
  and canary seam 51 names the change. On 2026-11-11, with the first Spark
  under its clock cap (max 2100 MHz, reading 2067 to 2099 MHz under load), uly2 matched one GPU bit
  for bit at the three geometries, and at batch 2 and on a padded stream
  ([VALIDATION](docs/VALIDATION.md#ltx-2-3-latent-reread)).
- LTX 2.3 and 2.5 image to video and guide renders under sequence parallelism
  no longer hold one row of timestep modulation for every token of the clip on
  every rank. ComfyUI keeps that modulation one row a latent frame; each rank
  expanded it to 114,688 bytes a video row through the whole block loop, 1.5
  GiB at 1280x704 and 13.9 GiB at 3840x2176, both at 121 frames, and the
  loader's price did not count it, so a large render could be admitted and then
  run out of memory. A rank now keeps ComfyUI's frame rows and reads its own
  rows from them. The figures are arithmetic from the checkpoint's widths, not
  a hardware reading. On three or more Sparks the loader also prices LTX under
  `auto` at the sequence degree `auto` runs for a batch it does not split, the
  whole world, where it priced degree 2 and could refuse a render that `uly4`
  was admitted for.
- The loader now counts the memory an LTX noise mask takes when it varies
  inside a frame, as a painted mask does. ComfyUI then holds one timestep row
  for every video token, and each Spark holds them for the whole clip. The
  price left that out, so such a render could be admitted and then run out of
  memory. For two Sparks that share a clip the loader adds 1.8 GiB on each at
  1280x704 and 16.9 GiB at 3840x2176, both at 121 frames. A mask with one value
  in every frame, as image to video sets it, adds nothing on LTX 2.3 and 2.5;
  the video-only LTXV takes the rows under any mask and is priced so. A mask
  that takes the rows on a clip from VAE Encode or VAE Encode (for Inpainting)
  is not counted, because the graph does not state the clip's size. Where the
  loader refuses such a graph, its message names the mask beside the render
  activations. The amounts are set at or above what ComfyUI's own LTX 2.3 and
  2.5 code holds on the CPU, scaled to the checkpoint's width; they are not a
  hardware reading.
- The loader now prices two clips for an LTX 2.3 or 2.5 render without audio
  whose sampler runs a negative beside the prompt. ComfyUI joins the two in one
  call at any CFG but 1.0, and at 1.0 under a CFG++ sampler, so every Spark
  holds both clips, and the price counted one: a large render could be admitted
  and then run out of memory. On two Sparks that share a clip of 121 frames the
  second clip adds 2.2 GiB on each at 1280x704 and 20.4 GiB at 3840x2176, and
  with a painted mask 4.0 and 37.4 GiB. The shipped LTX templates run at CFG 1.0
  and still count one clip, as do a `cfg2` layout, video packed with audio, a
  dual-model guider and the video-only LTXV, where a rank holds one clip or
  ComfyUI makes two calls when memory is short. Where the graph does not show the pair, as with a linked
  CFG, a prompt of more than 1,000 bytes or two Init nodes, the price stays at
  one clip and a refusal names it. A refusal also names LTXV Add Generated
  Keyframes, LTXV Add Latent Guide and LTXV Generated Keyframes To Guides,
  whose added frames are not in the price. The figures are arithmetic from the
  loader's own rates; no hardware reading backs them.
- The loader now adds 6.75 GiB to the LTX price on each Spark where Sparks
  share one render, as `uly2`, `cfg2` and `auto` do. A Worker there holds the
  buffers of the exchange and more of its own memory, which the price left out,
  so near the limit a render that was let through can be refused before it
  loads. With 110 GiB free the longest 3840x2176 text to video clip without
  sound goes from 281 to 241 frames on two Sparks for LTX 2.3 FP8 with its BF16
  text encoder, and from 369 to 329 for LTX 2.5 INT8 with its INT8 one. At a
  CFG above 1, where the prompt and its negative run in one call, LTX 2.3 FP8
  on `uly2` goes from 137 to 113 frames there, so the common 121 no longer
  fits. `dp2`, `single` and one GPU keep their price, and so does a model that
  ComfyUI manages. A model the Workers already hold is not charged it again. The
  figure comes from 50 readings of fresh Workers in text to video renders
  without a LoRA on two Sparks. For `cfg2`, for a prompt and its negative in one
  call and for four Sparks it is an estimate until measured; by the price, four
  Sparks go from 425 to 361 and from 553 to 489 frames
  ([VALIDATION](docs/VALIDATION.md#ltx-calibration)).
  Known limit: after changing models, a long 4K LTX render may need more memory
  than the price says; recycle the Workers first
  ([TROUBLESHOOTING #52](docs/TROUBLESHOOTING.md#52-driver-side-footprint-preflight-refused-a-render)).
- Fix: where the loader refuses an LTX or MiniMax H3 load and names a pair's
  `uly2+fsdp` preset as one that fits, it prices the render on that preset's
  layout. It priced it on the layout in use, so from four Sparks it could name
  a pair on which the render does not fit. CPU tests.
- Fix: where the loader refuses an LTX 2.5 load, it now names the INT8 text
  encoder on disk where that would fit in place of the BF16 one. It did not
  know the two files, whose names end in `-comfy-int8-convrot` and `-bf16`, for
  one model in two precisions. The same holds for the INT8 file of the
  distilled LTX 2.5 model beside its BF16 one. CPU tests.
- The render memory check now counts the model where Sparks share one render and
  the model has yet to load, as under `auto`. It compared ComfyUI's sampling
  estimate alone with the free memory, so a model that could not fit was let
  through and loaded. It now adds the file, 9 GiB that a Worker holds beside it
  and the 5 GiB reserve. A 1024x1024 picture on two Sparks needs 26.9 GiB free
  for Krea 2 FP8 and 49.4 GiB for FLUX.2 dev FP8, and Wan 2.2 TI2V 5B needs 26.3
  GiB at 1280x704 and 121 frames. The refusal says what would fit, each only
  where the load itself fits too: more free memory, a smaller file, a smaller
  picture or clip, or one GPU. `dp2`, `single`, one GPU, a model the Workers
  hold, and one that ComfyUI manages are priced as before; LTX and MiniMax H3
  have a price of their own. The 9 GiB comes from the first renders of 162 fresh
  Workers without a LoRA on two DGX Sparks: 132 held no more, and 24 held up to
  12.0, which the reserve covers. Known limits: Workers that have rendered
  another model hold most of it already, so the check can ask for up to about 10
  GiB too much there, as for the second model of a Wan 2.2 14B render or a
  change between two FLUX.2 dev files; the refusal says to recycle the Workers
  first. It does not see the free memory of the second Spark, for example with a
  language model running there. An explicit preset loads its model before the
  check, as a rule. ComfyUI's estimate can be too low for a long clip
  ([TROUBLESHOOTING #79](docs/TROUBLESHOOTING.md#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency)).
- Wan 2.2 TI2V 5B image to video under sequence parallelism no longer holds one
  row of timestep modulation for every token of the clip on every rank. ComfyUI
  keeps that modulation one row a latent frame; each rank expanded it to 36,864
  bytes a token and kept the whole table through the block loop, 0.94 GiB at
  1280x704 and 121 frames, which no memory price counted. A rank now keeps
  ComfyUI's frame rows and reads its own rows from them, and WanDancer does the
  same. The output stays bit-equal to ComfyUI's in the CPU tests. The figure is
  arithmetic from the checkpoint's widths, not a hardware reading.
- The loader prices a video-only LTX batch at the clips one data-parallel rank
  samples. It charged the whole batch, so on a pair `dp2` at 1280x704, 121
  frames and batch 4 was priced at 21.4 GiB of render activations where a rank
  holds 14.1, and the loader could refuse a render that fits. The same holds
  wherever a preset or `auto` leaves ranks to data parallelism, as `uly2` does
  on four Sparks. A batch the data-parallel degree does not divide, and video
  packed with audio, keep the whole batch's price: a named preset refuses the
  first and `auto` runs it as sequence parallelism, and data parallelism
  refuses the second.
- `auto` takes cfg2 on Boogu FP8 below 1.2 MP and on Chroma below 1.64 MP
  only when the prompt and the negative encode to different text rows, as on
  the shipped graphs, and Ulysses for an equal pair. Chroma FP8 from 1.2 to
  1.64 MP is the exception: Ulysses runs SAGE there and reads one-step NRMS
  0.057 to 0.078 against row 0 of a same-build dp2 render, the one-GPU
  reference, so no bytes-equal route replaces cfg2 and every pair keeps it. No
  Chroma FP8 equal pair has been measured on both routes; the 0.034 cfg2 reading
  below is BF16. At 1.64 MP and above Chroma takes Ulysses for every pair.
  Anima's row had the same scope until its withdrawal (the Anima entry above).
  One GPU folds an equal pair into one batch-2 call, which cfg2's two calls do
  not reproduce: on 2026-11-07 such pairs read one-step NRMS 0.014 to 0.042
  against one GPU on Anima and Boogu, and no full schedule matched, while the
  shipped pairs stayed bit-identical; Chroma BF16 had read NRMS 0.034 on an
  equal pair. The sampler nodes tag the pair on the latent, and the render's
  telemetry records it as `pair_differs`. Explicit `cfg2` on an equal pair
  still renders. At world 4 an equal pair on these rows no longer refuses at
  batch 1: it takes the family's Ulysses row, folded into `uly2+ring2`, and
  at batch 2 `uly2+dp2`
  ([cfg2 rows](docs/VALIDATION.md#campaign-k-equal-pairs)). On 2026-11-11,
  with the first Spark under its clock cap (max 2100 MHz, reading 2067 to 2099 MHz under load), the rule read as
  drawn on Boogu FP8: the shipped pair under `auto` took cfg2 and matched one
  GPU exactly, and an equal pair took uly2 and matched it too
  ([Boogu](docs/VALIDATION.md#evidence-boogu)).
- Sampler Custom renders run the first-use identity gate, as KSampler renders
  do. The six LTX graphs and p-h3-image used to render on stock residency until
  someone ran the Identity Gate node, and refused on a `*+fsdp` preset. Now the
  first render of a new combination runs the check on its own call: the same
  guider, sampler, noise and seed, on the first two steps of its sigma schedule.
  It records the verdict, the render follows, and later renders skip the check.
  A graph with no LoRA, whose family slab residency does not cover, records
  INCONCLUSIVE with nothing to compare, as a KSampler graph does; a LoRA,
  explicit slab, comfy-managed residency or a `*+fsdp` preset gets a real
  comparison ([TROUBLESHOOTING #61](docs/TROUBLESHOOTING.md#61-the-first-render-took-minutes-and-the-next-one-took-seconds)).
  On a `*+fsdp` preset a graph that takes its sigmas from Basic Scheduler (DGX
  Monarch) still needs a PASS from the Identity Gate node first, because that
  node loads the model before the sampler can run the check.
- Basic Scheduler (DGX Monarch) loads under the authorization a render gets.
  Every rank prices the load first, and a capacity rescue accepted in the panel
  covers it under the same checks, for the same checkpoint file. A LoRA stack
  is covered only with `auto_gate=off`, as at the samplers. The notice at Queue
  now names Dual Model Guider (DGX Monarch) and Qwen Image 2.1 Cache (DGX
  Monarch), says which loader the second model needs, and says that a stock
  node on the model line with no DGX Monarch version has to come out. Dual
  Model Guider (DGX Monarch) now refuses two loaders whose Init nodes hold
  different settings, where 1.4.0 used the conditional model's Init and ignored
  the other. Connect both loaders to one DGX Monarch Init ([TROUBLESHOOTING #63](docs/TROUBLESHOOTING.md#63-a-toast-at-queue-time-says-the-workflow-is-missing-dgx-monarch-nodes)).
- A dual-model render (Ideogram 4) runs the first-use gate over both of its
  models. The proof is the dual render itself, and its PASS binds both
  checkpoints and LoRA stacks under a combination key of its own, so it grants
  only that pair and a single-model PASS never grants it; the Worker checks
  both before it uses the grant. On cfg2, where each rank holds one of the two
  models, a dual render keeps stock residency. On a `*+fsdp` preset it still
  refuses under `auto_gate=first_use`, now because the clean-reload proof
  reloads one model, and comfy-managed residency still refuses it. A dual check
  that cannot finish turns slab and low-RSS off for that pair alone, and a FAIL
  recorded for the pair or for either of its two models turns them off for the
  dual render. Both slots report their family and residency to the check, and
  two slots that report another family or another residency earn no dual
  PASS; a Worker reply that does not cover every rank once, or that says
  "true" or "false" in words, proves nothing ([TROUBLESHOOTING #61](docs/TROUBLESHOOTING.md#61-the-first-render-took-minutes-and-the-next-one-took-seconds)).
- A dual render keeps the classic LoRA bake when either model has failed
  its own identity check for the in-place bake, even if the pair passed.
- The identity gate compares its proof latents byte for byte, as its PASS
  says. It compared values, so two latents that differed only in the sign of
  a zero passed; they now end FAIL, with a difference of 0.0.
- When the identity gate's capacity check stops a ceremony and the gate ledger
  cannot take its row (a read-only or full output folder), the refusal says
  the row could not be recorded, where it said it recorded one.
- The driver's own check of an FSDP clean-reload proof requires the baseline
  and the reload to name one checkpoint kind on every rank; it admitted a
  baseline kind that contradicted the reload, and ranks that named different
  kinds, from a Worker that misreports.
- A Krea2 or MOSS reference-image render whose first attempt was retried (an
  old model cleared, Workers restarted, a busy fleet healed) refuses at once
  on the driver again when its topology cannot take the references; the
  retry had lost the driver's reading and was refused by the Worker only
  after setup and load.
- After seventeen graphs each saw an identity check abort in one session, the
  first graph no longer stays on stock residency for every model until ComfyUI
  restarts: the oldest of the 16 session records gives its graph the settings
  it asked for before it drops.
- A ComfyUI run from a Git worktree or a submodule keeps its identity gate
  PASS from one session to the next: the gate read its commit as "unknown"
  there, so it ran the check again every session. A packed branch ref now
  matches by its whole name.
- A malformed `DGXM_AUTO_GATE_WAIT` (a word, `nan`, `inf`, a negative) no
  longer stops the whole node pack from loading: the setting is read when a
  render waits for another render's identity check, and such a value waits
  the default 1800 s with one warning.
- The resident-adoption evidence refuses a named pipe at a checkpoint path at
  once; its read used to wait for a writer that never came. It also binds each
  file to the one the resident's load opened by its stat key (device, inode,
  size, mtime, ctime), so a file changed after or during that load, or on
  storage whose clock runs behind, is refused rather than hashed as the
  resident's bytes.
- The gate ledger reads under a shared lock, so a panel poll or a loader check
  that lands while a ceremony appends no longer reads one half-written row as
  damage; a writer that holds the lock longer than 1.5 s (stopped, frozen or
  stalled) is not waited for, so it never holds a render. Every write syncs
  the ledger's folder before any other writer can return, and a sync that
  fails fails that write and its retry, so a consent is never saved without
  its audit row; ComfyUI remembers nothing about the ledger between writes, so
  one deleted and written again, or moved or hard-linked away and back while
  ComfyUI runs, is synced like any other (the cost is one folder sync a row,
  under 1 ms where it was measured, and rows are written per check, consent
  and waived render, never per plain render). A writer that finds the ledger
  replaced while it waited for the lock writes to the file the path now names,
  not to the one it opened. A row whose folder sync fails after it is written
  is in the ledger and readers read it, so the words about it say that it is
  in the ledger and may not survive a power cut: the ledger's log line, a
  withdrawal, the capacity stop's sentence, `dgxm gate --repair`, the
  panel's and Studio's answer to a refused consent, the Auto-allow toggle's
  answer, the log lines for a standing or environment bypass and for a waived
  render, and a rescue load's certificate used to say the verdicts will not
  persist, the denial stands, or the row could not be recorded, appended,
  written or kept. A consent whose audit row met this is still refused, and
  the repair still stops there with exit 2. A non-finite number is written as
  null.
- The gate ledger follows a linked ComfyUI output folder, as ComfyUI does when
  it saves, so an output folder that is a link to another disk, or lies below
  one, keeps its checks, consents and residency settings. A link whose target
  is missing, such as one to a disk that is not mounted, is refused rather than
  followed onto the disk below, and nothing is made there. Unlike 1.4.0, a link
  at the ledger's own name, `dgxm_gate_ledger.jsonl`, is refused too: move the
  file it leads to into its place. A folder above the output folder that this
  account may enter but not list is no obstacle. When the ledger cannot be read
  or written, the ComfyUI log now names the cause and the path, and the answer
  to a refused consent points to that log ([TROUBLESHOOTING #5](docs/TROUBLESHOOTING.md#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc)).
- Fix: a damaged line in the gate ledger, as a full disk or a power cut leaves,
  is logged once by each process instead of at every telemetry poll, where it
  filled ComfyUI's log panel. An unfinished last row in the Gate's report file
  no longer swallows the next report, which made `dgxm gate --last` call a
  finished run failed.
- Turning Auto-allow capacity rescue off, like revoking one consent, now takes
  effect first and writes its audit row after, as best it can: turning a
  bypass off is the safe direction, so the ledger may show a grant that
  nothing honours, and calls revoked a bypass still in force in two cases
  only: a power cut that undoes a setting whose folder did not sync, and two
  ComfyUI processes sharing one cache directory whose toggle changes overlap
  (both below). The toggle used to
  write the row first and stay on when the row failed. When the row
  is not durable or not written, the answer is a 200 that says so in a new
  `notice` field, and the panel shows those words under the toggle, or in
  place of the revoked consent's row, without "Could not". When the setting
  could not be saved, the toggle reads it back, either way: if it reads the
  new value (only its folder did not sync), the change stands, turning it on
  clears the eligible cards as before, and the panel says the setting may not
  survive a power cut; if it reads the old value, the answer is the 503 it
  was, and an off writes no revoke row. Turning it on used to answer 503 here
  while rescue ran without asking. A setting whose file does not decode reads
  as off, as it does everywhere; one the OS will not let the driver read
  answers that 503, so an off writes no revoke row while the file may still
  hold on. Within one ComfyUI process, two toggle changes now take
  turns, so an on and an off at once can no longer leave rescue on behind a
  revoke row; one that cannot take its turn within its bound answers 503 and
  changes nothing. Two processes that share one cache directory still do not
  take turns. An on whose request timed out while its audit row waited no
  longer turns rescue on afterwards; an off that lands late still stands, and
  the driver log says so. The panel's ledger count reads "audit records", not
  "waivers": it counts every waiver and certificate key, revoked ones
  included.
- A consent refused because its row is in the ledger but not durable now
  says a standing or environment bypass still applies "without a durable
  audit row", as the log line beside it does, and that log line names its
  source as "a capacity bypass from env" rather than "a env capacity bypass".
- A LoRA graph on a `+fsdp` preset with the default Init passes its first-use
  identity check once and keeps that PASS. The check expected the slab path,
  which FSDP never takes, so it ended INCONCLUSIVE in every session ("slab
  residency was requested but not exercised"), cost about 40 s, turned
  slab_weights off for the session, and one session refused the render while
  the next let it through
  ([TROUBLESHOOTING #92](docs/TROUBLESHOOTING.md#92-a-render-refuses-with-fsdpgateprooferror-and-the-retry-says-the-same-thing)).
  A rank that reports slab residency under FSDP, where the Worker turns it
  off, makes the check INCONCLUSIVE.
- A check on a topology that shards the weights (FSDP) vouches only for its own
  context. It wrote its verdict for Fleet's per-rank context too, though Fleet
  renders the whole model on one rank, with slab residency and lazy swaps the
  check never ran. This changes released behaviour: a LoRA graph on an
  unvouched family that passed under FSDP gave Fleet KSampler a PASS. Fleet
  cannot run the check itself, so a Fleet render of it now runs on stock
  residency (or refuses under comfy-managed residency) until a normal render
  on a topology without `+fsdp` earns the Fleet PASS. A dual-model check
  likewise writes nothing under Fleet's context, which never reads a dual key.
- Every refusal of an FSDP render that no exact identity gate PASS authorizes
  is tagged class P and names the model, the topology preset, the verdict that
  stands, and what to do next: a topology without `+fsdp`, `auto_gate=off`, or
  the Identity Gate node to try the proof again. It was an untagged error.
  Under FSDP a fault of the Worker fleet that cuts the check short keeps its
  own type, and its text adds one sentence naming the model and the preset and
  saying the check recorded no verdict, changed no setting, and runs again on
  the next render; a typed class C refusal, such as a refused price, keeps its
  own words.
- A fault of the Worker fleet during an identity check costs the model nothing.
  On the pair one killed actor turned a PASS into RETESTING for good and turned
  `lora_low_rss` and `slab_weights` off for the session, after which each LoRA
  strength change could cost 80 to 100 s; every render refused while the
  driver stopped a lost fleet did the same; and the Identity Gate node after
  `dgxm restart` waited 52 s and failed untyped. Now such a check withdraws its
  RETESTING row with one appended row, keeps every verdict and setting as it
  was, and the render follows the gate ledger as it stood; the Identity Gate
  node answers "The Worker loops restarted; queue again". A Worker whose I/O
  thread is stalled on a stuck read (`this Worker's I/O thread did not answer
  ...`) counts as such a fault too, since that thread reads bounded sample
  windows and headers of the model files, capacity and status, and never loads
  the weights or runs the path under test. The stall counts at both of the
  calls that reach a check: the file identity, and the load's price a render
  asks before it. A Worker lost at that price counts too, as it does at every
  later call: a refused price counts when every rank that gave no price
  reported the stall itself or failed as a lost Worker or another fault of
  the fleet (the class C refusal reads as before; a rank that did not answer
  in time, or failed in another way, is not this case and keeps the denial).
  After two such
  faults in a row once a check's proof renders began, the automatic check of
  that combination rests for the session and renders it on stock residency
  (under FSDP or comfy-managed residency, which have no stock to fall back
  to, the render refuses class P and names what works), saying so and naming
  the Identity Gate node. One stuck read counts once, however many renders it
  stops. A check decides on everything already in hand when
  the fault comes: every proof render and swap cycle counts from the moment it
  returns, so a stock reference that already differs keeps the denial. A
  fleet the driver has already marked lost is read as lost too: its dispatch,
  policy apply and setup reads refuse with a typed error the check knows,
  where a plain error had cost the levers or, in the cross-residency leg,
  written INCONCLUSIVE over a PASS
  ([TROUBLESHOOTING #2](docs/TROUBLESHOOTING.md#2-every-attach-times-out-after-one-failed-attach)).
- After an identity gate PASS that proved slab residency, the session uses
  slab residency. The check's last proof render loads the model on stock
  residency to compare, and that copy stayed for the session: more memory,
  and with the levers off a LoRA change could cost 80 to 100 s. When every
  rank holds that one model whole, the PASS now drops it with the Workers' own
  unload, which copies nothing on unified memory, and the next render loads
  the proved residency (on Krea2 FP8 about 4 s once). A copy held only in part,
  or beside a second model, stays as before, since its drop would copy weights
  to the host. The drop comes after the PASS row is written, so an unload that
  hangs or is interrupted never delays or loses the verdict. After
  INCONCLUSIVE or FAIL the stock copy stays.
- A check under `slab_weights` off or comfy-managed residency no longer
  revokes the `slab_weights` on contexts it never runs, so an earlier PASS
  there stands; under `auto`, a PASS that did not run slab no longer leaves
  those contexts refused for the session: their first render runs its own
  check.
- A default Init with `lora_low_rss` turned off gets the in-place LoRA bake
  that a default render's PASS allows, where the classic bake does not fit.
  The permission read the stock policy the render fell back to for want of a
  lora-off PASS, which is the very case it exists for, so it was never sent
  and the refusal's advice looped.
- Every view of the gate ledger keeps one row per combination and context, the
  settings a verdict was read in. `dgxm gate list`, the `l` key of `dgxm top`,
  Studio's gate inspection, the PASS log line (except an FSDP reload check's),
  the quarantine log line, the normal render's and Fleet's stock fallback
  lines, and the stock refusal that says no PASS stands ("(stale, read in the
  context topology uly2, slab on, low-RSS auto)") name that context. The
  first-use notice ("this model+stack combination on topology uly2 is ...")
  and its closing verdict name the topology. The panel's summary and the
  Cluster Status node show counts, one per combination and context, and name
  none. A view kept only the newest row per combination, so a RETESTING row
  under one preset read as the state of a render under another, which kept its
  own PASS.
- Fleet KSampler and the Identity Gate node give a combination the levers its
  graph asked for when another combination's aborted check had turned them
  off, as the samplers already did, so that check no longer changes their
  capability context.
- After an identity check was cancelled or could not finish, another checkpoint
  is priced with the residency settings the graph asked for. The check turns
  `slab_weights` and `lora_low_rss` off for the combination it ran on, but the
  UNET Loader and the samplers read them as off for every model in their
  capacity price, so a checkpoint that fits only under slab was refused on each
  queue until ComfyUI restarted. The loader keeps them off while the graph still
  loads a file the check ran on, also with another `weight_dtype` or LoRA set.
  Basic Scheduler (DGX Monarch) gives them back too, except to a model the check
  ran on, either one of a pair included
  ([TROUBLESHOOTING #5](docs/TROUBLESHOOTING.md#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc)).
- KSampler Pipeline waits until fewer than `pipeline_depth` renders are in flight
  before it prices the next seed, so at depth 1, the default, it can free
  ComfyUI's models and the Workers' idle caches for it. Before, it priced each
  seed there behind the render before it, when neither may be freed, so a sweep
  could refuse where the same seeds render one by one, and the finished images
  were lost
  ([TROUBLESHOOTING #56](docs/TROUBLESHOOTING.md#56-minimax-h3-render-refused-activation-footprint-preflight)).
- A model on an explicit topology loads once when its first render runs the
  identity gate. The UNET loader placed it on every rank, the gate dropped it
  a moment later, and the first proof render loaded the file again: about half
  a minute to a minute and a second pass over the file per rank, and on
  2026-11-06 a capacity
  refusal for the Kandinsky 5 Pro template, priced while the first copy's host
  memory still counted. The loader now leaves the load to the gate's first
  proof render when the gate will run. A graph with a BasicScheduler (DGX
  Monarch) still loads at least twice, because the scheduler loads the model to
  compute its sigmas before the gate. A Krea 2 or FLUX.2 file that the loader
  placed on slab residency loads a third time, because the scheduler runs on
  stock residency until a PASS or an accepted capacity rescue covers the
  combination. No shipped template uses the node. The gate, its verdict and the
  render are unchanged ([TROUBLESHOOTING #61](docs/TROUBLESHOOTING.md#61-the-first-render-took-minutes-and-the-next-one-took-seconds)).
- A LoRA renders as it does in stock ComfyUI. The Workers baked a LoRA with
  ComfyUI's classic merge, the math stock runs only with DynamicVRAM off,
  while stock's default applies a LoRA when a layer casts its weight, in the
  forward's dtype and with requantization seeded by the module's name. The
  pruned INT8 MiniMax H3 file with the p-h3-image LoRA read NRMS 0.077 against
  stock at one step and 0.257 at 8 steps, and Kromoss BF16 with a DMD LoRA
  read 0.0365 to 0.0635 at one step. Every bake now computes the weight stock's cast
  computes; a probe found it bit-identical to stock on the file's INT8 ConvRot
  and BF16 layers. MOSS-Image INT8 with a LoRA still refuses (#129) until a
  hardware run measures it
  ([TROUBLESHOOTING #145](docs/TROUBLESHOOTING.md#145-a-lora-render-on-a-worker-differs-from-stock-comfyui)).
- `[worker_args] fp8_matrix_mult` (`"auto"`, `"on"` or `"off"`) chooses whether
  the models the actors build take ComfyUI's FP8 matmul path. ComfyUI's
  `--fast fp8_matrix_mult` reaches only the driver's own loads, because the
  actors start ComfyUI without its argument list: `"on"` gives every actor build
  the loader option the flag stands in for, `"off"` builds a loader's
  `fp8_e4m3fn_fast` as `fp8_e4m3fn`, and `"auto"`, the default, keeps the
  previous behaviour. Every model build in the driver and in each actor logs
  one `FP8 compute:` line naming the operations class ComfyUI picked.
  `dgxm doctor` shows the setting, `dgxm status` prints it when cluster.toml
  sets the key and `dgxm status --json` always carries it, and
  `tools/fp8_paths.py` reads from a checkpoint's header which class it takes
  under each setting. On 2026-10-31 the FP8 matmul path rendered plain FP8
  files as noise on GB10, in the actors under `"on"` and in the driver under
  `--fast fp8_matrix_mult` alike, though it sampled 24 to 30 percent faster,
  so `"on"` is unsafe there and the default stays `"auto"`. FP8 speed on GB10
  comes from comfy-kitchen files: the Krea2 Turbo fp8_scaled file sampled in
  65 s against 73 s for BF16 at one-step NRMS 0.068, while a BF16 file cast to
  `fp8_e4m3fn_fast` drifted past the 0.10 floor
  ([Models](docs/MODELS.md#fp8-compute-paths),
  [VALIDATION](docs/VALIDATION.md#fp8-compute-paths),
  [TROUBLESHOOTING #141](docs/TROUBLESHOOTING.md#141-fp8-renders-run-no-faster-than-bf16)).
- The two probes of #93 item 6 ran on the head and changed nothing: comfy-kitchen's
  own NVFP4 GEMM was the fastest path at every MiniMax H3 linear shape, and its
  built-in Sol-Attn kernel ran as fast as the sol_attn package's with about twice
  its error against exact attention, so the lever keeps the package
  ([VALIDATION](docs/VALIDATION.md#item-6-probes-nvfp4-gemm-and-sol-attn-2026-10-31)).
- INT8 ConvRot linears run a Triton GEMM kernel in place of comfy-kitchen's
  CUTLASS kernel, in the ComfyUI process and in every actor, with identical
  output; in the 2026-10-28 and 29 comparison MiniMax H3 and Wan Animate 2
  rendered 16 to 25 percent faster. `[worker_args] int8_gemm = "cutlass"` turns it off in the actors and
  `DGXM_INT8_GEMM=cutlass` in the ComfyUI process. A process without Python.h,
  Triton or a validated comfy-kitchen release (0.2.37, 0.2.40 or 0.2.41) runs
  CUTLASS and logs one WARNING ([Models](docs/MODELS.md#int8-gemm-kernel),
  [TROUBLESHOOTING #138](docs/TROUBLESHOOTING.md#138-the-log-shows-an-int8-gemm-warning-and-int8-renders-run-stock-cutlass)).
  The kernel option's install points ran on hardware, one short render per
  process kind ([VALIDATION](docs/VALIDATION.md#int8-gemm-kernel-comparison-2026-10-28-and-29)).
- MiniMax H3 image to video now has speed and memory records at 5, 10 and 15
  seconds (1344x768, 20 steps) on the pair and on one Spark. On the pair a
  15 second clip samples in about 45 minutes with exact attention and 26 with
  Sol-Attn under its waiver, and a session admits it twice. One rank on the
  sibling alone rendered it in 83:31 with 75 GiB free at the lowest, after
  the one-hour sample timeout cut off a first attempt. A single RTX 5090's
  reported 8.6 minutes for the same clip stays beside them
  ([BENCHMARKS](docs/BENCHMARKS.md#minimax-h3-speed-and-memory-by-clip-length-2026-10-29-to-2026-10-30-head-capped)).
  The activation charge runs 1.4 to 2.2 times the pair's measured activation
  and 1.9 to 3.3 times one rank's
  ([VALIDATION](docs/VALIDATION.md#h3-capacity)).
- The MiniMax H3 activation preflight is refitted to five hardware points and
  Config A's measured use: it charges each rank an 11.0 GiB floor and 129,024
  bytes per row on the rank, in place of 1,032,192 bytes per row with no
  floor, and keeps 73,728 bytes per row of the whole sequence. On the pair it
  admits the 15 second clip's second request in a session and the gate's slab
  path, which the old charge of 60.1 GiB per rank refused against the 17.6 GiB
  the render measured. The one-rank BF16 shape that the 2026-08-05 kill made a
  refusal rendered on 2026-10-31 beside the driver, holding 5.5 GiB, so the
  preflight now admits it, and it admits the 15 second clip on one Spark with
  36.7 GiB to spare. Each completed render clears by 6.5 GiB or more, and the
  charge stays above what every measured render used
  ([VALIDATION](docs/VALIDATION.md#h3-capacity),
  [TROUBLESHOOTING #56](docs/TROUBLESHOOTING.md#56-minimax-h3-render-refused-activation-footprint-preflight)).
- The refitted price passed its hardware checks on 2026-10-31 with both
  driver preflights on. The 15 second MiniMax H3 clip rendered on one Spark
  in both layouts: one rank on the sibling alone in 99:31, and one rank on
  the head beside the driver in 105:51, where the earlier charge refused it
  at the loader. The 61.7 GiB BF16 file rendered at 5 seconds as one rank beside
  the driver through the capacity rescue in 22:30
  ([VALIDATION](docs/VALIDATION.md#activation-across-clip-lengths-measured-2026-10-29-and-30),
  [BENCHMARKS](docs/BENCHMARKS.md#minimax-h3-speed-and-memory-by-clip-length-2026-10-29-to-2026-10-30-head-capped)).
- `compile_dit` no longer forces stock residency on the families it leaves
  eager, such as Qwen-Image, Qwen Image 2.1, LTX and Ideogram4; the Init
  tooltip names the families it compiles ([TROUBLESHOOTING #14](docs/TROUBLESHOOTING.md#14-first-render-pauses-9-s-with-compile_dit-on)).
- Before a render-site capacity check refuses, the driver unloads the models
  ComfyUI holds on its host, such as the last render's text encoder and VAE,
  and checks again; set `DGXM_DISABLE_DRIVER_UNLOAD=1` to turn this off. It
  stands down only for work on the Workers attached now, so a Reset attached
  mesh or a Clear and retry earlier in the session does not stop it. On
  hardware (dev `e77694c`, 2026-11-12, the first Spark under its stability clock cap, max 2100 MHz, highest reading 2093 MHz) the session that had shown the fault ran again with its
  reset: the render-time check unloaded two models, gained 39.2 GiB, and the
  render ran. The loader's own unload after a reset is not yet run on
  hardware, since that load fitted with the swap credit alone
  ([VALIDATION](docs/VALIDATION.md#found-on-the-release-build),
  [TROUBLESHOOTING #56](docs/TROUBLESHOOTING.md#56-minimax-h3-render-refused-activation-footprint-preflight)).
- Before a render-site capacity check refuses, the driver now also asks the
  actors to release their allocator caches once ComfyUI's own models are
  unloaded, so a session's second render no longer counts the first render's
  retained activations as spent. The identity gate runs the same checks for
  the whole request before its proof render: a request that cannot fit the
  slab path gets one INCONCLUSIVE capacity row and no proof render, renders on
  stock residency, and the next request checks again ([TROUBLESHOOTING #56](docs/TROUBLESHOOTING.md#56-minimax-h3-render-refused-activation-footprint-preflight)).
- Fix: after the Workers' models go, the render-site capacity checks charge
  the DiT again. The memos that credit a model a finished render or a
  pipelined submission placed outlived a Clear VRAM node at `hard`, an
  identity ceremony's clean reload and the driver's other drops of every
  rank's models, so under `auto` a re-queue after a hard Clear VRAM was priced
  with its DiT credited although the Workers had dropped it, and could admit a
  render whose DiT and activations do not fit together. These doors now
  drain them, the mesh's own included (a fleet marked defunct and a new
  fleet in place of a retired one, a configuration change, a topology change or a failed setup's rollback, a
  worker-policy change on which a Worker drops a model, which its
  `apply_worker_args` reply now names), and every check, the
  gate's capacity check included, reads one record of what this box's
  Workers hold in each model slot, tracked at load and dispatch.
  The credit is the same under `auto` and an explicit preset: ComfyUI's
  cached loader node does not load the DiT again after a hard clear or a
  recycle, so either one ends the credit until a load or a render's dispatch
  records the checkpoint again. CPU tests; not run on hardware
  ([TROUBLESHOOTING #56](docs/TROUBLESHOOTING.md#56-minimax-h3-render-refused-activation-footprint-preflight)).
- Fleet KSampler now checks the combined memory demand of the jobs
  assigned to the driver's host before the first lease of each wave.
  Each independent group loads a full copy even when an ordinary render
  could shard the model. Each local Worker must confirm its own placement
  before the driver can credit the wave. A contradictory reply still
  returns the result and leaves residency uncertain. These checks have
  CPU coverage only
  ([TROUBLESHOOTING #52](docs/TROUBLESHOOTING.md#52-driver-side-footprint-preflight-refused-a-render)).
- Fix: the render-site capacity checks credit a DiT only for what the
  Workers on the driver's box hold in the slot the model loads into. Five
  cases credited a load the Workers did not have, so a render whose DiT and
  activations do not fit together could be admitted: a check that cleared a
  pending load credited the retry of a render stopped before its dispatch;
  a pipelined submission kept its credit after a plain render of another
  file replaced it; a failed render of another file left the first file
  credited; a second loader into the same slot left the first file credited;
  and a file the unconditional slot held was credited for the main model,
  which loads it again. An explicit preset whose loader left its load to the
  identity gate's ceremony was also credited, although nothing had loaded.
  After a failed or abandoned render the checks now ask the driver box's
  Workers once what they hold. Each must confirm the file, slot and loader
  options. With no answer, the refusal says the weights were charged in full
  and why. An unload that raises is treated the same way: a Clear VRAM node
  at `hard`, the capacity rescue's slot drop or one of the identity gate's
  unloads whose call failed after the Workers had dropped their models left
  the DiT credited, so the next render of it passed the driver's checks with
  no charge for its reload. A render whose own setup dropped the model after
  it was priced (a route change under `auto`, a policy change, the reset of a
  wedged fleet) went out on the price that credited it; it is now priced
  again after the setup and before its dispatch. CPU tests; not run on hardware
  ([TROUBLESHOOTING #56](docs/TROUBLESHOOTING.md#56-minimax-h3-render-refused-activation-footprint-preflight)).
- Fix: under a `*+fsdp` preset the render-site driver footprint and MiniMax
  H3 checks charge a DiT load still to come at one rank's shard, the price the
  loader node already charges for the same load, wherever the loader's rule
  proves a shard build on the driver's box. They charged the whole file, so a
  first render the loader admitted could be refused one node later. Both
  sites call the one rule; where it proves no shard build both charge the
  whole file. CPU tests; not run on hardware ([TROUBLESHOOTING #52](docs/TROUBLESHOOTING.md#52-driver-side-footprint-preflight-refused-a-render)).
- Fix: several refusals named a way out that is refused as well, or that cannot
  help. A Krea2 render with reference latents was sent to topology `single`,
  which on two GPUs is dp2 and refuses a batch of one; that refusal, the one
  for audio and video latents, and the Krea2 and LTX texts now name the one-GPU
  run, Init `mode=local` with `gpus_per_host=1`. So does every other refusal
  that sends a render to `single`: those of the model families, for ring pads,
  the ring cuDNN kernel, NVFP4 scales and Skip Layer Guidance. On four
  Sparks the MiniMax H3 and LTX refusals offered a two-rank layout; they now
  name a preset whose degree is the whole world, `uly4` there, and offer it only
  for more Sparks than the render uses. LTX's also names `cfg2` for video without
  audio whose prompt and negative run in one call: each Spark then holds one of
  the two clips. The driver, slab and LoRA bake
  capacity refusals no longer offer to drop the page cache, which their
  MemAvailable reading already counts, and the bake refusal no longer offers
  `slab_weights=off`, which needs more memory. The FSDP price past world 2 now
  says that it charges a pair's half and not the rank's own share. Only the
  words changed. CPU tests ([TROUBLESHOOTING #16](docs/TROUBLESHOOTING.md#16-single-preset-refuses-because-the-latent-batch-does-not-divide-dp)).
- Fix: with `lora_low_rss` off the loader node and the render-site footprint
  check charge the stock host copy, as they do for `slab_weights=off`. The
  Worker turns slab off without `lora_low_rss` and loads stock, but the
  driver priced the slab load it never makes where `slab_weights` was on or
  `auto` met a vouched family; the Worker's own price still refused a load
  that could not fit. Every driver price now reads the Worker's rule from
  one place. CPU tests; not run on hardware.
- Fix: where ComfyUI keeps every model through the driver's unload but the
  cached blocks it returns free enough for the render, the check runs again
  on the reading after the release and lets the render through. It refused
  on the first reading, and the same render passed when queued again. CPU
  tests; not run on hardware.
- Fix: the loader node stops asking the Workers about the models a graph
  loads into the other slot at the first question that goes unanswered. One
  such question already means no credit, and each one after it waited the
  whole 10 s quote deadline on a rank gone silent. CPU tests.
- Fix: memory figures out of range no longer end a check with a raw error or
  show a figure that cannot be. A reserve, a Worker's MemAvailable reading or
  the Init node's reserve widget that is not finite reads as unset. A MiniMax
  H3 clip of no frames under context windows counts no audio rows, where the
  count divided by zero. A read that fails on an opened checkpoint refuses
  class P as the header check, naming the file, where a raw system error
  passed through. A stock price whose credit exceeds the load shows 0 GiB
  needed, not a negative figure, and a LoRA stack baked in place lists no
  credit or dropped model on the card. CPU tests.
- Fix: two LTX Add Guide nodes that each take one canvas and feed two
  samplers are no longer added together. Each render carries one chain of
  guides, so the LTX activation check charges the canvas its largest chain,
  and a guide chained behind another still adds to it. CPU tests.
- Fix: the loader compares MiniMax H3 canvases after applying each sampler's
  context window. A wider clip can have the largest window even when a
  longer clip has more rows in total. CPU estimates only.
- Fix: the driver can estimate render memory and latent dimensions from a
  legacy scaled FP8 header without reading tensor values. CPU tests.
- Fix: the render memory check prices a batch at the share one data-parallel
  rank samples. It priced the whole batch, so a batch that fits could be
  refused before dispatch on dp2, on `single` on a pair, and on four Sparks
  under `uly2`, `cfg2` or `auto`: eight Wan 14B clips of 81 frames at 720p were
  priced at 108.9 GiB where each rank samples four, 54.4 GiB. The reference and
  pose check counts one rank's rows the same way. The render memory check also
  counts an old model the load drops first, as far as that frees more than the
  new model takes, so a change to a smaller model is no longer refused for room
  about to be free. CPU tests; not run on hardware ([TROUBLESHOOTING #79](docs/TROUBLESHOOTING.md#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency)).
- At CFG 1 the MiniMax H3 dispatch estimate includes Sampler Custom's
  negative when it may run, including when the sampler is unknown.
  The deadline counts whole negative calls known to run at every step.
  The old estimate counted the positive alone and under-charged wherever the
  negative was the larger call. On the t2va template's canvas (1344x768, 124
  frames) a negative that alone carries one keyframe adds 0.19 GiB on one
  rank and 0.13 GiB per rank under uly2. The shipped templates do not move:
  the video ones use the KSampler, which names its sampler. CPU tests.
- Fix: the loader node reads only the nodes ComfyUI will run in three more
  places. The explicit dp batch check no longer refuses a load for a sampler
  that never runs; the checkpoints a consent covers and the Old-Model card
  spares no longer take a stock loader's file or a loader that never runs;
  and the MiniMax H3 and LTX activation prices no longer take a canvas that
  never runs, which charged a longer clip than the graph renders or, for a
  dead LTX canvas with its size on a link, charged nothing. CPU tests.
- Fix: the loader's memo of driver models it charged keys each file by the
  name its loader widget shows, not its base name, so a larger file of the
  same name in another folder no longer takes the smaller one's credit and
  goes uncharged. CPU tests.
- Fix: the Wan SCAIL, SCAIL-2 and Animate 2 activation check credits an
  explicit preset's eager load, as the driver footprint and MiniMax H3 checks
  do. It charged the file a second time against a reading that already held
  it, so a long clip or a busy box whose activations fit was refused. CPU
  tests; not run on hardware
  ([TROUBLESHOOTING #47](docs/TROUBLESHOOTING.md#47-wan-scailscail-2-render-refused-activation-footprint-preflight)).
- Fix: a checkpoint whose header length field is damaged no longer makes the
  render-memory price, or the latent shape read from the same header, read the
  file's weights into the driver's memory. The declared length is now held to
  the bound the strict header parser uses and to the file's size before any
  header byte is read; a length outside them makes no claim, and the render
  goes on to the Workers' own checks. CPU tests.
- Fix: the MiniMax H3 activation check, the reference and pose check and the
  driver footprint's reference report read a Sampler Custom render's
  conditioning from its guider. They read only a KSampler request's own, so a
  Sampler Custom render, p-h3-image's among them, was priced on its latent
  alone: a p-h3-image edit with nine large pictures counted 8,285 rows where
  the same conditioning on KSampler counts 83,714. The sample deadline reads
  the guider's rows too. CPU tests; not run on hardware
  ([TROUBLESHOOTING #56](docs/TROUBLESHOOTING.md#56-minimax-h3-render-refused-activation-footprint-preflight)).
- Fix: the reference and pose check counts only the positive entries that can
  run in one step. It summed every entry's references, so two entries whose
  timestep windows never overlap, sharing one reference, were priced as one
  call holding both (7.19 GiB where either needs 6.88). Overlapping windows,
  and entries with no window, keep the sum. It prices the largest pose of the
  entries that can share a step; it took the first, which could be smaller
  than a later entry's own. CPU tests; not run on hardware
  ([TROUBLESHOOTING #47](docs/TROUBLESHOOTING.md#47-wan-scailscail-2-render-refused-activation-footprint-preflight)).
- The driver's deadline for a render's sample call grows with the work. For
  MiniMax H3 and Wan SCAIL, SCAIL-2 and Animate 2 it allows 600 s per step at
  109,466 packed rows per rank, scaled linearly with the rows on each rank, at
  least 120 s per step and at most six hours in all. A MiniMax H3 step gets
  that once for each model call the request states: each positive entry, and
  each negative where the sampler runs the negative (CFG other than 1, or a
  sampler that keeps it at 1), on a two-checkpoint guider's second model too.
  `DGXM_SAMPLE_TIMEOUT`
  stays the floor, 3600 s unless set, and wins over the cap. A 15 second H3
  clip on one Spark, which sampled for 80 minutes and was cut off at the hour,
  now gets 200 minutes; other families keep the larger of the floor and 120 s
  per step. Each render logs its deadline and the terms behind it at INFO
  ([TROUBLESHOOTING #139](docs/TROUBLESHOOTING.md#139-a-long-render-fails-with-timeouterror-when-the-sample-deadline-passes)).
- MiniMax H3 Context Windows (DGX Monarch) carries ComfyUI 0.44.0's MiniMax
  H3 context windows (#17425) to the Workers. It takes the stock node's
  widgets, and each Worker applies ComfyUI's own node to its render clone, so
  each window is one model call on a shorter clip, which Ulysses splits as it
  splits a whole clip. The sample deadline counts every window's rows. It
  refuses class P on a Worker whose ComfyUI predates 0.44.0, on another
  family and on a two-checkpoint guider's negative model. For joint windows,
  the render check prices the largest window of the dispatched model.
  The loader compares each canvas at its own window size only when it can
  establish the canvas and joint windows for every sampler.
  At the node's defaults the t2va template at 15 seconds (1344x768, 362
  frames) is charged 15.9 GiB per rank under uly2 where the whole clip was
  25.0. With `sequential_steps` above 0 both checks still charge the whole
  clip because the sequential peak remains unmeasured. A canary seam
  checks the stock contract. The recorded one-GPU and uly2 runs of 2026-11-04
  used joint windows and produced identical latents; a Worker on ComfyUI 0.43
  and `sequential_steps` above 0 have not run on hardware
  ([MODELS](docs/MODELS.md#model-minimax-h3-t2va-fl2va-ref2va-av),
  [VALIDATION](docs/VALIDATION.md#minimax-h3-context-windows),
  [TROUBLESHOOTING #142](docs/TROUBLESHOOTING.md#142-a-render-with-minimax-h3-context-windows-dgx-monarch-refuses)).
- Sampler Custom explains before dispatch when a two-model guider at CFG one
  would skip a prediction the selected sampler needs.
- Sampler Custom recognizes stock operations that force a negative pass
  at CFG one for MiniMax H3 and MiniMax-H3-Image, without enabling
  automatic cfg2. Workers can import the stock alternative Euler sampler
  when ComfyUI loaded it under a path on the driver.
- MiniMax H3 checks the actual model call when a sampler overrides its
  sampling method. A schedule that skips every call can finish without
  a missing-text or window-shape refusal.
- MiniMax H3 and MiniMax-H3-Image explain how to wire negative text on Dual
  Model Guider when the negative model needs it. An encoded empty prompt
  works. A skipped negative pass needs no text.
- MiniMax H3 Context Windows (DGX Monarch) takes the two inputs ComfyUI master
  added on 2026-12-06, `sequential_steps` and `carry_frames`, with stock's
  defaults, so a master graph that sets them is carried, not silently
  rendered without them. At 0 steps, the default, the request stays byte for
  byte what it was. Above 0 otherwise supported layouts run stock's sequential steps. From
  the second window on, stock holds the carried frames with a latent mask,
  which the sharded H3 forward runs at stock's times. A Worker whose ComfyUI
  node lacks the input, such as 0.47, refuses class P inside the sample
  load guard. With an explicit topology the loader can load models earlier.
  A second model that receives a short window with the shapes of the whole
  clip also refuses class P. Use joint windows or ordinary CFG with negative text. No
  sequential render has run on hardware
  ([TROUBLESHOOTING #142](docs/TROUBLESHOOTING.md#142-a-render-with-minimax-h3-context-windows-dgx-monarch-refuses)).
- A MiniMax H3 render whose latent carries a latent noise mask, from Set
  Latent Noise Mask or from the sequential steps above, runs on the sharded
  forward. Each masked row takes the time stock's forward gives it. The
  two-block CPU tests cover six masks at one rank, Ulysses 2 and ring 2,
  and three masks at three and four ranks. The Gate can use a mask on the
  first request. A PASS does not establish masked-row fidelity. No masked
  render has run on hardware, and what a mask adds to a rank's peak memory is
  not measured
  ([MODELS](docs/MODELS.md#model-minimax-h3-t2va-fl2va-ref2va-av),
  [VALIDATION](docs/VALIDATION.md#minimax-h3-masked-rows)).
- A capacity-rescue consent now keeps slab residency when stock residency
  cannot load the checkpoint. The identity gate records INCONCLUSIVE with
  `cross_mode=CAPACITY`, takes no lever, and the render proceeds under slab.
  On 2026-10-30, before this change, the 61.7 GiB MiniMax H3 BF16 file was
  refused under stock. Since the change it has rendered on one Spark under
  `DGXM_AUTO_RESCUE=1` (2026-10-31), and on the pair and on one Spark under
  `DGXM_ALLOW_SLAB_RESCUE=1` and under the panel's card (2026-11-04). The pair
  under `DGXM_AUTO_RESCUE=1` and the Auto-allow toggle have no render record
  ([VALIDATION](docs/VALIDATION.md#bf16-capacity-rescue-2026-10-30-a-recorded-limitation)).
  `DGXM_ALLOW_SLAB_RESCUE=1`, `DGXM_AUTO_RESCUE=1` and the Auto-allow
  toggle give the same consent record as the panel click. The panel now lists
  the rescue card a refusal offers after such a verdict or after an update, and
  a Worker's rescue offer becomes that card when the driver holds no rank
  ([TROUBLESHOOTING #5](docs/TROUBLESHOOTING.md#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc)).
- Worker-assisted VAE decode, off by default: with
  `[worker_args] worker_vae_decode = "auto"` the stock VAE Decode and VAE
  Decode (Tiled) nodes split a video decode over the Workers, the driver
  decoding its own share and each rank on another GPU the rest. ComfyUI's own
  decode loop runs once on the driver with only its per-unit decode swapped,
  so the output is byte-identical to the one-host tiled decode: MiniMax H3
  through both nodes, and the Wan 2.1 and 2.2, HunyuanVideo 1.0 and 1.5 and LTX
  video VAEs through VAE Decode (Tiled). A decode splits on Python 3.11, 3.12,
  3.13 and 3.14 only: the split compares the code that Python compiled on both hosts,
  and on another version, or where the hosts run two versions, the decode stays
  on the driver and the log says why. So does the decode of a decoder whose code
  holds a Python instruction that this check cannot follow, or may change one of
  the decoder's own buffers or weights. A VAE with quantized layers, and any
  decode on a driver whose ComfyUI decodes on the CPU, stay on the driver. A
  Worker loads the driver's VAE file, by the name Load VAE lists,
  in the driver's dtype, decodes under the driver's attention and torch
  backend flags, holds one decode VAE that `status()` reports and `clear_vram`
  drops, and declines any unit it cannot decode exactly, which the driver then
  decodes with one WARNING; a reply of any other shape or dtype than the stock
  function's is refused the same way. Replies waiting on the driver stay
  within a 2 GiB budget. Each decode logs whether it split and over how many
  ranks, and `dgxm doctor` shows the last one. The key stays out of the
  Gate's contexts and the trust fingerprint. CPU tests compare bytes against
  real ComfyUI. On the pair the saved PNG frames were pixel-identical for
  Wan 2.1, LTX 2.5, MiniMax H3, HunyuanVideo 1.5 and 1.0 (through Kandinsky5
  Video Lite) and Wan 2.2 TI2V 5B. These hardware compares ran on development
  builds from 2026-10-31 to 2026-12-08; the split of this release has been
  compared on the CPU only. LTX 2.3 and LTX 2.5's convolutional VAE are
  unchecked ([Models](docs/MODELS.md#worker-assisted-vae-decode),
  [VALIDATION](docs/VALIDATION.md#worker-assisted-vae-decode),
  [TROUBLESHOOTING #140](docs/TROUBLESHOOTING.md#140-a-vae-decode-did-not-split-over-the-workers)).
- A Wan 2.2 TI2V 5B template, `dgx-monarch-wan22-ti2v.json`, runs the one
  FP16 checkpoint with the Wan 2.2 VAE at the settings of ComfyUI's own TI2V
  template: 1280x704, 121 frames at 24 fps, 20 uni_pc steps at cfg 5 and
  shift 8. auto runs it on uly2. A Load Image wired to `start_image` makes it
  image to video, and the Wan adapter shards the per-frame timesteps that
  image brings. Its VAE splits under Worker-assisted VAE decode through VAE
  Decode (Tiled), and on CPU the real file splits byte-identical to the stock
  tiled decode. On 2026-11-04, over the shipped 20 steps, one GPU matched stock
  ComfyUI pixel for pixel and uly2 matched one GPU, so the row is HW
  ([MODELS](docs/MODELS.md#model-wan-2-2-ti2v-5b),
  [VALIDATION](docs/VALIDATION.md#evidence-wan-2-2-ti2v-5b)).
- p-h3-image, PrunaAI's 8 MP image model on MiniMax H3 (ComfyUI #17506),
  runs on the MiniMax H3 adapter: ComfyUI builds its DiT as MiniMax H3. The
  `dgx-monarch-p-h3-image.json` template follows the vendor's text-to-image
  workflow on the BF16 DiT, text encoder and VAE, with the prompt upsampler,
  the 8-step grid and both shifts at 1.0. ModelSamplingMiniMaxH3 (DGX
  Monarch) carries ComfyUI's ModelSamplingMiniMaxH3 to the Workers, which
  apply the stock node to the render clone; it refuses class P on another
  family, and a one-frame image latent that no H3 shift reaches refuses
  rather than sample at 12.0 and 3.0. The W4A8 file reads as `w4a8`, not
  `fp8`, and FSDP refuses it. On CPU the H3 sharded forward returns stock's
  bits on the image graph, and the hardware comparisons on the pair passed, so
  the row is HW; VALIDATION names three observations that are still open.
  Studio names the text that reaches a Basic Guider the prompt. MODELS also
  documents the Sol-H3-VAE decoder, which decodes on the driver
  ([MODELS](docs/MODELS.md#model-p-h3-image),
  [VALIDATION](docs/VALIDATION.md#evidence-p-h3-image),
  [TROUBLESHOOTING #144](docs/TROUBLESHOOTING.md#144-a-p-h3-image-render-or-modelsamplingminimaxh3-dgx-monarch-refuses)).
- Worker-assisted VAE decode keeps three ComfyUI 0.44.0 decodes on the
  driver, with one line each: the Sol-H3-VAE decoder, which decodes the whole
  clip in one pass, the p-h3-image VAE, which decodes one frame, and a VAE
  whose compute dtype the VAE Compute Dtype node set, which a Worker cannot
  build the same way ([TROUBLESHOOTING #140](docs/TROUBLESHOOTING.md#140-a-vae-decode-did-not-split-over-the-workers)).
  [MODELS](docs/MODELS.md#model-minimax-h3-t2va-fl2va-ref2va-av) says what
  this project does with ComfyUI 0.44.0's p-h3-image model, Sol-H3-VAE
  decoder and MiniMax H3 context windows, and
  [VALIDATION](docs/VALIDATION.md#comfyui-0440-additions) lists the
  behaviours no hardware has run.
- Worker-assisted VAE decode accepts a Worker's unit only as the answer for
  the unit it asked. A reply labelled for another unit, or with True or a
  negative number as its unit, is refused, and that rank is retired; before,
  a reply for another unit of the same shape filled the unit that was asked,
  and a unit number outside the plan left the decode waiting 660 seconds
  before it decoded that rank's units on the driver. In-tree Workers never
  sent either.
- Worker-assisted VAE decode builds a unit's input when a rank claims the
  unit and keeps none: before, every tile's or temporal chunk's input was
  built on the CPU before the split started and held to its end (128 MiB for
  a 1920x1080, 161-frame Wan decode at a 256 pixel tile, 52 MiB for a
  1344x768 MiniMax H3 clip of 200 latent frames). An input that cannot be
  built now retires that rank and the unit decodes on the driver, where
  before it failed the decode. A latent held on a device is copied to host
  memory once, and its units are cut from that copy.
- Worker-assisted VAE decode leaves a MiniMax H3 VAE alone when another
  custom node has replaced the model's chunk decode on the VAE object: the
  decode stays on the driver, with one line saying why, and the replacement
  stays in place. Before, the split decoded past it and then removed it
  ([TROUBLESHOOTING #140](docs/TROUBLESHOOTING.md#140-a-vae-decode-did-not-split-over-the-workers)).
- Worker-assisted VAE decode works with ComfyUI's default settings: with the
  DynamicVRAM loader, inside a running prompt, and with the memory and stream
  settings that only the driver or only a Worker has, `--high-ram` and
  `--force-non-blocking` among them. The driver compares the
  weights as ComfyUI hands them to each layer. That includes HunyuanVideo
  1.5's published file, which lacks eight entries that the model has, and
  MiniMax H3's F16 file with `--bf16-vae` or `--fp32-vae`. A layer class that a newer
  ComfyUI adds, such as `CenteredRMSNorm` of 2026-12-22, is compared between
  both processes like the others. An LTX VAE splits under `--fp32-vae` too. A
  decoder that builds on a torch class the check does not know, or that fails
  another of its checks, stays on the driver, with one line saying why.
- When a Worker is lost just before its first unit of a VAE decode, the driver
  decodes every unit. A Worker that is short of memory for a unit first
  releases the memory its own process holds idle.
- FlowRVS's mask VAE, whose decoder gives one channel, splits under
  Worker-assisted VAE decode too.
- A split VAE decode that a cancel or an error ends is logged as `stopped
  before it finished`, and `dgxm doctor` does not show it as the last decode.
- Worker-assisted VAE decode compares comfy-kitchen's enabled backends as well
  as its release, so a driver started with `--enable-triton-backend` decodes
  alone, since no Worker enables that backend. A Worker reads them again at
  every unit, with the order that a custom node chose for one thread.
- When a Worker runs out of memory inside ComfyUI's attention, the driver
  decodes that unit. ComfyUI itself would go on with a formula in smaller
  steps, which rounds differently. With `--use-split-cross-attention` or
  `--use-quad-cross-attention` ComfyUI picks those steps from free memory
  before any error, on one machine as on two, so a decode can still round
  differently when less memory is free. When a Worker runs out of memory inside a
  convolution, torch goes on with another cuDNN plan and keeps it, so that
  Worker takes no more units of a VAE decode until the Workers restart. A
  Worker on the same machine as ComfyUI cannot see this by default: it inherits
  ComfyUI's allocator `cudaMallocAsync`, under which torch counts no such error.
- Worker-assisted VAE decode also carries over which of torch's attention
  kernels the driver allows, their order, and torch's default dtype. A custom
  node could change them in the driver alone, and the Workers' tiles would then
  round differently.
- Worker-assisted VAE decode also carries over which library torch prefers for
  matrix products (`TORCH_BLAS_PREFER_CUBLASLT` among the ways to set it) and
  which kernel it takes for a depthwise convolution. A Worker with another GPU,
  another NVIDIA driver version or another cuDNN or cuBLAS library than the
  driver decodes nothing, and the log line names the difference. So does one whose
  torch replaced other GPU kernels at its import, which depends on the installed
  releases of triton and of NVIDIA's CUTLASS package, or where a custom node
  changed the workspace size of cuBLASLt. The same holds while
  ComfyUI runs with one of the variables that change how torch or its libraries
  compute, such as `NVIDIA_TF32_OVERRIDE`; the log line names it. A Worker
  starts without them, `CUBLAS_WORKSPACE_CONFIG` aside.
- On unified memory, the memory freed before a VAE decode now covers the
  padding that ComfyUI's Seamless Tiling (VAE) node adds from 0.49.1 on.
- Worker-assisted VAE decode stays on the driver when a custom node has
  replaced code the VAE's decoder uses, even if both hosts have that custom
  node, since a setting of the custom node can differ between the hosts. This
  includes a function put over one of torch's own that only torch's layers
  call, and one behind a torch decorator. The same holds for an attention
  function from a custom node or an installed attention package, so MiniMax
  H3's VAE does not split under `--use-sage-attention`. The decode also stays
  on the driver inside `torch.autocast`, with `--fast autotune` or
  `torch.cuda.tunable` on, and after a custom node rearranged the VAE's weights
  in memory (MiniMax H3 under DynamicVRAM still splits, because the loader hands
  its decoder the weights in the file's order). The log line gives the
  reason and, where it can, names the function
  ([TROUBLESHOOTING #140](docs/TROUBLESHOOTING.md#140-a-vae-decode-did-not-split-over-the-workers)).
- Worker-assisted VAE decode compares a result as well: at every split decode
  the driver and each Worker first decode the same small piece of fixed noise,
  and a Worker whose result differs in one bit gets no unit. The log line names
  the Worker and what to compare, and it gives the time the piece took. The
  driver and the other Workers decode the picture in that case
  ([TROUBLESHOOTING #140](docs/TROUBLESHOOTING.md#140-a-vae-decode-did-not-split-over-the-workers)).
- The driver of a split VAE decode checks its own code and settings once more
  before it returns the picture. Where something in the ComfyUI process changed
  them during the decode, it decodes every unit again itself and the log says so.
- Worker-assisted VAE decode now checks that both processes use matching
  decoder code and settings. A custom node could previously change only the
  driver's units, mixing different decoders in one image without an error.
  The checks follow helpers, class definitions, inherited lookup order,
  captured inputs and bounded tables of functions and values. They compare
  shared decoder links, nested options and small buffers omitted from the
  weight file. A decoder or callback that counts earlier calls through
  its settings can keep the decode local. The checks also compare which
  attention function each module and block will actually use.
  A stale binding after a reload,
  an unreadable input or an active weight transform can keep a decode local
  even when both hosts have the same extensions installed. A warning explains
  why. The checks cannot prove every dynamic lookup or the behavior of native
  kernels. A Worker from before this release takes no unit until updated.
- Worker-assisted VAE decode now checks a revision captured at startup
  from the loaded ComfyUI package, including namespace packages. Missing,
  ambiguous or malformed checkout evidence keeps the decode local. Restart
  ComfyUI and the Workers after updating the checkout.
- A Worker that cannot start a decode now returns its reason for the
  requested unit. The driver discards replies for other units, including
  refusals, before attributing a failure to the current decode.
- Three fixes from the 2026-11-04 release test. The identity gate's stock
  comparison frees what the driver host can reload before it gives up, so the
  Flux 2 template renders on a fresh pair instead of refusing with its 33 GiB
  text encoder on the head ([TROUBLESHOOTING #66](docs/TROUBLESHOOTING.md#66-the-gate-says-inconclusive-on-a-graph-with-no-lora)).
  A LoRA change on a base a Worker already holds is priced as the in-place
  swap the store makes, without a second copy of the file, so the Wan-Animate 2
  memory-saver template no longer refuses under an explicit topology. And
  where a model call is sharded, every rank batches cond and uncond the way
  the leanest rank does, so two boxes with different free memory no longer
  stall on mismatched collectives
  ([TROUBLESHOOTING #79](docs/TROUBLESHOOTING.md#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency)).
- On four or more Sparks, a layout that shards each model call without FSDP
  and splits the batch over data-parallel groups (`uly2`, `ring2` or `cfg2`
  with dp2, which `auto` picks at world 4 for an even batch) no longer stalls
  under `dpm_adaptive`. Each group sizes its steps from its own slice and can
  make more model calls than the other, and the cond batch exchange on every
  call spanned all ranks, so the longer group waited for ranks that had
  finished until the timeout. The exchange now runs only among the ranks of
  one data-parallel group. A pair of Sparks is unchanged.
- A data-parallel render keeps its progress bar and stall guard alive until
  the last group finishes. Each group's result leader sends its own done, and
  the driver stopped reading at the first one, so a slower group's steps were
  dropped and a gap longer than `DGXM_SAMPLE_STALL_TIMEOUT_S` marked a healthy
  mesh stalled ([TROUBLESHOOTING #86](docs/TROUBLESHOOTING.md#86-a-render-error-says-the-fleet-stalled-or-a-worker-refuses-with-a-poisoned-cuda-context)).
- A Cancel is no longer lost when a step arrives in the tenth of a second
  before the driver looks for it. ComfyUI's progress bar hook clears the
  interrupt flag as it raises, and the driver's progress thread died there, so
  no Worker heard of the Cancel and the render ran to its end. A KSampler
  Pipeline render that waits more than an hour for its turn also keeps its
  progress; before, the driver declared its healthy Workers stalled 600 s into
  sampling and the finished seeds were lost. Fleet KSampler now gives each job
  the deadline of a render on one GPU, `DGXM_SAMPLE_TIMEOUT` included, in place
  of its own 900 s or 120 s a step, and a cancelled Fleet queue ends as a
  cancel in ComfyUI and in Studio, not as a failed node ([TROUBLESHOOTING #139](docs/TROUBLESHOOTING.md#139-a-long-render-fails-with-timeouterror-when-the-sample-deadline-passes)).
- The loader's early batch check reads only the samplers that take its model.
  A dp2 mesh feeding the Fleet KSampler with a batch of one, or a batch-one
  branch on another loader, no longer refuses a valid load; a sampler the
  check cannot tie to the loader gets its answer at render submit
  ([TROUBLESHOOTING #16](docs/TROUBLESHOOTING.md#16-single-preset-refuses-because-the-latent-batch-does-not-divide-dp)).
- Chroma's cfg2 trim removes only the equalizer's hard padding. A custom
  conditioning whose attention mask carries a finite bias on some text tokens
  keeps those tokens and its mask, as a one-GPU render does; before, the trim
  dropped them and the mask.
- Gate authority holds every box to the driver's torch and CUDA build. Each
  Worker reports its build at setup and in the Gate ceremony's provenance, and
  checks a grant's build against its own. A pair on two builds refuses a risky
  render and names each box's build, where before a Worker recreated with only
  a new torch reused a PASS proven under the old one. When the driver is the
  one that differs, the refusal says to restart ComfyUI: a running ComfyUI
  keeps the torch it loaded, and doctor's rows read each disk, so they can all
  match. A matched pair keeps its PASS rows ([TROUBLESHOOTING #8](docs/TROUBLESHOOTING.md#8-version-skew-between-hosts)).
- A sharded FLUX.3 render refuses at load, class P, when the installed
  ComfyUI's block no longer reads the norm global the parity route binds; it
  used to warn and render with a possible bf16 difference. A topology
  without sequence parallelism, such as `single`, still renders ([TROUBLESHOOTING #121](docs/TROUBLESHOOTING.md#121-a-flux3-checkpoint-fails-to-load-on-comfyui-older-than-0410)).
- A LoRA change on a quantized model with slab residency keeps one copy of the
  weights. ComfyUI bakes a quantized weight into a new tensor, and the swap
  left every patched weight in cudaMalloc beside its idle slab region, up to
  twice the patched bytes in unified memory while the slab figures counted one
  copy. Each key now goes back to its own slab region, its scales included, as
  the swap finishes with it, and the allocator cache is released after the
  swap. The fresh load no longer copies weights that are already in the slab
  onto themselves, and it moves every quantized layer's scales into their own
  slab regions: ComfyUI's loader leaves a copy of each scale in cudaMalloc
  beside the slab, an eighth of the payload on NVFP4. The quantized stray
  figure counts the payload and scales a weight still holds outside the slab.
  A stack change whose newly patched key would bake to a payload larger than
  its slab region loads fresh, where the bake is priced, instead of leaving an
  unpriced copy in cudaMalloc.
- A LoRA whose keys match no weight of the model (one that carries only
  attention settings, a text-encoder LoRA, or one built for another family)
  stays a lazy swap across strength changes. It used to leave no un-bake
  record, so the next change reloaded from disk and the first-use Gate ended
  inconclusive and turned `lora_low_rss` and `slab_weights` off for the
  session. With both levers off, a quantized model on stock residency no
  longer unloads every model for such a change, which copied the whole model
  to the host (93 s on the pair for a change that alters no weight).
- With `lora_low_rss` off, a LoRA change on a quantized model on stock
  residency takes ComfyUI's patches off in place on unified memory: the
  patched weights come back from ComfyUI's host backup and no other weight
  moves. It used to unload every model, copying the whole model to the host
  and back, 83 to 100 s per Worker on the pair for 40 patched weights of a
  12 GiB model, and the other slot's model went to the host with it. The swap
  itself no longer unloads the other slot. That is the state a session is in
  after an automatic Gate that does not pass. The hot-swap line now shows its
  build and unpatch times.
- Under any `+fsdp` preset a LoRA that patches a parameter the FSDP wrap keeps
  whole, an fp32 island such as ChromaRadiance's nerf embedder or a
  zero-dimensional parameter, bakes and restores whole on each rank. It
  failed with an untyped "parameter is not FSDP-sharded". An island the load
  cast to another dtype still refuses class P.
- Under FSDP a LoRA stack the bake refuses class P (a quantized key, a key the
  file holds under no name, a live dtype the file lacks) refuses before any
  weight is written, and the Worker keeps the model and the stack it was
  rendering. It used to drop the model and load it again, only to meet the
  same refusal.
- The FSDP LoRA bake reads every tensor through one descriptor bound to the
  checkpoint header it read and to the file the load pinned, so a checkpoint
  replaced during the bake refuses instead of baking another file's bytes. It
  drops the checkpoint's pages from the page cache when it is done.
- Under FSDP the bake chooses the checkpoint tensor a key restores from by the
  file alone, so every rank chooses the same one. Where ComfyUI's own load
  function puts a renamed tensor under the key, that tensor binds; where the
  file holds the key under two spellings whose tensors differ and nothing
  names one, every rank refuses class P before any weight is written. The
  choice used to follow each rank's rows, so one rank could refuse and drop
  its model while its peer baked and waited for it at the first collective.
- The un-bake record binds the checkpoint's change time as well as its inode,
  size and modification time. A checkpoint rewritten in place with its old
  size and modification time put back no longer restores the patched keys
  from the new bytes beside the old rest of the model; the swap reloads. A
  metadata-only change (chmod, chown) now costs one reload instead of a lazy
  swap.
- An FSDP load gives a buffer registered under two names its constructed dtype
  under both, as the copying load does, and keeps one tensor under two names
  one tensor. No stock model class on ComfyUI today shares a buffer this way.
  The load's log line counts a recast buffer at its new size.
- A LoRA capture on a quantized checkpoint parses the embedded quantization
  map once, not once per patched key, which cost seconds on a broad LoRA.
- On a discrete GPU, or where the unified-memory probe fails, `slab_weights`
  stays off with a warning, an explicit `on` or a configured `"auto"`
  included. A slab wraps host memory as GPU memory, which only unified memory
  makes true.
- The slab capacity card no longer calls its 5.0 GiB floor "above" a larger
  `uma_reserve_gb` that the arena cap clipped under it.
- The LoRA bake's memory price charges the whole checkpoint for a file that
  mixes ordinary LoRA pairs with keys of a form it does not map (LoKr, LoHa,
  OFT, GLoRA), where it priced only the LoRA pairs. A LoCon file's
  `.lora_mid.weight` prices with its pair, and a bare `.weight` or `.bias`
  that ComfyUI's `load_lora` reports as not loaded adds nothing, as before.
  A file that ComfyUI's `convert_lora` turns into new patches before loading
  prices whole: the Flux BFL and MOSS-Image control forms, whose converters
  make bare keys into applied patches and widen the model's input (which the
  Worker's LoRA shape guard refuses before any bake), and USO, whose
  converter names a slice of a fused weight the price cannot place. A Wan
  Fun file, which `convert_lora` only renames (`lora_unet__` to
  `lora_unet_`), prices by the weights it patches, as before.
- The cross-rank capacity agreement refuses, before anything loads, a reply
  set in which a rank that will hold a requested model slot returned no price
  for it (a Worker of another build, or a reply cut short), where it admitted
  the load when any one rank priced the slot. On a dual-model cfg2 pair each
  slot is read from the rank that holds it; everywhere else every rank must
  price every slot. The refusal names the slot and the rank, says nothing was
  loaded, and points at
  [TROUBLESHOOTING #93](docs/TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box).
- The cfg2 notice on a prompt and a negative of equal text rows names the
  checkpoint and the sizes at which uly2 read bytes equal to one GPU (for
  example the Krea2 Turbo FP8 checkpoint at 1536 square), so a user can tell
  whether the reading covers their own file.
- TROUBLESHOOTING #50 now says that MiniMax H3's dispatch price and sample
  deadline count the largest single model call, with the negative only where
  the sampler runs it, and MODELS says the same of MiniMax-H3-Image's dispatch
  price.
- A held model whose size the driver cannot read earns no credit at the loader
  price, as DESIGN now says.
- A Worker-assisted VAE decode checks that each Worker's VAE holds the
  driver's weights. Each side reads its own file's safetensors header and
  maps the file onto the model ComfyUI built from it: every entry the file
  supplies is hashed, by the model's value at the VAE's compute dtype where
  the model holds it under the file's name and shape, and by the file's own
  bytes where it does not (LTX 2.5's VAE file carries one such entry);
  every entry ComfyUI builds that the file does not supply is framed by
  name, shape and dtype only (HunyuanVideo 1.5's VAE has eight, which hold
  whatever memory they were given, so hashing them by value refused every
  HunyuanVideo 1.5 split). A side that cannot map the file declines and says
  why: a file that is not safetensors or whose header cannot be read, an
  entry held with another shape or as no tensor, a file entry the model does
  not hold beside one the file does not supply (a loader that renamed or
  converted a weight), a model that holds none of the file's entries or no
  weights, a state that is not a mapping, or a file that ends inside an
  entry or changes while it is read. Any other error while a side takes its
  digest, such as an I/O error reading the file or an error reading or
  hashing the model's weights, declines the same way and names the error's
  kind and the file by its folder and name, never its full path, with one
  WARNING per file and error kind until a digest of that file is taken: the
  driver decodes alone rather than failing the decode, and a Worker's rank
  refuses the split. A Worker whose digest
  differs, whose file changed while it loaded,
  or whose request carries no digest declines, and a held VAE whose digest
  differs is loaded again. Hashing at the compute dtype keeps the validated
  splits of F16 VAE files (Wan 2.2, HunyuanVideo 1.5, MiniMax H3 video) at
  `--bf16-vae` under ComfyUI's DynamicVRAM, where the driver keeps the
  file's F16 weights. A VAE with weight patches on its patcher stays on the
  driver, since a Worker loads the file without them. The driver takes the
  digest once per routed decode, where it builds the first unit request, so
  a decode the split would not send to a Worker never pays it: about 0.1 s
  for Wan 2.1's VAE up to about 4.5 s for MiniMax H3 video's, measured on a
  GB10's CPU under load until hardware times it
  ([TROUBLESHOOTING #140](docs/TROUBLESHOOTING.md#140-a-vae-decode-did-not-split-over-the-workers)).
- With `compile_dit` on, a rank whose compile failed for one model of a
  two-model render now runs its other model eager too, so every rank and
  every model runs one path. Every rank, the one that failed included, logs
  `a rank could not compile its DiT blocks`
  ([TROUBLESHOOTING #14](docs/TROUBLESHOOTING.md#14-first-render-pauses-9-s-with-compile_dit-on)).
- Radiance on `auto` with a prompt and a negative of different text rows now
  renders on Ulysses. It reads as Chroma, whose cfg2 rows took such a pair
  below 1.64 MP, and the Worker then refused it, since cfg2 cannot pad the
  pair on a pixel-space latent. Auto now asks the Worker's own rule before it
  picks a cfg row, and the reason names the row it skipped.
- The attention pin record and its waiver read the module the forward will
  run at each pinned path, not the pin the load cached. A LoRA's attention
  module left in place over a pin this host could not bind no longer runs
  unasked on one GPU, and the record and the card name its kernel.
- A MOSS-Image text attention bias that cannot be read refuses before
  sampling on a topology that splits the prompts across cfg ranks (uly2+cfg2),
  on the driver and on every Worker rank alike. Before, only the cfg group
  holding that prompt failed, and the other waited at the cfg gather until
  the stall guard ended the render.
- A Chroma, Flux, Flux 2 or LongCat-Image render whose prompt carries an
  attention mask the sharded forward cannot apply now refuses on the driver
  before dispatch, and on every Worker rank before sampling when the driver
  cannot read the checkpoint header. ComfyUI's Apply Style Model node attaches
  such a mask to one prompt when its `strength_type` is `attn_bias` and its
  strength is not 1.0. Before, on uly2+cfg2 only the cfg group that ran that
  prompt refused. On Chroma the driver then kept the fleet although the other
  two ranks still waited at the cfg gather, so the next render could wait up to
  600 seconds and fail. Flux, Flux 2 and LongCat-Image recycled the fleet
  instead. Without a cfg split, a mask on an entry with a step window still
  refuses at the step that first runs the entry. A render that takes no step
  still returns its latent. The refusal now says that cfg2 needs two GPUs, a
  negative prompt and CFG above 1.0, and that one GPU runs any such render
  ([TROUBLESHOOTING #77](docs/TROUBLESHOOTING.md#77-a-chroma-omnigen2-or-z-image-usp-render-refuses-a-mask-or-sequence-length)).
- With `fsdp_prefetch_depth` above 1, FSDP now prefetches blocks in the order
  each forward runs them. Z-Image, Omnigen2, Boogu, Kandinsky5, PixelDiT and
  FLUX.3 run a stage the wrap listed later, so the last block of the late
  stage gathered blocks that had already run and held them whole between
  steps. Omnigen2's and Boogu's reference refiner, which runs only with
  reference images, is no longer prefetched at all. The default depth of 1
  prefetches nothing and is unchanged.
- A FIFO or a folder at a checkpoint's path no longer blocks the driver: the
  header sniff, the upstream gate, the layer-record reader, the Gate's
  fingerprint and the render memory price open without blocking and treat
  anything but a regular file as a file they cannot read.
- Every sequence-parallel forward now refuses, class P and before its first
  collective, an attention override dgx-monarch did not install, and Wan, its
  variants, Qwen-Image and Anima refuse an attention hook not marked
  shard-local that their stock forward would run on a rank's own rows. Before,
  most forwards dropped such an override unread and ran such a hook on local
  rows. No shipped graph can carry either to a Worker today.
- Under the shared NVFP4 activation scale, a sharded Linear that its family's
  list of Linears does not name refuses, class P, and names its path. Before,
  such a Linear took its whole input, pad rows and all, into the scale while
  other layers of the same stream left them out. Every Linear of the layouts
  ComfyUI builds today is named, Flux's gated Ovis MLP included, so nothing
  that renders today changes. The rows a block names apply to that block
  call alone: a model that a patch or a wrapper runs again inside a block
  starts its forward with no rows named, so its input, time and final layers
  count their whole input, and a second model run there is no longer read
  against the first one's rows.
- An NVFP4 Kandinsky 5 file, and on ComfyUI 0.48.0 and later an NVFP4 MiniMax
  H3 or MiniMax-H3-Image file, now renders on a sequence-parallel topology
  above 8,192 rows with the scales one GPU takes. Above that count ComfyUI runs
  Kandinsky 5's feed-forward in four pieces (and, in every release through
  0.49.3, its query and key in two) and the MLP of an H3 block in two, and an
  NVFP4 layer with no static input scale takes one activation scale a piece.
  Each rank cut its own rows instead of the whole stream. With more than 8,192
  rows on a rank, which every shipped Kandinsky 5 video size and most H3 clips
  reach on uly2, the render refused, class P, as a dgx-monarch fault; with more
  than 8,192 only in total it completed on one scale where one GPU takes two or
  four, so **such a render gives different pixels once**. Each rank now runs
  these layers once for each of ComfyUI's pieces of the whole stream. BF16 and
  FP8 files, and any render below the limit, take the same path as before.
  Proved on CPU with ComfyUI's own classes at toy width on 0.45.0, 0.49.1 and
  master; no NVFP4 file of either family has been compared on the pair yet.
- Two renders that differed from one GPU now match it. With UltraTex token
  masks, ComfyUI 0.47.0 and later run the projections and the image MLP of the
  FLUX blocks over 16,384 rows at a time once the stream is longer, and an
  NVFP4 layer with no static input scale takes one activation scale a piece. On
  `uly2` each rank cut its own rows instead of the whole stream: with more than
  16,384 rows on a rank such a file refused, class P, as a dgx-monarch fault,
  and with more only in total it took one scale where one GPU takes two. The
  ranks now take the pieces of the whole stream, and with every weight format,
  on `uly2+fsdp` too, the fused norm runs there at the row counts one GPU uses,
  and q and k are normalized and rotated in one call, as on one GPU. And on
  cfg2, a prompt and a negative of different length under a ControlNet are no
  longer padded to one length on Chroma, Qwen-Image, Mage-Flow and Lens: the
  model cut the pad off again, but the ControlNet read it as text, with no
  message. Each rank now makes ComfyUI's own call for its prompt. **Where such
  a render completed before, it can give different pixels once.** A list with a
  ControlNet whose lengths differ and that cfg2 cannot run call by call, such
  as one with a default conditioning, now refuses instead of rendering off one
  GPU ([TROUBLESHOOTING #97](docs/TROUBLESHOOTING.md#97-a-cfg2-render-refuses-saying-the-model-call-does-not-split)).
  Proved on CPU with ComfyUI's own classes at toy size on 0.45.0, 0.49.1 and
  master; neither has been compared on the pair yet.
- On cfg2, several combined prompts of different length against a negative of
  the same lengths, such as their Conditioning Zero Out copy, now give one
  GPU's picture on an NVFP4 file with no static input scale, with and without a
  ControlNet. ComfyUI joins the entries of each length in one call and takes
  one activation scale for it. The Worker padded the list into a single call
  with a single scale. Such a list is no longer padded, and the ranks share the
  scale of each of ComfyUI's calls.
  **Such a render of Krea 2, Qwen-Image, Mage-Flow or Lens gives different
  pixels once**; other weight formats keep theirs. Chroma, Z-Image and
  Kandinsky 5 refused such a list on cfg2, whatever its weights, and so did
  Radiance: they now render it. Proved on CPU with ComfyUI's own classes at toy
  size on 0.45.0, 0.49.1 and master, for Chroma, Qwen-Image, Mage-Flow and Lens;
  not compared on the pair yet.
- On cfg2, an NVFP4 file with no static input scale now takes its activation
  scales over the calls ComfyUI makes at each step. The Worker settled once a
  render, from the whole list of prompts, whether the two ranks share a scale.
  Three cases gave another picture than one GPU, with no message. Where a
  prompt or a negative has a timestep range and the texts that run change
  length at its end, the steps on one side of it took the wrong scale. Where
  one text of the pair is twice, three or four times as long as the other, or 3
  to 2 or 4 to 3, the ranks shared a scale, though ComfyUI makes two calls
  there. And several combined prompts of different length against as many
  negatives of other lengths were padded into one call, so a rank took one
  scale for texts that ComfyUI runs apart. **Such a render of Krea 2,
  Qwen-Image, Mage-Flow, Lens, Z-Image or Kandinsky 5 gives different pixels
  once**; other weight formats keep theirs. Such a list is no longer padded for
  such a file, and each rank runs ComfyUI's own calls, so two prompts and one
  negative of three lengths, which cfg2 refused, now render. Where ComfyUI
  joins a prompt and the negative in one call and another prompt keeps the
  ranks from an even split, as with two prompts of different length and a
  negative of the length of one of them, the step now refuses, class P, on
  every family, where it took the wrong scale before. A negative with the
  lengths of the prompts, a `uly2` topology or one GPU renders it. Proved on
  CPU with ComfyUI's own classes at toy size, for Chroma, Qwen-Image, Mage-Flow
  and Lens; not compared on the pair yet.
- `auto` no longer picks cfg2 for a list of prompts that the Worker can refuse
  there. It read the sizes and the lengths of the texts, not which of them share
  a model call. So two combined prompts with a negative of one of their lengths
  ended in a refusal on Krea 2, Qwen-Image and Chroma at the sizes and in the
  weight formats of their cfg2 rows (Krea 2 in BF16 and Qwen-Image FP8 storage
  files took Ulysses already), on LongCat in BF16 where all three texts have one
  length, and on Boogu with an NVFP4 file. With a timestep range the refusal
  could come in the middle of a render. A hook LoRA or a ControlNet on one side
  only ended the same way. One function now says whether cfg2 runs the
  conditionings of a step. The Worker refuses by it, and `auto` asks it for
  every part of the schedule, for the step that falls on the end of a timestep
  range, and for every amount of free memory. Where the answer can be no, `auto`
  takes Ulysses, and its reason names the row it skipped. Only where Ulysses
  refuses what the list carries, as references with the `index_timestep_zero`
  method or, on Qwen-Image and Boogu, a text mask that hides a row, does it keep
  cfg2, which can then refuse. It takes Ulysses too for a list it cannot read,
  as with a default conditioning, gligen boxes, a keep-mask that hides a row, or
  reference images on some of the prompts only; some of those would run on cfg2,
  so there it costs speed, and on an MXFP8, NVFP4 or cast file can give another
  picture. SAGE stays off for a list that skips a cfg2 row, so on an FP8 file of
  Krea 2 or Chroma it runs the attention kernel you chose and needs no
  SageAttention package. **Any render whose conditionings make `auto` pass over
  the cfg2 row, and that took Ulysses with SAGE before, gives different pixels
  once.** Examples: a list of prompts on a Kroma FP8 file from 1.2 to 2.36 MP,
  with any batch; and on four or eight Sparks, with a batch that they cannot
  share out, a list on Krea 2 or Chroma, or one prompt with one negative that
  both have a ControlNet. On two Sparks one prompt with one negative keeps cfg2,
  with a ControlNet, a mask or a hook on both sides too, and with a hook LoRA at
  strength 0 on one of them. An area on the prompt alone, or a mask there set to
  its bounds, takes such a pair to Ulysses where cfg2 can refuse it: over the
  whole latent with any weights, over a part of it with an NVFP4 file with no
  static input scale. A default conditioning and gligen boxes take it there too.
  A cfg2 that you set by hand still refuses such a list at the step that it
  cannot run, which can be in the middle of a render
  ([TROUBLESHOOTING #97](docs/TROUBLESHOOTING.md#97-a-cfg2-render-refuses-saying-the-model-call-does-not-split)).
- `auto` no longer turns SAGE on for a Radiance prompt and negative of different
  text lengths on an FP8 or FP8-cast file from 1.2 to 1.64 MP. cfg2 cannot pad
  such a pair, so it takes Ulysses, and SAGE does not give one GPU's picture.
  **Such a render gives different pixels once.** Above that size `auto` still
  picks SAGE for FP8, as for every pair.
- On cfg2, an NVFP4 file with no static input scale now refuses, class P, some
  combined prompts with a hook LoRA or a default conditioning, where free memory
  does not hold all of them in one call. Two prompts of one length then landed
  in two calls that one GPU makes in one, each with its own activation scale, so
  the picture was another than one GPU's, with no message. `auto` too kept cfg2
  for a few such lists, as three prompts of one length and three negatives of
  another with a hook LoRA on each, and now takes Ulysses. On a cfg2 that you
  set by hand, more free memory can help, and `auto`, a `uly2` topology, one
  GPU, or an FP8 or INT8 file renders them. Some lists with a hook refused
  though each Spark ran whole calls of ComfyUI's. They now render, and `auto`
  keeps cfg2 for a few of them, as four such prompts and four negatives. Other
  weight formats are not affected. Proved on CPU with ComfyUI's own classes at
  toy size, for Chroma, Qwen-Image, Mage-Flow and Lens; not compared on the pair
  yet.
- The refusal of an NVFP4 file on cfg2 that takes its activation scales from each
  model call named different text lengths as the only cause. It now names the
  others too: areas and masks set to their bounds, reference images and other
  inputs, a default conditioning, and too little free memory for one call.
- An FSDP quantized weight with rows, split at a size of zero or less, now
  refuses and names the size and the least one it takes. Before, that split
  never returned and grew without bound. A weight with no rows now refuses a
  size below zero and answers one piece of no rows at any other size, as
  torch does; before, it answered at once with no pieces. FSDP itself always
  splits into a positive number of pieces, so no render reached it.
- On four Sparks, `auto` now renders any odd batch on `uly4` where it used to
  choose `uly2+ring2` and the render then refused because a split stream did
  not divide four ranks: ring would attend the pad rows, and Ulysses leaves
  them out exactly. It does so only where every head count in the file splits
  four ways, for Flux, Flux 2, LongCat, Chroma (not Radiance), Qwen-Image,
  Lens, Mage Flow, Krea2, Ernie-Image, FLUX.3, MOSS-Image, MiniMax-H3-Image,
  CogVideoX, Wan text and image to video, Kandinsky 5 and Anima, a file in
  ComfyUI's older scaled-fp8 layout included, and only where the render runs
  one model: a dual-model guider keeps its route at every world, since,
  where the route has no cfg split, it runs a second file on every rank,
  whose heads the driver does not read, and the proof covers one model's
  forward. The sampler nodes now record
  each prompt's rows on the latent so the driver can count the streams. A
  render whose streams divide keeps `uly2+ring2`, which runs it today. The
  Identity Gate reads a verdict only in the context it was proved in, and
  that context holds the resolved topology, so a PASS a model earned on
  `uly2+ring2` does not cover a render `auto` now folds into `uly4`: the
  first such render runs the first-use check once, as in any new context,
  and a render whose streams divide keeps that PASS. The fold's
  rows are proved on CPU against stock at four ranks and have not run on four
  machines; no speed or memory figure is claimed for them. Where the heads do
  not split four ways, every ring_pad refusal that can read the model's heads
  (the attention, LTX, Wan, FLUX.3, MOSS-Image, MiniMax H3 and
  MiniMax-H3-Image checks) now says so and names
  two Sparks, one GPU, or a size and prompt length that divide, beside its
  waiver. A render that ran there under a ring_pad waiver now runs `uly4`
  with no waiver, so its output changes from the pad-attended result to the
  exact one: the same seed gives different pixels. That waiver stays listed
  in the panel until revoked, and it still covers a padded render `auto`
  keeps on `uly2+ring2`. The two MiniMax H3 refusals, which said "a uly*
  topology", now name the Ulysses presets their heads run at that world, or
  say none does, and as before name no `single` (H3 cannot take it) but a
  canvas that divides and the one-GPU reference.
- Radiance on `auto` now also skips cfg2 for a pair of different rows the old
  check could not read (two entries, a ControlNet, a timestep range or an
  area) where no entry ships a keep-mask, unless both sides hold the same
  lengths, as combined prompts and their zeroed copy do: the driver reads
  every entry's rows
  and masks from the sampler's tag, as the Worker does before it pads, so
  such a pair takes Ulysses instead of meeting the Worker's refusal, which
  came before the first step. A pair with a keep-mask the Worker does not
  pad, so `auto` keeps cfg2 for it as before; cfg2 runs such a pair of two
  entries or with a ControlNet, each side on its own GPU. No render that ran
  before changes route.
- Fix: on cfg2, HunyuanImage 2.1, HunyuanVideo 1.5, Flux 1, Flux 2 and
  LongCat-Image give a prompt and a negative of different length one GPU's own
  calls, one on each rank. The Worker padded the shorter one, which changed the
  pooled text on Hunyuan, the text positions on Flux 2 and the image positions
  on LongCat-Image with no message, and stopped the render on Hunyuan at a
  latent batch above one or with ByT5 or CLIP vision text, and on Flux 1 with a
  reference latent and a prompt over 256 tokens. **Such a render gives
  different pixels once on cfg2**: the old result was not what one GPU gives.
- On cfg2 every family now runs more of the lists that ComfyUI turns into
  separate model calls, each rank its own part. A render no longer refuses when
  free memory is too short for ComfyUI to run the prompt and the negative as
  one call, or when prompts of different length carry an area, a mask, a
  timestep range or a hook group that both sides share, or when the timestep
  range of one side has ended.
- cfg2 with fsdp now refuses, class P, a step that would give the two ranks
  different numbers of model calls, unless each of ComfyUI's calls holds an
  even number of conditionings. Two combined prompts and one negative of three
  lengths are such a step. Every model call gathers weights over both ranks
  there, so the rank with one call more would have waited for its peer. A
  family that pads nothing took that path before.
- A cfg2 step that cannot be split at an even latent batch, such as plain Euler
  at CFG 1.0 with two latents, now refuses, class P, with the card a single
  latent gets. It stopped with a bare error about a `cond_or_uncond` chunk.
- Some lists rendered on the five families named above only because the pad
  gave every prompt one length, and refuse now where the lengths differ, with a
  card that names the way out. On cfg2: a list with a default conditioning, and
  one whose two sides differ in their hook groups or ControlNets, such as one
  prompt with a hook LoRA against three negatives of which one carries it. On
  cfg2 with fsdp also: a list with two hook groups, and one of an even number
  of conditionings that would give the two ranks different numbers of model
  calls, such as three prompts and one negative, two prompts and two negatives
  of which only one side shares a call, or two prompts while the negative's
  timestep range is over. Use a Ulysses topology, or for the fsdp lists cfg2
  without fsdp. CPU tests against ComfyUI 0.45.0, 0.49.1 and master cover the
  first four entries, and a CPU run on 0.45.0 the last; none was run on
  hardware ([TROUBLESHOOTING #97](docs/TROUBLESHOOTING.md#97-a-cfg2-render-refuses-saying-the-model-call-does-not-split)).
- Data-parallel ranks now get their rows of the batch one GPU renders. Samplers
  that add noise while they run (`euler_ancestral`, the SDE samplers, `lcm`,
  LCM Upscale, `er_sde`, `seeds_2`, `sa_solver` and others), `ddim` with a
  noise mask, `s_churn` above 0 and the input noise of the HunyuanImage 2.1
  refiner and HunyuanVideo 1.5 super resolution drew that noise for each rank's
  latents alone, so every rank drew the same noise and the batch differed from
  the one a single GPU renders. Each rank now draws it for the whole batch and
  keeps its rows. **The same seed gives different pixels once under data
  parallelism with these samplers**: the old result was wrong, and each latent
  now gets the noise a single GPU gives it. Six inputs were wrong in the same
  way and are fixed with it: a noise mask or conditioning mask with one plane
  per video frame, of which each rank used only its own share; several noise
  masks on an image model whose latent has a frame axis (Krea2, Qwen-Image),
  which ComfyUI blends over that one frame where each rank blended only its
  own; a mask of height and width only, which was cut by its lines; a CLIP
  vision output of several images, of which every rank used the first; a
  conditioning mask set to its bounds, which each rank cropped to its own rows;
  and images joined to the latent whose count is neither one nor the batch
  size. `dpm_adaptive` still sizes its steps per rank, a custom sampler that
  draws noise with its own code still draws it per rank, and an NVFP4 file
  without a static input scale still takes its activation scales per rank, so
  these three can differ from one GPU ([TROUBLESHOOTING
  #159](docs/TROUBLESHOOTING.md#159-a-data-parallel-render-of-an-earlier-seed-gives-another-picture-after-the-update)).
- Fix: Qwen Image 2.1 renders on cfg2 with `comfy_managed` on and the cache
  device `auto` when the prompt and the negative have equal text rows, as with
  a Conditioning Zero Out negative. ComfyUI puts such a pair in one call and
  gives each conditioning its own slot of a writable prefix cache. The cfg
  split cut the rows of the call and handed both slots to both ranks, so the
  render stopped at its first model call with torch's "split_with_sizes expects
  split_sizes to sum exactly to 1". Each rank now gets the slot of the
  conditioning it runs. With the same settings and an NVFP4 file without a
  static input scale, the ranks also agree before each call to read, to fill or
  to go without the cache, so a scheduled prompt, or a cache that only one
  Spark has the memory for, does not leave one waiting for the other. On the
  CPU, with ComfyUI 0.45.0, 0.49.1 and a recent master, each rank equals
  ComfyUI's own cached steps on that conditioning bit for bit, and two NVFP4
  ranks issue the same exchanges; no hardware test has run it yet
  ([TROUBLESHOOTING
  #134](docs/TROUBLESHOOTING.md#134-a-qwen-image-21-ulysses-render-with-the-cache-device-auto-refuses-on-comfyui-503d785f0-or-later)).
- Fix: a Qwen Image 2.1 render whose cache device is `cpu` or `gpu`, or `auto`
  with `comfy_managed` off, no longer waits for the stall budget when its ranks
  find that cache in different states. Each rank chose alone. With an NVFP4
  file without a static input scale on cfg2, or with FSDP, one rank then ran
  each block twice and the other once. With any file, a prompt scheduled over
  timestep ranges stopped one rank and left the other waiting: on cfg2 beside a
  negative of equal length, and on Ulysses where only one Spark had room for
  the cache. The ranks that work on one image now choose together. Where only
  one Spark has room for the cache, ranks that share a model call go without
  it, and the render completes. A scheduled prompt that ComfyUI's own cache
  cannot follow, which ends a render on one GPU too, stops these ranks at that
  step, or later, if at all, where each runs its own conditioning, with a
  message that names the way out. The next render runs on the same fleet,
  except under data parallelism, where the fleet restarts as before. On the
  CPU, with ComfyUI 0.45.0, 0.49.1 and a recent master, two ranks give one
  GPU's output at every step it completes; no hardware test has run it yet
  ([TROUBLESHOOTING #134](docs/TROUBLESHOOTING.md#134-a-qwen-image-21-ulysses-render-with-the-cache-device-auto-refuses-on-comfyui-503d785f0-or-later)).
- Fix: Krea 2 refuses a `post_input`, `attn1_patch` or `attn1_output_patch`
  patch on a split layout as class P. The refusal carried no class, so the
  driver took it for a fault and restarted the Workers. Every rank refuses
  before its first exchange, so the next render now runs on the same fleet. The
  words are the same.

### Operations

- `dgxm up`, `dgxm down`, `dgxm restart`, `dgxm install-service` and `dgxm
  uninstall` exit 75 when a host did not confirm the outcome, as `dgxm status`
  and `dgxm doctor` do, where they exited 1 as for a definite failure. `dgxm
  uninstall` then says the outcome is unknown, names the host and keeps the
  config file. A host that is off, whose configured Python is missing or whose
  lifecycle lock cannot be taken used to read as one with a foreign unit, and a
  unit removal that timed out as a failed one
  ([INSTALL](docs/INSTALL.md#uninstalling)). An install whose connection drops
  or whose answer does not come in time reads UNKNOWN, not FAILED, and says
  that the package there was updated (on the command's own host, that it is up
  to date) and its Worker may run or be stopped.
- A message that advises `dgxm restart`, `dgxm up`, `dgxm install-service` or a
  plain `dgxm update` now says first to finish or stop every other render on
  these Workers: each of them ends every actor on every host, whoever started
  it, also those of another ComfyUI that is rendering. This covers the
  refusals, the log lines, the panel and `dgxm doctor`, the help of the four
  commands and the documents. Where no Worker can be running, as at the first
  start of a new installation, the advice stands without those words. The help
  of `dgxm up` and `dgxm install-service` now also says that they restart a
  Worker service that already runs. `dgxm update --verify` needs no such step,
  because it refuses while an actor runs.
- `dgxm init` no longer ends with the advice to run `dgxm up` when it has just
  started the Workers itself. It then names `dgxm doctor` and `dgxm status`
  only. Both of its questions about the worker services now say that a yes
  restarts a Worker that already runs, which ends every render on it. A start
  that was not confirmed is no longer called failed: `dgxm init` says to read
  `dgxm status` first and exits 75, as `dgxm up` does.
- A plain `dgxm update` whose Worker restart, or the `dgxm doctor` after it,
  could not confirm its outcome says so and names `dgxm status` before another
  update, where it ended with exit 1 and nothing of its own to say. The exit
  code stays 1.
- `dgxm install-service` says that systemd may still start the Worker when it
  refuses the restart. It said that the unit was not started again, while
  systemd could bring it up seconds later.
- Ctrl-C ends a `dgxm` command with one line, where it printed a Python stack.
  It says that the last step of a command that changes something may be half
  done, and points to `dgxm status` for the Workers that run. A shell
  still shows 130 and a script that runs the command still stops. An
  interrupted restart can leave a Worker stopped.
- `dgxm gate` starts no poll and no pause after its `--timeout` and gives each
  only the time that is left. A success that arrives late does not count.
- `dgxm diagnostics` holds its deadline while it resolves a name. A stalled
  resolver no longer keeps the capture open, and repeated polls share the one
  lookup.
- `dgxm status` no longer calls a Worker loop stray, with the advice to run
  `dgxm down`, when it could not ask the systemd user manager. It asks again
  through the account's runtime folder when the shell names none, as over plain
  ssh, and otherwise prints `systemd, unit state unknown`.
- `dgxm doctor`'s `frontend/backend skew` row reports a ComfyUI that is still
  starting as unobserved, with its pid and port, where it said no ComfyUI was
  running.
- `dgxm doctor`'s `RDMA rails` row counts the rails the fabric profile names, so
  one ACTIVE rail is healthy on a generic profile. For a missing rail it names
  the cable and the port at the other end first, then a reboot of that box. A
  port that has a link but is not ACTIVE reads as not configured, where it was
  taken for failed link training.
- An actor sweep that cannot get a handle on a process, as when the host is out
  of file descriptors, signals nothing for that process, says so and counts it
  as left. It fell back to the bare process number, which another process may
  have taken by then.
- `dgxm sol-install` discards a staged plan under the same folder rule that
  created it. A staging folder that only this account's own group can write no
  longer refuses the plan or keeps it.
- An update whose receipt folder is missing no longer risks closing another
  open file when the close of its parent folder fails.
- Worker commands take only a clear answer from the systemd user manager. An
  answer that misses, repeats or contradicts a property is UNKNOWN and stops
  nothing on that host. After a stop, a start or a unit removal, a manager that
  does not answer is UNKNOWN too, where it read as a stopped unit, and a unit
  that is still stopping is not reported down.
- `dgxm up`, `dgxm down` and `dgxm install-service` refuse a unit the manager
  would run from another file whether or not it could load that file, and say
  when the unit is masked. They also refuse when the unit file is in place but
  the manager does not read that folder. Each refusal comes before that host's
  Worker stops; these commands take one host after the other, so the Workers of
  the hosts before it are already stopped or restarted. `dgxm restart` and
  `dgxm uninstall` check the unit on every host first, and stop no Worker on any
  host when one refuses. `dgxm up` no longer stops a running Worker for a unit
  of its own that the manager could not load; `dgxm down` still stops it and
  `dgxm install-service` repairs it.
- On each host `dgxm up` checks the unit again after its own reload and
  `dgxm install-service` after the enable, before either stops a loop there.
  When an install is refused after the package was copied, it says how far that
  host got instead of "nothing was changed".
- `dgxm down` and `dgxm restart` say how many actor processes ended with the
  Worker service. The sweep after the stop could not see those and printed
  `reaped=0`; its own figures are unchanged.
- `dgxm sol-install` refuses as not provably idle when a process whose first
  thread exited has threads it cannot read, where it skipped that process.
- The cleanup of a failed start checks the unit again first, and stops,
  signals and records nothing when the manager then runs another unit file
  under that name.
- An update that puts a prior Worker back ends when a read contradicts the
  restored installation, such as another unit file or a drop-in, where it
  waited and could then report the Worker started.
- The check that a Worker owns its port compares whole socket names, so a file
  whose name holds such text is never taken for it, and a file it could not
  read reads as unknown.
- The driver restarts the Worker services by itself only when every host answers
  and shows no live actor, whoever started it. A second ComfyUI on the same
  Sparks, or a second config file in one ComfyUI, whose attach failed could end
  a render of the first. A host that does not answer, or whose processes or
  actor record cannot be read, holds the restart too, and so does an actor that
  outlived its own Worker loop. Every host is asked first and again right before
  its own stop; when one refuses then, the Workers already stopped start again.
  The look reads processes, so it does not see a fleet that another ComfyUI is
  just building. The error names the host and the reason and gives `dgxm restart`,
  which works as before. A wedged Worker service that no actor uses still repairs
  itself ([TROUBLESHOOTING #1](docs/TROUBLESHOOTING.md#self-heal-default-on)). The
  attach errors, and Doctor's `orphaned actor procs` row, no longer advise a
  restart that would end another client's render.
- Guided setup counts a process it cannot read as unknown, where a process
  with an empty command line and no readable status read as neither a Worker
  nor an actor.
- Fleet shutdown no longer stalls when its helper thread collects a read
  token that has already retired. Collecting an old token or registering
  another callback during cleanup no longer repeats a delivery in progress.
  A competing close reports pending cleanup if delivery has yet to finish.
  Setup and shutdown can finish a helper's deferred read cleanup after
  releasing the mesh lock. A callback added during an interrupted retirement
  survives recovery. Retrying one sample's retirement preserves the
  counts and deferred failures of other samples.
  Reset now checks cancellation for each live request. Cancelling one
  job no longer makes Reset wait for another job on the same setup or
  attribute that job to the interrupt.
- The Worker's actor ledger tracker keeps the ledger path of the home it
  started with, instead of reading `HOME` again on every tick. A Worker loop
  no longer overwrites the record of another live loop of the same account:
  the first keeps it, and the second says it could not publish its id and
  refuses attaches until the first exits. Two loops that start at the same
  moment can no longer both take the record: every write of the ledger holds
  a lock file beside it, `actor-procs.json.lock`, from its read to its
  write. The file stays in `~/.local/state/dgx-monarch/`; leave it there.
- Worker commands now find Worker loops of the calling account only, and a
  process lookup that fails (pgrep or pkill exiting with a fault) reads as
  UNKNOWN, never as a stopped loop: `dgxm down` no longer reports a host down
  on a lookup that failed. `dgxm up` refuses a Worker loop of another account
  on the same address before it stops anything on that host, and says that one
  account per Worker host is supported.
- `dgxm status` and Doctor call a Worker healthy only when its own loop owns
  the listening socket; a port held by another process reads `foreign` and
  fails the row.
- A host entry that is this machine but names another SSH user is refused by
  up, down, restart, status, install-service, uninstall and reap, before any
  host is touched.
- `dgxm down` and `dgxm up` act only on a Worker unit some release wrote,
  run by the user manager from that file; every start, install and guided
  setup refuses a drop-in in the unit's own, the dash or the shared
  `service.d` folder, or one the manager lists (TROUBLESHOOTING entry 90).
  A Worker run without a unit reads no drop-in, so none refuses its start.
  Each refusal names the files and says who can remove each: the `rm`
  command for one the account owns, the administrator for one it does not.
  A drop-in the distribution ships under `/usr/lib/systemd/user` or
  `/usr/local/lib/systemd/user` is noted, not refused, and the verified
  update accepts it too. A syncing `dgxm up` runs the start's checks before
  it copies the package, so a host whose start will refuse gets nothing.
- `dgxm install-service` runs a start's checks on each host (the Worker loop
  lookups, another account's loop, the user manager's view after a checked
  reload) before it syncs the package, and a host where one fails reads
  `FAILED (...)`, or `UNKNOWN (...)` when the check got no answer, and
  `nothing was changed there`. It checks the user manager again
  after its reload and restarts the unit, so a unit running under an earlier
  address is replaced; when that check or the reload fails after the new unit
  is written, the host says the unit is in place but was not enabled or
  started and no loop was stopped (TROUBLESHOOTING entry 90).
- A Worker unit that a stop left `failed` is cleared and reported, in
  `dgxm down`, a failed start's settlement, guided setup's compensation and
  the verified update's stop, instead of being read as still running.
- When systemd refuses to stop the Worker unit, `dgxm down` prints its reason and
  the next steps, where it said only that the stop failed. For a masked unit it
  gives the unmask step alone, and for a unit file the user manager does not
  read it says when the stop command helps.
- Fix: `dgxm sol-install` refuses a `sol-attn` that was installed by hand,
  without `-e`, from another commit of its repository, and says to uninstall it
  and plan again. pip keeps such a package when the version is the same, so the
  plan called the pinned selection satisfied and apply ended with "Sol
  installed." while that host kept the other code. The line for a host with
  nothing to change now says that the packages are installed at the pinned
  versions, because an installation from a wheel file records no commit
  ([TROUBLESHOOTING #84](docs/TROUBLESHOOTING.md#84-a-sol-attn-render-refuses-with-a-waiver-card-or-stalls-on-its-first-call)).
- `dgxm restart` refuses before any stop when a host's check gets no answer
  or when its start would refuse (the same checks the start runs, the user
  manager's view of the unit included), and copies the package before any
  stop. When a stop does not finish on every host it starts again every
  Worker whose stop began, after a lost connection or a stop that did not
  answer in time too, except on a host where an old loop did not end; the
  driver's restart after a failed attach takes the same path. A stop now waits
  up to 182 s, past the 90 s a unit's stop can take, the actor reads before it,
  the loop's own end and the actor sweep, and `dgxm down` and `dgxm restart`
  say before each host's stop how long it can take.
- `dgxm up`, `dgxm down`, `dgxm restart` and `dgxm install-service` give a
  Worker loop that was started without a unit up to 10 s to end after they tell
  it to stop, and go on as soon as it is gone; a loop that needed longer than
  0.5 s was reported as a failed stop, and `dgxm up` could take it for the new
  one. One that is still there is not killed and nothing is started beside it,
  an installed unit included: the message names the host and the process and
  says what to do, and `dgxm restart` no longer reports that old loop as
  started again. systemd still ends a unit's own loop, and kills it after the
  unit's stop time. The new loop has 10 s to listen, where a start looked once
  after 1.5 s, and `install-service` reports a unit active only when its loop
  owns the listener. `dgxm up` and `dgxm install-service` say before each
  host's start how long it can take, 285 s and 185 s at most, where both gave
  up after 60 s, and neither reports a slow host as an unavailable transport or
  a failed install. A start inside `dgxm update --verify`, which stopped the
  Workers before, has 75 s for each host, where it had 60 s, so a host that
  does not answer leaves time for the next one, and the update's limit for all
  of them grows with the number of hosts. The first update from
  1.4.0 still runs under that release's own limit, 180 s for the starts of all
  hosts together.
- A Worker start that fails now reads as failed where it could read as unknown:
  its cleanup gives the new unit its own stop time and the new loop up to 10 s
  to end, where it looked once after half a second. A loop that is still there
  after that is not killed, and the start stays unknown, but its line says that
  a loop may still be there and what to run, where it named a missing marker. A
  start that cannot take the lock on its Worker's record says so in the same
  way, and it and `dgxm down` name the lock file to check when that comes back.
  A failed `dgxm up` or `dgxm install-service` says why in words, with the
  state, the last log lines and a drop-in of the distribution that shapes the
  unit, where it printed the marker words of its own script, and an install
  that ended early says how far it came. The updater accepts its private folder
  below a folder with the setgid bit, which every new folder there takes. `dgxm
  top` says in its header that the cluster.toml it found could not be read,
  with the error, where it showed no Workers and no reason. The wait of `dgxm
  gate` for its run ends at `--timeout` also when the driver sends its answer
  in slow pieces, and an answer cut off in the middle is one error line, not a
  traceback.
- A line that a login shell prints, a missing Python at `cluster.python` and a
  lifecycle lock that cannot be taken no longer read as a foreign unit: `up`,
  `down`, `install-service` and `uninstall` name the cause, a home folder that
  is itself a symbolic link included. A failed copy in `dgxm restart` names the
  hosts whose package may already be new, and `dgxm uninstall` names the source
  link it leaves behind. Two Worker hosts that share one home folder are told
  so when an attach is refused (`other_boot`), where the advice was a restart
  that could not help. An installation that guided setup made against an
  existing checkout is no longer refused after a mount gave its disk another
  device number ([TROUBLESHOOTING
  #2](docs/TROUBLESHOOTING.md#2-every-attach-times-out-after-one-failed-attach),
  [#76](docs/TROUBLESHOOTING.md#76-an-operator-workflow-refuses-reports-unknown-or-leaves-worker-services-stopped),
  [#90](docs/TROUBLESHOOTING.md#90-install-service-or-uninstall-refuses-an-existing-worker-unit),
  [#113](docs/TROUBLESHOOTING.md#113-lifecycle-commands-refuse-with-policy_stale-after-a-policy-edit)).
- `dgxm up`, `down` and `restart` read a user manager that fails a
  `daemon-reload`, or answers `systemctl --user show` without a load state,
  as no answer: the host reads UNKNOWN, nothing is stopped or started there,
  and `restart` stops no Worker on any host (TROUBLESHOOTING entry 76). The
  start's second reload, just before it stops the old loop, is checked too.
- A Worker loop of another account whose owner cannot be read makes the
  loop lookup unknown, so a start refuses there instead of reading the
  address free, and `dgxm status` says it could not tell.
- A Worker loop owns its listener only when one of its descriptors is
  exactly that socket; a loop whose `stat` or descriptor link cannot be read
  leaves the owner unknown, never "another process".
- The check behind a failed bring-up's poison counts a process of yours that
  is there but cannot be read as unknown, not as gone.
- Guided setup reads a process whose first thread has ended through the
  threads that still run, in its ownership check and before and after it
  publishes the unit, so an actor or Worker there is never missed. Before it
  starts the Worker it checks that the user manager loaded the unit from the
  file it just wrote, and starts nothing otherwise. Ownership evidence it
  cannot parse, such as a drop-in list beside a claim of no overrides, reads
  unknown.
- A verified update that stops partway says the hosts "may run different
  releases" when none was left untouched, and tells a Worker that did not
  start apart from one it could not confirm running.
- A receipt write that fails after the receipt was published (its folder's
  sync or close failed, or the rollback could not remove it) no longer reads
  as failed. `dgxm update` and `dgxm doctor --repair` say the receipt may be
  on disk at its path and to check it before trying again; `dgxm setup`
  prints `receipt: UNKNOWN` with the path, and its result code reads
  `receipt_write_unknown`, or ends in `_receipt_write_unknown` for a setup
  that was refused or failed. Studio's update reads such a receipt as
  unknown.
- A ComfyUI port that answers the pack's route with a success whose body is
  not JSON, such as a login page, no longer proves the pack absent: the
  update reads driver activity as unknown and refuses.
- `dgxm top --replay` refuses a recording row whose timestamp is too large
  to read and names its line.
- `scripts/setup_env.sh --worker` checks `DGXM_SIBLING` before it changes
  anything, and a test holds that order with fake programs only.
- INSTALL's removal step keeps the checkout while a Worker or Studio unit is
  only a link to a missing file.
- The actor sweep holds an actor whose parent cannot be read, signals nothing
  on that host and says why; it signals through a pidfd, and it skips a host
  only when its package has no reaper module, not when the reaper cannot load
  its own parts.
- The sweep, Doctor's orphan report, the verified update's actor count and
  the idle check before a Sol-Attn install see a process whose leader exited
  while its threads run.
- A guided setup cleanup cut off part way is finished by the next cleanup of
  the same setup run.
- Guided setup takes its service back when the new Worker crashes at its start
  or does not listen in time. It used to leave the unit enabled there, so
  systemd started the crashing Worker again every three seconds, while no
  config was written, `dgxm uninstall` had nothing to work with and a second
  setup refused. It still leaves everything it cannot prove to be its own, and
  now prints the commands that remove the rest by hand.
- Guided setup says why a host refused at the last check before the install,
  such as lingering that is off, a lock another `dgxm` command holds or a
  Worker that appeared, and what to do. It used to say only that the activation
  is unknown.
- Guided setup and the Sol-Attn install accept a 0775 folder writable only by
  the account's own group; the Worker's lock folders stay strictly private.
  A folder that carries a POSIX access list is refused there, as in the
  managed-source check, the setup activation and the verified update, and so
  is a Studio resource file that carries one in the source check of setup
  and of the verified update: the group bits show the list's mask, and a
  named entry may let another account write.
  Sol-Attn wheels are held to the driver pin's member and size bounds.

- A normal ComfyUI exit (Ctrl+C, or the server closing by itself) now stops
  the Workers' actors through Monarch's own exit step, and the driver logs no
  error, whether or not a call is in flight: it logs one INFO line as the exit
  begins ("The driver is exiting: Monarch's exit step stops the Worker actors,
  and the driver reports no Worker faults from here on"), a call that the exit
  stops neither evicts nor stops that fleet again nor reads as a lost Worker,
  and a cleanup already stopping a dead fleet logs none of its own lines. In
  CPU tests over loopback a local fleet's actors went with the driver, and a
  Worker service's within a few seconds (Monarch allows each up to 10 s when
  a call holds it). 1.4.0's own exit stop ran after Monarch's, against a
  closed client: in CPU tests it
  logged `ERROR proc stop on detach timed out` at an exit with no call running
  or with a call holding its actor, though not with short calls in flight. A
  cluster's Worker actors outlived a normal 1.4.0 exit (in a CPU test they were
  still running 100 s later), and only the actor lease ended them. That exit
  stop is gone. A ComfyUI stopped by SIGTERM, killed, or restarted by
  replacing its process without running its exit steps still leaves its
  actors to the lease
  ([TROUBLESHOOTING #51](docs/TROUBLESHOOTING.md#51-a-worker-actor-outlives-its-client-and-holds-tens-of-gib)).
- A lost Worker's fault toast and render error now open with the cause in
  plain words, ahead of Monarch's own text: "The Worker on the sibling was
  stopped by signal 9 (SIGKILL)", "... exited with code 3" or "The driver
  lost contact with the sibling". Signal 9 adds where to look for an
  out-of-memory kill and never says there was one. A late fault from a mesh
  the driver no longer holds reads "a Worker of an earlier fleet", never
  today's boxes. The render's error has a new type,
  `dgx_monarch.worker_loss.WorkerLostError`, which ComfyUI names and Studio
  shows as the error code; 1.4.0 showed Monarch's
  `monarch._rust_bindings.monarch_hyperactor.supervision.SupervisionError`,
  which stays chained under it. A refusal the driver raises while it handles
  the loss keeps its own type and words. TROUBLESHOOTING #4 says how soon each
  shows up on 0.8.0, measured with Worker services killed or frozen over
  loopback: a call in flight usually fails within about a second of its process
  dying, an idle Worker's death is reported after about 30 s, and a render on
  a lost box fails when the driver's stop of that fleet ends: with a call in
  flight, about 98 s after the loss of a box beside a live one and about 56
  to 68 s when the fleet's only box is lost, on loopback. At the failure
  itself the driver now logs one WARNING, once per fleet, with the cause in
  plain words, that it stops that fleet once no render holds it, and that a
  render still waiting on it gets its error when that stop ends, within the
  actor stop's cap plus the proc stop's own limit (about 105 s at Monarch's
  defaults); it says nothing once the driver is exiting. A
  render queued or a Reset pressed while that stop runs is refused, as
  before, but now says the driver is still stopping the old fleet and to try
  again when it ends, where it used to advise a Reset or a ComfyUI restart
  that could not help then; the Reset's line is a WARNING, not an ERROR. A
  Reset that is refused now logs the sentence its reply carries, also while a
  failed bring-up blocks the session and where its time runs out before it
  picks a fleet; a **Reset attached mesh** that finds no fleet to stop logs
  nothing, as before, and neither does the reply that the server's deadline for
  a Reset has passed. A consent request refused for its origin or its action
  header logs its reply's sentence too. The WARNING of a Worker lost while a
  render waits on it shows as a browser toast too, once per fleet. It comes from
  the sampling, the setup of a running fleet, a model load, the file identity
  check, the scheduler's model load, the split VAE decode and a Fleet job; a
  capacity quote, a fleet's bring-up and, on a cluster, the Identity Gate's
  check of the Workers' builds do not send it. A frozen box, or a Worker process
  killed alone, sent no toast at the failure before; a killed Worker service
  sent one in Monarch's own words, which still comes beside this one
  ([TROUBLESHOOTING #4](docs/TROUBLESHOOTING.md#4-supervisionerror--process-exited-with-non-zero-code)).
- The ownership occupancy metrics (`[monarch.diagnostics] metrics = true`) are
  now gauges, which torchmonarch 0.8.0's meter makes, in place of up-down
  counters that carried each level as a change since the last export. A
  collector reads them as gauges, not sums. Turning metrics off and on again
  no longer depends on Monarch merging two instruments of one name; a loopback
  collector read the right level after the restart
  ([CLUSTER.md](docs/CLUSTER.md#monarchdiagnostics)).
- A rank's reply that the driver cannot read, for example one whose class
  the driver cannot import, now fails like any other rank's failure: the
  error names the endpoint and opens with the box it came from, where it used
  to reach the user as a bare unpickling error after the call's own handling.
  A render's own reply reads the same way, and such a reply never evicts the
  fleet: its call completed.
- A failure text that says only "connection lost" no longer marks a fleet
  dead: in both Monarch builds that text comes only from QUIC, which the pack
  never runs.
- A Worker's diagnostic switches can now be set on any Worker unit, from one
  file: `~/.config/dgx-monarch/worker.env` on that box, `NAME=value` lines,
  then a recycle. The unit a verified update writes starts its loop through
  `/usr/bin/env -i`, which clears every variable a unit drop-in sets, so the
  drop-in the docs named for `DGXM_DISABLE_CONTEXT_ROOM`,
  `DGXM_DISABLE_COPY_FREE_DROP` and the debug faults never reached such a
  Worker. Each actor reads the file as it starts and takes six names and
  nothing else (those three with `DGXM_DISABLE_BACKUP_FREE`,
  `DGXM_FAULT_BACKUP_RANK` and `DGXM_ACCEPTANCE`). The file must belong to the
  Worker's user and be writable by no one else, a name already in the
  environment wins, and it is never silent: the Worker logs
  `Worker switches set on this box: ...` at each start, the driver repeats it
  at every setup, and the Worker's status lists it as `worker_switches`
  ([CLUSTER.md](docs/CLUSTER.md#setting-a-worker-side-variable)).
- A Worker logs one line when it accepts an identity gate grant, naming the model
  slots the grant covers, for example `identity gate grant accepted on rank 1: the
  gate PASS covers both model slots, [cond] ideogram4_fp8_scaled.safetensors with 1
  LoRA and [uncond] ideogram4_unconditional_fp8_scaled.safetensors with no LoRA`.
  A dual-model render's grant over both slots can now be checked from a Worker
  journal. The line names checkpoints as the model store's lines do and counts
  LoRAs without naming them; a single-model grant logs the same line with its one
  slot.
- `dgxm doctor` adds an `INT8 GEMM` row for this box and one per configured
  host: the configured kernel and whether the Python headers, Triton and a
  validated comfy-kitchen are there. The rows warn and never fail
  ([TROUBLESHOOTING #138](docs/TROUBLESHOOTING.md#138-the-log-shows-an-int8-gemm-warning-and-int8-renders-run-stock-cutlass)).
- Worker services keep torch inductor's compile cache in
  `~/.cache/dgx-monarch/inductor`, so `compile_dit` no longer repeats its
  autotune after a reboot; set `TORCHINDUCTOR_CACHE_DIR` to place it elsewhere ([TROUBLESHOOTING #14](docs/TROUBLESHOOTING.md#14-first-render-pauses-9-s-with-compile_dit-on)).

- After a worker death and a timed-out stop, a host whose process table
  cannot be listed answers unknown and keeps the replacement latch. It used to
  count nothing and answer gone, which released the latch. `dgxm reap` and the
  lifecycle sweeps report such a host as unaccounted for, and doctor's orphan
  row says unobserved ([TROUBLESHOOTING #87](docs/TROUBLESHOOTING.md#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn)).
- `dgxm doctor`'s Worker service row reads unobserved, not FAIL, when the host
  answered but could not tell whether the loop runs or listens, so doctor exits
  75 and `dgxm update --verify` keeps the new release instead of restoring the
  old one. A listener check whose `awk` is missing or fails reads unknown, not
  closed, so auto-heal no longer restarts a running fleet on it
  ([TROUBLESHOOTING #1](docs/TROUBLESHOOTING.md#1-attach-fails-with-mesh_attach_config_timeout)).
- `dgxm doctor` reads only a `last` and an `nvidia-smi` that succeed: a failed
  run, or `nvidia-smi`'s own error text, reads unobserved instead of a clean
  boot history or a GPU process. A worker host whose `/proc/swaps` is
  unreadable or malformed reads unobserved instead of swap off, and one that
  cannot read its fabric state in sysfs reads unobserved instead of failing.
- `dgxm doctor`'s `FP8 matmul (actors)` row warns when `fp8_matrix_mult = "on"`
  and a host reports a GB10 GPU, the case MODELS.md documents as unsafe, and
  names those hosts ([TROUBLESHOOTING #141](docs/TROUBLESHOOTING.md#141-fp8-renders-run-no-faster-than-bf16)).
- `dgxm doctor --repair` records a mode change that ran but could not be
  confirmed as `unknown` with one change, in a `partial` receipt, instead of
  saying nothing changed ([INSTALL](docs/INSTALL.md#operator-receipts)).
- `/dgxm/metrics` writes each series once on a host with more than one GPU:
  the GPU series and the Worker actor's counters carry `worker_index`, and the
  memory and rail series appear once per host ([CLUSTER](docs/CLUSTER.md#metrics-reference)).
- An actor ledger whose actor list is not a list reads as corrupt and empty,
  and a row with an infinite, NaN or fractional pid or start time is dropped,
  instead of raising out of the liveness check and the sweep.
- `dgxm setup` accepts the same `--artifact` twice: the plan it prints and the
  plan it validates now count the paths once.
- Fix: `dgxm setup` names the real cause in its plan, before it installs
  anything. With two or more hosts and no `--fabric-profile`, a host that did
  not answer, has no interpreter or has no active RDMA port, or hosts whose
  ports differ in link layer, ended the run as "setup input is invalid"; the
  plan now shows with the blocker `fabric_profile_not_inferred` and one for
  each host at fault. With `--profile advanced`, a host whose GPU facts could
  not be read no longer reads as unsuitable hardware: the plan shows the
  `balanced` settings and the blocker `profile_hardware_not_observed`. Such a
  dry run now exits 0 with `ready` false, like any other blocked dry run, where
  it exited 2, so a script must read `ready`. A config folder that another
  account can write, that is reached through a link or that this account cannot
  use blocks the plan; with `--install-service` the apply met it only after the
  Workers were installed, and a folder that this account cannot enter ended
  even the dry run as a failed local read, with exit 1. A 0775 folder of the
  account's own private group is now accepted, by `dgxm init` too. An artifact
  a host cannot read is reported as unreadable and no longer voids the host's
  whole reply. A `--fabric-profile` setup cannot use is named as the wrong
  option ([INSTALL](docs/INSTALL.md#prerequisites-checked-by-setup),
  [CLUSTER](docs/CLUSTER.md#guided-setup-profiles)).
- The desktop entry quotes paths for both of the Desktop Entry format's escape
  layers, so a path with a backslash, a quote, a backtick or a dollar sign
  reaches the launcher unchanged, and the icon path keeps its backslashes.
- `scripts/setup_env.sh --comfy` stops with the repair when torchaudio is
  installed but does not import, whatever the ComfyUI version, and checks a
  donor copy imports before it reports done.
- Setup profiles say what native return's qualification covers, CPU-staged
  returns on one selected rail, and what it does not, instead of saying it
  awaits requalification; they keep it off.
- Workers and the driver give freed host memory back at once: the worker
  loop sets `MIMALLOC_PURGE_DELAY=0` for every cluster actor, the driver's
  launch for a local actor, and `scripts/comfy-driver.sh` exports it, because torch 2.15.0's bundled mimalloc 2.5.2 purges so late
  that an actor kept 15 to 18 GiB of host memory after a stock load and the
  next load was priced short ([TROUBLESHOOTING #146](docs/TROUBLESHOOTING.md#146-a-worker-keeps-a-dropped-models-host-memory-and-the-next-load-is-priced-short)).
  On 2026-11-06, on dev `79bb47e`, the head actor held 1.8 to 1.95 GiB after
  the kandinsky5-video-pro, flux1-dev and wan-scail loads, against 15 to 16
  GiB before, the kandinsky re-price admitted with 11.0 GiB to spare, and the
  release test of that build rendered 66 templates with no error, the seven
  that need user inputs skipped
  ([VALIDATION](docs/VALIDATION.md#host-memory-2026-11-06)).
- A verified update no longer refuses a package whose pip RECORD lists,
  outside site-packages, only the bytecode pip compiled for that package's own
  sources under `PYTHONPYCACHEPREFIX`. Every other entry outside site-packages
  still refuses. The refusal now names its cause, and for four causes what
  clears it: an entry outside site-packages, a malformed RECORD, a package
  installed twice and a missing shared file. A Worker whose torchmonarch lives
  in its own Python prints its cause and remedy under its host name, and any
  Worker whose release differs is named on a line of its own, beside "worker
  hosts do not exactly match the current driver release". The official xfuser
  0.8.0 wheel may share `tests/conftest.py` with torchmonarch, in either
  install order, and the check counts it at torchmonarch's hash; a deleted copy
  refuses and asks for a torchmonarch reinstall
  ([TROUBLESHOOTING #155](docs/TROUBLESHOOTING.md#155-a-verified-update-refuses-foreign-distribution-inventory-is-ambiguous)).
- A verified update whose target needs a package an interpreter lacks, or
  holds at another version, now names each requirement and the interpreter
  that failed it (`driver`, or `host_<n>` in cluster.toml order) and refuses
  with `target_dependencies_unsatisfied`, where it read "release staging
  failed before any live change" and named nothing. The check of the
  torchmonarch pin's own dependencies now names every interpreter that fails
  it, where it stopped at the first. The first update from 1.4.0 still runs the
  1.4.0 checks
  ([INSTALL](docs/INSTALL.md#update-commands)).
- Fix: a Clear VRAM node set to `hard` now unloads through the driver's own
  unload, so where a model left ComfyUI it forgets the driver models a loader
  charged, and the next loader with nothing held charges them again rather
  than none. ComfyUI's own unloads, its `/free` route and the models it evicts
  during execution, still leave that memo, as in 1.4.0: a loader that runs
  again after one of them with nothing held does not charge what of that stack
  loads again in that queue, on a shipped template the VAE at the decode. After
  Unload Models (`/free` without `free_memory`) or an eviction the encodes come
  from ComfyUI's node cache; after Free Model and Node Cache (`/free` with
  `free_memory`) each encoder is held when the loader prices or priced at its
  loader node by the driver spend price
  ([TROUBLESHOOTING #52](docs/TROUBLESHOOTING.md#52-driver-side-footprint-preflight-refused-a-render)).
- Fix: `dgxm doctor`'s `unexpected shutdowns` row no longer leaves out one
  reboot always: it leaves out the oldest record only when that is a reboot
  whose pair it cannot see, so after a wtmp rotation, or in a full window with
  an even count, a hard power-off is counted
  ([TROUBLESHOOTING](docs/TROUBLESHOOTING.md#pd-stuck-state)).
- Fix: the driver's cleanup after a lost Worker no longer leaves a fleet that
  only a ComfyUI restart clears when it could not send its stop. It now waits
  out a setup rollback or a Gate policy restore that holds the lifecycle lock,
  or a native latent read that outlived its render until that read ends, and
  stops the fleet itself; refused for another reason (a read whose job never
  ends), it says "no stop was issued", and Reset attached mesh stops the
  fleet. A fleet that died also takes no new worker policy or setup, so a
  Gate's policy restore no longer sends one to it
  ([TROUBLESHOOTING #65](docs/TROUBLESHOOTING.md#65-dgxm-status-and-dgxm-doctor-are-green-and-every-attach-still-fails)).
- Fix: a setup rollback whose stop of a dead Worker's processes times out now
  keeps that timeout as its cause, so the next render replaces the fleet once
  the driver proves the processes gone; a rollback stop that reports a failure
  names the Reset that retries it. Both said "the setup rollback stop was
  interrupted" and asked for a ComfyUI restart.
- Fix: after a lost Worker's cleanup has stopped the fleet, `dgxm doctor` and
  `dgxm status` read the mesh as idle until the next render, and while that
  stop is still running they read it as busy; both read DIRTY before, with a
  Reset the driver refused, and `dgxm status` exited 1 until the next render.
- Fix: a Reset that retries a stop which failed ends when Monarch reports on
  that retry, not up to 100 s later behind the first stop's record.
- Fix: the next render over a fleet whose publication was interrupted now
  refuses, with the cause, while that fleet's stop is unconfirmed, and replaces
  it once the driver proves its processes gone after a Worker died; before, it
  started a second fleet beside processes whose stop was unknown.
- Fix: a cluster.toml saved while a render attaches no longer leaves a fleet
  built from the old settings that later attaches reuse as matching the new
  file. The attach reads the file once, takes its settings and its digest
  from those bytes, and refuses a file it cannot read, naming it.
- Fix: a cluster.toml edit that empties or changes `client_bind`, or empties
  `transport_security`, no longer stops the attached fleet before it is
  refused. The fleet keeps its models, and putting the setting back reuses it,
  where it cost a fresh attach and a cold load. A second cluster file with
  another `client_bind` is refused before its `[monarch]` settings replace the
  ones the attached fleet runs with, and these refusals write no `attach_trace`
  line ([CLUSTER](docs/CLUSTER.md)).
- Fix: the restart-ComfyUI refusal after a failed bring-up that followed a
  liveness release now says the fleet it replaced was proven gone, where
  only the handle's text said so before.
- Fix: with native latent return on, a latent read whose start was interrupted
  twice now settles and returns, where its render could wait for ever.
- Fix: a Worker lost while the driver brings a cluster fleet up no longer
  leaves the session refusing every render until ComfyUI restarts. The next
  render, and Reset attached mesh, ask every host whether the processes that
  bring-up spawned are gone, and once every host says so a fresh fleet
  attaches in the same session; while a host still shows them, the refusal
  names it. With another fleet attached, whose processes keep every host
  busy, Reset attached mesh resets that fleet first and then asks every host,
  where it reset that fleet and reported success while the session stayed
  poisoned. A bring-up that failed before every rank's process started also
  needs the Worker loop it attached to gone on every host, since a stalled
  loop may still hold its spawn; the refusal names such a host, and a Worker
  service restart there clears it (`dgxm up` on a host that cannot list its
  loops, since it syncs the package and restarts every Worker). A bring-up that failed before it called Monarch now names
  its cause (a spawn host that cannot be isolated, a Worker module that will
  not import) where it read "cleanup state unavailable". Before, the Reset
  answered `no_live_mesh`
  and only a restart helped
  ([TROUBLESHOOTING #69](docs/TROUBLESHOOTING.md#69-worker-bring-up-is-interrupted-during-spawn-rollback-or-client-lease-startup)).
- Fix: a render under another Init folder or cluster.toml path no longer
  starts a second fleet beside a fleet of this session whose stop is
  unconfirmed; it refuses with that fleet's cause and remedy. Every fleet of
  one session counts as sharing machines, since a machine's several addresses
  cannot be told apart, so a second, separate cluster driven from the same
  session waits for that stop too. Fleets that stopped or still run are left
  as before.
- Fix: a second fleet of one ComfyUI session, attached from another
  `cluster.toml` path, no longer fails its first render with EADDRINUSE. It was
  given the rendezvous port of the first fleet's own first setup, which failed
  while the first fleet still held that one, and got the same one again after
  each failure that replaced the fleet. The ports are now given out in turn
  across all fleets of the session, and one that another attached fleet holds,
  or that is in use on the driver's own box (by a second ComfyUI, or by a
  process a killed one left), is passed over ([TROUBLESHOOTING #3](docs/TROUBLESHOOTING.md#3-next-render-hangs-at-nccl-rendezvous-after-a-crash)).
- `dgxm doctor` no longer has an `nccl master port` row. A healthy fleet serves
  its rendezvous port for as long as it is attached, and the row then warned of
  a stale TCPStore and advised `dgxm restart`, which ends that fleet.
- Fix: with two Worker fleets attached in one session (graphs that name two
  cluster files), Reset attached mesh and the panel's Worker rows now act on
  the fleet that the mesh status describes, where they took the one attached
  first: a Reset could stop the healthy fleet and leave the one the status
  called DIRTY. The answer names the cluster file of the fleet that stays
  attached, and the button says that another stays. A model that only one of
  the two fleets had loaded is no longer credited as loaded on the other, at
  the loader node or at the render, and a Reset, an unload or the attach of one
  fleet no longer makes the driver charge again for a model the other still
  holds ([TROUBLESHOOTING #65](docs/TROUBLESHOOTING.md#65-dgxm-status-and-dgxm-doctor-are-green-and-every-attach-still-fails)).
- Fix: a cluster bring-up that fails with its spawned processes rolled back,
  or before it starts any process, no longer leaves the session refusing
  every render until ComfyUI restarts. Its rollback stop completed without
  error, so nothing it started still runs, and the next render attaches a
  fresh fleet without asking any host.
- Fix: the liveness check no longer reads a process as gone when its main
  thread has exited and another thread still runs. The kernel shows such a
  process as a zombie with no command line while it keeps every page; it now
  counts as alive or unknown, and only a zombie with no thread left counts as
  gone. The latch release, the bring-up lift and the early stop end all rest
  on this check.
- Fix: the stop of a fleet that lost a Worker ends as soon as every host shows
  the fleet's processes gone, where it waited out Monarch's report on the lost
  host, about 30 to 90 s with nothing left to stop; the render that met the
  loss gets its error, and the next render attaches, that much sooner. A
  status poll that meets the dead fleet starts its stop and answers at once,
  so `dgxm status` and `dgxm doctor` read the stop as busy rather than the
  driver as unreadable, and a poll that arrives while a refresh runs reads
  the mesh row as it is now, where it read the last refresh's row or none
  ([TROUBLESHOOTING #4](docs/TROUBLESHOOTING.md#4-supervisionerror--process-exited-with-non-zero-code)).
- Fix: that liveness check now keeps asking every 5 s until 5 s before the
  stop's own bound, each check cut to the time left, where it stopped asking
  once a whole 20 s check no longer fit (40 s into a 105 s stop). On the pair
  the live box's actors leave 60 to 70 s into it, so a render that lost a
  Worker mid-render got its error at the stop's timeout, about 105 s after
  the loss.
- Change: the driver sets Monarch's proc-state query limit to 15 s, where
  Monarch's default is a minute, and reads it back at every mesh build. A
  stop after a lost Worker waits behind that query, so the live box's
  actors now leave under half a minute into it where they took over a
  minute, the render that met the loss gets its error that much sooner, and
  every stop figure the driver prints shortens with it. Only the driver sets
  and reads the limit, so a Worker on any package is unaffected. `HYPERACTOR_MESH_GET_PROC_STATE_MAX_IDLE` where ComfyUI starts
  still raises it, up to a minute
  ([TROUBLESHOOTING #4](docs/TROUBLESHOOTING.md#4-supervisionerror--process-exited-with-non-zero-code)).
  With the shorter limit, Monarch could end a Reset's stop with its timeout
  when the Reset was pressed seconds after `dgxm restart`, and the session
  stayed locked until ComfyUI restarted. Reset attached mesh now reads every
  Worker loop's id first. When every loop serves a new id, it records the old
  fleet's death, its stop ends once every host shows the old processes gone,
  and a stop that still times out is released by that same proof
  ([TROUBLESHOOTING #2](docs/TROUBLESHOOTING.md#2-every-attach-times-out-after-one-failed-attach)).
  A stop that timed out with no worker death behind it, a Reset pressed while
  `dgxm restart` still ran among them, no longer needs a ComfyUI restart once
  `dgxm restart` has run on every host: the next render or Reset finds every
  loop on a new id and releases the latch when every host shows the old
  processes gone. Its refusal now says so, and so does doctor's FAIL row,
  which said "Every attach fails until this clears" even after `dgxm restart`
  had run.
- Fix: a Worker lost while nothing runs is stopped as soon as Monarch reports
  its fleet lost, about 30 s after the loss, where nothing happened until a
  status call or the next render asked. A render queued while the driver
  still stops a lost fleet now waits for that stop and then attaches a fresh
  fleet, where it was refused "the driver is still stopping the previous
  Worker fleet ... try again when it ends"; a status poll still answers at
  once.
- Fix: a capacity quote against a frozen Worker refuses within its deadline,
  where its refusal said "(deadline 30 s)" after 94 s on the pair: the quote
  no longer waits for the stop of the fleet it found broken, and a slow poll
  step counts the time it took. Neither does the render the quote refused,
  which still waited for that stop (on the pair the quote decided at 12.6 s
  and the refusal arrived at 58.7 s): the quote's own wait had already
  started the stop, and the render's error handling then waited 46 s for the
  fleet that stop held. Its cleanup, which gives back the render's prepared
  sample and its claim on the fleet, waited on the same lock. The stop now
  runs on while the refusal reaches you, gives those two back itself when it
  ends, and the next render waits for it at its start. The same holds in the
  KSampler Pipeline node at pipeline_depth 2 or more, where the refusal also
  waited for the earlier seeds still in flight (up to
  DGXM_PIPELINE_ABORT_TIMEOUT, 30 s by default) and then for the fleet's
  stop: those seeds are now let go on a thread of their own, which lets the
  stop run, and the next render waits for both at its start, whichever prompt
  it belongs to. Should that thread fail or hang, the next render, Init and
  Reset refuse the fleet with the restart, and `dgxm status`, the doctor and
  Studio say the same rather than reading it idle. A refused quote no longer
  says that the fleet was not torn down when it had met a lost Worker and the
  driver was stopping that fleet. Ctrl+C during a quote ends it instead of
  reading as a rank that did not answer.
- Fix: stopping ComfyUI with Ctrl+C during a render prints the exit notice
  and nothing after it, where the render's raw "Endpoint call ... failed"
  error and a traceback followed, and, after a Worker restart, a "proc stop
  on detach failed" ERROR line.
- Fix: after a Worker was lost mid-render, `dgxm doctor` printed FAIL "Every
  attach fails until this clears" and `dgxm status` exited 1, while the next
  render replaced the fleet by itself. Both now say that the next render
  checks every host and replaces it, doctor warns and status exits 0. The
  same holds once a render's check has read a host alive or unreadable and
  that answer is older than the 2 s the next render reuses it: the row prints
  the answer with its age and says that the next render checks every host
  again and replaces the fleet once the old processes are gone. A newer answer
  still fails. Doctor
  no longer fails a Worker loop that restarted less than a minute ago and has
  not yet published its id; it warns and says to run it again.
- Fix: a Reset sent while a render's interrupt is still landing waits for it,
  up to 15 s, where it was refused at once with words that did not mention
  the interrupt; a refusal after an interrupt names it. The log line of the
  next render's recycle no longer calls an interrupted render a crashed one.
- Fix: a malformed `DGXM_RENDER_SESSION_TIMEOUT` or
  `DGXM_PIPELINE_ABORT_TIMEOUT` no longer stops ComfyUI loading the pack's
  nodes: it reads as the default with one warning, and `inf` waits as long
  as the platform allows. `DGXM_SAMPLE_STALL_TIMEOUT_S=nan` reads as the
  default instead of calling every render stalled at once. An attach budget
  written as `2m30s` is read as Monarch reads it.
- Fix: a lease-expired actor exits even when nobody drains its log stream,
  so it frees its memory on time.
- Fix: the liveness check on a cluster host no longer counts another Monarch
  program's actor processes of the same user, such as a test run's: they kept
  the host "alive", so every stop ran to its bound and a failed bring-up's
  poison never lifted. A process held by a live program that is no Worker
  loop, in that program's session and with no row in the host's ledger, is
  left out and named in the probe's log line; anything the check cannot place
  still counts, and nothing is signalled.
- Fix: `dgxm reap` and the sweeps of `dgxm up`, `down` and `restart` no longer
  stop the actors of a ComfyUI that runs in a container. The process id its
  actors name exists only inside the container, so a sweep on the host read
  their driver as gone. A sweep inside a container whose first process is
  ComfyUI or the Worker loop took their actors for orphans too, and one with
  another cluster.toml could stop the actors of a Worker loop it does not name
  when their driver runs on another box or in a container. That last case needs
  1.5.0 on the driver too: an older one's actors do not say where it runs
  ([TROUBLESHOOTING #51](docs/TROUBLESHOOTING.md#51-a-worker-actor-outlives-its-client-and-holds-tens-of-gib)).
- Fix: after a lost Worker and a stop that timed out, a ComfyUI no longer
  refuses every render and Reset because a second ComfyUI on the same box has a
  live fleet on the same Sparks. Its actors kept every host "alive" for the
  check that releases the old fleet, until this ComfyUI was restarted. That
  check, and the one that ends such a stop early, now leave out the actors of
  another 1.5.0 driver that runs on this box, and the probe's log line counts
  them. The driver still restarts no Worker by itself while that other fleet's
  actors run ([TROUBLESHOOTING #87](docs/TROUBLESHOOTING.md#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn)).
- Fix: a bring-up that failed while a Worker loop was frozen left the
  process its queued spawn started when the loop resumed running for good,
  and the session refused every render until ComfyUI restarted, which did
  not end that process either. An actor that no client ever leases now exits
  by itself at its first-lease deadline (360 s at the defaults), which frees
  its memory; for a spawn the driver never saw settle, the next render lifts
  the poison only once that host's Worker loop has been replaced, by the
  driver's own restart with `auto_heal` on, as below, which it makes once
  for a bring-up, or else by `dgxm restart`
  (an actor whose Worker runs an older package keeps
  that package's own lease, so a driver updated first loses no fleet); the refusal, the Reset answer, `dgxm status` and
  `dgxm doctor` name the hosts that still hold it, where they said to restart
  ComfyUI. What a host shows may be another ComfyUI's render, which
  `dgxm status` does not show, so they send you to every ComfyUI that uses
  these Workers, on any machine, and give `dgxm restart`, which ends it at once
  with every other actor, only for when no other render runs; and `dgxm doctor`,
  run on the driver's box, lists such a process on every host once its
  driver is gone. Each actor now carries the boot id and the process namespace
  of its driver (`DGXM_DRIVER_BOOT`), so a doctor on another box, or on the
  host of a driver's container, says nothing of it.
  With `auto_heal` on, the next render or Reset attached mesh no longer
  refuses while the frozen loop that may hold the spawn still runs: it
  restarts every Worker service itself, once for that bring-up, and builds a
  fresh fleet when every host then shows the loop gone. It does so only when
  every host answered gone and every host it holds on still runs the loop the
  bring-up dialed; anything less, or a restart that does not finish, leaves
  the refusal and its remedy as they were. None starts once ComfyUI is
  exiting. While it runs, a render or Reset refuses with words that name it,
  so no fleet is built between its stop and its start. This fix, and the
  deadline of a capacity quote against a frozen Worker above, are proven by CPU
  tests only: no run on two Sparks has had them yet.
- Fix: an older Worker beside one that could not read its own source digest
  is refused as two builds; a capacity reply that answers a slot more often
  than the request asked it, a slot the request did not ask for, or another
  fleet size reads as a rank that did not answer. A graph with two live
  loaders of one slot asks that slot once per model: the slot holds one model
  at a time, so the loader's credit sets aside the larger of their loads.
- Fix: a stale fleet that a restart detour retires is recorded as holding no
  model, so the next prompt's memory check does not credit it; a first
  attach refused before Monarch loaded leaves no transport policy behind, so
  a corrected `[monarch.rdma]` block is admitted without a restart.
- Fix: `dgxm update --verify` now switches the Worker hosts one at a time and
  sends no host its activation before the host ahead of it reads back as
  switched. A switch whose reply is lost, or that never ran, is read back
  under the same locks first, and one that never began is cancelled there,
  so a lost reply on the first host no longer leaves the second host on the
  new release and the first unknown: the update goes on, or restores the
  prior release on both. Only a host that still cannot be read ends the
  update `activation_unknown`, and the update then names each host's state
  and the repair, and its receipt's `activation` step counts the hosts it
  switched, the one it could not read and those it never reached. Earlier,
  every host was switched before any result was read
  ([INSTALL](docs/INSTALL.md#verified-activation-and-recovery)).
- Fix: a verified update that finishes on every host now removes the old
  release slots each host can prove dead, in its own `release_retirement`
  step that never changes the update's outcome. Under the lifecycle lock it
  repeats finalize's check, keeps this update's slot and the one it replaced
  by real path, and removes only a slot whose own transaction is over and
  that no process of yours still uses; a slot another update is staging, a
  slot guided setup installed, and anything unreadable stay. A process whose
  own reads fail is read again through its threads, so a live thread of a
  process whose first thread has exited still holds its slot, and so does a
  process whose arguments alone name it. A process of yours that does not show
  its open files, such as the `sftp-server` of an open file transfer, holds
  every old slot of its host; your user manager, the helper it starts, an ssh
  login and the system's `ssh-agent` are left out once the system proves what
  they are. A host whose `/proc` hides such processes keeps every slot. All of it
  is read again right before each rename and each removal, and the update names
  the process or the reason that held slots. A slot is renamed before removal,
  a host starts no new removal after 120 seconds, and the receipt counts the
  slots removed, their bytes and the slots kept back. Every update used to
  leave its slot behind and nothing removed them, so a host that updates often
  filled its disk with old slots over time ([INSTALL](docs/INSTALL.md#verified-activation-and-recovery)).
- Fix: a Worker unit write that fails during a verified update, on a full or
  failing disk, no longer leaves a fixed `dgxm-worker.service.next` file that
  made the rollback's own write fail and every later verified update refuse
  until it was deleted by hand. A file of that name left by an earlier
  release is no longer in the way.
- Fix: a Worker thread that exits while a verified update reads the Worker's
  threads no longer ends the update `stop_unknown`.
- Fix: a verified update whose cluster smoke passed its checks but could not
  confirm the stop of its own ProcMesh now ends
  `cluster_smoke_cleanup_unconfirmed`, and one whose smoke a signal killed
  ends `cluster_smoke_killed`, where both read `cluster_smoke_failed`. Each
  still restores the prior release once every new Worker's stop is
  confirmed, and the update's contract now says so. A doctor or smoke whose
  process ended with no verdict follows the same rule: `doctor_killed`,
  `doctor_timed_out` (180 seconds) and `cluster_smoke_timed_out` (600
  seconds) restore the prior release, where they stopped the new Workers and
  left them for the forward repair. A smoke that lost its evidence in its
  checks stays `cluster_smoke_unknown` even when its cleanup failed too,
  where the cleanup's failure took its place and restored the prior release
  ([INSTALL](docs/INSTALL.md#verified-activation-and-recovery)).
- Fix: every verified update that stops after its Worker stop now ends with a
  line that says which release each host is on, whether its Worker runs, and
  the repair, `dgxm up` where that one command repairs it, and says first
  when a restore of the old release was not confirmed; the lines above it
  name the hosts compensation restored, the one it could not confirm, and
  the hosts whose old-release Worker did not start. A failed compensation or
  a prior start that did not confirm read only "activation failed and
  compensation was not confirmed" or "definite changes were compensated". The
  restore now starts the old release on every host, where it stopped at the
  first host that did not confirm and left every later host stopped.
- Fix: the cluster smoke's entry point, run by a script of its own, exits 75
  (unknown) for a ProcMesh cleanup it could not confirm, where it exited 1 as
  for a failed check. Guided setup already read those cleanup codes as
  unknown.
- Fix: `dgxm update --verify --receipt PATH` refuses with exit 2, before the
  update lock and any update step, when PATH already exists or its folder
  cannot take the receipt (a symlink or file in the path, a folder it can
  search but not open, an unsafe ancestor, another user's folder, a folder it
  cannot write); the check walks the path with the writer's own walk. It ran
  the whole update on every host first and then exited 1 with no receipt. A
  receipt folder on a filesystem without hard links, such as a vfat or exFAT
  stick, now gets its receipt, created exclusively under its final name,
  where publication failed, and a folder the writer creates there may show
  the mount's mode, never more open than the folder it was made in, where it
  was refused after the update had run
  ([INSTALL](docs/INSTALL.md#operator-receipts)).
- Fix: a custom `--receipt` path no longer sets a folder that already exists,
  such as a home or a group-shared folder, to owner-only access; only the
  folders the writer creates get `0700`.
- Fix: a verified update whose controller cannot write its process record now
  warns and reports the update's own result, where it reported "bootstrap
  refused" with exit 2 after the update ran.
- Fix: a plain `dgxm update` now refuses with `activity_unknown` when a
  ComfyUI port answers the pack check with an HTTP error other than a missing
  route at the probed address, such as 401 or 403 from a login layer or a
  server error, or answers from another address after a redirect, a missing
  page there included. It read those as "ComfyUI is not
  running" and could update and restart the Workers under a live driver. The
  same check gates `dgxm update --verify`'s activity guard and guided setup's
  activity check, which now refuse `activity_unknown` on such an answer too,
  where they went on when no ComfyUI process was seen
  ([TROUBLESHOOTING #70](docs/TROUBLESHOOTING.md#70-dgxm-update-gate-or-top-misses-a-comfyui-driver-on-a-custom-port)).
- Fix: `dgxm update`, `status`, `doctor`, `gate` and `top` now find a ComfyUI
  that listens on one address of the box other than 127.0.0.1, and one on a
  custom port where psutil is older than 6.0. `update` and guided setup also
  find another account's on a custom port; the others leave that one alone,
  unless they may read its sockets, as root may. `gate`, `top` and
  `diagnostics` take your account's first, and `--host` names another. All of
  them ask directly when the environment names a proxy, and so does doctor's
  `worker VAE decode` row. A plain `dgxm update` took such a ComfyUI for
  "ComfyUI is not running" and could restart the Workers under a live driver;
  behind a proxy it refused with ComfyUI stopped. When the process list cannot
  be read in full, a plain update now refuses with `activity_unknown`, and
  `--host` names the address
  ([TROUBLESHOOTING #70](docs/TROUBLESHOOTING.md#70-dgxm-update-gate-or-top-misses-a-comfyui-driver-on-a-custom-port)).
- Fix: `dgxm update` no longer goes on while a ComfyUI is still starting, or
  while one runs in a container that publishes another port than the one
  inside. It took the refused connection for "ComfyUI is not running" and could
  restart the Workers under that driver. It now refuses with `activity_unknown`
  until the ComfyUI answers or is stopped, also when two ComfyUI are set to one
  address, where only one can answer, and when one took any free port with
  `--port 0` and that port is not known. So do `dgxm update --verify` and
  guided setup where they counted no ComfyUI process ([TROUBLESHOOTING #70](docs/TROUBLESHOOTING.md#70-dgxm-update-gate-or-top-misses-a-comfyui-driver-on-a-custom-port)).
- Fix: the `frontend/backend skew` row of `dgxm doctor` reads a shortened flag
  such as `--front-end-v`, where it judged the installed package and could say
  ok while another frontend was served, and no longer reads `@prerelease` as a
  version ([TROUBLESHOOTING #19](docs/TROUBLESHOOTING.md#19-blank-comfyui-canvas-grid-renders-no-menusidebar-after-an-update)).
- Fix: a command that asks a question and can read no answer, as with
  `</dev/null` or under `nohup`, now says so. `dgxm init` ended in a traceback,
  also after it had written the config; it now exits 2 and says what was
  written. `dgxm update --verify`, `dgxm setup --apply` and `dgxm doctor
  --repair` take it for no and name `--yes`; the update reported that an
  operation had failed, with exit 1, and now ends as cancelled, with exit 2
  ([INSTALL](docs/INSTALL.md#update-commands)).
- Fix: a second ComfyUI without this pack, or another program on port 8188 or
  8191, no longer hides the healthy driver's `mesh` row or makes `dgxm status`
  exit 75 ([TROUBLESHOOTING #65](docs/TROUBLESHOOTING.md#65-dgxm-status-and-dgxm-doctor-are-green-and-every-attach-still-fails)).
- Fix: three `dgxm doctor` rows said something untrue. A dropped ssh connection
  failed the env row, and a verified update then put the old release back; it
  is now unknown (exit 75). The `frontend/backend skew` row overlooked
  `--front-end-version=X` and `--front-end-root`, and warned that a healthy
  ComfyUI gave no reply, because it also asked the port where a driver with an
  attached mesh listens for Monarch. The `memory headroom` row called the
  weights of a loaded slab model page cache to drop ([TROUBLESHOOTING #19](docs/TROUBLESHOOTING.md#19-blank-comfyui-canvas-grid-renders-no-menusidebar-after-an-update),
  [#101](docs/TROUBLESHOOTING.md#101-reading-the-attach-trace-after-a-cluster-attach-times-out)).
- Fix: when `dgxm uninstall` can read no answer to its question about
  `cluster.toml`, as with `</dev/null` in a script or under `nohup`, it keeps
  the file, says so and exits 0. It removed the services and then ended in a
  traceback, or under `nohup` in "uninstall refused", with exit 1
  ([INSTALL](docs/INSTALL.md#uninstalling)).
- Fix: when a verified update's staging fails, its cleanup removes only the
  registration of its own staged checkout, where it pruned every git worktree
  whose folder was absent at that moment, such as one on a disk that was not
  mounted.
- A verified update between two commits with the same torchmonarch pin, the
  usual case, now downloads and stages that wheel once and leaves the
  driver's torchmonarch untouched at the driver commit, where it downloaded
  the wheel twice and reinstalled it in place; a failed reinstall of the same
  wheel no longer ends the update `driver_commit_unknown`.
- Fix: a verified update no longer refuses the driver pin's payload check when
  a folder above the site, such as `/home`, is a symlink. A symlink at the
  site itself or inside it still refuses.
- Fix: a verified update with a Worker host, other than the driver, whose home
  lies below a symlinked folder, such as `/home` on another disk, no longer
  stops the Workers and then refuses both the new release and the restore;
  `dgxm up` and `dgxm restart` accept a release slot there too. A symlink from
  the home down still refuses. The first update from 1.4.0 still runs the 1.4.0
  checks, which leave every Worker stopped there, so run this release's updater
  for it ([INSTALL](docs/INSTALL.md#upgrading-from-140)).
- Fix: a verified update restores the prior release after a failed start or
  check even when its SSH session, pipe or log disk is gone by then. It read
  the failed print as an unknown outcome and restored nothing: the Workers
  stayed down after a failed activation, or on the new release after a failed
  check.
- Fix: Studio, an update, the actor ledger or the desktop entry's installer no
  longer creates `~/.local/state/dgx-monarch`, or a folder above it, writable
  by the group under Ubuntu's `0002` umask, which made every later Worker
  command refuse. For folders an earlier release created that way, the refusal
  of `dgxm restart`, and of `dgxm up` unless it runs with `--no-sync`, prints
  the `chmod` that repairs them ([TROUBLESHOOTING #113](docs/TROUBLESHOOTING.md#113-lifecycle-commands-refuse-with-policy_stale-after-a-policy-edit)).
- After `dgxm uninstall`, the refusal of a source link that has no Worker unit
  names the link to remove, where it blamed a foreign unit or an override. A
  temporary link that a stopped update left behind no longer fails every later
  verified update on that host.
- `dgxm update` prints why its lock was not taken, or what stopped it, such as
  a missing git. It said that another update was active for each of them.
- Fix: the uninstall steps in the install guide no longer delete the checkout
  when `dgxm uninstall` refuses, as it does while Studio's service is
  installed; that left Worker and Studio services behind with no `dgxm` to
  remove them. `dgxm uninstall` now stands alone, with what a refusal means,
  and the removal of the node pack refuses while a dgx-monarch service unit
  is still installed on the machine or `COMFY_DIR` is unset
  ([INSTALL](docs/INSTALL.md#uninstalling)).
- The install guide's optional swap procedure writes its swappiness to
  `/etc/sysctl.d/99-dgxm-swap.conf`, where it overwrote any file named
  `99-swap.conf`, and comments out only the fstab line for `/swap.img`
  itself; its undo step names the earlier file too. The launcher and Sol
  install blocks now put the plan and the apply in separate blocks, so a
  paste never applies a plan nobody read.
- `dgxm doctor --repair` refuses a named pipe at the config path at once,
  where it waited on the pipe until Ctrl-C.
- Doctor's `sageattention` row fails, with the import error and the rebuild
  advice, for a Sage build that is installed but cannot import (a build from
  before a torch update, or one missing a part or a dependency), as
  TROUBLESHOOTING entry 89 says. It read such a build as "not installed" and
  OK; only the package itself missing reads that way now, as ComfyUI reads it
  at launch.
- Fix: a verified update that goes back because doctor failed names four more
  rows on its `doctor diagnostics:` lines: `sageattention`, `frontend_skew`,
  `transport_security` and `worker_system_python`. It printed them as `other`,
  which names no cause. Doctor's new `Worker host account` row reads
  `worker_host_account` there ([TROUBLESHOOTING #89](docs/TROUBLESHOOTING.md#89-doctors-sageattention-row-fails-its-kernel-probe-or-counts-fallbacks)).
- Doctor's `sageattention fallbacks` row counts the driver log one line at a
  time, where it read the whole log into memory first.
- Doctor's `actor NCCL backend` row reads unobserved (WARN) when torch does
  not import in doctor's own interpreter, and confirms only the actor start
  setting; it read OK and said local actors import that torch. On a cluster
  each host's env row and `torch version match` show the actors' torch.
- A `/system_stats` reply of an unexpected shape no longer ends `dgxm doctor`
  with a traceback (which a verified update read as a failed doctor step):
  a `system` field doctor cannot read gives an unobserved (WARN) frontend
  row, and any other field of the wrong type reads as absent.
- Doctor's frontend row reads unobserved, naming the pid and port, for a
  ComfyUI that does not answer `/system_stats` within 2 s, where it read "no
  running ComfyUI found" and OK. For a process that gives no reading, only
  one that runs from a ComfyUI checkout counts; another `python main.py
  --port N` program stays out. A reply with ComfyUI's `system` field is read
  wherever the process runs from.
- Removing the config file at uninstall, from the command line or Studio,
  checks just before the removal that the folder still names the file that
  was reviewed, and keeps a file put there since. A check that compared the
  folder with itself, and so could never fail, is gone.
- `dgxm launcher --apply` reports the real error when it cannot create its
  temporary file, such as a full disk, where it reported a missing file, and
  a failed cleanup never hides the first error; its lock and folder close on
  every path.
- `dgxm init` asks again for a host name the config loader refuses (such as
  one with `@`), and checks the whole file with the loader before it writes
  anything: a config that would not load, such as one with an IPv4-mapped
  address, is refused with the loader's reason and leaves an earlier config
  as it was. It published such a file over the earlier one and then ended
  with a traceback.
- `dgxm gate --timeout` takes 1 to 86400 seconds (a day) and `dgxm reap
  --grace` 0 to 86400, as Studio bounds the same fields; anything else, a
  negative, infinite or not-a-number grace included, is refused with a line
  that names the limit. An explicit `--host` for `dgxm gate`, `dgxm top`,
  `dgxm update` and `dgxm diagnostics` must be `HOST:PORT` with the port,
  and only an IPv6 address goes in brackets (`[::1]:8188`); a bare host, a
  user, a path, a query or white space is refused before any request, where
  a bare host went to port 80 in gate and top and to 8188 in diagnostics. The gate's
  wait now runs on the monotonic clock, so a wall clock stepped during the
  wait neither ends nor stretches it, and the gate closes each response it
  reads.
- `dgxm sol-smoke`, and Studio's Sol smoke, import dgx-monarch on each host
  from the source that host's Worker service runs (its release slot, its
  synced copy, or this checkout for a Worker on this machine), chosen by the
  same ownership check `dgxm up` makes. They ran an isolated Python with no
  path to the package, so the smoke failed to import wherever
  `cluster.python` lacked an editable install, and elsewhere imported that
  install rather than the Worker's release. The check, the bind to the real
  folder and the import all run under the host's lifecycle lock, and a link
  a writer outside the lock moves meanwhile refuses the run. A source the
  check refuses stops the smoke with the check's own words, a missing source
  folder with the advice to run `dgxm up`, and a held lock with its cause.
- `dgxm diagnostics` holds each telemetry read to its window over the whole
  exchange, headers included: a server that sent a header byte now and then
  could hold one read for several times its window. The connect shares the
  same window across every address a name resolves to, where each address
  had the whole window.
- Fix: a render that was cancelled, failed or refused, a Fleet wave's included,
  is no longer shown as the last render with all its planned steps. The panel,
  `dgxm top` and Studio keep the last render that finished, and the run summary
  in `dgxm top` reads `stopped render` and `no render running` in place of a
  total. A clock that is set during a render no longer gives a wrong or
  negative render time or step time. A Cancel that arrives while the Workers
  price a dual-model render ends as interrupted, not as a node error about
  changed files ([TUI](docs/TUI.md#what-it-shows)).
- `dgxm top` no longer reads one failed telemetry poll as the end of a live
  render: the run summary keeps the open stage, and the gate stages before
  it, and reads `driver unobserved` until the next good poll; the render box
  reads `driver unobserved` for that poll instead of `idle`. It marked the
  render complete for that poll and then began a new summary without the
  earlier stages. A stage timed from the polls across such a gap, as after a
  driver that died mid-render came back, says how many of its seconds, and
  of the total, no poll observed.
- `dgxm top`'s event row under the rail graphs puts each marker under its own
  tick from the first tick on; until the graph's window filled, markers sat
  at the left while their samples drew at the right. A null or malformed
  `events` field and a panel too narrow for the row no longer turn the rails
  panel into an error line.
- `dgxm top` no longer exits on `s` in a folder it cannot write or on `l`
  with a ledger row whose verdict is null: the save runs on a worker thread
  from a copy of the history and a failure reads `recording not saved` in a
  notice, one save runs at a time, each into a new file it creates (a taken
  name gets `-2` and on), and a missing or null ledger field reads `?`. A paused or replayed
  run summary shows its own view even when the live one failed, a replay
  refuses a row whose `t` is not a number, and the header and event ticker
  skip loop and event entries of another shape. The live view no longer
  copies the whole history at every redraw, and the header reuses one
  console to measure its lines.
- `dgxm top` no longer shows a value where it read none. A rail keeps its rate
  while the driver serves the same reading again, where a busy rail read 0.00
  GB/s on every such poll, and a first, stale or reset reading reads `unknown`.
  GPU memory reads `unknown` when nvidia-smi fails, and the retained pool when
  its scan fails or none has completed, not 0 GiB. Scans that run out of time
  keep the last pool figure for at most 60 s, an unknown pool no longer hides
  the rest of the memory bar, and another account's CUDA process no longer
  stops the pool scan or, where root runs the scan, adds to its figure. The
  header's Worker dots show the driver's own service checks; they read `?` on
  every install. A first-use run that ended before the dashboard opened shows
  its render and total, and a refused or abandoned one reads `no render
  running`, not `running`. Opened during or after a later request, the
  dashboard no longer adds the first render's time to the model load, and a
  later render that no poll saw replaces the run on screen. The time of a
  request that was cancelled before its render no longer counts as the next
  request's. The ticker gives each event one row, so long ones no longer hide
  the newest. Two boxes whose names end alike get different labels, notices
  keep a bracketed file name, `w` says when it cuts the detail, and the driver
  is read past a proxy named in the environment. The step count of a dp>1
  render no longer goes back, in `dgxm top` and in the sidebar
  ([TUI](docs/TUI.md#what-it-shows)).
- Fix: a Studio update reads ComfyUI's queue just before it stops the
  driver service and refuses, leaving ComfyUI running, while a prompt runs or
  waits there or when the queue does not answer; a render sent after the
  review is no longer cut off ([Studio](docs/STUDIO.md)).
- Fix: a Studio update checks its receipt path at review, before it stops
  the driver and in its controller, and refuses a taken or unwritable path
  before any change. A path taken after those checks no longer shows a
  finished update as unknown or leaves ComfyUI stopped: the update reads as
  it ended, and the operation record keeps the receipt and says whether the
  file was written, was not, or cannot be told. The record shows the
  sentence that says where the hosts were left whole, in its own field.
- Fix: a Studio update or review refused because another `dgxm update` holds
  the update lock now reads "refused before any change" in place of
  "unknown, needs reconciliation", and a refused legacy update no longer
  says it never fetched.
- Fix: `dgxm-studio --token-file` no longer replaces, and at exit removes,
  an existing file at that path because it has a token's shape: it replaces
  only a file its state directory records it wrote there, by path and
  content, and at exit removes a file only while it is still the file this
  run wrote and holds its token, so a file another program rewrote in place
  or put there stays. Each replacement or removal first moves the file it
  read aside and checks it there, so a file another program puts at the path
  while the token is written is kept and the start is refused. The record
  keeps up to four earlier paths whose files killed starts left, so a failed
  switch to a new path never strands them. In the state
  directory itself it can name only `owner-token`, so the token can never
  land in `operations.lock` ([Studio](docs/STUDIO.md)).
- Fix: `dgxm studio down` holds the companion's lock while it removes a dead
  token file and sign-in page, so a Studio started at that moment keeps its
  fresh sign-in link. Where that removal, or a start's removal of a killed
  start's files, moved another program's file aside and could not put it
  back, it names the file and where it now is on stderr, as the exit removal
  does. A first Studio start that meets a busy port no longer
  binds its new state directory to the driver address it was given.
- Fix: `dgxm studio up`, `down` and `token --rotate` now take their lock,
  `studio-unit.lock`, in the dgx-monarch folder of the config home the
  Studio unit lives under, where they took it under the state home, so two
  shells with different `XDG_STATE_HOME` values take turns. A lock that
  cannot be taken is a refusal with its cause. `down` and `--rotate` first ask systemd which file it runs
  `dgxm-studio.service` from and refuse, changing nothing, when it is not the
  file dgxm wrote; `--rotate` also refuses a drop-in of this account or a
  pending reload, as `up` does. Those checks, and the unit file write, take a
  directory that is group-writable only through a group of the owner alone,
  as the rest of Studio does ([Studio](docs/STUDIO.md#keep-studio-running)).
- Fix: Studio's driver controls and Studio update now also refuse a driver
  unit that another service's `PartOf=`, `BindsTo=`, `Requires=`,
  `Requisite=`, `Upholds=` or `Conflicts=` names, or whose own `Upholds=`
  names another service, so a stop or restart never carries to a service
  nobody reviewed, and one that a socket, timer or path
  unit triggers or another unit's `OnFailure=` or `OnSuccess=` names, which
  would start it again after a stop. They accept a
  drop-in the distribution ships for every user service and record it with
  the review, accept a driver unit under an absolute `XDG_CONFIG_HOME` the
  Studio process sees, refuse a unit path with `..` parts, and read each
  identity file once through a descriptor that follows no link
  ([Studio](docs/STUDIO.md#start-studio-with-the-driver)).
- Fix: Studio and Studio update count a group-writable file or folder that
  carries a POSIX access list as writable by another account, as the command
  line does: the driver unit and source files, the driver and update
  interpreters (read on the file a venv's `python` link names), the update
  checkout, the Studio unit file, its folder and the folders above it, the
  unit lock and cluster.toml. Remove the list with `setfacl -b`, or the group
  write bit with `chmod g-w`
  ([TROUBLESHOOTING #124](docs/TROUBLESHOOTING.md#124-studio-refuses-a-submission-retry-upload-cancellation-operation-or-update),
  [TROUBLESHOOTING #132](docs/TROUBLESHOOTING.md#132-dgxm-studio-up-refuses-or-the-always-on-studio-does-not-start)).
- Fix: an artifact keeps its place in Studio's history when it is added to or
  removed from a project; that change no longer counts as a new write.
- Fix: a Studio management operation that cannot be scheduled, as when the
  companion is shutting down, reads failed with `dispatch_failed`, where it
  stayed `applying` with nothing running it.
- Fix: a Studio update whose receipt write is interrupted, or fails after the
  receipt was published, records the receipt as unknown, not failed.
- Fix: a Sol install review no longer marks staging made on other machines
  (another host's SSH name or user) as removed after asking only the current
  hosts; it lists that staging as `other_hosts` and leaves it for a review
  that reaches those machines. Staging on the same machines is still removed
  after the interpreter, a Worker address or the host order changed.
- Fix: Studio reads cluster.toml once for its `[studio]` table and its hosts,
  and `dgxm studio tunnel` reads its port once, so a save at that instant can
  no longer mix two versions of the file. The tunnel's last advice line
  names `[::1]` for a Studio that listens there.
- Fix: Studio's driver start, stop and restart, and Studio update, accept the
  driver unit STUDIO.md shows. They refused every unit with "The user service
  manager omitted required identity properties", because systemctl prints no
  line for a unit's empty command lists. A unit systemd shows as failed is
  refused by that name with the commands that clear it, and a driver start,
  stop or restart whose unit check refuses it before it is sent records failed
  with the reason, not unknown. Checked against systemd 255 by reading units; a
  start, stop, restart and update of a live driver unit are **NOT RUN**
  ([TROUBLESHOOTING
  #124](docs/TROUBLESHOOTING.md#124-studio-refuses-a-submission-retry-upload-cancellation-operation-or-update)).
- Fix: `dgxm studio`, `studio open` and `studio token` no longer refuse a
  healthy always-on Studio after the machine was suspended or its clock was set
  forward. They compare its files with the start time systemd recorded, where
  they worked that time out from the clocks. A Python warning no longer costs
  Studio's Doctor or status report. A telemetry recording that ends at its 4
  MiB limit says so. On a driver without the prompt cancel route, cancelling a
  queued job deletes it from the queue as documented, where a 405 answer left
  it to render ([Studio](docs/STUDIO.md#keep-studio-running)).
- Fix: a Studio operation that a check refused before it changed anything, for
  example because the config or the plan changed after the review, a file it
  checks was gone or another `dgxm` command held the config lock, records
  failed with the reason, where it recorded unknown with a code. An outcome
  nobody saw stays unknown and keeps the known cause. Worker, reap and doctor
  repair receipts keep the last 200 lines the command printed, cleaned; they
  kept an exit code only. An uninstall review names the hosts that hold it
  back. A Sol review without idle maintenance is refused before it stages
  packages, and staging of an apply that was refused is removed at the next
  review. Gate reports past 4,096 rows keep the newest and count the rest,
  where they kept the oldest. Guided setup's cluster smoke runs in a process of
  its own: it ran inside the companion, so after one failed attach the check of
  every later setup with verify on ended as unknown, with the config and Worker
  service left in place, until Studio restarted. `dgxm studio up`, `open` and
  `token --rotate` accept a service whose state directory is on a file server
  with a clock behind this host's. Checked with stand-ins on the CPU; a failed
  attach followed by a second setup on two machines, and a start on such a file
  server, are **NOT RUN** ([TROUBLESHOOTING #124](docs/TROUBLESHOOTING.md#124-studio-refuses-a-submission-retry-upload-cancellation-operation-or-update)).
- Fix: a cleaned receipt note shows a path as one `[path redacted]` when a
  folder in it has a hyphen or a part of it reads as a host name. It was cut in
  pieces and read, for example, `[path redacted] redacted]`.
- Fix: a Studio gate operation's `timeout_s` and a reap's `grace_s` are now
  at most 86400 seconds. A management number too large for a float (a 310-digit integer, say) is a
  field refusal (HTTP 400) in place of an HTTP 500. Studio's status report
  now keeps the `fp8_matrix_mult` setting and its source.
- Fix: a memory shortage met by a Worker's check of its own CUDA context after
  a failure no longer marks that Worker poisoned until a Recycle, whether the
  allocator or CUDA reports the shortage; a sticky device fault still does. A
  Worker that fails before setup no longer touches a GPU, and a Worker-assisted
  VAE decode unit declines on a poisoned Worker and checks the context when it
  fails
  ([TROUBLESHOOTING #86](docs/TROUBLESHOOTING.md#86-a-render-error-says-the-fleet-stalled-or-a-worker-refuses-with-a-poisoned-cuda-context)).
- Fix: in a two-model capacity quote, a first model due its one-time reload
  onto slab residency is now charged that reload, so the second model is priced
  against the memory left after it; it was charged nothing and the second model
  was priced against all of memory.
- Fix: with `load_profile` on, a report write that fails, as on a full disk,
  removes the file it created, so failed writes no longer pile short reports
  past the cap of 20.
- Fix: with `compile_dit` on, a DiT block that cannot be wrapped no longer
  leaves the blocks before it compiled under a log that said the model ran
  eager: the Worker unwraps them, and on a fleet every rank runs eager when
  one rank's compile failed, so the boxes never run one model on two paths
  ([TROUBLESHOOTING #14](docs/TROUBLESHOOTING.md#14-first-render-pauses-9-s-with-compile_dit-on)).
- Fix: a Worker's status, file identity and capacity answers now do their
  slow reads (checkpoint headers, the family memo, `nvidia-smi`) on a thread
  of their own, so a cancel, the lease heartbeat and the latent handoff
  acknowledgement no longer wait behind them, as they could for seconds on
  slow storage or a slow `nvidia-smi`. A read stuck on dead storage holds only
  that thread: the first answer behind it comes back unknown after a stated
  limit and every later one at once until the read returns, a capacity quote
  that cannot answer refuses the render class C as a rank that does not answer
  in time does, and the Worker's exit never waits on the stuck read
  ([TROUBLESHOOTING #58](docs/TROUBLESHOOTING.md#58-worker-status-poll-timed-out-while-a-render-is-in-flight)).
  A custom node pack that fails to import gets a hint that names its cause: a
  circular import, a module of another version or a native library that
  failed to load, where it read as a missing dependency every time.
- Fix: a status reply taken while a Worker drops a model, or after a drop that
  failed part-way, keeps its memory block; it carried a memory error in its
  place. The status figure `lora_backup_gib` now counts a quantized weight's
  backup at its stored size, as ComfyUI counts it; it read the dequantized
  size, twice the bytes for an FP8 model.
- Fix: the `int8_gemm=triton` option now attaches to a comfy-kitchen
  installed in editable mode, found the way Python's own import finds it; it
  looked only on the import path, so such an install kept ComfyUI's kernel, and
  a second copy on the path was hooked in its place.
- Fix: a Worker's fabric repair reads `NCCL_SOCKET_IFNAME` as NCCL does, as a
  list of name prefixes with `=` for exact names and `^` to exclude, and
  leaves a selector that selects an interface that is up as written; it read
  the whole value as one device name and rewrote valid selectors such as
  `=eth7` or `eth` to the first RDMA rail
  ([CLUSTER](docs/CLUSTER.md#fabric-profiles)). `dgxm doctor` reads the
  selector by the same rules on each Worker host, where it read a valid
  selector as an absent interface.
- Fix: a status poll that lands inside a Worker's healthy setup or teardown
  now reads `setup_in_progress: true`, not a failed setup cleanup, so the
  panel and `dgxm status` read the Worker as unknown, not blocked, for the
  seconds a setup takes ([TUI](docs/TUI.md)).
- Fix: a second Worker setup in one actor process now puts back the fabric
  variables the first one wrote before it writes its own, so a variable only
  the earlier profile named no longer lives on.
- Fix: cluster config checks. `dgxm setup` refuses an IPv4-mapped client or
  worker address, as the loader already did, so it never writes a
  `cluster.toml` its own loader refuses. Two `[[hosts]]` entries with one
  fabric IP or one ssh name are refused with both names. A `[fabric.*]`
  override that writes a file or runs a program (`UCX_STATS_DEST`,
  `UCX_MEMTRACK_DEST`, any `*_COMMAND`) is refused like the `*_FILE` keys, and
  so is a `nan` or `inf` value. A `[studio] driver` on port 0 is refused.
- Fix: in local mode, a selected `cluster.toml` that exists but cannot be read
  is now an error that names the file, as in cluster mode; it was read as
  default settings.
- Fix: what the driver remembers of its own configuration. A local fleet that a
  Reset, a Clear VRAM node or a lost Worker retired now starts again on the
  `config_path` the Init node names; it took the `[worker_args]` and
  `[monarch]` tables of the file the default search finds, or none. One failed
  name lookup no longer makes the driver count its own box as remote, which
  skips the checkpoint weights in the capacity checks and the MiniMax H3
  activation check, until ComfyUI restarts; it asks again after 60 seconds,
  without holding the render for a slow resolver. A cluster.toml that is not
  UTF-8, or that the account cannot read, stops a mesh build, and any `dgxm`
  command that needs the file, with an error that names it; `dgxm` printed a
  traceback. Removing or changing `[monarch.diagnostics] otlp_endpoint` while
  ComfyUI runs now asks for a ComfyUI restart, not for a variable to be unset
  that only dgx-monarch had set.
- Fix: a checkpoint replaced while a Worker loads it, or in the moment after,
  no longer inherits the old file's model family in the family memo, which
  chooses the residency of its next load; the memo files a family only under
  the file identity the load read.
- Fix: a custom node pack that imports one of ComfyUI's own extra nodes at
  import time, as rgthree-comfy does, now loads in the Workers as it does in
  ComfyUI; it failed there with a circular import inside ComfyUI's
  `comfy_extras`. Workers load ComfyUI's extras with ComfyUI's own loader before
  their packs, as ComfyUI does, about 1.7 s once per Worker process on a Spark
  when a pack is there to load
  ([TROUBLESHOOTING #11](docs/TROUBLESHOOTING.md#11-custom-sampler-renders-as-euler--sampler--is-not-registered-on-this-worker)).
- Fix: a Worker now also searches the extra model folders of its host's
  ComfyUI. When it starts it reads `extra_model_paths.yaml` in the ComfyUI
  folder, with ComfyUI's own reader, and adds the model folders under `output`;
  before, a model or a custom node pack in such a folder was in the driver's
  list and missing on every Worker. A file that cannot be read stops the
  Worker, and the message gives its path and the reason. A missing model names
  the folders searched. A pack that imports one of ComfyUI's inner modules by
  its bare name, such as `import model_management`, loads in a Worker too, and
  a failed import says when the pack has a `prestartup_script.py`, which a
  Worker does not run. Under comfy-managed residency a Worker now ends each
  sample with ComfyUI's own end-of-node clean-up, so no allocation graph
  outlives the render. When the Init node's `uma_reserve_gb` is set back to 0
  and `cluster.toml` names none under `[worker_args]`, a live Worker's reserve
  goes back to 0; before, it kept the last value until the mesh was set up
  again. The memory figures count the slabs of both models of a dual-model
  render. A load error from the checked file reader names the user's own file,
  not `weights.safetensors`, a model that is read again says why in the log,
  and a family memo that is not text is rebuilt with a warning instead of
  failing the load. No render has measured these on hardware yet
  ([TROUBLESHOOTING #158](docs/TROUBLESHOOTING.md#158-was-not-found-here-for-a-model-the-driver-lists-or-a-worker-that-cannot-read-extra_model_pathsyaml)).
- Fix: a Worker whose ComfyUI start-up stopped part-way, as when a custom node
  pack exits the interpreter at import, now refuses its next setup and names
  the stage, where it reported success without its later custom node packs.
- Fix: on a fleet larger than the pair, the backup agreement's room refusal
  now names the six tightest other ranks by figure and counts the rest, where
  a fleet of 32 or more ranks got a formatting error in place of the refusal,
  and every rank the config allows keeps its own number in the agreement,
  where rank 64 read as rank 0.
- Fix: the capacity quote credits dropping a resident model with what its load
  held, read at that load; a larger file put under the same name afterwards
  inflated the credit and could admit a load the memory would not hold.
- Fix: a Worker that makes room for its GPU context now also weighs a cgroup
  memory limit on its unit or above it: the step counts as available no more
  than the least room it reads under a `MemoryMax=` or `MemoryHigh=` an
  operator added; it read only the host's available memory. This holds under
  cgroup v1 and on a hybrid host as under v2. The reading is one sample, not a
  reservation, so another process can use that room before the step writes. A
  limit the Worker cannot read, a limit or usage file that holds no byte count,
  or a set limit with no usage file beside it leaves no room, so the step
  writes nothing and logs a WARNING naming the file; before, it read as no
  limit.
- Fix: a Worker that fails inside ComfyUI's sampling preparation now still
  crosses the exchange its peers wait in, so the healthy Worker refuses at once
  naming a peer's failure, where it waited for supervision or the 600 s stall
  limit
  ([TROUBLESHOOTING #86](docs/TROUBLESHOOTING.md#86-a-render-error-says-the-fleet-stalled-or-a-worker-refuses-with-a-poisoned-cuda-context)).
  Under FSDP, which takes no readiness exchange, a Worker that fails or refuses
  before its first exchange of the render votes the same way in the first
  exchange its peer reaches, so two Workers that both fail early each answer.
- Fix: a sharded render on a Worker whose Python lacks `sageattention` now
  refuses on every rank before any exchange, once the loaded model says the
  Sage kernel runs, where that Worker failed at its first attention call and
  the other waited up to the stall limit; the refusal names the install, then
  Reset attached mesh or a ComfyUI restart, because a running Worker keeps the
  answer it read first; a model whose head dimension Sage cannot carry
  (Ideogram4) still runs on TORCH_FLASH; and an attention
  kernel that fails to build for one render refuses, where the Worker kept its
  previous kernel and could render under another kernel's record
  ([TROUBLESHOOTING #89](docs/TROUBLESHOOTING.md#89-doctors-sageattention-row-fails-its-kernel-probe-or-counts-fallbacks)).
- Fix: the refusal for a missing sol-attn package now says to click Reset
  attached mesh in the DGX Monarch panel or restart ComfyUI after the install.
  The driver reads that answer from the Workers' last setup, so an install
  alone brought the same refusal back ([TROUBLESHOOTING #84](docs/TROUBLESHOOTING.md#84-a-sol-attn-render-refuses-with-a-waiver-card-or-stalls-on-its-first-call)).
  A refusal that lists attention kernels to pick no longer offers the one it
  refuses, nor a Sage kernel whose package is missing.
- Fix: a LoRA bake on FSDP shards finds a key ComfyUI renames at load only
  under the prefix ComfyUI's own load reads, so a checkpoint that holds a
  tensor under two prefixes can no longer bind the one the model was not
  loaded from.
- Fix: an interrupt stops every Worker of a render at the same step. The
  Workers see the cancel at different moments, and one could stop a step
  before its peer, which then waited inside its next exchange until the fleet
  was recycled. On a fleet locked step for step (FSDP, sequence or cfg
  parallelism) the Workers now cross the cancel at each step boundary, beside
  data parallelism within each data-parallel group, and a Worker cancelled
  before sampling passes the cancel to its peers in the first exchange they
  reach. When every Worker confirms the cancel, the fleet and its loaded models
  stay for the next render; a Fleet run, or a cancel that any Worker did not
  confirm, still recycles.
- Fix: the driver no longer refuses a render for an attention kernel that a
  LoRA names in a key ComfyUI skips: one that does not start with
  `diffusion_model.`, or, in the BFL, MOSS-Image and USO control LoRA formats,
  one that does. The render ended before the load with a waiver card, or with
  none for spark, although no pinned kernel would have run. The refusal for a
  kernel that does run now says what the waiver covers: the checkpoint with its
  LoRA stack, the topology and world, and exactly those kernels with their
  parameters ([TROUBLESHOOTING #117](docs/TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel)).
  `dgxm diagnostics` and Studio's capture no longer drop the phases of a Worker
  whose clock is behind while calling the capture complete, nor add old ones
  from a Worker whose clock is ahead, and an `--output` path may contain `..`,
  which was refused as a symbolic link
  ([CLUSTER.md](docs/CLUSTER.md#monarchdiagnostics)).
- Fix: a Cancel while a dual-model render bakes its LoRAs into the loaded
  weights no longer breaks the next render. The Worker kept the half baked
  model, blocked its slot and still answered a clean cancel, so the next render
  failed with "a previous unload failed" though no unload had been tried. The
  Worker now drops that model, and the next render loads it again. The same
  holds when a cancel or a changed file stops a load or a LoRA swap in its last
  checks. A cancel that leaves the Worker unable to load recycles the fleet
  instead of counting as clean ([TROUBLESHOOTING #22](docs/TROUBLESHOOTING.md#22-a-previous-model-load-could-not-be-cleaned-up--model-reuse-is-blocked)).
- Fix: a slab arena's memory descriptor closes on exec, so a process a Worker
  starts never inherits it, and a stock-load refusal on a discrete GPU no
  longer suggests slab_weights=on, which cannot turn slab residency on there.
- Fix: a Studio job that already ended keeps its state when the driver's
  history or a cancel's outcome says otherwise, and now records the driver's
  status and the cancel's outcome beside it once, where it dropped both and
  scanned the job's outputs again every cycle. A queue reply without both of
  its lists counts as no snapshot, so it can no longer settle a job that
  then completes as cancelled for good, and a queue row with an empty prompt
  id no longer makes a new job every cycle ([Studio](docs/STUDIO.md)).
- Fix: one 404 from ComfyUI's prompt cancel route no longer refuses
  cancelling running jobs until Studio restarts: Studio asks again after a
  minute. Studio's start no longer loads every stored job and operation to
  find the few that were in flight, and the observer's retry pause can no
  longer fail in its own calculation after a long run of faults.
- Change: on a ComfyUI without the prompt cancel route, a cancel falls back to
  queue deletion, which never says whether it removed anything. Studio now
  shows that job as unknown until the driver holds the prompt in neither its
  queue nor its history, and then as lost, a new settled state that can be
  retried. It used to settle such a job as cancelled, though a driver restart
  could have dropped the prompt with nothing cancelled. Jobs already settled
  cancelled keep that state.
- Fix: Studio's file route refuses HEAD (405). It sent the file's body after a
  HEAD's headers, which a client then read as its next response.
- Fix: Studio reads media from the driver on a connection pool of its own, at
  most 8 at once, and answers `media_busy` (503) past that. A browser that
  stopped reading a video held a connection from the pool Studio reads the
  queue on, and enough of them made those reads fail.
- Fix: `studio.driver_service` and Studio's driver service control refuse
  only the Worker unit the product installs, `dgxm-worker.service`; a unit
  name of your own with "worker" in it is accepted.
- Fix: Studio takes a ComfyUI driver whose paths or arguments hold the word
  "worker", such as a home folder or an output directory of that name; it
  refused it as a Worker. Only the Worker service's own command
  (`-m dgx_monarch.cli.worker_loop`) is refused now, in every form.
- Fix: Studio's diagnostics capture follows the command line's rule for its
  last seconds: a fetch the time left cannot hold is not started, so a healthy
  capture no longer reads partial and its operation unknown. The capture file
  is written off the event loop, so Studio keeps answering while it is.
- Fix: `dgxm studio tunnel` reads a sign-in page that names port 0 as no live
  Studio, as it does a page of any other shape, since no companion binds 0.
- Fix: Studio reads its workflow catalog once at start, as it does its page,
  so a Studio left open across an update no longer hands the new release's
  templates to the old page.
- Fix: Studio checks a runtime event page whole before it stores any of it,
  and stores its events, gap and cursor together; a page refused part way
  stored its first events, and a corrected replay of them was then refused
  as a conflict.
- Fix: Studio streams a large output to a browser on a slow link to its end;
  a 20 second limit on the whole transfer cut it, and now only a driver that
  stops sending for 20 seconds ends it. With ComfyUI down, the file and
  thumbnail routes answer 503 with the driver's state in place of HTTP 500.
- Fix: Studio's Queue no longer offers Retry on a failed or cancelled job
  that another ComfyUI client queued, which the companion always refused; the
  row says to reuse and review its workflow instead.
- Fix: Studio's page waits for the review of an operation or a grid as long as
  it takes. It gave up after 20 seconds, so a review that took longer, such as
  a setup with a large model file, a first Sol install or a large grid, never
  reached the page and could not be applied from it. Every other request,
  submitting a grid and retrying its cells included, keeps the limit and ends
  with a plain sentence
  ([Studio](docs/STUDIO.md#state-reconciliation-and-limits)).
- Fix: the list of missing references no longer blocks a library import. After
  2,000 of them Studio refused every library whose outputs are missing on this
  host. The oldest entries now make room, and the review says how many. Import
  receipts still have a limit of 2,000 or 16 MiB
  ([Studio](docs/STUDIO.md#state-reconciliation-and-limits), [TROUBLESHOOTING #124](docs/TROUBLESHOOTING.md#124-studio-refuses-a-submission-retry-upload-cancellation-operation-or-update)).
- Fix: a Studio job that failed after the driver's clock was set back shows its
  error. The event that carried it was dropped as an old one.
- Fix: Studio reads the newest jobs and outputs for the page from an index. It
  read and sorted every stored one for each refresh, so the page slowed down as
  the history grew. The first start on an older state directory builds the
  index.
- Fix: `scripts/comfy-driver.sh --log` refuses a log path that is a symlink to
  nothing, which it accepted and then created the file the link pointed at.
  The log writer ignores INT, QUIT and HUP so it can keep copying shutdown
  lines while the log and original stdout remain writable. An IPv6 `--listen` address
  is printed in brackets. The launcher reads every line of the legacy
  `EXTRA_ARGS` input where only the first counted, and a
  carriage return in it is refused.
- Fix: `scripts/setup_env.sh` requests torch 2.15.0 from the cu132 index
  instead of 2.12.0. A different local build of 2.15.0 can satisfy pip.
  The helper does not verify the CUDA build. With `--comfy`, a broken
  installed torchaudio can still stop setup even if ComfyUI no longer
  requires it. When the helper replaces torch, it reports torchvision
  and torchaudio requirements that conflict with the installed version
  and any sageattention module it finds. It offers advice after the torch
  step, then checks the environment again at exit and prints updated
  advice on stderr. The torch notes name their box. The torch step
  upgrades no companion; with `--comfy`, the ComfyUI requirements step may
  still replace a torchvision pinned to the old torch, and the last note
  never says to remove a torchaudio the same run copied from the donor and
  saw import. The helper recommends a compatible torchvision build even
  after a torch downgrade. It suggests pip removal only if pip manages
  the installation and has a complete `RECORD`. Neither an import nor a
  requirement proves which torch was used at build time. The helper
  checks the installed torch distribution against complete
  version requirements, skipping markers, direct references and malformed
  lines. If a usable parser or matching torch metadata is missing, the
  note says the check did not run.
  It removes its constraint folder when an install fails. Where
  it cannot remove the folder, it goes on, names the folder and its box in
  one line after the note, and keeps the exit status the run had. It
  handles home paths containing `=`. The donor fallback checks for links
  and overlapping package paths before replacing torchaudio and its
  metadata. It leaves other wheel payloads alone and omits their entries
  from the copied `RECORD`. It accepts a donor without a package record
  but requires a regular `torchaudio/__init__.py`. A namespace alone
  fails the local import check. The helper judges an IPv4-mapped
  `DGXM_SIBLING` by the IPv4 address inside it.
- Fix: the read-only process inspector (`tools/process_inspection.py --serve`)
  keeps serving on a host whose `/usr/bin/python3` is 3.9. It ended with a
  timeout traceback a quarter second after it said it was ready.
- Fix: `tools/collect_network_state.py --sudo` reports whether a timed-out
  command ended, was killed or refused the signal. In the first two cases
  it tries to restore the saved terminal settings. For the privileged
  read, `killed` means the child exited on `SIGKILL`.
- Fix: `tools/collect_network_state.py --output-dir` accepts the directory it
  makes below a parent with the set-group-ID bit, as group-shared folders have.
  It refused its own private directory there and left it behind empty.
- Fix: `tools/collect_network_state.py` starts on Python 3.9 and 3.10. It ended
  with an ImportError there.
- A guided render's spend marks, and the loader's record of the checkpoint it
  priced, are keyed by the task id ComfyUI's queue gives each run. Where the
  driver cannot read that id, nothing matches and every spend is priced live,
  where the key fell back to the queue item's number, which is the client's
  priority, so a client that sent one prompt id twice at one priority could
  carry one run's marks to the next. The comfy seam canary now pins the task
  id.
- With native latent return on, the driver checks each RDMA descriptor before
  any read: every part must name an integer offset and byte count, the parts
  must tile the tensor in order with no gap or overlap, and each part's buffer
  must report exactly its byte count. A descriptor that fails reads nothing
  and settles its buffers as any other refusal before a read, where a lone
  part without a byte count, or a buffer shorter than its part, could leave
  the end of the latent unwritten.
- Changing checkpoints after capacity rescue restores the original slab
  setting, including a setting inherited from the cluster. An aborted Gate
  check no longer saves the temporary override as the graph's request.
- A consent memo whose bytes are not a memo no longer blocks every grant,
  revoke and toggle until someone deletes it by hand. The next one keeps the
  old bytes as `consent_memo.json.corrupt-<n>`, logs at ERROR that every
  earlier grant is gone, and starts an empty memo; until then the memo holds
  no grant and `GET /dgxm/consents` reports it under `memo_problem`. A memo
  the OS will not let the driver read still refuses, and the refusal now
  names the file and the step that clears it
  ([TROUBLESHOOTING #157](docs/TROUBLESHOOTING.md#157-a-consent-click-says-the-consent-memo-could-not-be-read-or-every-consent-is-gone)).
- An identity-gate FAIL that cannot read the consent memo logs an ERROR
  naming the checkpoint, where it revoked nothing without a word, and its
  revoke of every class C consent for the checkpoint is one memo write. The
  quarantine refuses the checkpoint either way.
- A repeated consent request with no identifiable prompt now stays for a
  person to answer. A stale automatic dismissal reports a conflict if the
  prompt changed before removal.
- Clear and retry checks the current prompt and fleet again before acting.
- A pending consent card carries the id of the prompt that raised it, as
  `prompt_id` on each row of `GET /dgxm/consents`, where the driver can tell
  which prompt that was: ComfyUI's execution context names it, and without
  one the driver takes the queue's running prompt only when exactly one
  prompt is running. A question raised again by a later prompt names the
  later prompt. `POST /dgxm/consent` takes an optional `prompt_id` on accept
  and dismiss: when it names a prompt other than the one that holds the
  card, the driver answers 409 and the card stays for that prompt, so an
  automatic client never answers a card another prompt has taken over. A
  card that names no prompt answers such a request 409 too, saying the card
  names none, and stays for the panel. The panel and Studio name no prompt
  and work as before.
- Clear VRAM (DGX Monarch) at `recycle` no longer starts a Worker fleet only to
  stop it. When every fleet of this ComfyUI session has a confirmed stop, the
  node passes its latent on at once. A live fleet is still stopped first, and a
  stop that timed out or a failed bring-up still withholds the latent while it
  is unresolved.
- Basic Scheduler (DGX Monarch) attaches again by itself after every Worker loop
  restarted, as the UNET Loader's eager load does. It refused on every queue
  while ComfyUI kept the loader's output
  ([TROUBLESHOOTING #2](docs/TROUBLESHOOTING.md#2-every-attach-times-out-after-one-failed-attach)).
- Refusals about comfy-managed residency now say how to leave it wherever it
  was turned on: turn the Init node's `comfy_managed` widget off, remove
  `comfy_managed` from `cluster.toml` if it is there, and reset the attached
  mesh. Several named the widget alone, which changes nothing when the file
  sets the key, and
  asked for `dgxm restart` where the reset is enough. Worker status no longer
  calls a comfy-managed model fully loaded: `full_load`,
  `model_loaded_weight_gib` and the LoRA backup figures are null there, since
  ComfyUI's dynamic loader does not report them, and the partial-load guard's
  journal line says so. The capacity refusals of an FSDP load, of a LoRA
  stack's read and of a comfy-managed load now say what would fit, in figures,
  on the fleet card and on one box, and so does the last stock check before a
  load. The comfy-managed one offers slab residency only where one copy of the
  file fits over the 5 GiB host floor; a larger `uma_reserve_gb` can still
  refuse it. No price and no limit changed ([TROUBLESHOOTING #62](docs/TROUBLESHOOTING.md#62-comfy-managed-residency-what-the-comfy_managed-widget-does-and-everything-it-refuses),
  [#93](docs/TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)).

### Development

- The test battery keeps off the machine's own Worker. It runs with a
  private `HOME` of its own (with links to `~/ComfyUI` and `~/monarch-env`),
  service manager tools meet a stand-in that fails the test, and a write by
  the test process under the operator's `~/.local/state/dgx-monarch`,
  `~/.config/systemd/user`, `~/.config/dgx-monarch` or
  `~/.local/share/dgx-monarch` is refused and fails the test by name, as does
  a real actor ledger naming the test process or one of its children; other
  changes there during a run are listed once at its end. A test had left the
  actor ledger tracker running, which rewrote the real ledger with the test
  process as the loop until the run ended, and every attach on the real pair
  refused meanwhile; four Doctor repair tests left a lock file in the real
  config lock folder on every run.
- Tests whose ranks bind a port picked earlier start them again on a new port
  when another process took it first, instead of failing on EADDRINUSE.
- Two real-ComfyUI test files, the auto latent ratio and MOSS-Image support,
  now also remove ComfyUI's top-level `node_helpers` module when they hand
  ComfyUI's modules back. Since ComfyUI `7ab6aa1b`, `comfy.supported_models`
  reaches it through `comfy.hooks`, and their teardown check failed on it.
- CONTRIBUTING.md says what a report from a cluster larger than two Sparks
  must carry (the versions, the graph's shape, the driver's topology line and
  refusal, the latent's sha256 on that layout and on a validated one for the
  same graph and seed, the rank identity line, and a second shape that needs a
  pad row), and what the project does with it: a fix where a reading of the
  code finds the fault, held by CPU tests, an `auto` change only for a layout
  exact by construction with two
  independent reports of an identical latent, speed recorded as reported, and
  never a default that changes the arithmetic on reports alone. A second issue
  form asks for exactly that. The MiniMax H3 fold at four Sparks does not meet
  that bar, one identical latent and one set of passing one-step checks, and
  stands as an exception the maintainer allowed. Reports name nobody; a person
  is named only to credit an enhancement in the code. The identity gate's
  first-use check compares renders on the reader's own mesh and layout only,
  so a report's two hashes are the only test of a layout against a validated
  one.
- `scripts/test_cpu.sh` runs the gate checks CI runs beside the suite before
  it: the protected test inventory first, then the refusal ledger, the TRUST
  citations, the leak check, ruff, mypy, compileall, the generator and artifact
  checks, CI's source archive census on a copy of the tracked files, and the
  shell and browser-asset checks. A local green run now covers every CI gate
  except the CI-only steps `tests/test_cpu_gates.py` names, where before the
  gates surfaced only after a push; CI's tools can still be other versions
  than yours. A gate is skipped and named when CairoSVG, the build module, a
  Git checkout, shellcheck or node is missing, `DGXM_SKIP_GATES=1` skips them
  all, and `tests/test_cpu_gates.py` holds every CI step to a local gate or a
  named CI-only reason. No gate writes a tracked file: the refusal ledger tool
  gains a check mode, `python tests/test_refusal_classes.py --check`, which
  compares in memory and prints any difference, and CI's step runs the same
  command where it used to rewrite the ledger and put it back.
- The sweep runner ends the session when a waived retry's queue will not
  clear, as it already did after every other leg, and when the cache reset
  before a waived, resident or probe leg leaves the queue busy or gets no
  answer. The next leg or the next cell's reset no longer queues behind work
  that may still be running, and such a record re-runs on resume
  ([SWEEP](docs/SWEEP.md#5-reading-results)).
- A session-close recycle that does not answer `ok` makes the sweep runner
  exit non-zero, and `run_summary_<session>.json` names its answer under
  `close_recycle`. The cell records stand. A recycle whose response cannot be
  read, a body that is not JSON or one cut short, is such an answer at session
  open, at close and at every reset, instead of ending the runner without a
  summary ([SWEEP](docs/SWEEP.md#4-running-a-scoped-sweep)).
- The sweep's audio compare reads every audio file of both legs and keeps each
  file's sample rate, channel count and length. Legs that differ in file
  count, rate, channels or length read CHECK instead of correlating what they
  share, and so does a file soundfile cannot decode, which used to end the
  session. The report lists audio results in a section of their own, and
  envelope correlation, which no calibrated threshold backs, changes no
  verdict ([SWEEP](docs/SWEEP.md#5-reading-results)).
- The comfy canary's MageFlow two-rank test stops at once when one rank fails,
  reports that rank's error and leaves no rank thread behind. The cond-batch
  agreement test kills and reaps every child process it started when a rank
  fails or times out. The Boogu key-order test reports a refusing rank's own
  error, not the broken barrier its peer was left with. The dual-model cfg
  test now hands its gather a non-contiguous view, so it fails if the
  production conversion goes.
- Fix: one red check in the comfy canary no longer hides the checks after
  it. Every check after Install now runs once Install has passed, and the
  job still ends red when any of them failed; the seam script runs every
  seam and ends naming each broken one. Until now the first failure stopped
  the run, so a broken seam on the release entry left about fifty checks
  unrun against ComfyUI 0.47.0 (2026-12-01).
- Fix: the Boogu two-rank exactness test and the Ideogram 4 stock equivalence
  tests no longer fail on a healthy tree on a runner whose GEMM for each batch
  item rounds apart from its GEMM over every row. Two of the tests' stand-ins
  for the ranks' exchange handed a rank its attention rows as a slice of the
  whole axis, a view the real exchange never hands: yunchang returns a tensor
  of its own. At batch 2 torch ran that view through another GEMM than
  stock's dense rows, and the Boogu test went red on some x86 runners. Those
  two now hand back dense rows, as does a third in the Chroma pad test that
  made the same slice and failed no test, and a test holds all three to the
  layout yunchang's own function returns. The tests also log the layout of
  every Linear GEMM both forwards run and replay each Linear at stock's
  layout and at the rank's, which the views ComfyUI's own Boogu block makes
  on both sides call for, and hold the comparisons behind a Linear to float
  rounding only on a host where those bits differ, naming the Linear and both
  layouts; on any other host every comparison still holds its own bound. The
  Ideogram 4 tests skipped on a host that rounds with the row count and now
  run there, a masked prompt's latent within 1e-5. Their toy model's weights
  are now frozen, as ComfyUI freezes every diffusion model's, and the probe
  refuses a model left unfrozen, because torch picks a Linear's GEMM by
  whether its weight requires grad as well as by its input's layout
  ([ADAPTERS](docs/ADAPTERS.md)).
- Fix: the sweep runner reads a driver answer that urllib cannot parse, such
  as a body cut short or a malformed status line, as a transport error at
  every call, so it ends the session with its summary instead of a traceback
  ([SWEEP](docs/SWEEP.md)).
- Fix: the sweep tools keep what a session measured. A damaged gate ledger row
  costs only itself, not the cell's record and the session. A cell whose
  reference could not be read runs again once it can. A cell that runs again
  starts new memory files and keeps the earlier ones. Ctrl-C or a plain `kill`
  cancels the leg's own prompt, recycles the fleet, writes the summary and
  exits 130; where another client's work is queued, it leaves the fleet to that
  work and exits 3. The driver is asked directly, past any proxy the shell
  names, and a driver without the pack's nodes no longer stops the converter.
  `memsample` passes over damaged rows and exits 1 when it cannot write its
  file. `benchmark/run_matrix.py` names the layout a four-Spark render really
  ran, and refuses an output path it cannot write before the first render. The
  campaign export accepts a leg whose memory sampler failed
  ([SWEEP](docs/SWEEP.md#4-running-a-scoped-sweep)).
- Fix: one read of ComfyUI's queue that broke off no longer counts as an empty
  queue in the sweep. The runner replaced the fleet under another client's
  queued work then; it now reads once more after two seconds.
- Fix: the sweep no longer replaces the fleet under another client's queued
  work. A session that finished its cells, or ended on a rejected template,
  recycled the fleet without asking, and so did the replacements at session
  open and between cells. Those two now wait up to five minutes for that work,
  and a session that meets it leaves the fleet to it and exits 3. A LoRA whose
  `comfy_attention` key names no module path ComfyUI resolves pins nothing and
  no longer costs its template the lora-on cells
  ([SWEEP](docs/SWEEP.md#6-rig-rules)).
- The documents name every placeholder in code marks. Outside them GitHub drops
  `<name>` as an unknown tag and leaves a hole in the sentence;
  `tests/test_public_docs.py` looks for one that is not in them.
- Fix: the sweep's audio note says when the samples differ, and the
  bit-identical bar says it holds the frames only
  ([SWEEP](docs/SWEEP.md#5-reading-results)).
- Fix: `benchmark/run_matrix.py` loads a case's `loras` through the LoRA
  loader in order and lists them under `loras_applied`, where before it
  rendered the base model and recorded the stack, and it passes every
  DGXMonarchInit widget a case sets, such as `attention` or `compile_dit`,
  checked against the widget. Before the first case renders it checks every
  case: a key it does not know, a case name that is not one file name (the
  latent sidecar used it as a path), or a bad value for the sampling route,
  an Init widget, the LoRA stack, the SD3 shift or the Skip Layer Guidance
  widgets stops the matrix. `vae` is kept for the reader and changes nothing
  measured. A key the case's route does not read (cfg, scheduler and the
  negative on the flux2 route, guidance on the ksampler route) stays in the
  row and is named under `settings_not_applied`, since one `[defaults]`
  block can serve both routes.
- Fix: the sweep's matrix step raises the node pack's loggers to WARNING
  only while it runs and then puts each level back, where it left them
  raised for the rest of any process that called it, a test session
  included. The test suite now fails, by name, any test that leaves the root
  logger, a `dgx_monarch` logger or `logging.disable` changed, and restores
  them ([CONTRIBUTING](CONTRIBUTING.md#test-and-citation-maintenance)).
- Fix: the sweep touches only its own work on a shared driver. A drain after
  a timeout deletes and interrupts the sweep's prompt by its id instead of
  wiping the whole queue, and names other work still queued at its bound,
  which ends the session with no restart asked for; the cache reset before a
  leg and the transport probe at session open name such work the same way.
  Such a session skips the close recycle, which would take the fleet from
  that work, and writes `other_work` in its
  summary, not `wedged`, and exits 3, not 1, even after a template was
  rejected earlier in the session. The consent grant and dismissal read only
  cards for a checkpoint the cell loads, by its whole name below the model
  folder: the same file name in another folder does not match, and a card
  naming only the file name of a checkpoint in a folder is not taken
  ([SWEEP](docs/SWEEP.md#4-running-a-scoped-sweep)).
- Fix: a sweep cell is scored only against the reference files its
  reference's record names. Each rendered leg records the name, size and
  SHA-256 of every file it saved; files another wave or a later run replaced
  in ComfyUI's shared output folder, a reference leg that did not render, or
  a record from before the digests read CHECK and name the reference to
  re-render. A reference of the same session whose record cannot vouch for
  its files is rendered again before the selected cell that reads it, so
  that cell scores in the same session. A selected reference runs before the
  selected cell that reads it ([SWEEP](docs/SWEEP.md#5-reading-results)).
- Fix: an FSDP sweep cell keeps its verdict past its resident twin only when
  the twin met a capacity wall. A twin that refuses class K again after the
  cell's waiver reads CHECK, since nothing was compared; any other answer of
  the twin is a finding. A
  twin, warm, probe or waived leg that crashed, timed out or lost its poll
  leaves the record unsettled, so a resume runs it again once; at the second
  such attempt in a row, whichever leg failed, the record settles as a
  finding naming the legs and the count, where a warm, probe or waived leg
  used to settle at the first and a twin could re-run on every resume. A
  record a wedged driver wrote still always re-runs, and so does the cell's
  own timeout or crash. `--skip-crashed-references` lets a twin's
  deterministic crash stand when the twin is the only unanswered leg
  ([SWEEP](docs/SWEEP.md#4-running-a-scoped-sweep)).
- Fix: sweep records reach the disk whole, through a hidden sibling and one
  rename. A record that does not read no longer stops the resume or the
  report: the resume keeps it as `<id>.json.unreadable<N>` and runs the cell
  again, and the report lists it. The sweep's waits run on the monotonic
  clock, and a memory sampler that will not stop is reported without an
  error that ended the session.
- Fix: both sweep report files and `cells_counts.md` redact this box's host
  name, the driver's and the sibling's hosts in any case, the driver each
  record names and any private IPv4 or IPv6 address (IPv6 in either case),
  and neither report file is written if a private value survives in either.
  The JSON summary carried the driver address unchecked
  ([SWEEP](docs/SWEEP.md#5-reading-results)).
- Fix: the sweep converter reads an edge through a Reroute or a bypassed
  node from the node behind it, as Studio does, folds a PrimitiveNode's value
  into the widget it feeds, and names a muted source, an ambiguous bypass or
  a PrimitiveNode it cannot fold. A template that fails to convert or left its folder
  leaves no graph behind, `matrix --convert` derives no cells after a
  failure, and a run whose cells name a graph that is gone stops before it
  touches the fleet. Media annotated `[output]` or `[temp]` is looked up in that
  folder, palette frames and 16-bit gray frames are scored by what they
  show, a 16-bit colour PNG, which Pillow reads at 8 bits, is not scored and
  reads CHECK instead of matching a frame that differs from it, and the
  media generator renames each file only once it is whole
  ([SWEEP](docs/SWEEP.md#3-adding-a-template)).
- Fix: the native-return timing summary refuses a report short of its own
  plan, and the Chroma numerics probe copies only the layers `--layers`
  keeps.
- The three campaign pages count records whose resident comparison was
  skipped in a column of their own, which no count showed before, with a
  dated correction on each (3, 5 and 3 primary records); no record or
  verdict changed. `tools/campaign_stats.py` reads cell records through the
  sweep's own reader, so a record cut short is named and left out of an
  export instead of stopping it. The Chroma pad matrix gains a divisible control under its
  own settings, not yet measured, in place of a pointer to a control that
  differed in cfg, sampler, scheduler and seed.
- Fix: the protected-test digest now covers module-level xunit hooks,
  `__test__`, `pytest_generate_tests`, a skip or importorskip that runs at
  import under any name, through a helper of the module, in a class body or
  in a definition's decorators, defaults or bases, and a raise at import such
  as `unittest.SkipTest`, any of which could turn off every protected test of
  a module with the check still green. A skip mark does not count
  ([CONTRIBUTING](CONTRIBUTING.md) names the import-time skips the digest does
  not see).
- The verified update's older release-switch, compensation and finalize
  scripts are removed: they ran only for a release slot with no captured
  Worker installation, which no command creates, and a failed step in the
  switch script could still print that it had switched. The tests that held
  the lifecycle lock around them now hold it around the real installation
  helper.
- CI's two unit jobs request torch 2.15.0 instead of 2.12.0 and assert
  torch 2.15.0+cu132 and CUDA 13.2. The Studio workflow runs on a push to main
  as well as dev, and every action is pinned to one revision with its version
  beside it.
- `tools/leak_check.py` scans tracked bytes and gzip streams beginning at the
  start of a file or of a member's expanded data, including after a plain
  member. Adjacent members are scanned together. Unreadable gzip streams
  and expansion beyond three layers or 1 GiB per layer stop it with exit code 2.
  The limit counts expanded bytes. The scanner tracks line and column as
  it finds matches, avoiding a separate offset for every line.
  Its GitHub token rule covers every token prefix, the one `gh auth token`
  prints among them, and the dotted form of an installation token: `ghs_`
  followed by 36 or more letters, digits, dots, dashes and underscores with a
  digit among the first 128, so a long snake_case name with no digit and no
  word of 20 or more letters is not read as one, and one that holds either
  can still be (`--help` names both false alarms). A gzip file of many small
  members, and a long run full of token prefixes, are each read in time that
  grows with their size.
- The leak check's address rule covers 10.0.0.0/8, 172.16.0.0/12,
  169.254.0.0/16, fc00::/7 and fe80::/10 beside 192.168.0.0/16 and
  100.64.0.0/10. It finds IPv6 addresses in compressed, full, IPv4-mapped and
  zone-scoped form. A pattern finds the candidates and Python's `ipaddress`
  decides, so a version such as v10.1.2.3, a time, a hash, a C++ scope or a
  Python slice is not reported. The exact names of these seven blocks pass. An
  address written as hexadecimal, as in `/proc/net/tcp`, and an IPv6 address
  whose colons are percent-encoded are not found. The
  campaign export tool replaces the same addresses. Examples and test
  fixtures now use the documentation ranges.
- `tools/check_protected_tests.py` fingerprints a test's reachable code in
  file order, including repeated statements and the test's position relative to
  them. Format 3 recomputes the digests. A comparison across formats cannot
  distinguish test edits from algorithm changes. The check lists all twelve
  canary files.
- Studio's parity baseline counts (18 nodes, 66 graphs) are the release's
  own pinned numbers, where the inventory recounted them from the working
  tree and so could never differ from it.
- Studio's build tool Vite moves from 7.3.7 to 7.3.8, which fixes a critical
  fault in Vite's development server: exposed to the network, it lets others
  run code on that machine
  ([GHSA-p4f5-76q4-ffq7](https://github.com/advisories/GHSA-p4f5-76q4-ffq7)).
  Users were not exposed: the package ships the built files and not that
  server, and `npm run dev` binds 127.0.0.1. The change of version alone leaves
  the built files the same, byte for byte. In a checkout with `studio/node_modules`, run `npm ci` in
  `studio/`.
- The repository tools say what they could not do: `tools/fp8_paths.py` exits 1
  with no prediction for a file or folder it cannot read or find,
  `tools/h3_image_row_check.py` refuses a rank count below 1 in `--world`, and
  `--self-check` on one rank, where its control cannot differ, and assigns zero
  real rows to fully padded ranks. `tools/campaign_stats.py` counts a recycle
  only when it succeeded (`recycle_failed` holds the rest). It checks ordered
  CSV headers even in exports with no rows and refuses unreadable gzip files,
  missing or duplicate names and rows with the wrong field count.
  `tools/check_artifacts.py` holds the manifest to the table `--sync` would
  write from the templates' own lists. `tools/count_t5_tokens.py` follows a
  chain of string primitives to its prompt. It exits 2 on a cycle, an
  unreadable prompt or a workflow with no prompt.
- The H3 context-window and sigma-shift tests against a real ComfyUI skip only
  on a ComfyUI older than 0.44.0. On 0.44.0 or newer a missing H3 node or
  helper fails the test, naming the version, where it skipped green.
- The pair scope grid test lets any exception other than the topology
  refusal fail the test, where any exception counted as a refused cell.
- The INT8 layout tests read ComfyUI's version from `comfyui_version.py`
  only where every top-level binding of `__version__` is a plain, chained or
  annotated assignment. A tuple target, an augmented assignment, a binding
  inside a block, an import, `:=` or `del` leaves the version unread, so no
  missing format is excused.
- CPU tests now pin the stop probe's reading of a rank (a zombie leader whose
  other threads run, or whose thread group is unknown, counts as running; a
  leader reaped between two reads counts as gone) and the real-ComfyUI test
  helper's restore of a checkout module outside the comfy namespace.
- The sweep grants and dismisses only a consent card its own prompt raised:
  the grant takes a card of the cell's cold leg and the dismissal a card of
  the refused leg, each sends `prompt_id` with its request, and a card that
  names another prompt, or none, is left. A sweep beside another tab, Studio
  or a script on one driver could otherwise grant or dismiss a card that
  other work raised for the same checkpoint. A dismissal counts as done only
  where the driver answers that it dismissed the card; an answer that
  dismissed nothing is recorded as a failure with what the driver said
  ([SWEEP](docs/SWEEP.md#1-cells-and-expected-results)).
- A sweep leg records the files its own prompt's history names, frames and
  audio alike, where it took every file under the leg's prefix, and an audio
  leg's files are recorded and vouched for as frames are. Where the history
  names files of a kind under the leg's prefix, only those of its names that
  are plain files at the top of the output folder count, which may be none: a
  name in a subfolder, of type temp or missing from disk never lets the leg
  take other files under its prefix. Only a kind the history names no file of
  is listed by the prefix. A compare reads
  each side by the names its leg's record holds, reads each file once, checks
  it against the recorded size and SHA-256 and decodes those same bytes, so a
  file replaced between the check and the decode is never scored. The compare
  reads CHECK with `changed between check and decode` or `is not one its
  leg's record names`.
- The sweep scores a PNG's transparent colour (its tRNS chunk) as alpha in a
  gray or RGB frame of 8 bits or fewer; two frames that differ only in which
  colour is transparent read as different, where they read identical. A
  16-bit frame that carries one is not scored and reads CHECK.
- A sweep record, a sweep media file and the matrix runner's latent sidecar
  are each written to a hidden sibling with a new name on every write, made
  exclusively, and renamed into place: two writers never share a partial
  file, where each kind had one name for it, and a symlink at the name is
  replaced and not written through. The file keeps the mode a plain open
  gives under your umask.
- A sweep record whose `cell`, `pin`, `fidelity` or `legs` is not a table,
  whose leg is not a table, or whose `findings` or `notes` is not a list
  reads as unreadable: the resume keeps it aside and runs the cell again, and
  the report lists it and reports the rest, where either could end in a
  traceback.
- A sweep file kept aside (`<id>.attempt<N>.json`, `<id>.json.unreadable<N>`)
  takes the number after the highest in use, so removing one never makes a
  later one replace another, and a cell id that holds a glob character is
  numbered like any other.
- The sweep summary's JSON carries each row's own `pin`. When the records
  come from more than one build the top `pin` changes shape: `mixed: true`,
  a `count`, the keys that differ under `differs` and every pin under
  `pins`, and the Markdown gains a "mixed build pins" heading that names
  those keys. It was the first record's pin, whatever the others held.
- A sweep's wait on the driver's queue keeps its bound: each queue request
  and each pause between two takes no more than the time left, where a short
  bound could wait a full 60 s request and a 5 s pause.
- `benchmark/run_matrix.py` stops before any case runs when the matrix file
  sets `mode` or `config`, under `[defaults]` or on a case: the command line
  sets both, and the file's value was dropped unseen. A flux2 case needs no
  `negative`; a ksampler case still does.
- `benchmark/rdma_return_bench.py` refuses a timing report whose repeat count
  or row count is a Boolean, whose minimum, median and maximum are out of
  order, or whose single repeat reports a spread.
- `benchmark/rdma_return_bench.py` says HOLD only when something may be left on
  a Worker. A Worker that is down, or on another torchmonarch, now ends the run
  as `REFUSED`, where the script parked and asked the operator to leave healthy
  Workers alone. The script also renews its actors' client lease until it stops
  them, so a HOLD over an unsettled return still keeps its actors and their
  buffers now that an actor no client speaks to exits by itself
  ([CLUSTER](docs/CLUSTER.md)).
- `tools/check_artifacts.py --strict` and `--pending` apply after `--sync`
  and `--capture` too: a write that leaves rows pending fails under
  `--strict`, where it returned 0
  ([INSTALL](docs/INSTALL.md)).

## [1.4.0] - 2026-10-28

**Upgrading from 1.3.0.** Follow [INSTALL](docs/INSTALL.md#upgrading-from-130): the first update runs the 1.3.0
updater, whose process scan can refuse an idle host while a zombie ComfyUI
process lingers; wait for it to go and run the update again. If a host's
Workers run from a release slot, use only `dgxm update --verify`
([TROUBLESHOOTING #118](docs/TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)). The torchmonarch pin, the required
dependencies and the Gate protocol do not change. SCAIL and SCAIL-2 now refuse
`cfg2`, every cfg composite and ring beyond world 2
([TROUBLESHOOTING #136](docs/TROUBLESHOOTING.md#136-a-scail-or-scail-2-render-refuses-cfg2-and-ring-beyond-world-2)), and on ComfyUI 0.43.0 a
MOSS-Image edit with an image strength above 0 and other than 1.0 refuses under
sequence parallelism ([TROUBLESHOOTING #135](docs/TROUBLESHOOTING.md#135-a-moss-image-edit-with-an-image-strength-other-than-10-refuses-under-sequence-parallelism)).
`dgxm setup --apply` keeps the existing file's `[fabric.<name>]`, `[monarch]`
and `[studio]` tables and your `[worker_args]` keys, so stop adding them back
([CLUSTER](docs/CLUSTER.md#re-running-setup)).

### Everyday use

- Studio history settlement stores a finished job's artifacts before it
  writes the job's terminal state, so a snapshot never shows a succeeded job
  without its outputs. This fixes the rare HTTP smoke test failure in which
  the snapshot route read between those two commits.
- The Studio observer publishes its driver state once per completed cycle,
  so a snapshot never reports the driver connected before the cycle that
  observed it has finished, and a lasting event-watcher fault no longer
  blinks off and on mid-cycle.
- Studio marks a job succeeded only after history settlement has stored its
  outputs, not when ComfyUI's live success event arrives, and the event
  watcher wakes the observer so settlement runs as soon as the driver writes
  its history entry. The observer publishes its telemetry report once per
  cycle, after both of its requests, so a snapshot never pairs one cycle's
  runtime event status with an older telemetry sample.
- Studio's output viewer follows the job this tab submitted, or the newest
  active job, with a status line that shows its state, one node's step count,
  the elapsed time on the companion's clock or the driver's own total, and a
  failure's code and first sentence with a link to Queue. When that job
  succeeds the viewer shows its last final output unless you chose another
  result or opened a comparison, fetching the output when the snapshot window
  omits it, and a reload never shows an earlier result as new. The recent
  outputs strip shows thumbnails of job outputs, job summaries carry the
  driver's start and end times and the companion's first running observation,
  the shared presentation contract gains job-state tokens and an m:ss duration
  rule, and Create counts unknown outcomes until Queue reconciles them.
- Studio's review dialog opens with a plain summary: whether the job is ready
  or what blocks it, the model files, seeds, prompt text, requested topology,
  the checks the backend still runs and the expiry, with the immutable record
  closed below and a reason under a disabled Submit. New drafts default to the
  Random seed policy; the seeds a job ran with show in the review, the viewer
  footer and Queue rows, ride on job summaries as `submission.effective.seeds`,
  and copy alone through the gallery's Copy seed. Use this seed puts an
  output's seed into the draft with the Fixed policy as one undoable change,
  and the dialog closes after every submit so a refusal or an unknown outcome
  shows its banner. Summaries carry seeds above 2**53 - 1 as exact digits,
  imported jobs show their prompt's seeds, and an expired review says so and
  keeps Submit off.
- Studio's Create view lists packaged workflows by their Note titles in title
  order, with a filter box that matches words in the title or file name, a
  Clear button, Enter and Escape keys, and the chosen file name shown under
  the list. The command palette can also load a packaged workflow by title,
  and `GET /api/v1/workflows` gains a `title` field beside the unchanged
  file-stem `name`.
- Studio's Create panel explains how ordered prompt styles combine, with a
  worked example, and lets you move each applied style up or down; Library
  drops its Style mode select, which never changed the result. Grids opens
  with a how-to, starts with empty value fields and says why Validate every
  cell is disabled, and the telemetry panel and event console lose their
  close buttons in favor of the footer toggles and Settings.
- Every bundled template carries a reviewed App Mode layout, so ComfyUI's App
  Mode and the Studio Inputs tab open on the prompt, negative prompt, seed,
  size, sampling settings, input media, LoRA strength and model file instead
  of every input. `tools/gen_templates.py` writes the layouts from one checked
  table, and a new test inspects each template in Studio to confirm its
  inputs exist and follow the approved order.
- Studio reads a failed job for people: the viewer status line and Queue rows
  show the refusal class, the first sentence, the remedy, the TROUBLESHOOTING
  entry and, for a consent request, the driver's reason and action, with
  Grant and retry opening Operations on consent.apply when the companion
  allows management and a plain pointer when it does not. Queue rows show a
  thumbnail of each job's newest final output, fetched as the row scrolls into
  view.
- Studio's viewer status line and Queue rows show a step count only while the
  node that reported it runs. The companion clears the count when ComfyUI
  starts the next node, so a VAE decode after a sampler no longer reads as
  the sampler's last step; the bar sweeps until the running node reports
  steps of its own.
- The status line's Open Queue and Reconcile in Queue links open Queue on
  that job's row, expanded and scrolled into view, turning to the history
  page that holds it. When Queue's first history load leaves the job out,
  Queue reads that one job by its identity and shows it above the history. A
  link applies once, so a later visit to Queue opens on no row.
- The gallery's Copy named inputs, Copy API prompt and Export provenance keep
  every digit of a seed above 2**53 - 1, in the prompt, the frozen seed list
  and the workflow's widget values: Studio reads the job's full record with
  an exact parser instead of the browser's JSON reader, which rounds such
  numbers. Reuse settings, Send to edit, Upscale and Load workflow refuse a
  job whose recorded prompt or workflow holds such a number, name each input
  with its digits and leave the draft unchanged, since a draft field holds
  whole numbers exactly only up to 2**53 - 1.
- Studio's gallery Actions menu opens above its card's buttons on a solid
  background and stays inside the card. Before, it lay over its own Actions
  toggle, so a click meant to close it ran the menu item underneath, such as
  Copy named inputs or Save output membership. On Grids, the Saved
  prompt-style axes list wraps a style's record id, so Use as axis A and Use
  as axis B stay on screen at phone widths instead of pushing the page
  sideways.
- Studio's viewer keeps following this tab's job after later jobs push it out
  of the companion's 200-job snapshot. The tracker then reads the job by its
  identity, once per snapshot while it may still change and once after it has
  ended, so its status line, failure text and Open Queue link stay, and the
  link makes Queue read the job by its identity and pin its row.
- Studio's artifacts route lists outputs with equal creation times most
  recently stored first, as the snapshot does, so the viewer shows a finished
  job's last output even when the snapshot leaves it out ([Studio](docs/STUDIO.md#workspace-controls-and-media)).

### Installation and updates

- `dgxm setup --apply` keeps the existing file's `[fabric.<name>]`, `[monarch]`
  and `[studio]` tables and your `[worker_args]` keys, so stop re-adding them;
  fix any it refuses ([CLUSTER](docs/CLUSTER.md#re-running-setup)).
- `dgxm update`, guided service setup and the Comfy updater's verify step no
  longer refuse an idle host because a subprocess somewhere on the box exited
  during the ComfyUI process scan. The scan skips zombie and exited processes;
  a denied read of a command line still leaves the result unknown.

### Compatibility and verification

- The `moss_image` adapter follows ComfyUI v0.43.0's MOSS-Image forward
  (commit 9fe7ef764), which takes a text attention bias that the Text Encode
  MOSS-Image Edit node attaches when its `image_strength` is above 0 and
  other than 1.0. Under sequence parallelism such a render now refuses class
  P on every Worker before the first block, because the sharded attention
  kernel cannot add the bias; 1.3.0 dropped it and rendered as if the
  strength were 1.0
  ([#135](docs/TROUBLESHOOTING.md#135-a-moss-image-edit-with-an-image-strength-other-than-10-refuses-under-sequence-parallelism)).
  An all-zero bias still renders, single, cfg2 and dp2 apply the bias in
  ComfyUI's own forward, and text-to-image renders are unaffected. The comfy
  canary's signature contract and seam checks follow the same tree, so the
  daily canary runs green on ComfyUI master again.
- A hardware run on ComfyUI v0.43.0 on 2026-10-27 observed the MOSS-Image
  text attention bias refusal (#135) at the driver before dispatch on uly2 and
  ring2, and the next render on the same fleet matched stock with no Recycle.
  With the bias, renders on single and cfg2 and row 0 of a dp2 batch were
  bit-identical to stock on one GPU at one step and over 50 steps, and
  text-to-image uly2 stayed bit-identical to one GPU at one step and over
  50 steps, and to stock at one step
  ([VALIDATION](docs/VALIDATION.md#moss-image-bias-on-comfyui-426f5eea)).
- BENCHMARKS records a four-Spark owner's published 1.3.0 matrix, reported and
  not reproduced here: uly2+cfg2 ran fastest for CFG models and uly4 for
  MiniMax H3 and LTX ([BENCHMARKS](docs/BENCHMARKS.md#community-four-node-results-2026-10-27)).

### Rendering

- SCAIL and SCAIL-2 refuse cfg-parallel class P on the Worker, as PixelDiT
  does: one-step cfg2 probes of SCAIL-2 on 2026-10-28 read NRMS 0.116 and
  0.085 against one GPU while uly2 and ring2 were byte-identical. Use uly2 or ring2
  ([#136](docs/TROUBLESHOOTING.md#136-a-scail-or-scail-2-render-refuses-cfg2-and-ring-beyond-world-2)).
- SCAIL and SCAIL-2 refuse ring attention at any sequence-parallel world
  above two at injection, and the sweep matrix labels both refusals, after a
  four-Spark owner reported ring4 and auto's uly2+ring2 fold outside the
  fidelity limit at world 4; uly4 is the explicit choice there
  ([#136](docs/TROUBLESHOOTING.md#136-a-scail-or-scail-2-render-refuses-cfg2-and-ring-beyond-world-2)).
- Ideogram4 refuses a Ulysses degree that does not divide its 18 attention
  heads after the load and before any forward binds, as FLUX.3 and MOSS-Image
  do, where 1.3.0 went on into the all-to-all and crashed there; the sweep
  matrix labels it
  ([#137](docs/TROUBLESHOOTING.md#137-an-ideogram4-render-on-a-ulysses-degree-that-does-not-divide-18-heads-refuses-after-the-load-and-before-any-forward-binds)).
- The driver refuses a MOSS-Image render whose prompt carries an effective
  text attention bias before dispatch when Ulysses or ring is above one, on
  the same predicate the Worker's sharded forward uses, so no Worker loads
  the model for a render it would refuse. It reads both prompts, so on
  uly2+cfg2 a bias on one prompt refuses the whole render instead of one cfg
  group refusing while the other waits. single, cfg2 and dp2 still run stock's
  forward with the bias ([#135](docs/TROUBLESHOOTING.md#135-a-moss-image-edit-with-an-image-strength-other-than-10-refuses-under-sequence-parallelism)).
- Every Worker rank reads both prompts of a MOSS-Image render for the edit
  node's text attention bias after the load and before sampling, and refuses
  it class P under sequence parallelism, so a bias on one prompt alone refuses
  every rank together on uly2+cfg2 even when the driver cannot read the
  checkpoint header. The driver preflight and the sharded forward behave as
  before and share one scan.
### Development

- The comfy canary runs daily against both ComfyUI master and the newest
  ComfyUI release tag, as two entries of one job. The release entry changes only when
  ComfyUI tags a release, so a red master beside a green release points at an
  upstream change, and a red release on an unchanged tag points at this
  repository.
- The torchmonarch canary uploads its reports with actions/upload-artifact
  v7.0.2, the update Renovate proposed against main, and Renovate now opens
  its pull requests against dev, since main only ever fast-forwards to dev.
- A headless Firefox round on the Studio release candidate re-ran the twelve
  browser rows of the test procedure and added rows for the controls that had
  none: the viewer status line and step bar, the newest result and its strip,
  the review summary and its expiry, seeds, the workflow filter and palette
  group, prompt styles, the Grids how-to, App Mode inputs, failure details
  and the Queue link, Queue thumbnails, exact large seeds and the panel
  toggles. [STUDIO_INTERFACE_QA](docs/STUDIO_INTERFACE_QA.md#browser-evidence-2026-10-28)
  holds the record. `studio/tests/README.md` lists all 26 rows, one to one
  with that record's table, and `studio/tests/event_driver.py`, a CPU fixture
  that sends ComfyUI's driver events, refuses marked prompts and answers with
  the recorded template schema, runs the rows the plain fixture cannot.

## [1.3.0] - 2026-10-23

**Upgrading from 1.2.0.** Follow [INSTALL](docs/INSTALL.md#upgrading-from-120): the first update runs the 1.2.0
updater, so this release's packaged Studio file check starts with the next one.
If a host's Workers run from a release slot, use only `dgxm update --verify`
([TROUBLESHOOTING #118](docs/TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)). The torchmonarch pin and the required dependencies do
not change. Studio needs the `studio` extra, which neither update mode installs
([INSTALL](docs/INSTALL.md#optional-studio-companion)). Releases before this one refuse a cluster.toml that holds
`[studio]`, so add the table only after the driver and every checkout that
reads the file run this release ([Studio](docs/STUDIO.md#configure-studio-in-clustertoml)). MOSS-Image and Kromoss need ComfyUI 0.42.0 or newer on the
driver and every Worker ([TROUBLESHOOTING #125](docs/TROUBLESHOOTING.md#125-a-moss-image-checkpoint-fails-to-load-on-comfyui-older-than-0420)). A graph that wires Model
Sampling SD3 (DGX Monarch) to a checkpoint that samples at multiplier 1.0 now
refuses where it rendered noise ([TROUBLESHOOTING #128](docs/TROUBLESHOOTING.md#128-model-sampling-sd3-dgx-monarch-refuses-on-a-family-whose-comfyui-sampling-multiplier-is-10)).

### Everyday use

- Add an optional Studio companion, `dgxm-studio`, with bundled workflow
  controls, durable job records, project libraries, reviewed imports, grid
  experiments and job-bound evidence. It is a draft; read the
  [acceptance record](docs/STUDIO_ACCEPTANCE.md) first.
- `dgxm studio` starts Studio with one word. A new `[studio]` table in
  cluster.toml names the driver origin, the port, an optional driver service
  and an optional start command ([CLUSTER](docs/CLUSTER.md#studio-optional)); `--driver` and `--config`
  override it. It passes the config file `dgxm` itself uses, prints where each
  value came from and never probes ports. The first start on a fresh state
  directory needs `[studio] driver` or `--driver`, and Studio reads only a
  cluster.toml no other account can write ([Studio](docs/STUDIO.md#configure-studio-in-clustertoml)).
- Studio opens signed in. On a terminal with a display, `dgxm studio` and
  `dgxm-studio` send the browser to `sign-in.html`, an owner-only page in the
  state directory that carries the link `http://127.0.0.1:<port>/#token=...`,
  when `.html` files and `http` links open in the same browser. The page keeps
  the token in the tab's session storage and removes it from the address bar;
  the browser's history keeps the link, so treat it like a password. The token
  never appears in a process argument dgxm starts, a query string, a log or
  the journal. `--no-open` starts no browser, and a companion started with
  `--allow-management` makes no link; its token is typed into the form.
- `dgxm studio tunnel <host>` prints the one SSH line that reaches Studio from
  another computer,
  `ssh -o ExitOnForwardFailure=yes -L 127.0.0.1:<port>:127.0.0.1:<port> <host>`,
  the address to browse and what to do when ssh cannot forward the port. The
  line names the address the forward listens on, so ssh exits instead of
  opening a session without the forward; `--run` runs it ([#133](docs/TROUBLESHOOTING.md#133-the-sign-in-link-does-not-open-studio)).
- When no driver accepts a connection, Studio shows Driver not running with the
  command that starts it, disables Review generation and connects by itself
  when the driver answers ([#131](docs/TROUBLESHOOTING.md#131-studio-shows-driver-not-running)). The README front page shows Studio,
  captured against the CPU test fixture.
- Studio's Review generation takes empty text in a required input, as ComfyUI
  does. It had blocked 23 of the 71 bundled workflows as shipped, among them
  the MOSS-Image ones, which leave `double_layers` empty, and those with an
  empty negative prompt. A missing value or an unavailable choice still blocks
  review, and an Operations field the companion requires still asks for a value.
- A library import that the companion refuses with `record_window_limit`,
  because the catalog grew past the browser window after the review, clears
  the pending import, so file selection and a new review work again. The page
  had kept the import pending, and each retry resent the refused plan until it
  expired or the catalog shrank.
- `dgxm top` and the ComfyUI sidebar show memory in GiB, draw the memory bar on
  hosts with no slab-resident model, give the six 16-color segments six colors
  and show RX and TX rails for every box ([TUI](docs/TUI.md#what-it-shows)).
- Add five MOSS-Image workflows, for 71 in all.

### Installation and updates

- Verified update, release staging and setup refuse a target whose packaged
  Studio files are missing, extra or differ from their recorded SHA-256 table.
  Studio's own update needs `--config` and `--driver-service` and defaults to
  verified mode. The owner token prints only to a terminal, otherwise to a 0600
  file ([Studio](docs/STUDIO.md#install-and-start), [#123](docs/TROUBLESHOOTING.md#123-studio-refuses-to-start-or-refuses-the-browsers-host-origin-or-token)).
- The artifact manifest pins the six MOSS-Image DiT files, the BF16 and INT8
  ConvRot encoders and the FLUX.2 small decoder at Comfy-Org's and lodestones'
  commits, and the two Kromoss LoRAs.
- `dgxm studio up` installs and starts `dgxm-studio.service`, a user unit with a
  fixed port that also starts the `[studio] driver_service` unit when one is
  set. `dgxm studio down` removes it and keeps the unit when its stop fails;
  `dgxm studio open` prints the sign-in link, opens it when the session has a
  display and says when the service runs code older than the checkout;
  `dgxm studio token` prints the token file and, with `--rotate`, restarts the
  service for a new token. `dgxm uninstall` refuses while the service is
  installed ([Studio](docs/STUDIO.md#keep-studio-running), [#132](docs/TROUBLESHOOTING.md#132-dgxm-studio-up-refuses-or-the-always-on-studio-does-not-start)).

### Compatibility and verification

Node mappings, ordered inputs and defaults stay compatible; Skip Layer Guidance
(DGX Monarch) is a new node. The consent route records an optional `source`,
`panel` (the default) or `studio`, as the waiver row's `consent_source` and
refuses any other value with a 400; Studio's accept sends `studio`
([threat model](docs/THREAT_MODEL.md#companion-to-driver-systemd-and-cli)). The new consent source moves the Gate protocol to 14, which
burns 13, so with the new version each combination re-proves once on first use
([TRUST](docs/TRUST.md#protocol-invariants), [TROUBLESHOOTING #114](docs/TROUBLESHOOTING.md#114-every-combination-runs-its-first-use-gate-again-after-an-update)). The [MOSS-Image record](docs/VALIDATION.md#evidence-moss-image-sft)
is the release's acceptance record; on 2026-10-22 its identity legs ran again
on ComfyUI a071826fd and matched ([VALIDATION](docs/VALIDATION.md#moss-image-on-comfyui-a071826fd)). On 2026-10-21 a Studio lifecycle pass on
two Sparks ran Recycle, a respawn render and Fleet under the observer lease,
then `dgxm restart`, with no failure event ([Studio acceptance](docs/STUDIO_ACCEPTANCE.md)). The
[merged pull requests](https://github.com/Deen-Media/dgx-monarch/compare/v1.2.0...v1.3.0) hold the detail, and TROUBLESHOOTING numbers refer to
[that file](docs/TROUBLESHOOTING.md).

### Rendering

- Support MOSS-Image, the OpenMOSS team's 5B single-stream text-to-image
  model, with its SFT and Base checkpoints and lodestones' Kromoss fine-tune
  ([MODELS](docs/MODELS.md#model-moss-image-sft)). It needs ComfyUI 0.42.0 or newer, the first release with
  ComfyUI's support commit e087d8f6c ([TROUBLESHOOTING #125](docs/TROUBLESHOOTING.md#125-a-moss-image-checkpoint-fails-to-load-on-comfyui-older-than-0420)). The `moss_image`
  adapter shards the joint `[image, text]` stream in one contiguous window per
  rank, keeps the prelude and both text-embedder blocks whole on every rank,
  runs each block's fused-norm calls at stock's row count, names pad rows on
  every topology and refuses a padded ring class K. Under
  sequence parallelism it honors only an identity or `sequence_shard_local`
  block replacement, such as ComfyUI's Skip Layer Guidance skip, and refuses
  any other class P. Five BF16 templates ship at the vendor's settings: 50
  Euler steps at CFG 3 with the layer-22 skip for SFT, Base and Kromoss, a JSON
  layout graph on SFT, and 8 steps at CFG 1 for Kromoss with its DMD2 LoRA.
  Nine testing graphs cover the INT8 ConvRot files, an odd grid, a 1536 square
  canvas, the skip turned off, the second DMD LoRA, the DMD2 LoRA on Base and a
  LoRA slot.
- Promote MOSS-Image SFT, MOSS-Image Base and Kromoss to **HW** on the hardware
  ladder of 2026-10-21 at `ff8dab8300aa` with ComfyUI `d52a7a5ef`, re-measured
  on 2026-10-21 and 2026-10-22 at `9caa6aae660b`, the head capped at 2100 MHz
  ([VALIDATION](docs/VALIDATION.md#evidence-moss-image-sft)). BF16 uly2 was bit-identical to one GPU at one step and over
  50 steps from 1024 to 2048 square on SFT and at 1024 and 1536 square on Base
  and Kromoss, and on SFT to stock at one step from 512 to 2048 square; auto
  keeps it ([BENCHMARKS](docs/BENCHMARKS.md#moss-image-one-gpu-and-uly2-2026-10-21-to-2026-10-22-head-capped)). FSDP renders matched resident ones, so FSDP is
  supported. cfg2 keeps refusing on the shipped graphs, which carry the skip,
  and gets no row; ring2 is measured, not granted. The Kromoss DMD LoRAs bake to
  stock's merge on every key; their renders differ from stock's because stock
  applies a LoRA at cast time.
- The four CFG 3 MOSS-Image templates use ComfyUI's `normal` scheduler, within
  0.0005 of the vendor pipeline's sigmas at 50 steps where `simple` sits 0.069
  off; on 2026-10-21 the SFT graph on `normal` rendered on uly2 bit-identical to
  one GPU and to stock. The 8-step Kromoss graph and the testing graphs keep
  `simple`.
- The MOSS-Image INT8 ConvRot files pin comfy-kitchen's INT8 attention on all
  42 blocks, so single, cfg2 and dp2 ask for the Sol-Attn waiver and uly2 drops
  the pins ([TROUBLESHOOTING #117](docs/TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel)). On uly2, ring and cfg2 the family admits only
  BF16 and INT8 ConvRot.
- Run every INT8 linear of the sequence-parallel MOSS-Image and FLUX.3 Klein
  forwards through comfy-kitchen's INT8 GEMM, as stock does. Since the
  fused-norm parity change some dequantized the weight instead, and MOSS-Image
  INT8 uly2 read one-step NRMS 0.027 to 0.036 against the pin-stripped one-GPU
  render. On 2026-10-21 both families' INT8 uly2 renders were bit-identical to
  it, MOSS-Image ran 0.78 to 0.79 s a step at 1024 square against 1.01 to
  1.03 s, and every BF16 latent rerun was unchanged.
- Refuse a LoRA on a MOSS-Image INT8 file on every topology, class P, before
  any weight moves, in the driver, Fleet KSampler and every Worker. On
  2026-10-21 the Kromoss INT8 file with its DMD2 LoRA read one-step NRMS 0.985
  against stock on uly2.
  dgx-monarch bakes as stock's classic loader does, which with DynamicVRAM off
  renders the pair about 1.0 NRMS from stock's default, so the message names
  that default loader ([TROUBLESHOOTING #129](docs/TROUBLESHOOTING.md#129-a-moss-image-int8-grouped-int8-or-convrot-w4a4-render-with-a-lora-refuses-on-every-topology)). The quantization refusal says why
  INT8 ConvRot is admitted under sequence parallelism.
- The `moss_image` adapter follows ComfyUI master's MOSS-Image forward of
  2026-10-22 (commit 60aade0bb) and keeps d52a7a5ef supported; in CPU tests the
  sharded text-to-image forward is bit-identical to stock on both trees
  ([MODELS](docs/MODELS.md#model-moss-image-sft)). Reference images, which the new Text Encode MOSS-Image Edit
  node attaches, refuse class P on every topology but one GPU, at the driver
  and on every rank before any exchange ([TROUBLESHOOTING #130](docs/TROUBLESHOOTING.md#130-a-moss-image-render-with-reference-images-refuses-on-every-topology-but-one-gpu)).
- A one-GPU MOSS-Image edit computes its reference images' keys and values once
  per conditioning, as stock ComfyUI does, instead of on every model call.
  Stock caches them only in inference mode, which a Worker's sampling thread is
  not in, so on 2026-10-22 a one-GPU edit on hardware matched stock's latent at
  1.46 times stock's time a step. The adapter now runs stock's `extra_conds` in
  inference mode on every load, as the FLUX.3 adapter does, and stock's own rule
  still picks the branch ([ADAPTERS](docs/ADAPTERS.md#what-an-adapter-provides)). Off one GPU that step refuses reference
  images first, so no Worker computes them for a render it refuses. On
  2026-10-22 every edit and reference-free leg was bit-identical to stock, and
  the edit ran 2.119 s a step against stock's 2.142 ([VALIDATION](docs/VALIDATION.md#moss-image-on-comfyui-a071826fd)).
- The `qwen_image21` adapter follows ComfyUI master's Qwen Image 2.1 forward
  of 2026-10-22 (commit 503d785f0), which added a `prefix_cache` parameter for
  a writable prefix K/V cache, and keeps a071826fd supported; the
  `import-against-comfy-master` canary passes again. In CPU tests the sharded
  forward is bit-identical to stock on both trees, with the cache off and on
  ([MODELS](docs/MODELS.md#model-qwen-image-2-1)). Cache device `auto` refuses class P on Ulysses topologies under
  dynamic VRAM on ComfyUI 503d785f0 or later, where stock moved `auto` to the
  new writable cache, on every rank alike before any exchange; `gpu`, `cpu` and
  `off` are not affected, and `auto` on a071826fd passes as before
  ([TROUBLESHOOTING #134](docs/TROUBLESHOOTING.md#134-a-qwen-image-21-ulysses-render-with-the-cache-device-auto-refuses-on-comfyui-503d785f0-or-later)).
- Add Skip Layer Guidance (DGX Monarch), which carries stock
  SkipLayerGuidanceDiTSimple's widgets to every Worker, where ComfyUI's own
  node applies them; the graph advisor suggests it in place of the stock node.
  It refuses on a cfg topology, with a two-checkpoint guider and under sequence
  parallelism on any family but MOSS-Image. Model Sampling SD3 (DGX Monarch)
  refuses after it with a step window other than 0 to 1 ([TROUBLESHOOTING #126](docs/TROUBLESHOOTING.md#126-skip-layer-guidance-dgx-monarch-refuses-on-cfg2-on-a-sequence-parallel-family-that-does-not-apply-block-replacement-or-with-a-two-checkpoint-guider)).
- Refuse a LoRA whose patch changes a weight's shape, on every family and
  topology, before any bake, naming the key and both shapes. ComfyUI master
  since e3bee7ffc applies such a patch, such as the MOSS-Image color and depth
  control LoRA, where the bake failed with an untyped error ([TROUBLESHOOTING #127](docs/TROUBLESHOOTING.md#127-a-lora-that-changes-a-weights-shape-refuses-before-any-bake)).
- Refuse Model Sampling SD3 (DGX Monarch), in the driver and Fleet KSampler, on
  a checkpoint whose ComfyUI config samples at multiplier 1.0: FLUX.1 Schnell,
  Chroma and Radiance, Z-Image and Lumina 2, OmniGen2, Boogu, Mage Flow,
  Qwen-Image, Qwen Image 2.1, Ideogram 4, Krea 2 and Kroma, MOSS-Image and
  Kromoss, and Anima. The shipped graphs wire it only to Wan and Kandinsky 5,
  and a config the driver cannot read is let through ([TROUBLESHOOTING #128](docs/TROUBLESHOOTING.md#128-model-sampling-sd3-dgx-monarch-refuses-on-a-family-whose-comfyui-sampling-multiplier-is-10)).
- Copy each component when the un-bake restore rebuilds a quantized weight on a
  CPU module, where an un-bake to an empty LoRA stack could leave one key
  holding another key's bytes.

### Operations

- Drivers register GET `/dgxm/execution-events`, which grants the Studio
  companion a 30 s observer lease ([threat model](docs/THREAT_MODEL.md#browser-to-comfyui-driver)).
- Studio shutdown waits for the threads that settle history and write
  previews, and the store closes its database under its lock; a close under a
  running settlement crashed the companion with a segmentation fault. Studio's
  job, media, grid and runtime history pages no longer serve a row twice or
  skip one at a page end: each cursor carries the key SQLite sorted by.
  `dgxm-studio` binds its port before it prints or writes the token, so a busy
  port exits with one line and no token.
- A driver started with ComfyUI's `--base-directory` stamps the commit of the
  ComfyUI checkout it runs, found from the directory that holds ComfyUI's
  `folder_paths` module. The stamp read Git state under the user-data root the
  flag names and read `unknown`, so the artifact parity check refused every
  render the driver sent to Workers and Gate lookups read every PASS as stale.
  The runtime provenance snapshot, the telemetry and `dgxm top` now show the
  right commit too.
- A Worker's runtime directory falls back from `XDG_RUNTIME_DIR` to
  `~/.local/state`, then to `/tmp/dgx-monarch-<uid>`, when its path would pass
  64 bytes, so a long home directory no longer stops Workers from starting on
  Monarch's Unix socket path limit.

### Development

- CI builds the Studio frontend and checks that the bundled assets reproduce
  and that `tools/gen_studio_inventory.py` matches the source.
  `benchmark/run_matrix.py` takes Skip Layer Guidance's widgets as
  `slg_double_layers`, `slg_single_layers`, `slg_start_percent` and
  `slg_end_percent`, and the sweep matrix predicts MOSS-Image INT8 LoRA cells
  `refuse:P`. The Studio inventory waives the `dgxm studio` rows, because the
  page cannot start or stop the companion that serves it, and the original
  Studio specification gains a dated amendment for the always-on unit.

### Limits

- Studio is a draft: live update, Worker and Fleet coverage through Studio,
  end-to-end, accessibility and performance acceptance are **NOT RUN**
  ([acceptance record](docs/STUDIO_ACCEPTANCE.md)). On a rig, `dgxm studio token --rotate`, a restart after the
  process is killed and a Studio unit that starts a driver unit are **NOT RUN**.
- MOSS-Image RoPE scaling and the color and depth control, on ComfyUI master
  only on 2026-10-20, ship no template; the control LoRA refused on both ranks
  and the next render ran with no Recycle. No cluster edit has been compared
  with stock. cfg2 with the skip off is exact on a prompt pair of different
  lengths and measured on one of equal length. ring2 with a LoRA is not
  supported: every first-use Gate ceremony of that pair that reached a verdict
  failed.
- The Qwen Image 2.1 forward on ComfyUI 503d785f0 has not been re-run on
  hardware.

## [1.2.0] - 2026-10-16

**Upgrading from 1.1.0.** Follow [INSTALL](docs/INSTALL.md#upgrading-from-110): the first update runs the 1.1.0
updater, so this release's checks start with the next one. If a host's Workers
run from a release slot (remote hosts of guided multi-node setups, every host
after a verified update), use only `dgxm update --verify`; plain update leaves
them on 1.1.0 ([TROUBLESHOOTING #118](docs/TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)). From 1.2.0 on, plain update refuses such a
host and Doctor's `worker release version` row fails a stale one. Before
updating, turn `rdma_latent_return` off, add no `[monarch]` table and clear
`DGXM_RDMA_QP_SPLIT` where Workers start. Then install `xxhash` and what
`pip check` names on every host, clear what [TROUBLESHOOTING #119](docs/TROUBLESHOOTING.md#119-a-mesh-build-or-worker-start-refuses-on-an-ambient-environment-variable) names, add a
`[monarch.rdma]` target before re-enabling native return, rerun the editable
install after a verified update, and restart ComfyUI. The torchmonarch pin moves
to 0.7.0; FLUX.3 Klein needs ComfyUI 0.41.0 or newer, or commit 20b46065e.

### Everyday use

- A ComfyUI that stays up attaches again after its Workers restart within the
  30 s delivery timeout, and refuses older Workers before it dials (closes [#2](https://github.com/Deen-Media/dgx-monarch/issues/2)).
  So does a sampler render that meets restarted Workers, recording `reattach`
  and `reattach_s` (closes [#47](https://github.com/Deen-Media/dgx-monarch/issues/47)); the two-Spark recheck ran on 2026-10-16.
- Eager setup and Fleet queues heal an abandoned lease without **Reset attached
  mesh**. The sidebar shows the topology and each host's rail rates, red when a
  rail is down, and progress no longer sticks after a render.
- Add three Kroma v0.3.1 Turbo workflows, which matched stock at batch 1, and
  four FLUX.3 Image Klein workflows, for 66 in all.

### Installation and updates

- From 1.2.0 on, plain `dgxm update` refuses a release-slot host before it
  fetches (`release_slot_worker`, `release_slot_unknown`), checks the fetched
  commit's dependencies on every host, fast-forwards only if they pass, and
  refuses an uncommitted `pyproject.toml` edit or a linked worktree.
- Doctor, `dgxm up` and `dgxm restart` read a managed Worker's torchmonarch from
  its release; the skew warning sends a slot to `--verify`; Doctor checks that
  `/usr/bin/python3` is 3.9 or newer on each host.
- Verified updates take `--privileged-process-inspection`, keep exact legacy
  Worker units, and accept a foreground inspector of up to four hours.
- Every manifest row pins a Hugging Face commit, size and sha256 or names the
  file you supply (101 pinned, 6 supplied), and CI checks it. The LTX 2.5
  Gemma 4 row pins the vendor's current file, checked again against stock.
  `setup_env.sh --comfy` no longer needs torchaudio.

### Compatibility and verification

Node mappings, ordered inputs and defaults stay compatible. The new pin and
version make each combination re-run its first-use Gate ([TROUBLESHOOTING #114](docs/TROUBLESHOOTING.md#114-every-combination-runs-its-first-use-gate-again-after-an-update));
later edits that cannot change math, residency or transport keep PASS rows.
[Migration checks](docs/VALIDATION.md#gpu-checks-for-the-070-migration) ran the shipped Krea2 workflow at 1536 square on that build's
uly2 route (row 11; slab Gate PASS) and the shipped H3 workflow (output only) on
ComfyUI e8665ca. Later records ran on ComfyUI 29e28e2b4 (0.41.0); the
[FLUX.3 Klein record](docs/VALIDATION.md#evidence-flux-3-klein) is the release's acceptance record. The [merged pull requests](https://github.com/Deen-Media/dgx-monarch/compare/v1.1.0...v1.2.0)
hold the detail, and TROUBLESHOOTING numbers refer to [that file](docs/TROUBLESHOOTING.md).

### Rendering

- Support FLUX.3 Image Klein, step-distilled and base, for text to image and
  reference editing ([MODELS](docs/MODELS.md#model-flux-3-klein), [TROUBLESHOOTING #121](docs/TROUBLESHOOTING.md#121-a-flux3-checkpoint-fails-to-load-on-comfyui-older-than-0410)). Both rows are **HW**. uly2
  matched one GPU exactly on text to image from 1024 to 1536 square and, since
  each fused norm runs at stock's row count, on edits and small sizes
  (2026-10-16). ring2 and base cfg2 are measured, not exact; NVFP4 refuses FSDP.
- `auto` takes cfg2 where it was exact and beat uly2 in [Campaign K](docs/BENCHMARKS.md#campaign-k-cfg2-against-uly2-2026-10-14-head-capped): Krea2 FP8
  and BF16 from 1.2 to 2.36 MP, Chroma BF16, FP8 and INT8 to 1.64 MP, Qwen-Image
  FP8 to 1.77 MP, Boogu FP8 and Anima BF16 under 1.2 MP, and CFG++ at CFG 1.
- A checkpoint or LoRA that pins an approximate attention kernel refuses class K
  where the pin runs, until you grant the Sol-Attn waiver ([TROUBLESHOOTING #117](docs/TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel),
  closes [#30](https://github.com/Deen-Media/dgx-monarch/issues/30)). Sequence parallelism drops the pin. A BF16 or FP16 checkpoint's
  own pins refuse class P on `+fsdp`, and `first_use` refuses a running pin on
  cfg2+fsdp and dp2+fsdp even with the waiver.
- Refuse a checkpoint whose weight scales ComfyUI would drop, such as FLUX.3
  Klein's `fp8r` file, class P with no waiver ([TROUBLESHOOTING #120](docs/TROUBLESHOOTING.md#120-a-render-refuses-because-comfyui-would-drop-the-checkpoints-weight-scales)).
- A Gate FAIL quarantines only its own combination, LoRA keys on FSDP-replicated
  modules bake, Anima runs sequence-parallel again, padded Ulysses ran 2.2%
  faster in a Chroma test, and FSDP reload pricing credits freed shards.

### Operations

- Add a validated `[monarch]` policy for startup, RDMA and diagnostics. Config
  loading names a bad key, native return needs a `nic:` target per host, a
  policy edit reads `POLICY_STALE` (TROUBLESHOOTING #113) instead of locking out
  lifecycle commands, and a refused edit keeps the fleet and its export.
- A mesh build or Worker start refuses an ambient OTLP endpoint with export off
  and `MONARCH_RDMA_*` or `DGXM_RDMA_QP_SPLIT` values the policy did not set
  (TROUBLESHOOTING #119); so does an export that cannot start.
- Add opt-in Monarch metrics with ownership occupancy, OTLP export, and phase
  timings that split each native return. `/dgxm/metrics` adds step time,
  native-return latch and faults, and per-port rails; the finish record adds
  topology, table row, quant, kernel and pins. Monarch's profilers stay off.
- A failed native read latches native return off for the session
  (TROUBLESHOOTING #115). Doctor adds `listener generation` and `worker policy`
  rows and, like `dgxm restart`, names why a source probe failed. Fix partial
  `dgxm diagnostics` captures, `dgxm top` rates and phases, sidebar refresh
  after a reset, a Reset that raced a loader preflight and stale ledger temp
  files. Load profiles live in `~/.cache/dgx-monarch/profiles/`.

### Development

- CI type-checks under `check_untyped_defs`; canaries cover pins, scale replay,
  LoRA bakes and local actors. The sweep labels pinned cells and CFG 1 cfg cells
  under FSDP as refusals; the matrix runner records waivers and refusal classes.
  `tools/make_pin_probe_lora.py` and `rdma_return_bench.py --timing` are new.

### Limits

- Native latent RDMA stays off by default; [selected-rail checks](docs/VALIDATION.md#native-rdma) keep their
  recorded scope. Not yet run on hardware: FSDP LoRAs on H3, LTXAV or Anima, the
  credited Flux2 proof, return timing, clean cancellation and Kroma's batch-2 `dp2+fsdp`.
- Kroma keeps Ulysses: its cfg2 failed the same-math bar on 2026-10-16, so Krea2's cfg2 row
  excludes it, even when `family_adapter` names `krea2`, and the sweep labels Kroma cells to match.

## [1.1.0] - 2026-10-11

### Everyday use

- Show health separately from activity in the dashboard and browser. Healthy
  rendering reads READY / RENDERING with a wait instruction. Preserve legacy
  readiness JSON and recordings, and explain activity that CLI status does not
  observe. Unknown or blocked evidence remains visible.
- Add opt-in `dgxm launcher` access from a normal terminal, bound to the selected
  environment and cluster config. Preserve existing commands and make identical
  reruns a no-op. Setup verifies PATH resolution and the dashboard endpoint.
- Launch ComfyUI alongside its dashboard with `--with-top`, including from the
  desktop shortcut. Preserve foreground logs and terminal signals, and close
  only the driver and dashboard owned by that launch.
- Add a MiniMax H3 workflow that saves H.264/AAC MP4 at 24 fps. Keep the existing
  separate-frame/audio workflow. The catalog now contains 59 workflows.

### Installation and updates

- Add an optional fleet-wide Sol-Attention installer with a reviewed package
  plan and protected runtime checks. Keep the explicit GPU dense-control smoke
  separate from installation. Diagnose dependency requirements, Python headers
  and compiler caches; document the accuracy waiver and mesh recycling.
- Accept proven editable metadata companions and preserved core-library links
  during Sol maintenance. Keep installed-file ownership authoritative and reject
  ambiguous metadata, unsafe replacements and changes to protected packages.
- Derive the Torch install constraint from distribution metadata while retaining
  runtime/CUDA checks. Preserve working Torch builds and report useful package
  ownership details when verified updates refuse an installation.
- Support the verified color-matcher 0.6.0 test-data layout in TorchMonarch
  inventory checks, with a recovery command for older updaters. Keep checks for
  changed files, duplicate ownership and import shadows.
- Report Worker service health from fresh passive process and listener checks,
  separately from attached actor telemetry. Missing or failed observations
  remain unknown.
- Simplify guided setup and handoff: gather prerequisites before plan approval,
  validate private receipt paths and process-inspection capability early, and
  put launch commands and installation paths first. Detailed network auditing
  is optional; trusted isolation and operator acknowledgement remain required.
- Let users select a supported first-render model; Chroma is optional. Preserve
  recognized deletions of ComfyUI's two tracked placeholder files during setup,
  with a warning; other checkout changes still block it.

### Compatibility and verification

Existing node mappings, ordered inputs and defaults remain compatible. Core
runtime dependency pins are unchanged. An upgrade requires first-use checks
before cached identity-gate results can be reused.

[Operator acceptance](docs/VALIDATION.md#onboarding-and-operator-acceptance)
records the tested source, two-Spark execution and cleanup scope. Sol dense
kernel checks and a saved MiniMax MP4 are functional evidence, not sparse
attention or model-fidelity qualification. Native latent RDMA remains
**NOT RUN / HOLD**. The cuSPARSELt ARM64 packaging exception remains tracked in
[issue #5](https://github.com/Deen-Media/dgx-monarch/issues/5).

## 1.0.0

Initial release of DGX Monarch: distributed image and video generation in
ComfyUI, built for a pair of NVIDIA DGX Sparks.

### Rendering

- Split supported renders across both GPUs with sequence or CFG parallelism,
  or run independent prompts with Fleet.
- Shard supported model weights with FSDP when a checkpoint needs more memory.
  Text encoding, VAE decode and saving remain in the ComfyUI driver.
- Start from 58 example workflows, including Krea2, Ideogram4, MiniMax H3 and
  Qwen Image 2.1. [Model support](docs/MODELS.md) lists the tested checkpoints,
  precisions, inputs and parallel modes.
- Use automatic topology selection or choose an explicit layout. Slab
  residency and low-RSS LoRA handling offer memory savings where supported;
  first-use checks compare those paths before reuse.

### Installation

- Check dependencies with `tools/check_dependencies.py`. It verifies the
  official artifact before accepting the known upstream packaging exception;
  other dependency errors fail.
- Install from source into the Python environment used by ComfyUI, preserving
  its CUDA Torch build and building the pinned xFuser compatibility wheel.
- Configure both Sparks through guided setup with a reviewed plan, dependency
  and model checks, Worker service ownership checks, and saved receipts.
- Follow the repository's [setup skill](skills/dgx-monarch/SKILL.md), directly
  or through the [copyable README prompt](README.md#set-up-with-a-coding-agent).
  It covers discovery, approvals, installation, validation and recovery.
- Use the [first-render recipe](docs/QUICKSTART.md#first-distributed-render)
  for exact model files, pinned downloads, hashes and distributed settings.
  A fresh-agent trial on two Sparks completed saved Chroma renders and a
  non-destructive setup rerun. [Installation results](docs/VALIDATION.md#fresh-agent-installation)
  describe the tested baseline, reused components and limits.

### Operations

- Inspect the pair with Doctor, status, the ComfyUI sidebar and the terminal
  dashboard. Diagnostics distinguish failed checks from missing information.
- Apply verified updates with coordinated Worker activation, source checks,
  Doctor and a cluster smoke test. Prior releases and transaction records
  support recovery, including when a Worker shares the driver's Spark.
- Check capacity before loading and confirm owned actor cleanup before reuse.
  Worker services remain running when ComfyUI closes; stopping them is a
  separate operator action.

### Development

- Run CPU checks on GitHub-hosted x64 runners with Python 3.11 and 3.12, and
  ARM64 with Python 3.12. The x64 jobs also check package contents and CLI
  installation; ComfyUI canaries check upstream compatibility.

### Limits

- PyTorch still pins the NVIDIA cuSPARSELt ARM64 wheel with a platform-tag
  error. The [dependency checker](docs/TROUBLESHOOTING.md#109-pip-check-reports-cusparselt-is-not-supported-on-this-platform)
  verifies and reports this exception without changing installed packages.
- Support and measured speedups apply to the configurations listed in
  [Model support](docs/MODELS.md), [Benchmarks](docs/BENCHMARKS.md) and
  [Validation](docs/VALIDATION.md). A workflow template does not establish
  accuracy for every precision, LoRA, attention kernel or memory mode.
- FSDP is a capacity option and can be slower. Optional memory optimizations
  have their own checks and restrictions; failed comparisons do not grant
  support for them.
- The inter-node network must be isolated and source-restricted. The Worker
  API has no peer authentication; follow the
  [fabric requirements](SECURITY.md#fabric-trust-boundary).
- Native latent RDMA remains **NOT RUN / HOLD** and is off by default.
  Latents return through actor messages; distributed rendering uses NCCL.
- A failed reply channel can require a fresh ComfyUI or driver process after
  confirmed actor cleanup. See [Troubleshooting](docs/TROUBLESHOOTING.md).
