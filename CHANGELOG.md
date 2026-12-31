# Changelog

## [Unreleased]

## [1.5.1] - 2026-12-31

**Upgrading from 1.5.0.** Stop ComfyUI, run `dgxm update --verify` and start ComfyUI
again ([INSTALL](docs/INSTALL.md#upgrading-from-150)). No dependency changes. Every
combination runs its first-use Gate again, and memory consents are asked for once more.
On four Sparks many renders move to `uly4` and so give another picture for the same seed.

### Everyday use

- Two new templates make 77: Ideogram 4.6 text to image at 4 MP and image
  editing, both with Magic Prompt, on ComfyUI 0.48.0 or newer. On both Sparks
  the BF16 file gives the picture of ComfyUI's own nodes on one GPU
  ([Models](docs/MODELS.md#model-ideogram46)).
- Studio opens and runs workflows with ComfyUI's row nodes, such as Load LoRA
  (Text Encoder). It refused every one before. Dynamic slots are the one
  field type it still refuses ([#124](docs/TROUBLESHOOTING.md#124-studio-refuses-a-submission-retry-upload-cancellation-operation-or-update)).
- On four Sparks `auto` takes `uly4` for every render of one model that it can
  count and whose heads split four ways, not only where a stream pads. It gives
  one GPU's picture, where `uly2+ring2` came close. This rests on a community
  report, not on runs here ([Models](docs/MODELS.md#checking-the-four-spark-uly4-fold)).
- `uly2+fsdp` on four or more Sparks no longer lets two kinds of GPU traffic
  overlap. A community user saw 7 of 22 such renders hang on 1.5.0, and none of
  27 with a wait like the one added here. Only Qwen-Image 2.1 was tried, and this
  release itself has not run on four Sparks
  ([#13](docs/TROUBLESHOOTING.md#13-uly2fsdp--ring2fsdp-render-deadlocks-hangs-no-error)).
- 14 video templates of Wan, HunyuanVideo 1.5 and Kandinsky 5 now have a full
  render on two Sparks with their shipped settings. After its first two steps
  each gave exactly one GPU's result
  ([Validation](docs/VALIDATION.md#video-templates-2026-12-31)).
- MiniMax-H3-Image is hardware-tested over all its steps. Its files pin an
  approximate attention that one GPU keeps and two Sparks drop, so the two give
  different pictures ([Models](docs/MODELS.md#model-minimax-h3-image)).
- Choosing `cfg2` with Ideogram 4.6 now names the layouts that run it. It asked
  for a second model, which 4.6 does not have.
- The advice for a stock Load LoRA behind a DGX Monarch loader also names Load
  LoRA (Text Encoder), for a LoRA that belongs to the text encoder alone.

## [1.5.0] - 2026-12-31

**Upgrading from 1.4.0.** Follow [INSTALL](docs/INSTALL.md#upgrading-from-140) in its order: the first update runs
the 1.4.0 updater. Before it, install `nvidia-ml-py` for the driver and every
Worker, check that `sageattention` loads or is absent, and move unit drop-ins
away: `dgxm up` and `dgxm restart` now refuse a Worker unit that has a drop-in,
or another file, such as a renamed copy, in a drop-in folder ([#90](docs/TROUBLESHOOTING.md#90-install-service-or-uninstall-refuses-an-existing-worker-unit)), and on
plain source directories they and `dgxm down` refuse a unit that `dgxm` did not
write, a masked one and one run from another file. Step 1 there has a command
that finds the `cluster.toml` entries this release newly refuses. Release slots
take only `dgxm update --verify` ([#118](docs/TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)). Bring every host to one ComfyUI
commit, 0.45.0 or newer, and restart ComfyUI. Every combination runs its
first-use Gate again ([#114](docs/TROUBLESHOOTING.md#114-every-combination-runs-its-first-use-gate-again-after-an-update)). A Sol-Attn waiver granted on 1.4.0, and any
consent granted there for a render with a LoRA, are asked for once more. Add the
new `[worker_args]` keys `int8_gemm`, `fp8_matrix_mult` and `worker_vae_decode`
only when every checkout runs this release. Numbers such as #90 link to
[TROUBLESHOOTING](docs/TROUBLESHOOTING.md).

### Everyday use

- [Studio](docs/STUDIO.md#working-with-workflows) is a supported interface now. Generate checks and starts a job in one
  action and names the field that blocks it; Grids, Fleet and Operations sit
  under Utilities. New are a Duration control for MiniMax H3 and LTX, Remove in
  Library, video previews, and whole numbers that keep every digit. A refused
  prompt names the node and input at fault, and a job that ComfyUI queued
  without one of its outputs says so, in Grids too.
- Studio's gate inspection, receipts and command output show model file names
  with several dots, in a subfolder or of any model type, and hide a host's
  address also before a colon, a port or a full stop. Its consent review shows
  the same figures as the panel in ComfyUI, and Grids refuse an axis that the
  draft's LoRA stack would write over. Studio and `dgxm` now call ComfyUI under
  `/api`, so a proxy that lets single paths through needs those.
- Four new templates make 75: MiniMax-H3-Image (two, with the prompt expander
  off, [#153](docs/TROUBLESHOOTING.md#153-a-render-refuses-because-the-prompt-expander-is-on-with-an-empty-task-prompt)), p-h3-image and Wan 2.2 TI2V 5B. The pack copies missing demo
  inputs into ComfyUI's input folder unless `DGXM_DEMO_INPUTS=off`, and the
  Z-Image DCT model downloads again.
- Generate Text with a Qwen3.5 model, which the p-h3-image template runs as
  shipped, no longer stops with "Writable weights require prefetch" on ComfyUI
  0.48.0 and newer started with `--disable-async-offload`, as `comfy-driver.sh`
  starts it ([#164](docs/TROUBLESHOOTING.md#164-generate-text-fails-with-writable-weights-require-prefetch)).
- Nodes keep the name of a model or option that this ComfyUI lacks, and ComfyUI
  refuses the prompt until you choose another. The new Old model in the way card
  has Clear and retry, with an Always box and `DGXM_ALLOW_CLEAR_RETRY=1`
  ([#53](docs/TROUBLESHOOTING.md#53-a-render-failed-and-the-panel-is-asking-for-one-click)). A cancelled render no longer shows as finished.

### Installation and updates

- torchmonarch moves to 0.8.0 and torch to 2.15.0 ([#143](docs/TROUBLESHOOTING.md#143-under-torch-215-an-actor-dies-when-it-builds-its-first-process-group)). Stock xFuser 0.8.0
  replaces the patched build, which still runs; move every host to it after the
  first update, not before. Worker setup refuses any other build ([#104](docs/TROUBLESHOOTING.md#104-worker-setup-refuses-the-installed-xfuser-or-doctor-warns-about-it)).
- torch 2.16, the newest on 2026-12-29, does not run: yunchang 0.6.4, which
  xFuser's attention needs, does not load on it. Worker setup and doctor now say
  so and name torch 2.15.0 ([#163](docs/TROUBLESHOOTING.md#163-worker-setup-refuses-torch-216-or-doctors-yunchang-row-fails)); before, setup ended in a bare error and
  doctor said ok.
- The INT8 kernel needs the Python headers on every host ([#138](docs/TROUBLESHOOTING.md#138-the-log-shows-an-int8-gemm-warning-and-int8-renders-run-stock-cutlass)). A driver you
  start your own way needs `MIMALLOC_PURGE_DELAY=0` and
  `MIMALLOC_PURGE_DECOMMITS=0` ([#146](docs/TROUBLESHOOTING.md#146-a-worker-keeps-a-dropped-models-host-memory-and-the-next-load-is-priced-short)).
- Once 1.5.0 is installed, a verified update switches one host at a time and
  brings the old release back when the new Workers refuse to start or fail a
  check, also when your own terminal or ssh session is gone. It refuses before
  any Worker stops when another account's Worker holds a host's address, and
  names the cause and the state of the hosts when it stops or you interrupt it
  ([#118](docs/TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update), [#155](docs/TROUBLESHOOTING.md#155-a-verified-update-refuses-foreign-distribution-inventory-is-ambiguous)). Plain update refuses when it cannot tell whether a ComfyUI
  runs ([#70](docs/TROUBLESHOOTING.md#70-dgxm-update-gate-or-top-misses-a-comfyui-driver-on-a-custom-port)). `dgxm setup` names the real cause before it installs, and a
  blocked dry run exits 0 with `ready` false. `dgxm sol-install` refuses a
  sol-attn built from another commit until you uninstall it ([#84](docs/TROUBLESHOOTING.md#84-a-sol-attn-render-refuses-with-a-waiver-card-or-stalls-on-its-first-call)).

### Compatibility and verification

- Existing nodes, inputs and Gate protocol 14 stay. A PASS now names the torch,
  CUDA and xFuser builds and the ComfyUI commit, so a change of any of them runs
  the Gate again. Sampler Custom and two-model renders run it too ([#61](docs/TROUBLESHOOTING.md#61-the-first-render-took-minutes-and-the-next-one-took-seconds)); a
  graph with nothing to compare skips its proof renders ([#66](docs/TROUBLESHOOTING.md#66-the-gate-says-inconclusive-on-a-graph-with-no-lora)). Workers on two
  dgx-monarch builds refuse to render ([#8](docs/TROUBLESHOOTING.md#8-version-skew-between-hosts)).

### Rendering

- **The same seed can give another picture once**: with a LoRA, on Anima, on
  Ulysses, ring, cfg2 or data parallelism in some cases, where `auto` now picks
  another layout, and with some NVFP4 files. Steps 14, 19, 26 and 31 to 33 of
  [INSTALL](docs/INSTALL.md#upgrading-from-140) list the cases; the corrected renders stand below.
- New: [MiniMax-H3-Image](docs/MODELS.md#model-minimax-h3-image), p-h3-image with its node ModelSamplingMiniMaxH3 (DGX
  Monarch) ([#144](docs/TROUBLESHOOTING.md#144-a-p-h3-image-render-or-modelsamplingminimaxh3-dgx-monarch-refuses)), UltraTex LoRAs for FLUX.2 Klein 9B ([#148](docs/TROUBLESHOOTING.md#148-a-render-with-ultratex-conditioning-refuses-on-cfg2-dp2-ring-or-a-wider-mesh)), Ideogram 4 and
  4.6 on ComfyUI 0.48.0 or newer, MiniMax H3 Context Windows (DGX Monarch) for
  long clips ([#142](docs/TROUBLESHOOTING.md#142-a-render-with-minimax-h3-context-windows-dgx-monarch-refuses)), and latent noise masks on MiniMax H3.
- Both CogVideoX 1.5 templates rendered noise, on 1.4.0 too, and the start image
  was about 2 times too weak. The new node Model Sampling Discrete (DGX Monarch)
  mends the first; without it an ordinary sampler refuses. Open the template
  again or rewire your own graph ([#160](docs/TROUBLESHOOTING.md#160-a-cogvideox-render-is-noise-or-refuses-for-want-of-model-sampling-discrete-dgx-monarch)). Text to video now renders at 1360x768
  and takes longer.
- The Chroma template sets its creator's shift 1 with the new node Model
  Sampling AuraFlow (DGX Monarch), and the Wan Bernini-R prompt starts with the
  fixed task sentence of ComfyUI's graphs. Both pictures change; do the same in
  your own graphs.
- With comfy-kitchen 0.2.40, 0.2.41, 0.2.44 or 0.2.45, INT8 ConvRot files run a
  Triton kernel with identical output, 16 to 25 percent faster than 0.2.40's own
  on MiniMax H3 and Wan-Animate 2 ([comparison](docs/VALIDATION.md#int8-gemm-kernel-comparison-2026-10-28-and-29)). On MiniMax H3 the stock kernel
  of 0.2.45 is as fast. `int8_gemm = "cutlass"` with `DGXM_INT8_GEMM=cutlass`
  turns it off ([#138](docs/TROUBLESHOOTING.md#138-the-log-shows-an-int8-gemm-warning-and-int8-renders-run-stock-cutlass)).
- `worker_vae_decode = "auto"`, off by default, splits a video's VAE decode over
  the Workers where that is faster. [MODELS](docs/MODELS.md#worker-assisted-vae-decode) gives each decoder's least size and
  the memory it needs. A decode splits on Python 3.11, 3.12, 3.13 and 3.14 only
  ([#140](docs/TROUBLESHOOTING.md#140-a-vae-decode-did-not-split-over-the-workers)). Leave `fp8_matrix_mult` alone on GB10, where `"on"` renders plain
  FP8 files as noise ([#141](docs/TROUBLESHOOTING.md#141-fp8-renders-run-no-faster-than-bf16)).
- One Spark takes a MiniMax H3 clip of 362 frames at 1344x768; short clips are
  priced higher ([#56](docs/TROUBLESHOOTING.md#56-minimax-h3-render-refused-activation-footprint-preflight)). Before a memory refusal the driver unloads its models
  and the Workers free their caches ([#93](docs/TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)), and a capacity consent keeps slab
  residency ([#5](docs/TROUBLESHOOTING.md#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc)).
- A queue that 1.4.0 admitted can refuse, because more is priced: all the driver
  still has to load, a model that Sparks sharing a render have yet to load, 6.75
  GiB more for LTX on each such Spark, and an LTX noise mask, which a start
  image or a guide sets too, with 0.6 to 18.6 GiB ([#52](docs/TROUBLESHOOTING.md#52-driver-side-footprint-preflight-refused-a-render), [#79](docs/TROUBLESHOOTING.md#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency), [#82](docs/TROUBLESHOOTING.md#82-a-minimax-h3-guide-refuses-at-the-loader-node-for-its-encode)). A
  Spark's driver counts MemAvailable less 7.6 GiB as free ([#12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- A LoRA change is priced as a swap: on Wan-Animate 2 a new strength needs about
  8.7 GiB where it needed 38.6 GiB. With `lora_low_rss` off, a load is priced
  with its bake, and a pair where a Spark is still short refuses before its
  first step ([#12](docs/TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
- The sample deadline grows with the work, up to six hours, for MiniMax H3, Wan
  SCAIL, SCAIL-2 and Wan-Animate 2 ([#139](docs/TROUBLESHOOTING.md#139-a-long-render-fails-with-timeouterror-when-the-sample-deadline-passes)). `compile_dit` keeps slab on
  families it leaves eager, and its cache across reboots ([#14](docs/TROUBLESHOOTING.md#14-first-render-pauses-9-s-with-compile_dit-on)). Cancel stops
  every Worker at one step, or each data-parallel group at its own, and the
  fleet and its loaded models stay for the next render, except where native
  latent RDMA, off by default, still holds a finished result.
- `auto` takes Ulysses in place of cfg2 for some prompt pairs of Chroma, Krea 2,
  Qwen-Image, Boogu and Radiance on two Sparks, and `uly4` for MiniMax H3 and
  odd batches of most families on four ([#49](docs/TROUBLESHOOTING.md#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence)). For OmniGen2 FP16 it takes cfg2
  where ring2 would refuse the prompt. cfg2 runs more lists of prompts ([#97](docs/TROUBLESHOOTING.md#97-a-cfg2-render-refuses-saying-the-model-call-does-not-split)).
  On one GPU a checkpoint's own attention pins run without a waiver ([#117](docs/TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel)).
- New refusals of what gave a wrong picture or failed late: a padded ring on
  nine families until you grant its waiver; cfg2 for two models with different
  sampling settings; block patches, masks and hooks that a split layout cannot
  apply ([#72](docs/TROUBLESHOOTING.md#72-a-distributed-render-refuses-a-comfy-attention-patch-or-nag-style-hook)); references with `index_timestep_zero`, before the model loads
  ([#97](docs/TROUBLESHOOTING.md#97-a-cfg2-render-refuses-saying-the-model-call-does-not-split)); `dpm_adaptive` on `+fsdp` with data parallelism ([#156](docs/TROUBLESHOOTING.md#156-dpm_adaptive-refuses-under-a-data-parallel-layout-with-fsdp)); a forced
  `family_adapter` that does not fit ([#154](docs/TROUBLESHOOTING.md#154-a-forced-family_adapter-refuses-a-model-its-adapter-does-not-take-under-auto)); before the model loads, a batch
  that data parallelism cannot split, from four more Wan start nodes ([#16](docs/TROUBLESHOOTING.md#16-single-preset-refuses-because-the-latent-batch-does-not-divide-dp)),
  and an INT8 PixelDiT file on a split layout; before the first step, a
  `batch_index` list that does not fit a data-parallel batch, a picture size
  that WanDancer cannot render with audio ([#162](docs/TROUBLESHOOTING.md#162-a-wandancer-render-with-audio-refuses-the-picture-size)), and a Wan-Animate 2 size or
  an OmniGen2 prompt that the Sparks cannot share evenly ([#77](docs/TROUBLESHOOTING.md#77-a-chroma-omnigen2-or-z-image-usp-render-refuses-a-mask-or-sequence-length)); an unreadable
  header ([#152](docs/TROUBLESHOOTING.md#152-a-render-refuses-because-the-header-gate-could-not-read-the-checkpoints-header)); the `spark` kernel on cfg2 and dp2, and on one GPU where a
  LoRA sets it ([#117](docs/TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel)); `FA` or `FA3` without its package ([#104](docs/TROUBLESHOOTING.md#104-worker-setup-refuses-the-installed-xfuser-or-doctor-warns-about-it)); a Gate
  ledger file that is a link ([#5](docs/TROUBLESHOOTING.md#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc)); several Qwen Image 2.1 targets on Ulysses.
- Fixed, renders that differed from one GPU or from the first one: a later ring
  render of the same seed ([#161](docs/TROUBLESHOOTING.md#161-a-later-ring2-render-of-a-seed-differs-slightly-from-the-first-one)); the norms of the Wan models at some sizes,
  and, by the source and not by a render, those of HunyuanImage 2.1 and
  HunyuanVideo 1.5 at small sizes on ComfyUI 0.45.0 and 0.46.0; a split tiled
  decode and upscaled reference latents, which lost their memory order, both by
  the source and not by a render; Anima with several frames on Ulysses; two
  models on cfg2 with an area on the negative alone or a hook LoRA on the
  negative; an empty latent beside an encoded one under data parallelism; and
  the second stage of a split schedule in Sampler Custom, which began without
  noise.
- Fixed, renders that failed: Lens with an empty prompt or negative; Qwen Image
  2.1 with more than 10 references, or on cfg2 with its cache on `auto`
  ([#134](docs/TROUBLESHOOTING.md#134-a-qwen-image-21-ulysses-render-with-the-cache-device-auto-refuses-on-comfyui-503d785f0-or-later)); LoRA keys that ComfyUI renames, or that lie under `net.` or
  `model.model.`, on `+fsdp`; a sampler that ends in float64; a custom sampler
  that reports no prediction, on a video with audio; Sampler Custom with a
  schedule of no steps, such as Basic Scheduler at denoise 0, or with LCM
  Upscale; a KSampler Pipeline or Fleet sweep with one batch index for several
  rows; `TORCH_EFFICIENT` on a ring; and slab residency on a Python without
  `os.memfd_create`, such as uv's builds ([#22](docs/TROUBLESHOOTING.md#22-a-previous-model-load-could-not-be-cleaned-up--model-reuse-is-blocked)).
- Fixed, waiting and asking: a stopped process that holds a lock no longer holds
  up every render ([#35](docs/TROUBLESHOOTING.md#35-identity-gate-reports-errorinconclusive-after-a-prior-pass)); a Spark that fails in the middle of a render ends it
  after 30 s, by name ([#86](docs/TROUBLESHOOTING.md#86-a-render-error-says-the-fleet-stalled-or-a-worker-refuses-with-a-poisoned-cuda-context)); a second cluster file on the same Workers
  attaches again after `dgxm restart` ([#65](docs/TROUBLESHOOTING.md#65-dgxm-status-and-dgxm-doctor-are-green-and-every-attach-still-fails)); a damaged consent memo mends
  itself ([#157](docs/TROUBLESHOOTING.md#157-a-consent-click-says-the-consent-memo-could-not-be-read-or-every-consent-is-gone)); a granted capacity rescue holds on the first queue after a
  fleet reset; and the Sol-Attn waiver is asked for each model that runs
  ([#55](docs/TROUBLESHOOTING.md#55-rendering-under-an-accuracy-waiver-and-what-the-stamp-means)).

### Operations

- A ComfyUI that stays up reaches a Worker again after up to a day. A lost
  Worker is named in plain words, and the next render starts a new fleet without
  a ComfyUI restart ([#4](docs/TROUBLESHOOTING.md#4-supervisionerror--process-exited-with-non-zero-code), [#69](docs/TROUBLESHOOTING.md#69-worker-bring-up-is-interrupted-during-spawn-rollback-or-client-lease-startup)). If one host's Worker service alone restarted
  unnoticed, the next KSampler render refuses and names `dgxm restart` ([#2](docs/TROUBLESHOOTING.md#2-every-attach-times-out-after-one-failed-attach)).
- Closing ComfyUI stops the actors without an error in the log; after SIGTERM or
  a kill they can stay for up to five minutes and keep their memory; `dgxm
  restart` ends them at once, with every other render on these Workers. Queued
  renders print nothing, except one refusal if the process is still alive 30 s
  after a waiting render started ([#51](docs/TROUBLESHOOTING.md#51-a-worker-actor-outlives-its-client-and-holds-tens-of-gib)). `auto_heal` restarts Workers only when
  no host has a live actor ([#1](docs/TROUBLESHOOTING.md#1-attach-fails-with-mesh_attach_config_timeout)).
- `dgxm up`, `down`, `restart`, `install-service` and `uninstall` exit 75 when a
  host did not confirm, and touch only Workers of your own account ([#76](docs/TROUBLESHOOTING.md#76-an-operator-workflow-refuses-reports-unknown-or-leaves-worker-services-stopped)).
  `dgxm restart` checks every host before it stops one; it still ends every
  render on these Workers.
- A mesh build refuses `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT` and its metrics and
  traces twins, Monarch stop limits above 90 s together, and a changed
  `HYPERACTOR_CHANNEL_RECONNECT_TIMEOUT` ([#119](docs/TROUBLESHOOTING.md#119-a-mesh-build-or-worker-start-refuses-on-an-ambient-environment-variable)). Config loading refuses
  duplicate hosts and `[fabric.*]` keys that write files or run programs.
- Worker switches, `DGXM_SKIP_NODE_PACKS` among them, go into [`worker.env`](docs/CLUSTER.md#setting-a-worker-side-variable).
  Workers read `extra_model_paths.yaml` ([#158](docs/TROUBLESHOOTING.md#158-was-not-found-here-for-a-model-the-driver-lists-or-a-worker-that-cannot-read-extra_model_pathsyaml)). Occupancy metrics are gauges,
  GPU and actor series carry `worker_index`, and `--host` takes `HOST:PORT`
  only.
- Doctor adds rows for xFuser, yunchang, the INT8 and FP8 kernels, NCCL, the
  driver's memory reading, the VAE decode and the Worker account, and exits 75
  for a Worker service it cannot judge. Studio's service refuses a unit it did
  not write ([#132](docs/TROUBLESHOOTING.md#132-dgxm-studio-up-refuses-or-the-always-on-studio-does-not-start)), and `dgxm-studio --config` a cluster.toml that is a link
  or that another account can write ([#123](docs/TROUBLESHOOTING.md#123-studio-refuses-to-start-or-refuses-the-browsers-host-origin-or-token)). A Studio update refuses while
  ComfyUI's queue holds a prompt or does not answer ([#124](docs/TROUBLESHOOTING.md#124-studio-refuses-a-submission-retry-upload-cancellation-operation-or-update)).

### Development

- CONTRIBUTING says what a report from more than two Sparks must carry,
  `scripts/test_cpu.sh` runs CI's gate checks first, and CI uses torch 2.15.0.

### Limits

- Two Sparks ran the update from 1.4.0 on 2026-12-25, and renders on ComfyUI
  0.50.0 from 2026-12-26 to 2026-12-30, stock xFuser 0.8.0 and the corrected
  CogVideoX 1.5 and Chroma templates among them. On an earlier build of this
  release Studio ran jobs and its driver buttons there. Its page as shipped was
  tested on a CPU fixture only, and what Studio costs is not measured
  ([acceptance record](docs/STUDIO_ACCEPTANCE.md)). CPU tests alone hold some fixes,
  such as the memory order of a reference latent, the norms of the Hunyuan models
  on ComfyUI 0.45.0 and 0.46.0, and one of Worker recovery. All templates ran on two
  Sparks on 2026-12-30, at one step and compared with nothing, the two LoRA templates
  with LoRA files made up for the test
  ([record](docs/VALIDATION.md#release-test-2026-12-30)). Not tested: a
  card with its own memory, a fresh ARM64 pair and four machines. Native latent
  RDMA stays off by default. VALIDATION has the details of the runs of
  [2026-12-27](docs/VALIDATION.md#candidate-runs-2026-12-27) and
  [2026-12-30](docs/VALIDATION.md#candidate-runs-2026-12-30).
- These runs compared a part of the model families with one GPU, most of them at
  one to four steps. Not compared on this build: among others LTX, the Wan 2.2
  14B models, Qwen-Image 2512, Ideogram 4.6 and most NVFP4 files.
- Some renders on two Sparks still differ from one GPU, most likely by rounding:
  cfg2 with a prompt and a negative of the same length, Krea2 NVFP4, Radiance
  with a list of negatives, OmniGen2 on `ring2`, and data
  parallelism with noise at each step, `dpm_adaptive`, samplers with their own
  noise code or NVFP4 files with no static input scale, where the picture can
  change ([#159](docs/TROUBLESHOOTING.md#159-a-data-parallel-render-of-an-earlier-seed-gives-another-picture-after-the-update)).
- ComfyUI 0.47 and 0.48 pin comfy-kitchen 0.2.42 and 0.2.43, where INT8 files
  run CUTLASS with a WARNING. MOSS-Image INT8 files refuse a LoRA ([#129](docs/TROUBLESHOOTING.md#129-a-moss-image-int8-grouped-int8-or-convrot-w4a4-render-with-a-lora-refuses-on-every-topology)), and
  its grouped INT8 and ConvRot W4A4 files refuse a split layout. With
  `--max-concurrent-workflows` above 1, a prompt that fits alone can be refused.
  On a card with its own memory `slab_weights` stays off.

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
