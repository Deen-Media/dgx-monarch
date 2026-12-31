# Validation

This page supports the model support and performance claims with measured
results and known limits. For installation, start with [Quickstart](QUICKSTART.md).
For a workflow, use [Model support](MODELS.md); for speed comparisons, use
[Benchmarks](BENCHMARKS.md).

All hardware results below used two DGX Sparks with GB10 GPUs. They cover the
stated models, settings and software, not every combination supported by the
code. The records span different builds and do not constitute a complete
retest of the current release.

- [Installation and recovery](#dependency-and-setup-checks): fresh environments,
  two distributed renders, setup reruns and restoration.
- [Image models](#image-models) and [video/audio models](#video-and-audio-models):
  measured accuracy and untested configurations.
- [Memory calibration](#memory-calibration): measurements behind capacity checks.
- [Lifecycle](#lifecycle): cleanup, interruption and failure recovery.
- [Native RDMA](#native-rdma): selected-rail return checks and full-sampling limits; disabled by default.

## Monarch dependency migration

On October 12, 2026, an isolated official ARM64 TorchMonarch 0.7.0 wheel
loaded its native RDMA bindings with the existing Torch 2.12.0+cu132 stack.
The release wheel was built with Torch 2.14.1/CUDA 13.2; the check retained
the installed Torch version and dependencies. The empty native RDMA action
constructor succeeded without initializing a GPU or fabric manager.

Local CPU actor checks exercised child import identity, concurrent endpoint
dispatch, observer timeout and reobservation, lazy Future execution, terminal
Future timeout, and deferred ProcMesh stop. The GPUWorker dispatch-contract
probe also completed on a local CPU actor: status and cancellation remained
responsive during a busy operation, and the actor survived cancellation.
The production driver preparation and actor bootstrap helpers also launched
a real local CPU child after Monarch had already been imported. Driver and
child reported the same validated transport identity and native readback;
neither process imported Torch. The owned ProcMesh stopped successfully.
An explicit local OTLP check used the actual native provider and a temporary
loopback HTTP collector. The collector received a phase counter value of one
and a histogram with one observation totaling 0.25 seconds. After disabling
DGX metrics, 100 further local records were not exported; the DGX exporter
thread and test collector stopped. This does not claim shutdown of Monarch's
upstream provider or acceptance of a remote collector. Upstream log export
requires its separate explicit opt-in.
The full CPU suite passed 11,236 tests with 29 skips in 209 seconds on the
same overlay. Lint, full-package type checking, protected-test inventory and
refusal-ledger checks passed. Local Comfy CPU canaries checked 248 touchpoints,
86 templates and synthetic video export; these did not load learned models.
These checks used a scratch dependency overlay; the live environment was
unchanged. They establish native load and local semantics, not CUDA execution,
paired-fabric performance, render fidelity, or multi-host recovery acceptance.

### GPU checks for the 0.7.0 migration

**October 12, 2026:** candidate [source `ad199a9`](https://github.com/Deen-Media/dgx-monarch/commit/ad199a9b7d7016cfb106a060bc9a48d5c7d851b9)
with TorchMonarch 0.7.0 was compared with the 0.6.0 baseline at
[source `7ba25b7`](https://github.com/Deen-Media/dgx-monarch/commit/7ba25b7512310cf89dff245b950d8f794c9d233b).
Both used Torch 2.12.0+cu132 and ComfyUI
[`e8665ca`](https://github.com/Comfy-Org/ComfyUI/commit/e8665ca8e4089ab917567cdb491308e1397663d4).
These are checks of the complete upgrade configuration on the two Sparks,
with actor messaging for latent returns. They do not establish native RDMA
acceptance or isolate the effect of the Monarch dependency.

**October 13, 2026 UTC:** the shipped
[`dgx-monarch-krea2-t2i.json`](../example_workflows/dgx-monarch-krea2-t2i.json)
workflow completed without recipe changes. Only UI-to-API conversion and
private config/output locations differed. It used Turbo FP8 scaled, Qwen3VL
4B BF16, the Qwen image VAE, the original mouse prompt and blank negative,
1536×1536, seed 0, 8 steps, CFG 1 and euler_cfg_pp/simple. Auto mode selected
Ulysses 2 and the SAGE_AUTO policy through table row 11. The graph retained
its original first_use Gate and automatic residency settings.

The first-use slab cross-residency Gate passed with zero latent difference
across three two-step proof renders, taking 50.7 seconds. Its exact artifact,
source and capability context passed the public ledger integrity lookup.
After the requested render, both workers reported full loading with stock
cudaMalloc backing. One uncached 1536×1536 PNG decoded completely and showed
the intended mouse in visual review. Typed recycle, owned driver exit and
paired passive idle checks completed with persistent Workers unchanged.

The whole-prompt history interval was 145.737 seconds; the controller measured
146.134 seconds and the main eight-step sampling log reported 38.32 seconds.
These include different phases and establish no comparative speedup. SAGE_AUTO
selection is bound by context and logs, not a per-kernel trace. This is
functional acceptance of the shipped workflow and its recorded Gate; it is
not a stock-fidelity or cross-attention-kernel comparison.

The shipped
[`dgx-monarch-minimax-h3-mp4.json`](../example_workflows/dgx-monarch-minimax-h3-mp4.json)
also completed on October 13 UTC without recipe changes: 1344×768, 124 frames
at 24 fps, seed 0, 20 steps, CFG 1, res_multistep/simple, TORCH_FLASH, pruned INT8 DiT,
NVFP4 Qwen3VL encoder and both original VAEs. Only API conversion, consistent
node identifiers and private config/output locations differed. Auto selected
Ulysses 2; first_use and automatic residency remained enabled. Both workers
reported full loading and stock cudaMalloc backing after sampling.

The resulting MP4 passed complete CPU decoding: 124 H.264 frames at the exact
canvas/rate and AAC 32-kHz stereo audio, with 165,888 decoded sample frames
(165,334 expected plus 554 AAC tail samples). Four preview frames showed a
plausible glassblowing sequence; audio quality was not assessed by listening.
The two first-use proof renders took 133.4 seconds and remained
INCONCLUSIVE/no_material, granting no optimization PASS. Existing Sol-only
consent was carried unchanged; no actual use was observed in retained stamps
or logs, and raw per-rank waiver payloads were not retained. Typed recycle,
owned driver exit and subsequent paired idle checks completed with persistent
Workers unchanged.

The prompt history interval was 857.489 seconds, controller 858.884 seconds and
main sampling log 555.84 seconds; these are observations of different phases,
not a matched 0.6 comparison or a Monarch speedup. The 613 retained in-prompt
head samples peaked at 2,093 MHz, 63.55 W and 80°C, with minimum MemAvailable
43,578,156 KiB. Their largest gap was 205.28 seconds, so neither continuous cap
coverage nor an exact peak-memory claim follows. The post-run boot, cap unit
and service state matched the pre-run record.

The adapted controlled image recipe used Krea2 Turbo BF16, Qwen3VL 4B BF16 and the Qwen
image VAE at 1024×1024, 8 steps, CFG 1, Euler/simple, native shift 1.15 and
explicit TORCH_FLASH. A fixed prompt and zeroed negative conditioning were
used without prompt enhancement, with the identity Gate disabled for these
controlled comparisons. This was not the unchanged shipped Krea2 workflow.
Seeds 10041-10044 covered warmup and three
measured renders. Stock ComfyUI, DGX local and two-GPU Ulysses outputs matched
in decoded PNG pixels. Separate-process null controls covered stock only.
A candidate-only 1040×1040, one-step control also matched across those three
execution modes; it is not an eight-step or cross-version padding result.

The retained core set contains **31 renders and 57 exact pixel comparisons**,
checked with the unchanged [pixel comparator](../benchmark/sweep/compare.py).
Those pairs reuse the same outputs; they are not 57 independent experiments.
The comparisons comprise 18 pairings within the same topology across the
upgrade, 32 pairings across topologies, four stock process-null pairings and
three padding pairings. Decoded-pixel equality does not assert equality of
unsaved intermediate tensors or untested models and settings.

Warm whole-prompt history medians, excluding warmup, padding and status
observation, were:

| Execution mode | Baseline 0.6.0 | Candidate 0.7.0 |
|---|---:|---:|
| Stock ComfyUI | 17.547 s | 15.993 s |
| DGX local | 15.818 s | 15.820 s |
| Two-GPU Ulysses | 10.556 s | 10.627 s |

Each median uses three seeds. These are `execution_start` to
`execution_success` intervals, not kernel times or polling-inclusive controller
wall times. Stock timing also changed. The observations do not establish a
Monarch speedup or a statistically resolved performance regression.

A targeted interruption correctly refused recycling during active work and
interrupted the selected prompt, but retained one abandoned sample and did
not reach clean settlement within the observation budget. **Clean cancellation
acceptance remains unproven.** An explicit typed recycle stopped the owned
actors; fresh actors then completed an uncached recovery render in the same
driver. Its pixels matched the stock, local and Ulysses controls. The final
typed recycle and owned driver close completed, with the persistent Workers
preserved. This is explicit recovery evidence, not a clean-cancellation PASS.

A separate Krea2 RAW BF16 diagnostic at 1024×1024, 8 steps, CFG 1,
Euler CFG++/simple, TORCH_FLASH and `uly2+fsdp` passed the exact-context
`fsdp_clean_reload` Gate with identical latents and maximum absolute
difference 0. Its report and terminal ledger row agreed. This short RAW
recipe establishes that clean-reload proof only; it is not the representative
Turbo recipe, an external stock-pixel comparison or RAW quality acceptance.

Pipeline depths 1/2 and Fleet produced matching batched decoded images for
seeds 10042/10043, but differed from the single-image controls: NRMS
0.005310/0.006332 and maximum 8-bit pixel differences 24/44. A follow-up saved
the FP32 batch and verified each slice against earlier sequential and depth-1
actor hashes. Splitting that latent before VAE decoding matched stock, local
and Ulysses pixels exactly; decoding it together reproduced the earlier
pipeline/Fleet outputs in six comparisons. The difference is downstream of
matching sampled latent bytes, in the decode batch path, shape or associated
state. No specific kernel cause or blanket batched-pixel equality is established.

A reduced-canvas, adapted H3 workflow also completed: pruned INT8 DiT, NVFP4 Qwen3VL encoder,
video/audio VAEs, 512×320, 124 frames, 24 fps, 20 steps, CFG 1,
res_multistep/simple, TORCH_FLASH, Ulysses and seed 42. Complete CPU decoding
verified all H.264 frames and AAC 32-kHz stereo audio. Decoded audio contained
165,888 sample frames, including 554 AAC tail samples beyond ComfyUI's
165,334-sample input. Four preview frames showed plausible glassblowing;
audio quality was not assessed by listening.

The single H3 controller interval was 212.219 seconds, including loading and
two identity checks totaling about 23.2 seconds; observed sampling was
45.32 seconds. Its Gate remained INCONCLUSIVE/no_material with normal stock
residency, granting no optimization PASS. Existing Sol-only consent was carried
unchanged, with no actual use observed; raw actor waiver payloads were not
retained. No consent was created or changed. Head clocks stayed at or below
2,093 MHz in 192 prompt-interval samples against a 2,100-MHz cap; gaps reached
15.068 seconds, so this is not continuous coverage. Typed recycle, owned driver
exit and subsequent passive idle checks completed with persistent Workers
preserved. This is functional AV and cleanup evidence for the adapted
512×320 recipe, not unchanged shipped-workflow acceptance or a matched 0.6.0
fidelity or performance comparison.

Historical H3 timings used substantially different settings:

| Record | Shape and DiT | Pair timing and clock |
|---|---|---|
| September 0.6.0 t2va | 1344×768×124, FP8 scaled | 690.6 s cold / 564.5 s warm, whole-prompt polling |
| September 0.6.0 guide | 1344×768×124, INT8 ConvRot, guide at frame 62 | 772.8 s cold / 636.6 s warm, whole-prompt polling |
| Adapted 0.7.0 MP4 run | 512×320×124, INT8 ConvRot | 211.927 s prompt history / 212.219 s controller; 45.32 s sampling observation |
| Shipped 0.7.0 MP4 workflow | 1344×768×124, INT8 ConvRot, no guide | 857.489 s prompt history / 858.884 s controller; 555.84 s sampling observation |

All used 20 steps, CFG 1, res_multistep/simple and Torch Flash with Ulysses.
The historical rows had 6.3 times as many video pixels per frame as the
adapted 512×320 run. The shipped run matches their canvas, but model/guide,
prompt/seed, software and output paths remain unmatched; both pair records remained CHECK because their
audio comparator was missing. Exact historical graph/prompt/seed and full
model payload identities were not retained in the published records. No ratio
across these rows isolates Monarch or supplies a matched upgrade speedup.
See the [historical video measurements](BENCHMARKS.md#campaign-render-times-video-2026-09-27-to-2026-09-28-head-capped).

[Native return qualification](#native-rdma) has separate scope; the earlier
CPU-only and historical model records retain their original limits.

### Ownership and actor-start review (2026-10-13)

**October 13, 2026:** the review that
[TROUBLESHOOTING #112](TROUBLESHOOTING.md#112-the-torchmonarch-canary-reports-semantic-drift-against-a-new-release)
asks for compared two TorchMonarch 0.7.0 changes with the integration's
ownership rules: RDMA buffer drops that start at once, and shutdown timeouts
that cancel the rest of a stop. Ownership order is unchanged. The driver drops
its registration handles once after a completed read, sends the ACK only after
every drop is confirmed, and never retries a drop that failed or timed out;
since a timed-out drop may still be in flight, a retry could release it twice.
A timed-out `ProcMesh.stop` no longer finishes its remaining steps. In local
CPU runs on the pinned wheel, a zero deadline cancelled the stop before its
native step in 15 of 15 runs, and the procs kept answering until a fresh stop.
With a 10 ms deadline the Future still timed out in 10 of 10 runs, but the
native stop had already started and the procs were gone one second later. The
outcome of a timed-out stop is therefore unknown, as the integration already
assumes: it refuses another stop and any reuse, so procs that outlive a
cancelled stop are left to the actor reaper. The safety ladder stays ordered:
the reaper's 300 s lease grace, less one 30 s renewal interval, still exceeds
the 240 s teardown-token authority. The CPU smoke now asserts the zero-deadline
case on every canary run. It issues a second stop only to clean up its own
procs; production never does.

**October 13, 2026:** actor-start readiness was read against TorchMonarch
0.7.0's 30 s hold on messages to an actor that is still starting
(`HYPERACTOR_PENDING_ACTOR_DELIVERY_TIMEOUT`, upstream default). With a warm
page cache, a fresh driver's first queue built a two-actor fleet, one actor per
Spark, with the head under its 2,100 MHz GPU clock cap. The driver's
`readiness` phase recorded four observations totaling 3.921 s, the longest
3.519 s; `spawn` took at most 0.001 s and `attach` 0.005 s. The head actor's
journal shows about 5 s from its device line to the end of its custom-node
preload. The first held message, the readiness `status` call, answered in
about a tenth of the hold. No policy setting for the hold was added, because
the measured time is not within a factor of two of 30 s. A cold-cache start was
measured the same day, with dev `960d999` deployed. `drop_caches` ran on both
Sparks with the driver down, which left `Cached` at 1.3 GiB on the head and
0.7 GiB on the sibling at launch; the head was again under its clock cap. The
driver was ready after 10 s (5 s warm). The fresh two-actor fleet's
`readiness` phase recorded four observations totaling 4.622 s, the longest
4.151 s (3.519 s warm); `spawn` took at most 0.002 s and `attach` 0.016 s. The
render took 70 s in all, with no re-gate. The actor journals show 5 s on the
head and 6 s on the sibling from `Device: cuda:0` to `comfy bootstrapped`.
The first held message answered in about one seventh of the 30 s hold. The
decision stands: no policy setting for the hold.

## Onboarding and operator acceptance

**2026-10-11, source `09957d971441c59d4605092c064886c66841eb6e`, two DGX
Sparks with GB10 GPUs.** These checks preceded the v1.1.0 release commit;
they are not an exact-release-commit hardware retest.

Verified update completed with Doctor, an owned cluster smoke and exact
two-rank source readback. Worker startup identities and source files were
checked separately; persistent coordinator loaded imports were not directly
inspected. The fresh client reused existing dependencies: this was not a
clean-OS or independent dependency installation.

Optional Sol installation changed only `apache-tvm-ffi`, from 0.1.13.post3 to
0.1.14.post1, on both hosts; protected runtime file hashes remained unchanged.
Both GPUs executed `cute_sm120` on a 4,096-token BF16 dense control, with
relative L2 error **0.00298337** against PyTorch SDPA. This establishes kernel
execution, not sparse-attention or model fidelity.

The MiniMax MP4 workflow completed with **TORCH_FLASH, uly2, 512×320,
124 frames and 24 fps**. H.264 video and AAC audio streams were verified;
complete CPU decoding succeeded. The run carried an existing accuracy waiver;
no new waiver was created. Its identity gate had no LoRA/slab configuration to compare and remained
**INCONCLUSIVE**, not PASS.
This was functional output acceptance without an exact-fidelity comparison.

Headless rendering of actual Textual widgets showed **Health READY /
Activity RENDERING / Maintenance Wait**, then READY / IDLE / None. The combined
launcher's terminal handshake succeeded; native windows were not visually
inspected. Owned mesh recycle and driver/dashboard cleanup completed;
persistent Worker identities stayed unchanged and final idle checks passed.
Native latent-return RDMA was **NOT RUN / HOLD** in this October 11 record;
see the later [selected-rail checks](#native-rdma).

<a id="release-1-5-0-checks"></a>

## Release 1.5.0 checks

**2026-10-28 to 2026-11-15, two DGX Sparks with GB10 GPUs, the head capped at
2100 MHz throughout.** The hardware evidence for this release sits in the
feature records below, each naming the commit it ran on. The first nine items
ran through 2026-11-01, when the last code change was `4b71822`. The code has
changed since, as the [changelog](../CHANGELOG.md) lists, and the later
checks item names the records that followed. The release gate, release test
v5, first passed whole on dev `f297c70` on 2026-11-14
([record](#release-test-v5-f297c70)). The apex review's fixes of 2026-11-15
then merged as dev `07cc636`. They touch the cond batch exchange, the
`dpm_adaptive` refusal, the driver spend price, and Studio: what a workflow
load keeps, the companion's LoRA refusal, the field names and the bundle.
Release test v5 ran whole on `07cc636` on 2026-11-15 and passed
([record](#release-test-v5-07cc636)). A review of the whole 1.5.0 diff on
2026-11-16 then found faults in the driver's capacity prices, the consent
reader, the Workers' backup vote, Studio and the tools. Their fixes follow
`07cc636`. They are held by CPU tests and, where they reach, by the
[runs of 2026-12-25 to 28](#candidate-runs-2026-12-27) and
[of 2026-12-30](#candidate-runs-2026-12-30) (NOT RUN below). The release test ran
again on 2026-12-30, on the release candidate ([record](#release-test-2026-12-30)).
The gate renders every shipped template at
one step on the pair, so on `07cc636` it showed that no shipped template
changed status, first-use path or verdict with the apex review's fixes. Of
the apex review's fixes themselves it ran
one path, in its added cell: `dpm_adaptive` refused at the UNET loader under
`dp2+fsdp`. The main pass also ran the reworked spend price on its plain
path and the exchange on the pair's default group; the cases the apex
review's fixes change have run only in CPU tests and the Studio browser
rounds (NOT RUN below).

- INT8 GEMM kernel, 2026-10-28 and 29
  ([record](#int8-gemm-kernel-comparison-2026-10-28-and-29)): the render
  comparison ran the v1.4.0 build with the Triton kernel patched into every
  process, and every frame came out pixel-identical to stock CUTLASS: 1530
  saved frames of 24 cells and the 12 mp4 pairs of the other four. The vendored kernel then matched CUTLASS in 240 of 240 GPU
  cases, in a run whose commit the record does not name, and the merged
  option on dev `7404677` ran one short render per process kind, each process
  logging the kernel it took.
- Driver unload before a render-site refusal, 2026-10-29, on dev `d34d9b0`
  ([record](#driver-unload-before-a-render-site-refusal-2026-10-29)): the
  unload freed 19.0 GiB and let a refused render through, and a render that
  still did not fit refused with the readings taken after the unload.
- MiniMax H3 speed and memory at 5, 10 and 15 seconds, 2026-10-29 and 30
  ([BENCHMARKS](BENCHMARKS.md#minimax-h3-speed-and-memory-by-clip-length-2026-10-29-to-2026-10-30-head-capped),
  [activation record](#activation-across-clip-lengths-measured-2026-10-29-and-30)):
  both Workers on dev `e277238` and then `f129c62`, and the pair's first
  15 second renders on dev `50ad5e9`
  ([record](#the-15-second-render-measured-2026-10-29)). These rows time
  renders and read memory; none compares output.
- BF16 capacity rescue on the head, 2026-10-31, on dev `e4f23be`
  ([record](#activation-across-clip-lengths-measured-2026-10-29-and-30)): the
  61.7 GiB file rendered at 1344x768x124 as one rank beside the driver under a
  `DGXM_AUTO_RESCUE=1` consent, with both driver preflights off for the
  measurement, and the gate kept slab, INCONCLUSIVE with
  `cross_mode=CAPACITY`. The rescue attempts of 2026-10-30, before that
  change, ended refused
  ([record](#bf16-capacity-rescue-2026-10-30-a-recorded-limitation)).
- The refitted H3 price, 2026-10-31, on dev `4b71822` with both driver
  preflights on
  ([record](#activation-across-clip-lengths-measured-2026-10-29-and-30)): all
  three checks passed. The BF16 cell above rendered again in 1350.2 s with
  only `DGXM_AUTO_RESCUE=1` set, and the 362-frame cell rendered as one rank
  on the sibling alone in 5971.1 s and as one rank on the head beside the
  driver in 6351.0 s, where the 2026-10-29 fit refused it.
- Worker-assisted VAE decode on the pair, uly2
  ([record](#worker-assisted-vae-decode)), each pair of renders sampling the
  same latents: MiniMax H3 on dev `746a229` on 2026-10-31, 124 of 124 H.264
  frames identical by framemd5 and the AAC audio sample-identical, then on
  dev `4b71822` on 2026-11-01 with the decoder's frames saved as PNG, 124 of
  124 pixel-identical; Wan 2.1 T2V 14B, 33 of 33 frames, and LTX 2.5, 121 of
  121, pixel-identical on dev `4b71822` on 2026-10-31.
- FP8 compute paths, 2026-10-31, on dev `7b5b59e`
  ([record](#fp8-compute-paths)): 17 core cells. ComfyUI's FP8 matmul path
  rendered plain FP8 as noise in the actors and in the driver alike, and the
  Krea2 Turbo fp8_scaled file sampled 11 percent faster than BF16 at a
  one-step NRMS of 0.068.
- The item 6 probes, 2026-10-31 on the head
  ([record](#item-6-probes-nvfp4-gemm-and-sol-attn-2026-10-31)):
  comfy-kitchen's NVFP4 GEMM stays, and the Sol-Attn lever keeps the sol_attn
  package. The record names no dgx-monarch commit.
- Studio: the tester round 4 rows of 2026-10-30
  ([STUDIO_INTERFACE_QA](STUDIO_INTERFACE_QA.md#tester-round-4-checks-2026-10-30)),
  each run headless against the CPU event fixture on the bundle its own change
  built.
- Verified updates of both Workers on 2026-10-30 and 31 through `e4f23be`,
  `746a229`, `7b5b59e` and `4b71822`. Both Workers ran `4b71822` on
  2026-11-01, when `dgxm doctor` reported 49 checks and 0 failures. On
  2026-11-06 a verified update moved both to `79bb47e`, with doctor at 50
  checks and 0 failures
  ([TROUBLESHOOTING #155](TROUBLESHOOTING.md#155-a-verified-update-refuses-foreign-distribution-inventory-is-ambiguous)).
  For release test v5 on 2026-11-14 both Workers ran `f297c70`, with doctor
  at 51 checks and no failure before the pass, after its main pass and after
  its second leg ([record](#release-test-v5-f297c70)). For its pass on
  2026-11-15 both ran `07cc636`, with doctor at 51 checks and no failure four
  times: before the pass, after the main pass, after the second leg and after
  the added cell ([record](#release-test-v5-07cc636)). For the pass on
  2026-12-30 both ran the release candidate, and doctor found no failure: 57 checks
  before it, and 59 after its main pass and after its second leg. The two more were
  warnings, one for each Spark, of a Worker process whose driver was gone, because doctor
  asked 43 s after ComfyUI had ended. Those processes left by themselves about 80 s
  after it ended ([record](#release-test-2026-12-30)).
- Later checks, 2026-11-03 to 2026-11-15, each on the commit its record
  names: the other 32 cells of the 49-cell FP8 matrix
  ([record](#fp8-compute-paths-the-other-cells-2026-11-03)); Worker-assisted
  VAE decode on Wan 2.2 TI2V 5B and both HunyuanVideo VAEs
  ([record](#worker-assisted-vae-decode)); p-h3-image and Wan 2.2 TI2V 5B
  against stock ([p-h3-image](#evidence-p-h3-image),
  [Wan 2.2 TI2V 5B](#evidence-wan-2-2-ti2v-5b)); the ComfyUI 0.44.0 rows and
  the MiniMax H3 context windows ([record](#comfyui-0440-additions)); the BF16
  rescue under `DGXM_ALLOW_SLAB_RESCUE=1`, on the pair and on the sibling
  alone, and through the panel's card, on the pair and on the head beside the
  driver
  ([record](#bf16-capacity-rescue-2026-10-30-a-recorded-limitation)); the
  driver unload with a pipelined submission behind a render in flight
  ([record](#driver-unload-before-a-render-site-refusal-2026-10-29)); the
  capacity checks of 2026-11-05 ([record](#capacity-checks-2026-11-05)); the
  torch 2.15.0 ladder, steps 1 to 10 ([record](#torch-2-15)); host memory
  after a load ([record](#host-memory-2026-11-06)); the template release test
  through its pass on dev `79bb47e` ([record](#release-test-2026-11-04)); the
  fused AdaLN kernel switch and the cfg2 rows on equal prompt pairs
  ([fused AdaLN](#fused-adaln-switch-other-families),
  [cfg2 rows](#campaign-k-equal-pairs)); the Anima reading of 2026-11-10
  against stock that led to its text branch fix
  ([record](#anima-text-branch-fix)); the
  full Studio browser procedure of 2026-11-15 on the bundle of that day,
  `index-BFnkXPeL.js`
  ([STUDIO_INTERFACE_QA](STUDIO_INTERFACE_QA.md#browser-evidence-2026-11-15));
  the hardware of 2026-11-11 and the fixes it led to
  ([record](#fixes-2026-11-11)); the passes and proof blocks on the dev builds
  of 2026-11-11 to 14 ([record](#release-build-passes)); and release test v5,
  first on `40af2d7`, where it found the p-h3-image regression
  ([record](#release-test-v5-40af2d7)), then whole on `f297c70`, where it
  passed: of 75 templates, 73 rendered in the main pass and the 2 LoRA
  templates in its second leg, with no error
  ([record](#release-test-v5-f297c70)); and again whole on `07cc636`, the
  commit with the apex review's fixes, on 2026-11-15, with the same counts
  ([record](#release-test-v5-07cc636)).
- **NOT RUN:** the build and install check on the build this release ships;
  the ComfyUI 0.45.0 rows that compare against one GPU or run under
  comfy-managed residency ([record](#comfyui-0450)); the MiniMax-H3-Image rows
  its record lists as NOT RUN: the text to image template as shipped under `auto`,
  the edit template as shipped in a world of one GPU, the
  expander's picture stage, the empty expander's refusal, the edit template in
  the browser, the gate's two proof paths, cfg2 and dp2, the other text
  encoders, the sweep cells and a LoRA with a head-bank key
  ([record](#minimax-h3-image)); a MiniMax H3 split with too little memory free
  on the driver or on the Worker, which should end on the driver, and whether
  its 2 GiB reply budget binds; the BF16 rescue on
  the pair under `DGXM_AUTO_RESCUE=1`, and through the Auto-allow toggle on
  any layout; a Worker on ComfyUI 0.43 with context windows; the Studio checks
  the browser round could not make: a step count or a failure on the CPU
  fixture, a grant and retry under `--allow-management`, Reconcile in Queue
  for an unknown outcome, the review expiry at viewports other than 390×844,
  and Chromium, Safari, physical phones, assistive technology and GPU
  rendering; the eleven tester round 4 rows on this bundle; every layout at
  world 4; and the
  full sweep runbook. The rows of the dev builds of 2026-11-11 to 14 that did
  not run, the LoRA weights of a partly loaded one-GPU Worker among them, are
  listed with their reasons ([record](#release-build-not-run)). The sample
  deadline, the actors' cache release before a render-site refusal (the same
  release ran before the spend price's refusal in part A of proof block
  three: [record](#proof-block-0f133d8)), the gate's capacity check before
  its proof render, compile_dit's eager families and the inductor cache have
  CPU tests and no hardware record of their own. Each
  feature record below lists its own rows that have not run.
- **NOT RUN for the apex review's fixes of 2026-11-15**, each held by CPU
  tests. One path of those fixes ran on hardware, in the added cell of release
  test v5 on `07cc636` on two Sparks: `dpm_adaptive` named by a literal
  `sampler_name`, refused at the UNET loader under `dp2+fsdp`
  ([record](#release-test-v5-07cc636)). These did not:
  - The `dpm_adaptive` refusal in its other forms: Sampler Custom's SAMPLER,
    from KSamplerSelect or SamplerDPMAdaptative; the refusal at the sampler
    and at the Identity Gate node; and `dp2+fsdp`, `uly2+fsdp` and
    `cfg2+fsdp` on four Sparks or more.
  - The cond batch exchange over one data-parallel group on NCCL: over its
    sequence-parallel or cfg group under `uly2`, `ring2` or `cfg2` with dp2
    (four Sparks), and over xFuser's model replica group under
    `uly2+cfg2+dp2` (eight Sparks), whose communicator the exchange opens
    first. Two Sparks form neither layout; a multi-rank gloo test on one CPU
    covers the grouping and the unequal call counts.
  - A `dpm_adaptive` render to the end under `uly2`, `ring2` or `cfg2` with
    dp2 on four Sparks.
  - The driver spend price with a config file edited between queues, with an
    Init node whose `config_path` is a link, and with two Init nodes behind a
    lazy switch, before the loader or before its mesh input.
  - Studio's five apex rows at 1024x600 and 768x1024; Import JSON, the
    command palette, Fleet and a saved Library workflow, which load a workflow
    through the same inspection as the Workflow list; and the dev bundle at
    390x844 ([STUDIO_INTERFACE_QA](STUDIO_INTERFACE_QA.md#apex-review-checks-2026-11-15)).
- **NOT RUN for the loader-price fixes of the review of the 1.5.0 promotion
  (2026-11-16)**, which admit, or offer a clear, where the commit before them
  refused, each held by CPU tests alone: a re-queue whose loader ComfyUI
  kept, priced at the sampler after the driver unloaded its encoders, with
  those encoders out of the load window; the same price beside a swap credit;
  a loader that runs
  again while ComfyUI holds the graph's encoders, crediting them at 1.144; and
  the Old model in the way card for a loader `weight_dtype` change on the file
  a Worker holds stock.
- **NOT RUN for the review fixes of 2026-11-16** that change what a Spark
  or Studio does, each held by CPU tests:
  - A symlinked VAE file now splits under Worker-assisted VAE decode:
    `dgx-monarch-ltx25-t2v.json` on the pair with `worker_vae_decode = "auto"`
    and `models/vae/ltx-2.5-video-vae-bf16.safetensors` a symlink to other
    storage on both boxes, its split line and its bytes against the one-host
    decode.
  - A local fleet kept over a driver-only key: one Spark, the Init node in
    `local` mode with a `[worker_args]` table and the DiT loaded, then
    `worker_vae_decode = "auto"` added and the graph queued again, with no
    recycle line and the DiT still loaded.
  - The empty-find graph no longer refused: `dgx-monarch-minimax-h3-image-t2i.json`
    with the expander switch on, the task prompt box empty and Replace Text's
    `find` cleared, rendering with no #153 refusal.
  - A planning error that ends the split and not the decode:
    `dgx-monarch-ltx25-t2v.json` with `worker_vae_decode = "auto"` in a driver
    where other code mixed torch's legacy and new TF32 settings, its WARNING
    and a decoded video.
  - The Studio browser procedure on the bundle that holds these fixes,
    `index-Ct66OJHZ.js`
    ([STUDIO_INTERFACE_QA](STUDIO_INTERFACE_QA.md#review-fixes-2026-11-16)).
- **NOT RUN for the render-site fixes of the review of 2026-11-16** (the
  request and what the Workers hold), each held by CPU tests through the real
  sampler and guider nodes:
  - The swap credit at the render site: a change of model in one session
    under `auto` (FLUX.1 rendered, then a MiniMax H3 or LTX 2.3 template),
    where the render-time check should log `render preflight: ... fits once
    the Worker on the head drops ...` and unload nothing, where it used to
    log `driver unload: ... fits after unloading`.
  - The pending-load relief's quote with the render's LoRA stack: a Wan
    Animate 2 BF16 template with `lora_low_rss` off, its load pending on a
    fleet set up by another model, where the relief should log `driver
    unload: the pending load of ...` before the agreement, which used to
    refuse at dispatch.
  - The reference and pose check crediting an explicit preset's eager load:
    Wan SCAIL or Animate 2 BF16 under `uly2` with `auto_gate` off, a clip
    long enough that its activations fit the head's reading and the file
    beside them does not; it should render where it used to refuse.
  - The sample deadline per model call: MiniMax H3's 15 second clip on the
    pair, 20 steps, at CFG 2 with a negative, whose `sample deadline:` line
    should read `and 2 model calls a step` and 12000 s, where it read 6000 s.
  - The credit for the identity gate's no-render load under `auto`: a Wan
    SCAIL BF16 template's first use (the no-render path unloads every rank and
    loads the model), a render that then fails after the load, and a retry on
    a box whose reading holds the DiT, with room for the activations and not
    for the file beside them. The retry's reference and pose check (#47)
    should credit the file ("weights resident, credited") and let the render
    run; it used to charge the file again and refuse.
- **Run on two Sparks for the changes after 2026-11-16 (added 2026-12-22)**, on
  dev builds from 2026-11-24 to 2026-12-15, all on torchmonarch 0.8.0
  ([record](#pair-runs-late-1-5-0)): the attach within a render after the
  Workers restart, the error a lost Worker gives, a Worker service that is
  killed, a Worker loop that is frozen, the count of actor processes at exit,
  the split VAE decode of three families, five template graphs, one-step
  renders of five model families against one GPU and the equal-pair readings
  ([record](#equal-pairs-krea2-qwen-2026-11-24)). Fixes for faults those runs
  found are in later commits than any of these builds.
- **Run on two Sparks from 2026-12-25 to 2026-12-30 for the changes after
  2026-11-16 (added 2026-12-27 and 2026-12-30)**: the
  [first runs of the candidate](#first-candidate-runs-2026-12-26), the
  [runs of 2026-12-27](#candidate-runs-2026-12-27), its faults
  [read again](#candidate-reruns-2026-12-28) and the
  [runs of 2026-12-30](#candidate-runs-2026-12-30). They answer rows that this
  list held until then: stock xFuser 0.8.0 in a render with `sync_ulysses` on
  and off, NVFP4 edits on FLUX.3 Klein, a Reset pressed right after
  `dgxm restart`, the Identity Gate node after one, and the price asked of a
  frozen Worker. Studio ran with a live ComfyUI too, on
  `6f90cb91` ([rows](#studio-2026-12-27)).
- **NOT RUN for the changes after 2026-11-16 (as of 2026-12-30)**, each held by
  CPU tests:
  - The fix for a Worker loop that freezes before its actor has started.
  - The memory order of an upscaled reference latent on its way to a Worker.
  - The norms of HunyuanImage 2.1 and HunyuanVideo 1.5 at small sizes on ComfyUI
    0.45.0 and 0.46.0.
  - Studio of this build with a live ComfyUI. The
    [runs of 2026-12-27](#studio-2026-12-27) were on `6f90cb91` and its bundle. The
    bundle of this build ran in a browser on a CPU fixture
    ([record](STUDIO_INTERFACE_QA.md#browser-evidence-2026-12-29)).
- **NOT RUN for this release, because the machines are not at hand or the test
  would harm them.** What the CPU tests can show of these, they hold:
  - A graphics card with its own memory. Every hardware record is from DGX
    Sparks, whose CPU and GPU share one memory.
  - The installation on a fresh ARM64 pair, `scripts/setup_env.sh` included.
  - Four machines: `auto` taking `uly4` for a stream that pads, a cancel that
    one data-parallel group agrees on, and one refusal on every rank of a
    combined cfg and sequence split.
  - Memory exhausted on purpose, on the driver or on a Worker.
- **NOT RUN in part for three p-h3-image rows of 2026-11-05**
  ([record](#evidence-p-h3-image)): a trace of the W4A8 kernels, an even-total
  `ring2` render, and the INT8 ConvRot DiT beside the BF16 prompt upsampler.
- Build and install, on `35f1486`, the release commit of 2026-11-01, in a
  disposable Python 3.12 venv that holds only `build` and `pip`:
  `python -m build` wrote the sdist and the wheel (540 files, the `dgxm` and
  `dgxm-studio` console scripts and the Studio bundle inside). The wheel installed with `--no-deps` and
  reported 1.5.0, as did an editable install of a fresh clone of the commit
  after it; `dgxm --help` answered with the runtime dependencies of the rig's
  Monarch venv on the path. The full INSTALL recipe, which rebuilds the xFuser
  compatibility wheel against a ComfyUI interpreter, ran on 2026-11-03 on the
  head in two disposable venvs against a fresh ComfyUI clone at master
  `8a98ecf5`, up to the step that starts services: the wheel built
  byte-identical in both venvs, every torch file matched its RECORD, the
  dependency check passed, and the native Monarch, xFuser and ComfyUI imports
  and `dgxm --help` worked. That run found that ComfyUI's install guide
  installs torch 2.15.0, while every hardware record of that date was on
  2.12.0+cu132, and that torchaudio 2.11.0+cu132 no longer resolves from the
  public indexes. The torch 2.15.0 ladder has passed since
  ([record](#torch-2-15)), and [INSTALL](INSTALL.md#inspect-before-installing)
  records the torchaudio finding.

<a id="pair-runs-late-1-5-0"></a>

### Runs on the dev builds of 2026-11-24 to 2026-12-15

**Two DGX Sparks with GB10 GPUs, ComfyUI 0.45.0 (`4d64a8bc0`), torch
2.15.0+cu132 and torchmonarch 0.8.0 on both.** The doctor records of `c5d9084`,
`7e0a3b0` and `30937bf` name xFuser `0.7.0+dgxm.npuimport1`; those of `525778e`
have no xFuser row. The first Spark ran under a 2100 MHz clock cap and the
second uncapped. CPU test suites ran on the first Spark beside many of these
runs, so no time here is a speed figure. None of these builds is the release
candidate.

| Build and date | What ran | Result |
|---|---|---|
| `525778e`, 2026-11-24 | A KSampler render in a ComfyUI that stayed open, after `dgxm restart`, and after both Worker services were down 40 and 90 s | Attached again and rendered 4 of 4 after a restart and 6 of 6 after 40 s; after 90 s the attach failed, 2 of 2 |
| `c5d9084`, 2026-11-24 | The same after `dgxm restart`, and after 15, 40, 90 and 150 s down | Attached again and rendered 3 of 3, then 2 of 2, 5 of 5, 3 of 3 and 1 of 1; the re-attach took 9.5 to 12.3 s |
| `30937bf`, 2026-12-08 | The same after `dgxm restart` | Attached again in 12.4 and 12.6 s and rendered, 2 of 2 |
| `525778e` and `c5d9084`, 2026-11-24 | The second Spark's Worker service restarted alone, then `dgxm restart` | The render refused in 1.1 s, and rendered after `dgxm restart`, 2 of 2 |
| `c5d9084`, 2026-11-24 | A KSampler Pipeline after `dgxm restart` and after 40 s down, three runs each | Refused after about 6 s with "The Worker loops restarted; queue again", and rendered on the next queue, 6 of 6 |
| `c5d9084`, 2026-11-24 | The Identity Gate node after `dgxm restart` | Failed after 51 to 53 s with the lost-contact error, 3 of 3; the next queue ran. The later fix ran on [2026-12-27](#candidate-runs-2026-12-27) |
| `30937bf`, 2026-12-08 | The second Spark's whole Worker service killed (signal 9 to its main process, the Worker loop) during a render | The render ended 22 to 23 s later with an error that says the driver lost contact with that Spark, and the next render rendered in the same ComfyUI, 3 of 3 |
| `7e0a3b0`, 2026-12-01, and `30937bf`, 2026-12-08 | The second Spark's whole Worker service killed the same way during a fleet's bring-up | The render failed about 35 s after the kill. The next one rendered in the same ComfyUI, 4 of 5 and 3 of 3; in the other run on `7e0a3b0` two renders refused first |
| `7e0a3b0`, 2026-12-01, and `30937bf`, 2026-12-08 | The second Spark's Worker loop frozen for 43 to 44 s right after the attach, before its actor started | FAIL, 2 of 2: the render failed after about 34 s, and all 16 renders queued after it in each session refused, the last one after a Reset. In one more run on `30937bf` the first render after `dgxm restart` rendered. The later fix has not run on hardware |
| `c5d9084`, 2026-11-24, `7e0a3b0`, 2026-12-01, and `30937bf`, 2026-12-08 | The second Spark's Worker loop and actor frozen, then a render queued, whose price needs an answer from both | Refused 3 of 3, but late: after 94, 94 and 59 s, where the refusal names a 30 s deadline. The later fix ran on [2026-12-27](#candidate-runs-2026-12-27) |
| `30937bf`, 2026-12-08 | Reset pressed 3 s after `dgxm restart` | FAIL, 2 of 3: `proc_stop_timed_out` after 32 s, and every render queued after it in that session refused (1 and 15 renders). The third answered `recycled` in 5.5 s. The later fix ran on [2026-12-27](#candidate-runs-2026-12-27) |
| `30937bf`, 2026-12-08 | ComfyUI ended once each by Ctrl+C while idle, during a render and during a re-attach, and by SIGTERM while idle, with every process of both Worker services listed each second | Only the Worker loop was left on both Sparks 3 s after the idle Ctrl+C, 11 s after the one during a render and 111 s after the SIGTERM. During the re-attach no actor was running, and none started after |
| `30937bf`, 2026-12-08 | Worker-assisted VAE decode on `auto` against the driver's own decode: Wan 2.2 TI2V, HunyuanVideo 1.5 and MiniMax H3 | Every frame identical: 121, 33 and 124 |
| `7e0a3b0`, 2026-12-01 | One euler step on cfg2 against one GPU, for a prompt and a negative of different text rows: Krea2 RAW BF16 at 1280 square with a zeroed empty negative, with a real negative, and with a short negative at batch 2; Qwen-Image 2512 FP8 at 1216 square with a zeroed empty negative; Lens BF16 at 1344 square with the prompts of its template | Latents bytes equal, 5 of 5 |
| `7e0a3b0`, 2026-12-01 | The same on cfg2 for pairs of equal text rows: Krea2 RAW BF16 at 1280 square, with the zeroed positive as the negative and with two real negatives | NRMS 0.0104 with the zeroed positive, from a KSampler and from Sampler Custom behind a CFG guider, and 0.0390 and 0.0405 with the real negatives, as on `c5d9084` |
| `7e0a3b0`, 2026-12-01 | One euler step on uly2 against one GPU, for pairs of equal text rows: Chroma1-HD BF16 at 1248 square and INT8 ConvRot at 1024 square, with the prompt itself as the negative; Krea2 RAW BF16 at 1280 square and Qwen-Image 2512 FP8 at 1216 square, with the zeroed positive as the negative. The same step for Ideogram 4 FP8 at 1024 square, with its unconditional file | Latents bytes equal, 5 of 5. `auto` chose uly2 for the Chroma INT8, Krea2 and Qwen-Image renders |
| `30937bf`, 2026-12-15 | The FlowRVS, CogVideoX 1.5 T2V and I2V, WanDancer and Wan SCAIL2 templates as shipped, and each at one step on uly2 against one GPU | Each shipped graph rendered to the end, on uly2 by `auto`; each one-step uly2 latent was bytes equal to one GPU's, both stages of WanDancer included. The CogVideoX pictures were noise ([correction](#evidence-cogvideox-1-5-t2v)) |

The one-step renders on `7e0a3b0` used seed 4242, at CFG 3.5 on Krea2 and
Chroma, 4.0 on Qwen-Image, 5.0 on Lens and 7.0 on Ideogram 4. A Wan 2.2 TI2V 5B
render at 864x480 with 17 frames, 2,025 rows and so one pad row on uly2, was
bytes equal to one GPU too, on `7e0a3b0` on 2026-12-01 and on `30937bf` on
2026-12-08 and 2026-12-15. These readings show nothing about the split or the
pad row, because of the sampler: one `uni_pc` step returns the scaled starting
noise, whatever the model computes ([record](#evidence-wan-2-2-ti2v-5b)).

The table does not list every run of these builds. On `c5d9084` and `7e0a3b0`,
at their default settings, the error after a whole Worker service was killed
during a render came about 107 s after the kill. On `c5d9084` a service killed
during a bring-up left a session that refused all 15 renders after it, in one
run. On `30937bf` a render during which the second Spark's loop was frozen for
90 s ended 60 to 63 s after the freeze, 6 of 6; in the three runs that froze the
actor as well, a render queued 6 to 7 s after the resume refused and the next
one rendered.

More Krea2 readings of the same builds are under
[equal pairs](#equal-pairs-krea2-qwen-2026-11-24). Records: the private
evidence directory, the run folders of these builds.

<a id="first-candidate-runs-2026-12-26"></a>

### First runs of the release candidate, 2026-12-25 and 2026-12-26

**Two DGX Sparks with GB10 GPUs, dev `7c0b56ef`, torch 2.15.0+cu132 and
torchmonarch 0.8.0 on both, the first Spark under a 2100 MHz clock cap.** The
runs on the later commits are [below](#candidate-runs-2026-12-27).

| What ran | Result |
|---|---|
| `dgxm update` from 1.4.0, plain and with `--verify`, on both machines | Both moved to the new version, the health check was clean and a Krea2 render completed, each time. One more verified update, by the new version's own updater, worked too |
| Removal of old versions after an update | Both machines kept the two newest versions and removed every other one. While an `sftp-server` was open, the update kept one old version and named the process, as it should |
| `dgxm update` beside an open ComfyUI | Refused, nothing changed |
| ComfyUI 0.45.0 to 0.50.0, back, and forward again | A small Krea2 render was equal to the one from before after the way back, and to the first one on 0.50.0 after the second way forward |
| Every template and demo graph opened in a browser page of ComfyUI 0.50.0 | 118 of 118 opened with every node, value and link, and the 75 shipped templates did with Nodes 2.0 too |
| One Worker-assisted VAE decode on `auto` for each of ten VAE files | All ten were split over both machines, and the check decode of the second Spark matched the first |
| FLUX.2 Klein Base 9B in BF16 with an UltraTex LoRA, six views at 1024, one step: uly2 and uly2 with FSDP against one GPU | Latents equal |

Two faults came to light, and later commits correct both. MiniMax H3's VAE gives
other values in fp16 when it takes another number of tiles per call, and the two
sides of a split decode did not agree on that number. And an INT8 file whose
weights a Worker keeps in shared memory turned the Triton kernel off for every
later model of that Worker, which made them slower and changed no picture.

<a id="candidate-runs-2026-12-27"></a>

### Runs of the release candidate, 2026-12-27

**Two DGX Sparks with GB10 GPUs, dev `6f90cb91`, ComfyUI 0.50.0 (`908b255d8`),
torch 2.15.0+cu132, torchmonarch 0.8.0 and comfy-kitchen 0.2.45 on both, the
first Spark under a 2100 MHz clock cap and the second uncapped.** xFuser was
the patched `0.7.0+dgxm.npuimport1`, but for the runs on stock 0.8.0 named
below. Some family readings of the same day ran on dev `e6f88045`, and name it.
"One GPU" is the same graph on one Spark's Worker, unless a row says ComfyUI's
own nodes. Dev `7a168606` holds fixes for seven faults that these runs found; a row
or record says where one applies, and each was read again on the pair on 2026-12-28
([below](#candidate-reruns-2026-12-28)).

The readings of the model families stand in their own records:
[Krea2](#evidence-krea2-raw-turbo), [Chroma](#evidence-chroma),
[Radiance](#evidence-radiance), [Ideogram 4](#evidence-ideogram4),
[FLUX.3 Klein](#evidence-flux-3-klein), [Kromoss](#evidence-kromoss),
[HunyuanImage 2.1](#evidence-hunyuanimage-2-1-refiner),
[Qwen Image 2.1](#evidence-qwen-image-2-1), [Z-Image](#evidence-z-image-latent),
[Anima](#evidence-anima), [Boogu](#evidence-boogu),
[Kandinsky 5 Image](#evidence-kandinsky5-image),
[Wan 2.2 TI2V 5B](#evidence-wan-2-2-ti2v-5b),
[HunyuanVideo 1.5](#evidence-hunyuanvideo-1-5-sr),
[CogVideoX](#evidence-cogvideox-1-5-t2v) and
[MiniMax H3](#evidence-minimax-h3-t2va-fl2va-ref2va-av), with its
[context windows and masks](#minimax-h3-masked-rows). So do
[cfg2 with prompts of different length](#cfg2-uneven-pairs-2026-12-27),
[data parallelism with samplers that add noise](#dp2-noise-2026-12-27), the
[LTX noise mask](#ltx-calibration), the
[split VAE decode](#least-size-of-a-split-decode-2026-12-27) and one render with
[native latent return](#native-return-2026-12-27).

<a id="xfuser-0-8-0-2026-12-27"></a>

**Stock xFuser 0.8.0 against the patched 0.7.0.** Each graph ran three times on
the pair: on the patched build, on the stock build, and on the patched build
again. The latents of all three runs were bytes equal, and so were the two
ranks of each:

| Graph | Layout and kernel | One GPU |
|---|---|---|
| Chroma1-HD FP8 mixed, 1024 square, shift 1, CFG 1, one step | `uly2` | Bytes equal |
| The same file, CFG 3.5, 26 steps | `uly2` | Not compared; bytes equal to the row below |
| The same, and one step of it | `cfg2` | Not compared; the 26 steps bytes equal to the row above |
| Krea2 Turbo FP8, 512 square, one and 8 steps | `ring2`, TORCH_CUDNN | Not compared |
| The same, one step | `ring2`, TORCH_FLASH | Not compared |
| MiniMax H3 pruned INT8 ConvRot, 512x320, 5 frames, one step | `uly2` | Bytes equal |
| Chroma1-HD FP8 mixed, 1024 square, shift 1, CFG 3.5, one step, attention `FA` | `cfg2` | Not compared |

With `sync_ulysses` off on stock 0.8.0, the Chroma latents on `uly2` were bytes
equal to those with it on, at one step and at 26. The 26 Chroma steps took
31.74, 31.30 and 31.14 s on `uly2` and 21.97, 21.82 and 21.88 s on `cfg2`, in
the order of the runs, so the stock build is as fast.

Three rows say nothing about the two builds, or found a fault:

- Attention `FA` on `uly2` without the `flash_attn` package: stock 0.8.0 refuses
  class P. The patched build has no such check, and the render failed with an
  untagged error at the first attention call. A later commit looks for the
  package itself on that build
  ([#104](TROUBLESHOOTING.md#104-worker-setup-refuses-the-installed-xfuser-or-doctor-warns-about-it)).
- Attention `TORCH_EFFICIENT` on `ring2`: Wan 2.1 14B FP8 at 832x480 and 81
  frames, 16,380 tokens a rank, failed after the load on both builds, with a
  size mismatch. torch's kernel rounds one of its two results up to a multiple
  of 32 entries, and the ring merges by the other. A later commit cuts the added
  entries. On one GB10 GPU the entries kept were as near to the exact value as
  TORCH_FLASH's, within 0.032, at nine lengths from 16 to 16,384 tokens.
- `compile_dit` on Krea2 Turbo FP8 at 1024 square, `uly2`, with an empty compile
  folder each time: it rendered on both builds, with equal ranks. Each fresh
  compile gives other numbers: against the first run, NRMS 0.022 at one step and
  0.308 at 8 for the second run of the same patched build, 0.030 and 0.320 for
  the stock build.

<a id="xfuser-0-8-0-2026-12-30"></a>

**Addition, 2026-12-30.** The three runs were repeated on dev `3aea2a9b`, with the
same ComfyUI and packages and NVIDIA driver 580.196.11, in the same order: patched,
stock, patched. Every row of the table read the same. The latents of the three runs
were bytes equal, and so were the two ranks of each. Chroma at CFG 1 and MiniMax H3
were bytes equal to one GPU, and the 26 Chroma steps on `uly2` to those on `cfg2`.
With `sync_ulysses` off on the stock build the Chroma latents did not change. The
26 steps took 31.76, 31.52 and 31.09 s on `uly2` and 22.10, 21.95 and 21.87 s on
`cfg2`. The Chroma and MiniMax H3 latents were also bytes equal to those of
2026-12-27.

The Krea2 latents on `ring2` were not equal to those of 2026-12-27. These figures
were calculated from the saved latents of the first run on each build; no run judged
them:

| Krea2 Turbo FP8, 512 square, `ring2` | NRMS |
|---|---:|
| One step, TORCH_CUDNN, this build against `6f90cb91` | 0.028 |
| One step, TORCH_FLASH, this build against `6f90cb91` | 0.029 |
| One step, TORCH_CUDNN against TORCH_FLASH, on `6f90cb91` and on this build | 0.027 on both |
| 8 steps, TORCH_CUDNN, this build against `6f90cb91` | 0.245 |

So at one step the change of build moved the latents about as far as a change of
the attention kernel does. The cause was not isolated: this build holds the later
[correction of the ring's merge](#ring2-omnigen2-2026-12-28), and the NVIDIA driver
is a newer one too. No Krea2 render on `ring2` was compared with one GPU.

The three points above, on this build:

- Attention `FA` on `uly2` without the `flash_attn` package: both builds refused
  class P.
- Attention `TORCH_EFFICIENT` on `ring2`, one step at CFG 5: the same Wan 2.1 graph
  rendered in all three runs, with bytes equal latents over the runs and the two
  ranks. It was not compared with one GPU. The sampling took 55.4, 52.9 and 97.2 s,
  the first and the third on the patched build, and 72.8 s on `7a168606` on
  2026-12-28. In the third run both Sparks waited on the exchange between them for
  about a minute, by the record of their power; what slowed it was not found, and the
  latents are equal. The time of this graph varies, and no speed is claimed from it.
  The latents of the run on `7a168606` were not equal to these: NRMS 0.0017, with a
  largest difference of 0.089, calculated from the saved latents. As for Krea2 above, the
  cause was not isolated.
- `compile_dit`, again with an empty compile folder each time: it rendered on both
  builds, with equal ranks, and each fresh compile again gave other numbers. Against
  the first run, the third, on the same patched build, read NRMS 0.019 at one step
  and 0.305 at 8, and the stock build 0.023 and 0.366. So most of that distance is
  there without a change of build.

**Everyday use and recovery.**

| What ran | Result |
|---|---|
| Five templates exactly as shipped, layout `auto`, all their steps, first-use check on | All rendered. Seconds are the sampling: Krea2 at 1536 square on `cfg2` 31.6, LTX 2.5 text to video at 1280x704 and 121 frames on `uly2` 41.8, Kromoss Turbo with its LoRA on `uly2` 4.54, FLUX.3 Klein edit in BF16 on `uly2` 14.3, Chroma on `cfg2` 23.2 |
| `dgxm down`, `up` and `restart` without a ComfyUI | Both Sparks healthy after each, `dgxm doctor` at 54 checks and no failure. `dgxm install-service` refused the unit that the verified update had written, and changed nothing |
| Reset pressed 3 s after `dgxm restart` | `recycled`, and the next render rendered, 3 of 3. It answered about 8 s after the restart had returned |
| Reset pressed during `dgxm restart` | The same, 2 of 2 |
| Ctrl+C during `dgxm restart` | `dgxm status` named the state the Workers were left in, and one more `dgxm restart` repaired it |
| `dgxm down` for 40 s and `dgxm up`, under an open ComfyUI | The next two renders in that ComfyUI rendered |
| The Identity Gate after `dgxm restart`, under an open ComfyUI | The first render ended after 5.0 s with a class C error that says the Worker loops restarted. The same check, queued again, passed in 79.8 s, and a render after it rendered |
| ComfyUI ended by SIGTERM during a render | It ended in 0.8 s. When it was looked at 70 s later, no actor process was left on either Spark and both Worker loops still ran. A new ComfyUI rendered, its first prompt in 50.6 s |
| The second Spark's Worker service killed (signal 9) during a render | The render ended with the error that the driver lost contact with that Spark, and the next one rendered in the same ComfyUI, without `dgxm restart` |
| The same service killed while nothing rendered | systemd started it again. The driver reported the lost contact after 28 s in this run, and its stop of the old render processes ended 74 s after the kill. The next render, queued at 81 s, attached again and rendered without `dgxm restart` |
| The same service killed in two renders, one after the other | Both ended with that error, and the third rendered in the same ComfyUI, without `dgxm restart` |
| The same service killed during the first-use check | The check recorded no verdict and named the lost Spark, and the render that had asked for it still rendered on a new fleet. The check, queued again, passed |
| The second Spark's Worker loop frozen for 90 s during a render of 20 steps, 3 runs | The driver reported the lost contact after 10 s, and the render ended with that error 54 to 55 s after the freeze, while the loop was still frozen. The next render, queued 11 s after the loop ran again, rendered without `dgxm restart`, 3 of 3 |
| The same with that Spark's render processes frozen too, 3 runs | The render ended with the same error after 63 s. A render queued 5 to 6 s after they ran again was refused within 1 s, since old render processes were still alive there. The next one, queued 28 to 29 s after, rendered without `dgxm restart`, 3 of 3 |
| The same two frozen before a render was queued, which needs a price from both Sparks, 5 runs, 3 of them with three seeds at pipeline depth 2 | Refused class C after 12.6 to 13.0 s, with the second Spark named and nothing loaded. The next render, queued 3 s after they ran again, rendered without `dgxm restart`, 5 of 5 |
| ComfyUI killed while the second Spark's render processes were frozen | `dgxm doctor` warned of one render process left on that Spark and gave its process id. After `dgxm restart` the warning was gone, and a new ComfyUI rendered |
| The second Spark's Worker loop frozen while nothing rendered, then the first render of a ComfyUI | The attach waited for that Spark twice for 60 s. The render ended after 134 s with the error that the attach had failed because this Spark had not replied. By then the driver had restarted both Worker loops itself. ComfyUI was started again, and its first render rendered without the `dgxm restart` that the error had asked for. A later commit changes that error ([#1](TROUBLESHOOTING.md#1-attach-fails-with-mesh_attach_config_timeout)) |
| A second ComfyUI, whose cluster file names a port on the second Spark where no Worker listens, queued a render while the first one rendered 60 steps | Its render failed after 7 s. It was told that "the Worker service is down" at that address, "and the automatic restart did not go ahead", because both addresses "are in use, with actors running. Finish or stop every other render on these Workers, then run `dgxm restart` and queue again; this ComfyUI session stays usable". Both Worker loops kept their process, and the first ComfyUI's render finished, as did its next one |
| `compile_dit` with torch's compile folder on the second Spark made unwritable, so that only this Spark fails in the first step | FAIL: that Spark's Worker raised a `PermissionError` less than 3 s after its sampler began, but neither its journal nor the driver named it. The error came after 666 s and said only that the fleet had reported no progress for 600 s. The next render, without `compile_dit`, rendered. A later commit changes this ([#86](TROUBLESHOOTING.md#86-a-render-error-says-the-fleet-stalled-or-a-worker-refuses-with-a-poisoned-cuda-context)) |
| Three interrupts of a render with a Reset between them, and one during a model load | The next render rendered each time |
| One graph and seed three times: whole, cut in the middle of its 20 steps, whole again | The two whole latents were bytes equal |
| The same graph in two ComfyUI sessions, one after the other | Latents bytes equal |
| `dgxm status` once a second during a render | 97 answers, median 0.83 s, slowest 1.77 s. The render took 103.0 s, and 102.4 and 103.0 s without it |
| A model file that only the first Spark has | One error that names the second Spark, the file and the folders it looked in, and the next render rendered |
| More memory reserved than there is (100 GiB) | Refused class C, and the next render rendered |
| A LoRA strength changed on a loaded model, Krea2 Turbo FP8 at 1024 square, one step | Three changes in 2.5, 2.5 and 3.1 s a prompt, where the first render took 24 to 47 s |
| A classic LoRA bake short of memory, on two nearly full Sparks | Refused class C, and the refusal names 2.3 GiB for the bake (34.2 GiB needed, 33.1 and 33.4 free) |
| Two model files with a LoRA baked into one, interrupted three times | The latents after it were bytes equal to those before |
| A PASS of the first-use check for a BF16 file on `uly2+fsdp` with a LoRA | It served a second ComfyUI session. Fleet did not use it, as designed |
| Two cluster files in one ComfyUI session, one after the other | Both rendered |
| The benchmark tool's matrix of five cases, and its sweep stopped by Ctrl+C and called again | Passed. The sweep went on where it had stopped |

<a id="studio-2026-12-27"></a>

**Studio with a live ComfyUI.** Studio ran beside ComfyUI on the first Spark, on dev
`6f90cb91` with the page's bundle `index-DUvN6q0B.js`. Studio and its page have
changed since: this checkout ships another bundle, which ran in a browser on a CPU
fixture ([record](STUDIO_INTERFACE_QA.md#browser-evidence-2026-12-29)), and nothing
of this block has run again with a live ComfyUI. Studio now calls ComfyUI's routes
under `/api`, which concerns every row. Where another change touches what a row
says, the row ends with it.

A script called the HTTP interface that Studio's page uses, so a row shows the page
itself only where it says so. The jobs were bundled workflows with their own
settings, layout `auto` and the first-use check off. Their files were read by
number: none was noise or of one single value. None was compared with one GPU or
checked by eye.

| What ran | Result |
|---|---|
| One job of each kind, one after the other: an image (Krea2 Turbo FP8, 1536 square, 8 steps), a video (Wan 2.2 TI2V 5B, 1280x704, 121 frames, 20 steps), an edit (FLUX.3 Klein BF16, 16 steps), an upscale (Kroma Turbo, 1024 to 2048 square, 8 and 4 steps) and Fleet (FLUX.1 Dev, four pictures, 20 steps) | All five succeeded, in 63, 237, 55, 54 and 82 s, with loading and about 3 s of the script's own waiting. The image took `cfg2`, the video, the edit and both passes of the upscale `uly2`, and each Spark made two of the Fleet pictures. Studio named the same files as ComfyUI's history, and ComfyUI had run the submitted nodes and seeds. For each of the nine renders Studio stored the dispatch, the Worker results, the check of the result and the completion. A picture read through Studio was bytes equal to the one ComfyUI serves. Ran before changes to how Studio builds a prompt, lists a job's files and stores ComfyUI's messages |
| Three image jobs in the queue: the second cancelled while it waited, the first 5 s later while it ran | Both read cancelled, and the third succeeded. The first kept running when the second was cancelled, and ended 4 s after its own cancel. Ran before the change by which a cancel no longer waits for Studio's read of the telemetry |
| ComfyUI closed with Ctrl+C while a job ran, and started again under an open Studio | Without ComfyUI, ten reads of an earlier output each answered 503 `driver_not_running`, and the earlier job still read succeeded. After the start the job that was cut off read unknown with the reason `absent_from_driver`, the earlier output could be read again, and a new job succeeded. Ran before Studio read the telemetry apart from the queue and the history, which settle a job |
| A cell of the benchmark sweep with a limit of 30 s, and a Studio job queued behind it | The cell timed out and its prompt was interrupted. The Studio job then ran and succeeded |
| A grid of two seeds and two step counts, one cell left out, one cancelled in the queue and tried again | Three cells succeeded with their own seed and steps, and the one left out got no job. Only the cancelled cell has a second try. Another try of a finished cell was refused, and the grid and the second try, each sent twice, ran once. Ran before Studio checked that the prompt of each cell holds the values of its heading |
| One saved record of each of the six kinds, two small made-up input pictures and a copy of an output; export and import; a new start of Studio; a second, empty Studio | Everything read back as it was sent. After the new start the same records were there, and the pictures were bytes equal. A stale save was refused. The import of its own export changed nothing, as copies it made six new records, and the empty Studio then held the same six. A record changed on both sides waited for a choice. A wrong token, another origin, another host name and a body that is not JSON were refused, as was `dgxm restart` without `--allow-management`. Only the owner can read the state folder and its files. Ran before a change to what an import checks of the records it leaves as they are |
| Studio closed for 322 s while a job of 80 steps ran | The job ended 317 s after Studio had closed. Opened again, Studio read it as succeeded from ComfyUI's history and listed its output. It put the gap on record and showed no completed render that it had not watched. The record of the job before did not change, and the job after it had a whole one. Ran before the changes named in the first and third row |
| The same facts read before, after and during a render | `dgxm status`, the reader of `dgxm top` and Studio agreed with ComfyUI's own data in every field compared: the attached mesh in all three, and in the last two readiness, whether it renders and the ComfyUI commit. All 1075 rows of `dgxm gate --list` stood in Studio's gate inspection too. Ran before changes to how Studio and `dgxm top` read the telemetry |
| The pages in a headless Firefox 162.0.1 that is given no picture | The panel in ComfyUI's page showed the right counts of the gate results. In Studio's page, Operations showed the 1075 rows, a saved preset loaded into the draft, a changed value was still there after a reload, and the gallery listed the job's output as succeeded. `dgxm top`, in a terminal, showed the eight newest verdicts. Ran before changes to the panel, to `dgxm top` and, in Studio's page, to Operations, the saved records, the saving of a draft and the gallery |
| Driver start, restart, stop, start and update, each pressed once in Studio's Operations in the same browser, on a temporary ComfyUI user unit | All five succeeded, and systemd agreed: a new main process after each start and restart, none after the stop. ComfyUI answered 10 s after each start. The verified update, to the commit that was installed already, took 93 s. It put a new release folder on both Sparks, and ComfyUI answered 11 s later. `dgxm doctor` had 54 checks and no failure before and after. Ran before changes to Operations, to the checks before a driver action, to the update and to the doctor |

**NOT RUN with a live ComfyUI on 2026-12-27:** Generate, Queue, Grids, Compare and
Library import by hand in the page; a picture, clip or preview shown in it; a
render with a picture or mask uploaded through Studio; a job with a LoRA; a
cancelled Fleet job; a render that is refused, and a consent answered in Studio; a
Spark lost, or ComfyUI or Studio killed, during a job; native latent return;
`dgxm studio up`, `down` and `token --rotate`; a Studio unit that starts a ComfyUI
unit; an update to another commit, in legacy mode or one that fails; and what
Studio costs in time and memory.

**Memory: what a render was charged and what it took.** Free memory was read once a
second, so a dip shorter than that can be missed. "Took" is the free memory before the
render less the lowest during it. The figures are those of the second Spark, which runs
no ComfyUI, and the renders had one or two steps:

| Render | Charged, GiB | Took, GiB | Lowest free, GiB |
|---|---:|---:|---:|
| Krea2 Turbo FP8, 1536 square, `auto` (cfg2), on two nearly full Sparks | 27.8 | 22.2 | 8.8 |
| FLUX.2 dev FP8-mixed, 1024 square, `auto` (uly2), on two nearly full Sparks | 49.4 | 43.3 | 9.3 |
| Krea2 BF16 with a LoRA, classic bake, first render | 59.5 | 48.9 | 65.0 |
| MiniMax-H3-Image pruned INT8, 2048 square, first render | 47.0 | 38.2 | 75.7 |
| LTX 2.5 INT8 at 1280x704 and 121 frames, with two guides | 47.8 | 40.4 | 73.3 |
| The same with a third guide on its own branch | 48.0 | 41.1 | 72.8 |
| MiniMax H3 BF16 on `uly2+fsdp`, 1344x768, 124 frames, first render | 41.7 | 51.2 | 62.7 |

The first two charges are the price of the whole render: the load, the memory that
sampling needs and a reserve of 5 GiB. The others are the charge for the load alone,
without the sampling and without a reserve.

In the first row 1 GiB less than the price was refused, and the render ran with 3 GiB
more than it. The first two renders stayed 0.7 and 1.1 GiB under their price without
the reserve, and no page was swapped. Their loads alone were charged 17.2 and 38.0 GiB,
so they took about 5 GiB more than that. The last row took 9.5 GiB more than its load
was charged; torch's memory pool still held 8.5 GiB above its tensors after the render,
which the charge for a load does not count. The other four took less than their load
was charged.

<a id="candidate-reruns-2026-12-28"></a>

**The seven fixes, read again on 2026-12-28.** On dev `7a168606`, with the same
ComfyUI and packages and NVIDIA driver 580.196.07 on both Sparks:

| Fault on 2026-12-27 | Reading on `7a168606` |
|---|---|
| Attention `FA` on `uly2` without its package failed with an untagged error | Refused class P at the load, with the package that is missing and the version it needs |
| Attention `TORCH_EFFICIENT` on `ring2` failed with a size mismatch | The same Wan 2.1 render at 832x480 and 81 frames finished, with equal latents on both Sparks. Not compared with one GPU |
| A noise mask on LTX 2.5 took more than its charge | Even masks stayed under the new charge; the padded painted one took slightly more, and its charge was raised once more ([record](#ltx-calibration)) |
| A refused classic LoRA bake said that nothing was loaded, while each Spark held the model | The refusal says that nothing more was loaded. 34.2 GiB needed, 33.0 and 33.3 free |
| Anima with several frames was not equal to one GPU | Bytes equal ([record](#evidence-anima)) |
| An error of one Spark in the middle of a step was named after 666 s, without its cause | ComfyUI showed it 101 s after the render was queued, loading included, with the Spark and the cause. The next render rendered |
| After a failed attach the error asked for a `dgxm restart` that the driver had already made | The error asks only to start ComfyUI again, and the first render of a new ComfyUI rendered |


<a id="candidate-runs-2026-12-30"></a>

### Runs of the release candidate, 2026-12-30

**Two DGX Sparks with GB10 GPUs, dev `3aea2a9b`, ComfyUI 0.50.0 (`908b255d8`),
torch 2.15.0, torchmonarch 0.8.0, comfy-kitchen 0.2.45 and NVIDIA driver 580.196.11
on both, the first Spark under a 2100 MHz clock cap and the second uncapped.** xFuser
was the patched `0.7.0+dgxm.npuimport1` on both until 03:24 that night, and stock
0.8.0 from 03:24:40 on. Before that, stock 0.8.0 was in place only from 02:34 to 02:51,
for the second round of the comparison of the two builds. A row whose runs came after
the change names xFuser 0.8.0. The records of 2026-12-27 and 2026-12-28 had NVIDIA
driver 580.196.07. "One GPU" in this table is ComfyUI's own nodes on the first Spark,
unless a row says otherwise. Those renders were made on 2026-12-28 with the older
driver, so an equal latent here is equal across both drivers. "Before" is dev
`7a168606` on 2026-12-28, unless a row names another build. Latents and pictures were
compared as numbers, and nobody looked at the pictures.

| What ran | Result |
|---|---|
| Wan 2.1 14B FP8-scaled, text to video and image to video, `uly2`, 832x480, 9 frames, 2 steps of `euler`, CFG 1 | Both bytes equal to one GPU. Before: NRMS 0.0012 and 0.00092 ([record](#wan-2-1-two-steps)) |
| Wan 2.2 TI2V 5B from a start picture, `uly2`, one step of `euler`, CFG 1: 1280x704 with 41 and with 121 frames, and 1248x672 with 17 frames, which pads | All three bytes equal to a Worker on one Spark, rendered just before on the same driver. The 41 frames read NRMS 0.0014 on `6f90cb91` ([record](#wan-size-switch-2026-12-27)) |
| HunyuanImage 2.1 FP8 at 1024 square, HunyuanVideo 1.5 FP16 at 512x320 and 5 frames, Kandinsky 5 Image at 704 square, `uly2`, 2 steps, CFG 1 | All three bytes equal to one GPU, as before the change. So filling their norms does no harm here, and these renders do not show that it corrects anything ([record](#fused-norm-fill-reread)) |
| OmniGen2 FP16 on `ring2`, 1024 square, CFG 5, 4 steps: one seed twice in one process, on TORCH_FLASH, where `auto` chose `ring2`, and then, with new render processes, on TORCH_CUDNN with `ring2` set by hand | The second render was bytes equal to the first on both kernels. Before: NRMS 0.0020 apart on both. Against one GPU: NRMS 0.0020 and 0.0019 ([record](#ring2-omnigen2-2026-12-30)) |
| Lens BF16 with an empty negative, 1024 square, 2 steps, CFG 5, on `uly2` and on `cfg2` | Both bytes equal to one GPU. Before, both ended with an error |
| A LoRA made only for this test (rank 4, random numbers), on `uly2+fsdp`, 1024 square, 2 steps, CFG 1, with Anima BF16 and with HunyuanImage 2.1 FP8, whose files keep their tensors under `net.` and `model.model.` | Both rendered. Before, both refused the LoRA. Anima was bytes equal to one GPU ([record](#evidence-anima)). HunyuanImage 2.1 was bytes equal to a Worker on one Spark, and both lay NRMS 0.0137 from ComfyUI's own nodes ([record](#hunyuanimage-lora-2026-12-30)) |
| Fleet, four prompts with Krea2 Turbo FP8 at 8 steps, interrupted after two pictures, then the four prompts again at 2 steps | The second queue rendered in 14.6 s on the models that both Sparks still held. Before, the driver replaced the fleet and loaded the model again, and that queue took 38.2 s |
| Wan-Animate 2 Distilled BF16, 480x832, 10 steps, two chunks of 41 frames joined as its note says, `auto`, which took `uly2` | 81 of 81 pictures, and equal latents on both Sparks for each chunk. 452.6 s for the prompt, 167.7 and 188.5 s of it sampling. Not compared with one GPU |
| VAE Decode (Tiled) of a Wan 2.1 latent of 9 frames that the graph scales up to 2048x1344 | Split over both Sparks, 9 of 9 pictures equal to one GPU's ([record](#split-decode-wan21-2026-12-30)) |
| LTX 2.5 INT8 ConvRot with noise masks, `uly2`, 3 steps, the renders of 2026-12-27 again | On the second Spark every mask stayed under its charge. On the first, two of five took more ([record](#ltx-masks-2026-12-30)) |
| The p-h3-image template with its W4A8 prompt upsampler on and all 8 steps, 2912 square, on one Worker on the first Spark, on xFuser 0.8.0. On `3aea2a9b` it had stopped in Generate Text ([TROUBLESHOOTING #164](TROUBLESHOOTING.md#164-generate-text-fails-with-writable-weights-require-prefetch)), so this run and the next had a test build with the correction of that error, on top of `3aea2a9b` | The upsampler wrote its prompt and the model sampled all 8 steps, in 48.55 s. Decoding and saving the picture did not run: the session ended with an error after sampling, at a Save Latent node that the test script adds and the template does not have ([record](#evidence-p-h3-image)) |
| The same on both Sparks with `auto`, which chose `uly2`, on xFuser 0.8.0 | The latents of picture and sound were bytes equal to those of the one Worker. Sampling took 31.10 and 31.05 s. The session ended with the same error, so here too decoding and saving did not run |
| The runs of 2026-12-27 on the two xFuser builds again: patched 0.7.0, stock 0.8.0, patched 0.7.0, with Chroma, Krea2, MiniMax H3 and Wan 2.1 | The latents of the three runs were bytes equal in every graph but the one with `compile_dit`, where two compiles on the patched build differ too ([record](#xfuser-0-8-0-2026-12-30)) |
| Stock xFuser 0.8.0 installed on both Sparks in place of the patched build, with the lines of [INSTALL](INSTALL.md#upgrading-from-140) item 30, and left there | 23 s, with the restart of both Workers and the checks. `dgxm doctor` ran 57 checks without a failure and read xFuser 0.8.0 on both. On the second Spark pip reported a conflict, because the package record there still named the requirement of release 1.4.0, and installed 0.8.0 all the same |
| Split VAE decode of LTX 2.5 with its diffusion decoder, 1280x704 and 121 frames, on xFuser 0.8.0, against the decode on one Spark | 121 of 121 frames equal in both decodes. Decode and saving took 37.3 and 36.5 s, against 44.8 and 44.7 s ([record](#split-decode-2026-12-30)) |
| The same for HunyuanVideo 1.5, 1280x720 and 33 frames, on xFuser 0.8.0 | 33 of 33 frames equal in both decodes. Decode and saving took 26.5 and 24.4 s, against 30.1 and 29.2 s. On 2026-12-27 the first split decode was slower than one Spark ([record](#split-decode-2026-12-30)) |
| The same for MiniMax H3, 1344x768 and 124 frames, on xFuser 0.8.0 | 124 of 124 frames equal in both decodes. Decode and saving took 49.5 and 41.8 s, against 54.3 and 47.3 s ([record](#split-decode-2026-12-30)) |
| Split VAE decode of Wan 2.2 TI2V 5B, 1280x704 and 121 frames, on xFuser 0.8.0, while ComfyUI's loader found no room for the VAE on the GPU | Split all the same, and 121 of 121 frames equal to those that one Spark decoded on `6f90cb91` ([record](#split-decode-2026-12-30)) |
| A closing check in one ComfyUI session on xFuser 0.8.0: Krea2 Turbo FP8 with `slab_weights` on, `uly2`, 4 steps, then `dgxm gate` on it, and a tiled Wan 2.1 decode of 33 frames at 832x480 with the split off and with `"auto"` | The script ended with fail, because it still asks for a split of that decode. At 13.2 MP the clip is under the 24 MP from which this VAE splits, so it stayed on one Spark, as this release intends, and its 33 frames were equal to those with the split off. The rest passed: both Sparks took the Krea2 weights into shared memory, with 88.5 and 100.3 GiB of room left by the last check before sampling, and the gate read PASS, with equal latents with and without it |
| 29 of the still picture templates as shipped, with all their steps, on xFuser 0.8.0: Anima, Boogu, the dual-Spark split, Ernie-Image, FLUX.1, FLUX.2, the FLUX.3 Klein Base edit, HunyuanImage 2.1, Kandinsky5-Image, Kroma with its INT8 and upscale templates, Lens, LongCat-Image, Mage-Flow and its edit, the MiniMax-H3-Image edit, MOSS-Image and its layout template, OmniGen2, PiD 4K, PixelDiT, the quickstart, Qwen-Image, both RGBA edits of Qwen Image 2.1, Radiance, Z-Image and Z-Image DCT | All 29 rendered. The first-use check, which the templates ship switched on, compared anything only for FLUX.2 and for the INT8 and upscale templates of Kroma, and passed there. The other 21 checks had nothing to compare, made no proof render and ended INCONCLUSIVE, which is not an accuracy pass. The FLUX.2 and Lens templates name `uly2`. `auto` chose `cfg2` for Boogu, LongCat-Image and Qwen-Image, `ring2` for OmniGen2 and `uly2` for the others. In 28 of them both Sparks sampled, with one digest for each render. The plain Kroma template is the first pass of its upscale template, which had just rendered, so ComfyUI took it from its cache, with the latent of that pass. None was compared with one GPU, and nobody judged the pictures |
| The three full renders of the README's speed table on xFuser 0.8.0, `uly2` against one Worker on the first Spark: Krea2 RAW BF16 at 1536 square with 8 steps and Ideogram4 FP8 at 1024 square with 20 steps, three seeds each, and MiniMax H3 INT8 ConvRot at 1280x720 with 241 frames and 20 steps, one seed | The latents of every render were bytes equal on one GPU and two, for MiniMax H3 the video and the audio. The times stand in [BENCHMARKS](BENCHMARKS.md#selected-results) |
| The release test: every shipped template once on both Sparks, each sampler cut to one step, seed 1031, with the layout that the test sets, and with `euler` in the four templates that ship with `uni_pc` (Wan 2.1 text to video and image to video, Wan 2.2 TI2V 5B and SCAIL Preview), on xFuser 0.8.0 and the test build that also ran p-h3-image above | All 75 templates ended with success: 73 in the main pass and the two LoRA templates in a second leg, with LoRA files made up for the test, which say nothing about a real LoRA. Nothing was compared with one GPU, and nobody looked at the pictures ([record](#release-test-2026-12-30)) |

These runs do not cover Wan 2.1 with its shipped sampler `uni_pc` (compared the day after,
[below](#video-templates-2026-12-31)), a Wan render above CFG 1 at a length that meets the switch, a reference latent that was
upscaled, the Hunyuan models on ComfyUI 0.45.0 or 0.46.0, or a trained LoRA on
Anima or HunyuanImage 2.1.

<a id="fsdp-repeats-2026-12-31"></a>
### Repeated `uly2+fsdp` renders on two Sparks, 2026-12-31

A community report on four Sparks saw `uly2+fsdp` hang in 7 of 22 renders of Qwen-Image
2.1 ([TROUBLESHOOTING #13](TROUBLESHOOTING.md#13-uly2fsdp--ring2fsdp-render-deadlocks-hangs-no-error)).
The same render ran 25 times on two Sparks: release 1.5.0, ComfyUI 0.50.0, NCCL 2.30.7,
the BF16 file at 1024 square, 8 steps of `euler`, CFG 4, two seeds in turn. The Workers'
render processes started anew before every fifth render.

All 25 finished, and each latent was bit-identical to `uly2` with its seed, on both
Sparks. Sampling took 18.8 to 19.6 s warm and about 21 s after a fresh start, against 10.7 s
warm on `uly2`. The pair therefore keeps running without the wait that 1.5.1 adds for
larger fleets. These runs say nothing about four Sparks or about other models.

<a id="video-templates-2026-12-31"></a>

### Video templates with all their steps, 2026-12-30 and 31

**Two DGX Sparks with GB10 GPUs, release 1.5.0 (`8c9891ee`), ComfyUI 0.50.0
(`908b255d8`), torch 2.15.0, torchmonarch 0.8.0, xFuser 0.8.0 and comfy-kitchen 0.2.45
on both, the first Spark under a 2100 MHz clock cap and the second uncapped.** The tests
of release 1.5.0 had not rendered these 14 video templates with all their steps. Here each
ran once as shipped, in a new ComfyUI, with its own size, length, sampler and steps, and
seed 1031. `auto` chose `uly2` for all of them.

All 14 finished, with one digest of the latent on both Sparks. A program compared
neighbouring places within the frames, in all of the picture and in each half, and
found no noise. Seconds are the longer of the two Sparks' sampling, and the whole prompt
with the text model, the load, the decode and the saved file.

| Template | File | Size, frames | Steps, sampler, CFG | Sampling, s | Whole prompt, s |
|---|---|---|---|---:|---:|
| Wan-Animate 2 (`wan-animate2`) | INT8 ConvRot | 480x832, 81 | 6, `lcm`, 1 | 193.0 | 250 |
| Wan-Animate 2 Distilled (`wan-animate2-distilled`) | BF16 | 480x832, 81 | 10, `lcm`, 1 | 357.4 | 439 |
| Wan-Animate 2, warm (`wan-animate2-bfloat16-warm`) | BF16 | 480x832, 81 | 6, `lcm`, 1 | 230.6 | 306 |
| Wan-Animate 2, memory saver (`wan-animate2-memory-saver`) | BF16 | 480x832, 81 | 6, `lcm`, 1 | 274.8 | 353 |
| Wan-Animate 2, base quality (`wan-animate2-base-quality`) | BF16 | 480x832, 81 | 20, `euler`, 1 | 723.5 | 793 |
| Wan 2.1 text to video (`wan-t2v`) | FP8-scaled | 832x480, 81 | 20, `uni_pc`, 5 | 525.2 | 567 |
| Wan 2.1 image to video (`wan21-i2v`) | FP8-scaled | 832x480, 81 | 20, `uni_pc`, 6 | 533.7 | 585 |
| Wan 2.2 text to video (`wan22-t2v`) | FP16, cast to BF16 | 832x480, 81 | 10 and 10, `euler`, 3.5 | 262.8 and 265.6 | 595 |
| Wan 2.2 image to video (`wan22-i2v`) | FP8-scaled | 640x640, 81 | 10 and 10, `euler`, 3.5 | 223.9 and 223.4 | 505 |
| Wan Bernini-R (`wan-bernini`) | FP8-scaled | 832x480, 81 | 20 and 20, `res_multistep`, 5 | 436.7 and 435.7 | 923 |
| Wan SCAIL Preview (`wan-scail`) | BF16 | 512x896, 81 | 40, `uni_pc`, 5 | 1394.8 | 1452 |
| Kandinsky5-Video Lite (`kandinsky5-video-lite`) | as published | 768x512, 121 | 50, `euler_ancestral`, 5 | 501.4 | 557 |
| Kandinsky5-Video Pro (`kandinsky5-video-pro`) | as published | 768x512, 121 | 50, `euler_ancestral`, 5 | 2749.1 | 2826 |
| HunyuanVideo 1.5 (`hunyuan-video`) | FP16 | 1280x720, 121 | 20, `euler`, 6 | 1842.8 | 1971 |

"File" is how the weights are stored. By default ComfyUI computed the Wan and
HunyuanVideo templates in FP16, those with a BF16 file too, and both Kandinsky
templates in BF16. `wan22-t2v` asks for BF16 and got it.

The figures of `wan-animate2` are from its second run, on 2026-12-31. The first, the
evening before, ran beside other work on the first Spark: it gave the same latent and
sampled for 325.3 s. The warm template and the memory saver sample the same file with the
same settings and gave the same latent. The least memory available on the first Spark was
20.7 GiB, in the warm template.

**Against one Spark.** On 2026-12-31 each template also ran for its first two steps, at the
same size and length, with this pack on one GPU and then, in a new ComfyUI, on both Sparks
with `uly2`. The three templates with two models gave one step to each. All 14 latents
were bit-identical, for those three both after the first model and at the end. Two steps
do not measure the rest of a render, and nobody looked at the videos.

| Template | One GPU, s | `uly2`, s |
|---|---:|---:|
| `wan-animate2` | 89.8 | 67.2 |
| `wan-animate2-distilled` | 100.8 | 73.4 |
| `wan-animate2-bfloat16-warm` | 108.9 | 76.8 |
| `wan-animate2-memory-saver` | 110.3 | 86.4 |
| `wan-animate2-base-quality` | 101.9 | 73.3 |
| `wan-t2v` | 93.6 | 53.1 |
| `wan21-i2v` | 94.5 | 54.8 |
| `wan22-t2v` | 47.1 and 46.2 | 26.7 and 25.9 |
| `wan22-i2v` | 39.2 and 39.0 | 22.9 and 22.5 |
| `wan-bernini` | 38.5 and 38.0 | 22.6 and 22.0 |
| `wan-scail` | 122.6 | 85.3 |
| `kandinsky5-video-lite` | 35.0 | 20.7 |
| `kandinsky5-video-pro` | 193.4 | 109.9 |
| `hunyuan-video` | 339.8 | 187.4 |

These seconds are the sampling, with the first step's setup in it, so they say less about
the speed than a whole render would.

<a id="release-1-4-0-checks"></a>

## Release 1.4.0 checks

**2026-10-28, two DGX Sparks with GB10 GPUs.** The hardware evidence for this
release sits in the family and feature records below, each naming the commit
it ran on. The release commit adds documentation, the version and the SCAIL
refusal code over those commits; it is not an exact-release-commit hardware
retest.

- MOSS-Image text attention bias on ComfyUI `426f5eea`: the 2026-10-27 legs
  ran dgx-monarch `3438874fbf6c`
  ([record](#moss-image-bias-on-comfyui-426f5eea)). On 2026-10-28 the same
  legs ran again on `0511b0ff2142` and reproduced every row: all 40 latent
  and pixel arrays byte-identical to the 2026-10-27 record and the refusal
  text byte-identical, now raised at the driver's model patch preflight; 83
  comparisons, 77 PASS, 3 recorded, 3 harness-equivalent; the first Spark
  capped at 2100 MHz, highest sampled SM clock 2093 MHz.
- Wan SCAIL2 at world 2 on `e11889da5986`
  ([record](#wan-scail2-degree-2-probe-2026-10-28)): uly2 and ring2
  byte-identical to one GPU at one step, cfg2 not. The cfg and ring refusals
  that followed are CPU-tested; no hardware leg has observed them: **NOT RUN**.
- Studio: the 2026-10-28 browser round of 26 rows on the `0511b0ff2142`
  bundle, with the three faults it found fixed in the next commit
  ([STUDIO_INTERFACE_QA](STUDIO_INTERFACE_QA.md#browser-evidence-2026-10-28)).
- Verified updates of both Workers on 2026-10-28 through `9500c57`,
  `c852244`, `0511b0f` and `e11889d`, with `dgxm doctor` at 44 checks and 0
  failures after each.
- **NOT RUN:** the Worker-side bias scan, an all-zero bias, a one-prompt bias
  under uly2+cfg2, SCAIL Preview on cfg2, every layout at world 4, and the
  full sweep runbook; only the cells the records name ran.
- Build and install, on the release commit, in a disposable Python 3.12 venv
  that holds only `build` and `pip`: `python -m build` wrote the sdist and
  the wheel (521 files, the `dgxm` and `dgxm-studio` console scripts and the
  Studio bundle inside). The wheel installed with `--no-deps` and reported
  1.4.0, as did an editable install of a fresh clone of the commit after it;
  `dgxm --help` answered with the runtime dependencies of the rig's Monarch
  venv on the path. The full INSTALL recipe, which rebuilds the xFuser
  compatibility wheel against a ComfyUI interpreter, was **NOT RUN** for this
  release; the rig's own venv already carries that wheel. (Added 2026-12-30: it did
  until that day, when stock xFuser 0.8.0 replaced it on both Sparks
  ([record](#candidate-runs-2026-12-30)).)

<a id="release-test-2026-11-04"></a>

## Template release test (2026-11-04)

This release's own test ran on 2026-12-30 on the release candidate
([below](#release-test-2026-12-30)). Release test v5 on dev `07cc636`, passed on
2026-11-15 ([below](#release-test-v5-07cc636)), is the baseline it is compared
against. The pass on `f297c70` ([below](#release-test-v5-f297c70)) is the one before
that, and the passes here are the earlier ones.

**Correction, 2026-12-22.** This section first named the pass on `07cc636` as the
release's own test. It is not: the changes after it had not run the release test then.

The release test renders every shipped template once on the pair: one step at
seed 1031 on uly2, or ring2 for Omnigen2, which Ulysses cannot run, in one
driver session through the maintained launcher, with an 8 GiB MemAvailable
watchdog on both hosts. Seven templates are skipped, because they need inputs
a user supplies: the two LoRA templates, `dgx-monarch-identity-gate.json` and
`dgx-monarch-lora-low-rss.json`, and five whose demo inputs are not in the
test's ComfyUI input folder (`qwen-image21-edit-mask-rgba`,
`qwen-image21-edit-rgba`, `wan-flowrvs`, `wan-scail2` and `wandancer`). The
three passes of 2026-11-04 ran ComfyUI `8a98ecf58` (v0.44.0 code) and torch
2.12.0+cu132, and the two passes of 2026-11-06 and 07 the same ComfyUI on torch
2.15.0+cu132, each with the head's 2100 MHz cap applied once and its unit off;
no pass sampled the SM clock under load. The sibling ran uncapped.

| pass | dev | rendered | error | skipped | how it ended |
|---|---|---|---|---|---|
| 1, from 02:31 | `4b71822` | 22 | 7 | 2 | the watchdog fired during the LTX 2.3 image-to-video template, the 31st |
| 2, from 04:29 | `15b48c2` | 45 | 20 | 7 | the end of the list |
| 3, from 13:53 | `15b48c2` | 63 | 2 | 7 | the end of the list |

Passes 1 and 2 ran every template in one session with no reset between them,
so each load met what earlier templates had left on the Workers. Of pass 2's
20 errors, 19 were capacity refusals priced beside those models, and one was
the harness's topology choice for Omnigen2. Its Wan 2.2 text-to-video
template reported success after 900.3 s, which hid a 600 s stall: the two
ranks ran collectives of different sizes, the sibling's carrying twice the
head's elements, while the head read 12.5 GiB free and the sibling 26.1 GiB.

Pass 3 reset the attached mesh before every template, as Reset attached mesh
does, and waited 70 s for the next attach. Two templates failed:

- `dgx-monarch-flux2-t2i`: the identity gate's stock reference was priced at
  74.3 GiB against 63.0 GiB on the head, 11.4 GiB short beside the driver's
  33 GiB Flux 2 text encoder, so the gate ended INCONCLUSIVE and the render
  refused the same way.
- `dgx-monarch-wan-animate2-memory-saver`: the loader placed the bare BF16
  base, and the sampler's change to base plus LoRA was priced as a whole
  stock load beside it, 69.1 GiB against 61.8 GiB, 7.4 GiB short.

#139 fixed both and the stall, and the fixes ran on the pair from fresh
fleets. On dev `91fd15f` on 2026-11-05 the Flux 2 template unloaded the
driver's encoder for the gate's stock reference, passed the gate and
rendered, and a second queue rendered with the encoder loaded again
([TROUBLESHOOTING #66](TROUBLESHOOTING.md#66-the-gate-says-inconclusive-on-a-graph-with-no-lora));
the memory-saver's change was admitted on both ranks and rendered; and the
Wan 2.2 text-to-video template sampled 10 steps per stage with the head held
near 12 GiB for two minutes of stage 1, lowest 10.6 GiB, and no stall
([Wan 2.2 T2V](#evidence-wan-2-2-t2v-high-low)). On dev `7c3eecb` the
memory-saver's change loads base and LoRA fresh and samples in 41.4 s, and
the INT8 Wan-Animate 2 template took 100.1 s against pass 3's 240.1 s
([Wan-Animate 2](#evidence-wan-animate-2)). Each of those cells ran alone,
not as part of a pass.

**The pass on dev `79bb47e` (2026-11-06 and 07).** That commit was the last
code change at that date and is not the build this release ships. With
ComfyUI `8a98ecf58` and torch 2.15.0+cu132, the whole pass ran again from
23:38 on 2026-11-06 to 02:38 on 2026-11-07: 66 success, 0 error, 7 skipped,
the same seven. A pass on `7c3eecb` and torch 2.15.0 at
08:13 on 2026-11-06 had read 65 success, 1 error and 7 skipped: the error was
`dgx-monarch-kandinsky5-video-pro`, refused at the identity gate's re-price,
89.9 GiB against 83.0 GiB, 6.9 GiB short, because the actor still held the
host copy of the file the loader had placed and the stale gate dropped
([TROUBLESHOOTING #146](TROUBLESHOOTING.md#146-a-worker-keeps-a-dropped-models-host-memory-and-the-next-load-is-priced-short)).
On `79bb47e` that row renders in 150.1 s and every other row kept its status.
The head's lowest MemAvailable over the pass was 19.6 GiB, against 12.1 GiB at
08:13. Over the 65 rows both passes rendered, wall times read 5346 s against
5171 s, +3.4 percent, of which +210 s is `dgx-monarch-kroma-t2i` (290.1 s
against 80.0 s): its gate ran the same three proof renders, and the stock
load for the comparison took 234.1 s where it had taken 22.9 s, the only one
of 67 first loads over 60 s. The sibling's copy of that load finished in
under 80 s, the journals and the kernel log show nothing for those minutes,
and the same load ran in 13.4 s on a fresh fleet and 12.4 s after a slab load
on the idle rig at 07:23 ([host memory after a load](#host-memory-2026-11-06)).
It is recorded as a one-off the records do not explain. Without that row the
pass is 0.7 percent faster; the harness reads walls in 5 s steps, and the
first-use gate ran for 44 templates in this pass and 45 in the 08:13 pass,
since each deploy makes every combination stale. Records:
`out/vetting_2026-11-03/acceptance_v4_purge/` (`results_acceptance.tsv`, one
JSON per template, the 1 Hz traces of both hosts, `compare_v3_v4.txt`); the
08:13 pass in `out/vetting_2026-11-03/acceptance_v3_torch215/`.

<a id="demo-inputs-first-start"></a>

**The demo inputs at a first start, 2026-11-11.** On dev `4180679` and
ComfyUI `4d64a8bc072b`, the first Spark capped at max 2100 MHz, the driver's
input folder was listed before the pass's first driver start and again after
it. The start logged
`demo inputs: placed 10 template demo file(s)` with the folder and the names,
and that files already there are never replaced. Ten names were added,
each at the repository's byte size; none was removed; no entry that was there
before changed in size or modification time; and all 22 demo names were
present afterwards. The other 12 names were already there as local files of
other sizes, and the pack left them alone, so a graph that loads one of those
names reads the local file. The record is
`out/review_round_2026-11-07/final_v045/rE_grant_inputs/` in the validation
tree.

The whole pass ran again on dev `f297c70`, on torch 2.15.0+cu132, on
2026-11-14 and passed, and once more on dev `07cc636` on 2026-11-15, where
it passed with the same counts. The seven templates skipped here rendered in
both: the five whose demo inputs were absent here in the main pass, and the
two LoRA templates in the second leg
([release test v5 on f297c70](#release-test-v5-f297c70),
[on 07cc636](#release-test-v5-07cc636)).

## Comparison method

- **Native reference:** an independent stock ComfyUI workflow.
- **Local reference:** the corresponding DGX Monarch workflow on one GPU.
- **DP2 reference:** sample 0 of a two-sample data-parallel run using stock
  model forward calls. This is not automatically an independent native reference.
- **Resident comparison:** FSDP or a memory-saving load compared with ordinary
  residency. Passing this comparison does not establish native-reference fidelity.
- **Cross-rank agreement:** workers returned the same result. They can agree
  while both differ from a reference, so this alone does not prove accuracy.

One-step fidelity tests use normalized RMS difference (NRMS), usually with a
0.10 limit. Latent and decoded-pixel measurements are separate surfaces and
must not be substituted for each other. "Identical" below means equality of
the compared arrays. Full-render completion and warm timing are separate from
one-step accuracy. Multi-step differences are descriptive unless a test
explicitly declares a threshold; no general decoded-video or audio quality
threshold is claimed.

Two renders whose conditioning holds a driver VAE encode of several images
compare only if they share one conditioning. Until this release the driver
encoded such a batch in splits sized from free memory, and another split
gives other bits ([the conditioning rule](#conditioning-rule)).

September campaign runs used torch 2.12.0+cu132, torchmonarch 0.6.0 and world 2.
The first Spark was capped at 2100 MHz and the second was unrestricted.
Older records stamped NCCL 2.29.7, the torch build version; the loaded library
was 2.30.7. The pure-Ulysses image-family comparisons used NCCL 2.32.3,
with a separate comparison against 2.30.7. Software and recipe details for
the campaign records are in [Campaign results](CAMPAIGN_RESULTS.md).

A result applies to the named checkpoint, precision, topology, inputs and
comparison. It does not cover every workflow in a family. CPU tests, source
inspection, admission rules and successful loads are not hardware fidelity
results. `CHECK`, `INCONCLUSIVE` and a capacity refusal are not accuracy passes.
Native latent RDMA qualification is recorded [separately](#native-rdma);
model-render comparisons do not qualify that path.

## Campaign summary

The main campaign retained 2,597 primary records and 15 retries from 2,632
selected cases. Another 35 selected cases did not run because their reference
failed. Outcomes were 2,186 PASS, 86 PASS-capacity, 153 CHECK, 116 non-crash
FINDING and 56 crashes. PASS-capacity means an expected refusal, not a render.
A follow-on retained 98 primary records: 27 PASS, 59 PASS-capacity, 3 CHECK,
9 FINDING and no crashes. Its findings were refusals where the matrix expected
a render; its CHECKs lacked usable references.

Coverage was incomplete: 3,009 of 4,560 unselected cases had no record on any
tested version. Only 26 selected video cases and their local references ran;
the full Sol-Attn wave did not run. Physical-output auditing was incomplete,
and historical ownership and cleanup receipts were not recorded. Individual
results below do not remove those limitations or replace the original verdicts.
See [Campaign results](CAMPAIGN_RESULTS.md) for retained measurements.
(Correction, 2026-12-28: the published exports give 2,874 unselected cases
without a record, not 3,009. No retained table explains the difference.)

<a id="campaign-ring2-cudnn"></a>

**Addition, 2026-12-28: `ring2` on TORCH_CUDNN.** This page did not say that
`ring2` on this kernel mostly missed the limit in the main campaign. Of its 45
one-step comparisons with one GPU, 42 read above 0.10, at NRMS 0.105 to 1.111,
and all 42 are among the 153 CHECK. On TORCH_FLASH 7 of the same 45 cells read
above it. By family on TORCH_CUDNN:

| Family | Above 0.10 | NRMS |
|---|---|---|
| Chroma and Radiance | 16 of 16 | 0.494 to 1.111 |
| Krea2 | 12 of 12 | 0.105 to 0.820 |
| Kandinsky 5 | 2 of 2 | 0.399 |
| Lens | 2 of 2 | 0.363 and 0.653 |
| Z-Image | 2 of 2 | 0.204 and 0.651 |
| OmniGen2 | 2 of 2 | 0.916, both |
| Anima | 1 of 1 | 0.869 |
| Boogu | 1 of 1 | 0.472 |
| Flux | 1 of 1 | 0.650 |
| Hunyuan | 1 of 1 | 0.547 |
| LongCat | 1 of 1 | 0.555 |
| Qwen-Image | 1 of 1 | 0.717 |
| ERNIE-Image | 0 of 1 | 0.065 |
| PixelDiT and PiD | 0 of 2 | 0.0 |

The campaign ran the build of 2026-09-12. It merged the ring's blocks with zeros
where each block's log-sum-exp belongs. Since 2026-09-15 that value comes from
torch's own cuDNN operator ([DESIGN](DESIGN.md)), and every public release has
this repair. Two models have been compared with one GPU on this route since, at
one step each: Krea2 at 512 square on 2026-10-02 (NRMS 0.009443,
[xFuser check](#dependency-and-setup-checks)) and the FLUX.3 Klein Base edit
graph on 2026-10-16 (0.019 on BF16 and 0.030 on INT8 ConvRot, both rendered
under an accuracy waiver). OmniGen2 FP16, the one model that `auto` sends to
`ring2`, was compared at 4 steps on 2026-12-28 (NRMS 0.0020) and on 2026-12-30
(0.0019, [below](#ring2-omnigen2-2026-12-28)). Krea2 Turbo FP8 rendered on it on
2026-12-27 and 2026-12-30 and was not compared with one GPU. No other family has been measured on `ring2` with
TORCH_CUDNN since the repair.

<a id="ring2-later-render"></a>

**Addition, 2026-12-28: the first `ring2` render and later ones.** On `ring2` the
first render after ComfyUI starts can give another picture than a later one for
the same request and seed. The first record is from 2026-08-27: FLUX.1 dev BF16,
resident on `ring2`, was rendered, unloaded and rendered again, and the two
pictures read NRMS 0.004436, with a largest difference of 26 of 255. The same
sequence on `uly2` was exact. That night the first ring render of a ComfyUI
process gave one and the same latent in three processes, in one of them after a
`uly2` render and a new load of the model. A later ring render gave another
latent, the same in two processes, in one of them after two renders on
`ring2+fsdp`. So the change follows the ring renders of the process, not the
load. The day before,
the clean-reload check of OmniGen2 FP16 on `ring2+fsdp` had failed at a latent
difference of 0.141 on TORCH_FLASH. Since 2026-08-27 `ring2+fsdp` refuses
([DESIGN](DESIGN.md)).

The first-use check compares latents over separate loads, and the main campaign
kept its results (torch 2.12, the build of 2026-09-12). On `ring2`:

| Kernel | Checks | With a difference | Largest latent difference of those |
|---|---|---|---|
| TORCH_FLASH | 36 | 28 | 0.054 to 11.6 |
| SAGE_AUTO | 37 | 24 | 0.048 to 9.13 |
| TORCH_CUDNN | 36 | 0 | none |

None of the 52 checks with a difference passed. On every other layout every
check of that campaign read 0.0 on all three kernels. In that build the ring on
TORCH_CUDNN merged its blocks with zeros, as described above, so its row says
nothing about the repaired ring, which differed in the same way until 1.5.0
([below](#ring2-omnigen2-2026-12-28)).

The repair of 2026-09-15 did not touch the other kernels, and the difference was
read again after it, on TORCH_FLASH without a LoRA: MOSS-Image SFT BF16 0.185 and
Kromoss BF16 0.188 on 2026-10-21, OmniGen2 FP16 0.108 on 2026-11-04 and 0.103 on
2026-11-06 and 2026-11-07, the last two on torch 2.15. Wan SCAIL-2 FP8 read 0.0
on 2026-10-28. Since 2026-11-13 the check makes no proof render for a model
without a LoRA that takes no slab residency, OmniGen2 among them, so it no longer
reads this. The runs of 2026-12-27 did not test it either: Krea2 Turbo FP8 at 512
square gave equal latents three times out of three on `ring2`, one step on
TORCH_FLASH and on TORCH_CUDNN and 8 steps on TORCH_CUDNN, but each run was the
first ring render of a new process.

<a id="ring2-omnigen2-2026-12-28"></a>

On 2026-12-28 OmniGen2 FP16 was read on both kernels, on dev `7a168606`, which does not
hold the correction below, with ComfyUI 0.50.0, comfy-kitchen 0.2.45 and NVIDIA driver
580.196.07: the template's graph at 1024 square, CFG 5, 4 steps, one seed rendered
twice in one process, with new render processes for the second kernel. One GPU is
ComfyUI's own nodes.

| Kernel on `ring2` | First render against one GPU | The two renders against each other |
|---|---|---|
| TORCH_FLASH | NRMS 0.0020, largest difference 0.175 | NRMS 0.0020, largest difference 0.086 |
| TORCH_CUDNN | NRMS 0.0020, largest difference 0.197 | NRMS 0.0020, largest difference 0.084 |

At the template's 20 steps the TORCH_FLASH render read NRMS 0.0047 against one GPU.

The cause, as read in the code: yunchang, the
package under xFuser's ring attention, merges the ring's blocks in a TorchScript
function. Torch runs such a function plainly on its first call in a process and
as one fused GPU kernel afterwards, and the two round differently. `auto` chooses
`ring2` only for OmniGen2. From 1.5.0 on a Worker runs the same formula as a plain
function instead, on every ring kernel, so every ring render of a process takes
the same operations.

<a id="ring2-omnigen2-2026-12-30"></a>

**Addition, 2026-12-30.** On dev `3aea2a9b`, which holds that correction, the same
renders ran again with the same ComfyUI and packages, now on NVIDIA driver
580.196.11. One GPU is the latents of 2026-12-28:

| Kernel on `ring2` | First render against one GPU | The two renders against each other |
|---|---|---|
| TORCH_FLASH | NRMS 0.0020, largest difference 0.076 | Bytes equal |
| TORCH_CUDNN | NRMS 0.0019, largest difference 0.114 | Bytes equal |

At the template's 20 steps the TORCH_FLASH render read NRMS 0.0043 against one GPU,
with a largest difference of 0.917. So a later render of a seed no longer differs from
the first one, as the cause read in the code would have it. The small distance from one GPU
stays: a ring merges its attention from parts. No other family has rendered one
seed twice in one process, or been compared with one GPU, on a ring with the
correction, and `ring2+fsdp` has not been read with it either.

**2026-10-27, external reproduction.** Community four-Spark users reran the
cells of the published one-GPU and two-node campaign tables on their own
Sparks, with no clock cap, and reported the results publicly.
They compared 109 of the 117 published cells
([Benchmarks](BENCHMARKS.md#campaign-render-times-stills-2026-09-12-to-2026-09-28-head-capped)):
108 PASS and 1 CHECK, LTX 2.5 two-stage on `auto` at one-step NRMS 0.120
against the 0.10 limit. Their times ran a median 5.5 percent faster than
published, with 94 of the 109 cells within 10 percent and 104 within
15 percent. This project has not reproduced their runs.
[Benchmarks](BENCHMARKS.md#community-four-node-results-2026-10-27) records
them with their four-node results.

## Image models

<a id="evidence-krea2-raw-turbo"></a>

### Krea2 RAW and Turbo

Pure-Ulysses tests on TORCH_FLASH matched DP2 latents exactly:
RAW BF16 at 1536 and 1448 with odd/even text and image rows, batch 2 and the
template; RAW INT8 ConvRot and Turbo FP8-scaled on the template. This does
not cover the SAGE route (row 11), which auto chooses for FP8 above 2.36 MP,
and from 1.2 MP at CFG 1 under a plain sampler. The unchanged
ring2 control read NRMS 0.012292.

Resident-versus-FSDP comparisons passed with identical outputs for RAW
and Turbo BF16, FP8-scaled and, after its wrap repair, INT8 ConvRot. All 60
non-LoRA Krea2 FSDP records in the September campaign passed. Krea2 LoRA/FSDP
is different: the follow-on refused quantized shards and incompatible
FP32-stored/live-BF16 parameters before baking; it did not establish accuracy for those combinations.

NVFP4 Ulysses measured one-step NRMS 0.014 without shared activation scale
and 0.011 with it. A separate 512-square CFG-1 native control measured
0.018844. Padding can still raise a shared scale relative to an unpadded
one-GPU tensor. No hook-cost or non-Krea/non-Chroma NVFP4 control was measured.

**Addition, 2026-11-24.** The 0.014 reading was taken on 2026-09-03 and the
0.011 reading on 2026-09-05, both on the shipped template at 1536 square, CFG
1, euler_cfg_pp, one step, read on the decoded image. Since 1.5.0 only real
rows enter the shared scale, so a shared scale is no longer raised by padding.

Auto had no cfg2 rule for this model when this was written; cfg2 was explicit.
(Correction, 2026-12-28: since Campaign K of 2026-10-14 `auto` takes cfg2 by row 15
from 1.2 to 2.36 MP on FP8 and BF16, [the record](#campaign-k-cfg2).) Plain samplers at CFG 1
have no unconditional batch to split, while cfg++ samplers retain it. Unequal
cfg2 prompts use padding and a key mask; combined sequence/CFG topologies
refuse that asymmetric pair. ConditioningZeroOut is real conditioning, not
padding. Reference-image workflows refuse sequence or CFG splitting and
must use `single`. Padded ring/hybrid requests refuse unless an explicit
accuracy waiver is recorded. INT8 LoRA swaps measured 10.9/9.7/9.7 seconds.

**Addition, 2026-11-24.** That ConditioningZeroOut is real conditioning holds
for the zeroed rows themselves, but before 1.5.0 a zeroed negative shorter than
the prompt kept the pad's rows too and ran at the prompt's row count on cfg2;
the pad now stamps each conditioning's own count and the forward cuts to it
([MODELS](MODELS.md#model-krea2-raw-turbo),
[equal pairs](#equal-pairs-krea2-qwen-2026-11-24)).

**Addition, 2026-12-27.** On dev `6f90cb91` and ComfyUI 0.50.0
([the runs](#candidate-runs-2026-12-27)), against one GPU:

| Render | Layout | Reading |
|---|---|---|
| Turbo FP8, a batch of two from one prompt, 1024 square, 2 steps of euler_cfg_pp, CFG 1 | `dp2` | Each row bytes equal to the same row rendered alone |
| Turbo FP8, two prompts of 40 and 20 rows against a negative of 20, 1280 square, 2 steps, CFG 3.5 | `auto` took `uly2` by row 11, on TORCH_FLASH | Bytes equal |
| RAW NVFP4, 1024 square, one step, CFG 3.5 | `uly2` | NRMS 0.0163, largest difference 0.485 |
| RAW NVFP4 with lists of prompts, on `cfg2` | | [cfg2 with prompts of different length](#cfg2-uneven-pairs-2026-12-27) |
| Turbo FP8, batch 2, samplers that add noise at each step | `dp2` | [Data parallelism](#dp2-noise-2026-12-27) |

The shipped template at 1536 square took cfg2 under `auto` and sampled its 8
steps in 31.6 s, the first-use check aside. With the sampler `euler` in place of
its own, `auto` took uly2 and the same 8 steps sampled in 19.2 s.

<a id="evidence-kroma"></a>

### Kroma

**2026-10-12, source `328c16779a68feda57544cfc1ee43d1f314d73a4`, ComfyUI
`e8665ca8e4089ab917567cdb491308e1397663d4`.** Driver and actors used source
manifest `9af02423527ceb23064760a15350f81331ec0833797d6d3e95b9deba97619229`.
Pure Ulysses on two NVIDIA GB10 GPUs with TORCH_FLASH was compared with
independent stock one-GPU ComfyUI, using each checkpoint's own matched reference.

The full graphs used batch 1, 1024×1024, 8 Euler/simple steps, CFG 1,
denoise 1, native Flux-style mu 1.15 and ConditioningZeroOut. The BF16
upscale graph then decoded, scaled pixels 2x with Lanczos, re-encoded with
the same VAE and refined at 2048×2048 for 4 steps at denoise 0.2 and CFG 1.

| Graph or control | Stock comparison | Cross-rank latents |
|---|---|---|
| BF16, full 8 steps at 1024×1024 | Identical conditioning, latents, floating decoded images and PNG pixels; max abs 0 | Identical |
| Local INT8, full 8 steps at 1024×1024 | Identical conditioning, latents, floating decoded images and PNG pixels; max abs 0 | Identical |
| BF16 upscale, initial 8-step stage at 1024×1024 | Identical latents, floating decoded images and PNG pixels; max abs 0 | Identical |
| BF16 upscale, 4-step refinement at 2048×2048 | Identical latents, floating decoded images and PNG pixels; max abs 0 | Identical |
| Kroma BF16 padding, one step at 1040×1040 | Identical conditioning, latents, floating decoded images and PNG pixels; PNG NRMS 0 | Identical |
| Krea2 RAW shared-adapter control, one step at 1024×1024 | Identical conditioning, latents, floating decoded images and PNG pixels; max abs 0 | Identical |

The full-workflow criterion is exact equality of the compared tensors and
pixels. The one-step Kroma padding control uses the separately declared
decoded-PNG NRMS limit of 0.10: RMS(pixel difference) / RMS(reference pixels),
with a denominator of 1 for an all-zero reference. The Krea2 RAW control retains its predeclared
exact comparison. The padding threshold does not apply to RAW or full renders.
PNG comparisons use decoded integer pixel arrays, not PNG container hashes.

| Graph or control | Seed | Positive prompt and suffix | Text rows |
|---|---:|---|---:|
| BF16 | 2026101201 | Teapot prompt from the BF16 template plus ` kroma-20261012-bf16.` | 119 |
| Local INT8 | 2026101202 | Teapot prompt from the INT8 template plus ` kroma-20261012-int8.` | 117 |
| BF16 upscale | 2026101203, both stages | Teapot prompt from the upscale template plus ` kroma-20261012-upscale.` | 117 |
| Padding control | 2026101201 | Bicycle prompt below plus ` kroma-20261012-bf16.` | 73 |
| Krea2 RAW control | 2026101204 | Teapot prompt from the BF16 template plus ` kroma-20261012-bf16.` | 119 |

The templates at the tested source commit define the full graph and teapot
prompt. Each reference and candidate used the same prompt, seed, conditioning,
checkpoint and VAE. The padding control had 4,225 image rows and 73 text rows;
it qualifies that one-step comparison, not full 8-step padded rendering.
The independent bicycle prompt, before the table's suffix, was:

> A documentary photograph of a red bicycle leaning against a pale stone wall after the rain. A woven basket on the handlebars holds yellow flowers. Afternoon light casts soft shadows across the wet cobblestones, with crisp metal spokes and natural colors. Fine detail.

The RAW control derived from the BF16 graph by changing only the diffusion
checkpoint to `krea2_raw_bf16.safetensors`, the step count to 1 and the seed
to 2026101204. It checks the shared adapter correction, not a recommended
RAW generation recipe.

On prior source `c988d2c1ae7e7e7fd78cfb116db411a6e898f187`, the first
BF16 8-step comparison differed from stock (decoded-PNG NRMS 0.025169).
Preserving the complete stock row shape through Krea2's final projection
removed that BF16 difference in the fixed-source rerun above.
The earlier result does not qualify the fixed source or other workflows.
All five fixed-source comparisons produced finite outputs of the expected
shape with source-matched ranks. Their scoped identity gates passed and
owned actor cleanup was confirmed; these checks are separate from fidelity.

Tested files and SHA-256 identities:

| Artifact | SHA-256 |
|---|---|
| `kroma-v0.3.1-turbo-opd.safetensors` | `3cfb5bc847c804ea8e8f894677f7e16ebe4c9ff0f978896cc5e7eb1e64fc7d82` |
| Local `kromaKrea2_opd.safetensors` | `96043ecf3e920288fbf6f13ca81ba3629fe02e9f8729ed116382ebe4978e7839` |
| Control `krea2_raw_bf16.safetensors` | `f99bb0ff8e362b77342bc4994e0c50906fe7ef7074864b181b7d48d2fa6d03d7` |
| Local `qwen3vl_4b_bf16.safetensors` | `341d8e1bdd34d3c5119b5b768badf87ed2a1d663e79d331b85b4c1fc4f7bf498` |
| `qwen_image_vae.safetensors` | `a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f` |

The [artifact manifest](../example_workflows/artifacts.toml) separately lists
the pinned upstream encoder download, whose SHA-256 is
`36f3ff447ef59201722e8f9ce6020c9819fdcfba6aa2608c4e09b1c0ce114e34`.
Its file hash differs from the tested local encoder's, but a 2026-10-12
per-tensor comparison found all 713 tensors byte-identical, with equal dtypes
and shapes and none missing on either side, after the `model.language_model.`
to `model.` key rename that ComfyUI's `krea2` CLIP loader applies. Only the
header layout and metadata differ, so these results cover the pinned
download's encoder weights. The local INT8 conversion's upstream version and
provenance remain unverified. Comparing it with itself on one GPU does not
measure quantization error against BF16.

These resident results do not qualify LoRA, FSDP, cfg2, ring, hybrid topologies,
other attention kernels, reference-image conditioning, other quantizations
or unlisted dimensions. A Kroma BF16 file reads as family krea2, but Krea2's
cfg2 row 15 excludes Kroma: measured on 2026-10-16, cfg2 on the shipped
graph's zero-conditioning negative did not match one GPU, so `auto` keeps
Ulysses for Kroma at every CFG and sampler ([Kroma cfg2](#kroma-cfg2),
[cfg2 crossover rows](#campaign-k-cfg2)). The shipped 1024×1024 graphs, the
2048×2048 refinement and the INT8 file keep Ulysses as well.

#### Kroma manual FSDP

**2026-10-12, source `c334e4dca68297f7dadbc53e8982680ce04fbd6d`.** The
runtime manifest, ComfyUI revision and artifact hashes are the same as the
resident record above. Two NVIDIA GB10 GPUs with TORCH_FLASH used the shipped
graphs at 1024×1024, 8 Euler/simple steps, CFG 1, denoise 1 and native mu
1.15. BF16 refinement continued at 2048×2048 for 4 steps at denoise 0.2
following the same Lanczos pixel-upscale and VAE re-encode sequence. Each
candidate had an independent, matched stock one-GPU reference at
the same image batch size. The acceptance criterion remained exact equality.

| Checkpoint | Topology / batch | Stock comparison | PNG NRMS | Maximum PNG channel difference | Result |
|---|---|---|---:|---:|---|
| BF16 | `uly2+fsdp` / 1 | Conditioning, latents, floating decoded images and PNG pixels identical | 0 | 0 | Qualified |
| Local INT8 | `uly2+fsdp` / 1 | Conditioning, latents, floating decoded images and PNG pixels identical | 0 | 0 | Qualified |
| BF16 2x refinement, both stages | `uly2+fsdp` / 1 | Conditioning, both sampler latents, floating decoded images and PNG pixels identical | 0 | 0 | Qualified |
| BF16 | `dp2+fsdp` / 2 | Conditioning identical; latents and pixels differ | 0.0733553770 (7.335538%) | 254 | **CHECK** |
| Local INT8 | `dp2+fsdp` / 2 | Conditioning identical; latents and pixels differ | 0.0857061815 (8.570618%) | 232 | **CHECK** |
| BF16 2x refinement | `dp2+fsdp` / initial 2 | First stage completed; native VAE re-encode produced latent batch 1 and DP2 refused refinement | n/a | n/a | **BLOCKED**, no end-to-end comparison |

PNG NRMS is RMS(decoded pixel difference) / RMS(reference pixels), with a
denominator of 1 for an all-zero reference. PNG metadata is excluded. The
nonzero rows failed the exact criterion; no tolerance was substituted.
Both batch-2 T2I rows passed source/artifact checks, correctly assembled their DP
slices, and passed fresh FSDP clean-reload readiness proofs and the normal
first-use Gate. Those checks establish execution, not stock fidelity.
Within-group rank identity passed for `uly2+fsdp`; it is not applicable across
the two independent singleton DP groups in `dp2+fsdp`. Owned actor cleanup
completed for every candidate, including the blocked refinement. The final
paired idle/ownership check passed. The blocked run had a fresh first-stage
FSDP proof, not a passing refinement.

| Checkpoint / image batch | Seed | Suffix appended to its template's teapot prompt | Text rows |
|---|---:|---|---:|
| BF16 / 1 | 2026101201 | ` kroma-fsdp-20261012-bf16-b1.` | 124 |
| Local INT8 / 1 | 2026101202 | ` kroma-fsdp-20261012-int8-b1.` | 122 |
| BF16 2x refinement / 1 | 2026101203, both stages | ` kroma-fsdp-20261012-upscale-b1.` | 122 |
| BF16 / 2 | 2026101201 | ` kroma-fsdp-20261012-bf16-b2.` | 124 |
| Local INT8 / 2 | 2026101202 | ` kroma-fsdp-20261012-int8-b2.` | 122 |
| BF16 2x refinement / initial 2 | 2026101203, both stages requested | ` kroma-fsdp-20261012-upscale-b2.` | 122 |

Conditioning had shape `[1, text_rows, 30720]`; batch 2 refers to generated
images, not two separately encoded prompts. All pair inputs were identical.
The salts specify those inputs; they are not evidence of a fresh Gate ceremony.
The recorded normal first-use `fsdp_clean_reload` proof establishes the fresh
FSDP reload.

A BF16 resident `dp2` control reused the batch-2 inputs and produced latents
bit-identical to `dp2+fsdp` for both images. The stock-batch2 latent mismatch
therefore also occurs without FSDP. A stock-only BF16 diagnostic replayed
the first denoiser call with identical inputs: repeating the full batch of 2
was exact, while concatenating two batch-1 calls differed by maximum absolute
0.03125. The first observed Linear difference was `tmlp.0` on input shape
`[2, 1, 256]`: two values differed, maximum 1.4901161193847656e-8. This is not
a claim that this one layer solely caused the final drift. The complete
8-step diagnostic sampler still matched the original stock latent exactly;
the observer did not replace its output. The native Krea2 batch-shape
sensitivity was reproduced independently of FSDP.

The resident control's decoded PNGs differed from FSDP by NRMS 0.0110233649
(1.102336%), maximum channel difference 58. A separate VAE
diagnostic reproduced the FSDP pixels by decoding the identical latents as
one batch of 2, and reproduced the resident pixels by concatenating two
batch-1 decodes. Repeating the full batch-2 decode was exact. This demonstrates
a decode batch-shape difference; the original memory condition that selected
the historical decode batch sizes was not captured. It does not qualify DP2
or attribute all latent drift to a single operation.

The FSDP result qualifies the batch-1 T2I and BF16 refinement rows above.
Both refinement stages had exact within-group rank outputs; their native VAE
decode batch size was 1. The first-use proof may cover both stages; a separate
reload per stage is not claimed.

The initial batch-2 upscale candidate failed before refinement sampling.
On the pinned ComfyUI revision, native `VAEEncode` sends the IMAGE batch to
WanVAE as video frames. Temporal rounding maps two frames to one, producing
latent shape `[1, 16, 1, 256, 256]`. The stock graph's second sampler had that
same batch-1 shape; DP2 correctly refused a batch it cannot divide between
two groups. The graph is batch 1 only: increasing its initial batch widget
does not create independent-image DP2 refinement. No graph or ComfyUI changes
were made, and no end-to-end batch-2 refinement acceptance is claimed.

LoRA and unlisted topologies or shapes are not qualified by this record.
Existing resident refinement acceptance remains valid. The local INT8
provenance limitation above still applies; the 2026-10-12 per-tensor encoder
comparison above extends these results to the pinned upstream file. Strict actor
module-origin attestation was unavailable under the production policy; the
managed runtime was separately verified and normal source/artifact/generation
checks remained active. Native RDMA was not exercised.

#### Kroma cfg2

**2026-10-16, dgx-monarch `70fb8997e3ea7b4e771eb046a046a4c8e6d6fdf3`, ComfyUI
`29e28e2b488e7739c351c331d73da25aa435da5c`.** Campaign K's method compared
cfg2 and `uly2` with one GPU on two NVIDIA GB10 GPUs with TORCH_FLASH, the
first Spark capped at 2100 MHz: `benchmark/run_matrix.py` in cluster mode, with
the reference taken from batch row 0 of a same-build dp2 render of batch 2.
The cells used the BF16 template's checkpoint, prompt, seed 42, 8 Euler/simple
steps and native mu at CFG 1.5, not the template's CFG 1: plain Euler at CFG 1
drops the unconditional pass, so cfg2 has nothing to split there, and 1.5 is
the top of the model card's range. Each size ran two negatives. The template's
ConditioningZeroOut copies the positive's 103 text rows, so one GPU evaluates
both in one batch-2 call. An empty text negative has 5 rows, so one GPU makes
two batch-1 calls. Walls are warm sampler walls without text encoding or decode.

| Size | Negative | cfg2 against one GPU | cfg2 warm | `uly2` warm | One GPU warm |
|---|---|---|---|---|---|
| 1152×1152 | Zeroed (template) | One-step NRMS 0.0108; full schedule max abs 4.07 | 30.3, 22.3 s | 25.1, 25.1 s | 39.4, 39.0 s |
| 1152×1152 | Empty text | Identical, full schedule and one step | 19.3, 19.4 s | 25.2, 25.4 s | 39.1, 39.0 s |
| 1536×1536 | Zeroed (template) | One-step NRMS 0.0087; full schedule max abs 2.31 | 38.2, 38.4 s | 46.0, 46.2 s | 75.5, 75.8 s |
| 1536×1536 | Empty text | Identical, full schedule and one step | 38.0, 37.9 s | 46.8, 46.9 s | 76.1, 76.1 s |

`uly2` matched one GPU exactly for every pair, full schedule and one step.
On the zeroed pair cfg2 makes two batch-1 calls where one GPU makes one batch-2
call, the stock batch-shape difference the FSDP record above found. The
[cfg2 row bar](DESIGN.md#54-topology--auto-mode) needs cfg2 bit-identical to
one GPU at every measured size, so row 15's record excludes Kroma, which
`auto` recognizes by the merge record in its header, and a Kroma BF16 file
keeps row 12. The records are the cells `kroma-bf16-1152-cfg15-euler` and
`kroma-bf16-1536-cfg15-euler`. A CFG++ sampler at CFG 1, the other route to
row 15, was not run.

<a id="evidence-chroma"></a>

### Chroma

Cfg2 comparisons of the shipped 100/28-token prompt pair at
1024 square matched a one-GPU probe exactly for BF16, FP8-scaled, FP8 mixed,
MXFP8 and INT8 ConvRot. Trimming cfg padding before the stock forward keeps
its original unmasked call. Equal-length prompts take a different path:
BF16 cfg2 read NRMS 0.034 because stock batches both conditions together.
Since 2026-11-07 rows 20 and 19 grant only a pair whose text rows differ, so
auto keeps Ulysses for an equal pair ([equal pairs](#campaign-k-equal-pairs)).

**Addition, 2026-11-24.** On FP8 from 1.2 to 1.64 MP, and on an MXFP8, NVFP4
or cast file at any size, an equal pair now keeps cfg2
([equal pairs](#campaign-k-equal-pairs)). (Correction, 2026-12-22: on Chroma
this holds only below 1.64 MP. From there up every pair takes Ulysses.)

BF16 pure Ulysses matched same-build local references at 1024 and
1536 for 100/28 and 44/44 prompts, and across 26-step controls including
45/45 and 101/29 prompts. FP8-scaled and INT8 ConvRot tests
matched fresh one-GPU references for the one-step probe and both 26-step
renders, including a changed seed. Their warm times were 32.1 versus 46.2
seconds and 34.0 versus 50.0 seconds. Odd 1040-square FP8-scaled and Radiance
controls were exact. The 1536 FP8-mixed SAGE_AUTO probe read 0.072037.
These comparisons do not cover ring, hybrid or FSDP generally.

Ulysses excludes divisibility padding from attention and restores stock token
order. Effective attention masks still refuse under sequence parallelism;
a no-op mask is accepted. Chroma's text encoder does not create a masked
padding tail, so unequal prompts alone do not explain older deviations.
Padded ring/hybrid requests retain the explicit accuracy refusal.

Chroma NVFP4 remains blocked by `shard_quant_scale:chroma` on sharded
layouts. Shared activation scale reduced Ulysses NRMS from 0.131 to 0.120
and cfg2 from 0.134 to 0.129, still above 0.10. A waived probe of
the unequal 100/28 pair was exact, but the folded 44/44 pair remained above
the limit. Neither isolated success removes the guard. An older test had inconsistent token counts and supplies no accuracy evidence.

**Addition, 2026-12-25.** Every reading here was taken at ComfyUI's default
shift for this model, about 3.16. The template of 1.5.0 sets shift 1. The
comparisons stand, because both sides of each had the same shift. No reading
at shift 1 had been taken on two Sparks on that day.

**Addition, 2026-12-27.** At shift 1, on Chroma1-HD FP8 mixed at 1024 square
(dev `6f90cb91`, ComfyUI 0.50.0): 4 of the template's 26 steps at CFG 3.5 on
uly2 gave a latent bytes equal to the one of ComfyUI's own nodes on one GPU, with
ComfyUI's ModelSamplingAuraFlow at shift 1. One step at CFG 1 on uly2 was bytes
equal to one GPU too. All 26 steps gave bytes equal latents on uly2 and on cfg2;
no one-GPU render of the 26 steps was compared. The template as shipped took cfg2
under `auto`: 23.2 s of sampling, 34.6 s for the prompt. A padded canvas, 1040
square, on ring2 refused class K and named the other ways.

<a id="evidence-radiance"></a>

### Radiance

The pixel-space FP32 artifact measured one-step NRMS 0.036 on Ulysses,
0.034 on ring2 and 0.043 on cfg2 at 1024 square, CFG 3.5, with a completed
30-step render. The odd-text Ulysses test read 0.017. A native-workflow Ulysses probe matched its one-GPU reference exactly.
FSDP versus resident output was identical: the BF16 core replicated two
FP32 parameters and held 8.9 GiB per rank. Unequal cfg2 prompts refuse because
stock mask upscaling does not support this pixel-space padding path, unless an
entry ships its own keep-mask, which leaves the pair unpadded.

**Addition, 2026-12-27.** `chroma-radiance-x0` cast to FP8, 1024 square, 2 steps,
CFG 3.5, a prompt of 140 text rows, against one GPU (dev `6f90cb91`, ComfyUI
0.50.0):

| Negative | Layout | Reading |
|---|---|---|
| One of 78 rows, with a mask that hides a row | `uly2`, by `auto` | Bytes equal |
| Two, of 9 and 78 rows, with such a mask and without a mask | `uly2`, by `auto` | NRMS 0.0160, largest difference 0.1875, both times |
| Two, with masks that hide nothing | `cfg2`, by `auto` | Bytes equal |

<a id="evidence-ideogram4"></a>

### Ideogram4

Shipped dual-model Ulysses probes at CFG 7 matched one-GPU
pixels exactly for BF16, FP8 and INT8. Warm pair/single times were
34.0/56.1, 26.0/36.0 and 28.0/44.2 seconds. Separate conditional-only FP8
CFG-1 tests matched DP2 latents at 1024 and 1040 with 283/284 text rows and
with Ulysses+FSDP at 1024. That single-model FSDP result does not cover the
dual-model FSDP request. Separately, the September campaign has one
BF16, one FP8 and one INT8 dual-model Ulysses+FSDP record each matching its
resident twin, with the automatic gate off. The default first-use clean-reload
proof still refuses dual-model requests; cfg2+FSDP refuses on every setting.

Explicit dual-model cfg2 puts one checkpoint on each rank. The FP8
comparison read NRMS 0.000 against DP2 and completed 20 steps; each rank
held 8,850 MB. Separate cfg2 probes also read 0.0 for BF16, INT8 ConvRot,
MXFP8 and NVFP4-mixed pairs. Auto remains Ulysses.

The older Ulysses quant tests read INT8 0.032, MXFP8 0.069 and NVFP4
0.164, the latter failing the 0.10 limit. Ring2 measured 0.102 and is not
automatic. (Addition, 2026-12-28: that is one step of the FP8 pair against row 0
of a dp2 render, on 2026-08-11. The record names 1024 square, but its latent has
128 by 128 cells, which this model's 16 pixels a cell make 2048 square. The same
request on `uly2` equalled the reference.) These are topology-specific results, so cfg2 NVFP4 success does
not establish accuracy for NVFP4 Ulysses. Sharded attention uses TORCH_FLASH because head
dimension 256 exceeds the other supported kernels. `sync_ulysses=off` was
the faster measured setting, 24 versus 26 seconds, with unchanged output.
Those two times are one 2-second polling interval apart, and the setting
has no effect on the pinned xfuser 0.7.0, whose Ulysses all-to-all never
receives it (see [Adapters](ADAPTERS.md#what-an-adapter-provides)).
(Added 2026-12-22: stock xFuser 0.8.0, which a new 1.5.0 install takes, does
not pass the setting on either, by its source. A Chroma render read it there on
2026-12-27, with bytes equal latents on and off:
[record](#xfuser-0-8-0-2026-12-27).) The
shipped workflow carried the setting off until 1.5.0 and leaves it on now, so
that its setup matches the other shipped workflows'
([Models](MODELS.md#model-ideogram4)). Every record above was taken with it
off. With it on, on dev `e77694c` on 2026-11-12 (the first Spark under its
clock cap, max 2100 MHz, highest reading 2093 MHz), the shipped graph gave
the latent it gave with the setting off, three times, two of them from a
fresh fleet. A move to another template and back rebuilt no setup, and the
unconditional model stayed loaded across it
([the passes of 2026-11-11 to 13](#found-on-the-release-build)).

**Addition, 2026-12-27.** On ComfyUI 0.50.0 and dev `e6f88045` the FP8 template as
shipped was bytes equal to one GPU on uly2, with 25.2 s of sampling against 35.5.
Its first-use check read INCONCLUSIVE, because the graph has nothing to compare.
The same seed gives another picture on ComfyUI 0.50.0 than on 0.45.0, most likely
because ComfyUI changed the model's code between them. Ideogram 4.6 had not run then;
its own record is [below](#evidence-ideogram46).

<a id="evidence-ideogram46"></a>

### Ideogram 4.6

On 2026-12-30 release 1.5.0 (`8c9891ee`) ran Ideogram 4.6 dev on the pair, on
ComfyUI 0.50.0, torch 2.15.0, xFuser 0.8.0 and comfy-kitchen 0.2.45, with the first
Spark under its clock cap. The files are those of
`ideogram-ai/Ideogram-4.6-dev-Comfy` at revision `d93b2476`.

**BF16, all 12 steps.** A test graph with a fixed JSON caption, the workflows' sampler
settings and seed 1031 ran three times: with ComfyUI's own nodes on one GPU, with this
pack on one GPU, and on `uly2`. In the first seven cases the three latents were
bit-identical, and both ranks held the same one. The 4096 square case ran without
ComfyUI's own nodes. Seconds are the sampling, as this pack logs it, with the model
loaded.

| Case | Against ComfyUI's nodes | One GPU | `uly2` | Speedup |
|---|---|---:|---:|---:|
| 1024 square | Identical | 18.9 | 12.6 | 1.49x |
| 1040 square, an odd grid | Identical | 18.1 | 10.3 | 1.76x |
| 1184x1760, 2 MP | Identical | 34.4 | 22.7 | 1.52x |
| 2048 square, 4 MP | Identical | 80.3 | 49.5 | 1.62x |
| 1024 square, one reference of 1024 square | Identical | 21.1 | 12.9 | 1.64x |
| 1024 square, three references of three shapes | Identical | 25.6 | 15.8 | 1.62x |
| 2048 square, one reference of 2048 square | Identical | 108.6 | 62.5 | 1.74x |
| 4096 square, 16 MP | Not compared | 618.3 | 409.3 | 1.51x |

At 4096 square, in a session of its own, one GPU and `uly2` gave the same latent, and the
least memory available on any Spark was 58.5 GiB. The first case of each session also
holds the first call's setup, so its times say less than the others.

**The two workflows as shipped**, with the FP8 text model, Magic Prompt on, the
first-use check on and layout `auto`, once where `auto` sees one GPU and once on the
pair, where it took `uly2`. The latent of every picture was bit-identical on both.

| Workflow | Sampling, one GPU | Sampling, pair | Each further picture, one GPU | Each further picture, pair |
|---|---:|---:|---:|---:|
| Text to image, 1664x2496 | 80.3 | 48.3 | 82.9 | 51.2 |
| Edit of one picture of 1024 square | 20.3 | 12.2 | 21.1 | 13.2 |

A further picture is a new seed on the same request, so its time holds the sampling, the
VAE decode and the saving. The first picture took 147 s on the pair for text to image and
65 s for the edit, with the models loaded from disk and the caption written. The latents
were also equal with the If/Else Switch set to false, at 1184x1760, and with the BF16
text model in the text to image workflow. In the edit, which turns a clay vase blue,
Ideogram 4.6 Snapback left 68 to 69 percent of the pixels exactly as they were in the
source, and 21 percent moved by more than 15 of 255 levels.

**Magic Prompt.** Alone, on the first Spark: 71 s for the text to image request, with the
file loaded from disk, and then 19 s for the edit with the FP8 text model; 106 and 26 s
with the BF16 one. The answers held 263 to 623 tokens, at 13.6 to 15.5 tokens a second with FP8 and 10.8 to 11.5 with BF16.

**INT8 ConvRot, all 12 steps**, in the same test graph. The published file pins an approximate
attention kernel, which one GPU keeps and two Sparks drop. One GPU gave the latents of
ComfyUI's own nodes in all seven cases, with the pins on both. `uly2` gave the
latents of one GPU on a copy whose pins were emptied, in all seven. That copy was a
test file, not a published one.

| Case | One GPU as published | `uly2` | Speedup | `uly2` against one GPU as published, NRMS |
|---|---:|---:|---:|---:|
| 1024 square | 12.4 | 10.3 | 1.20x | 0.161 |
| 1040 square, an odd grid | 11.9 | 7.7 | 1.54x | 0.105 |
| 1184x1760, 2 MP | 24.0 | 16.4 | 1.47x | 0.146 |
| 2048 square, 4 MP | 55.6 | 38.5 | 1.45x | 0.232 |
| 1024 square, one reference of 1024 square | 14.6 | 9.3 | 1.58x | 0.024 |
| 1024 square, three references of three shapes | 18.4 | 12.0 | 1.53x | 0.045 |
| 2048 square, one reference of 2048 square | 76.7 | 51.5 | 1.49x | 0.030 |

On `uly2` the INT8 file's latents were NRMS 0.13 to 0.31 from the BF16 file's without a
reference and 0.02 to 0.04 with one, and at 4 MP it sampled in 38.5 s where BF16 took 49.5.

**Other layouts.** At 1024 square, without and with one reference, `uly2+fsdp` gave the
exact latent of `uly2`, in 21.7 and 22.8 s of sampling against 12.7 and 13.6.
`ring2` refused class K, because that length needs padding, and cfg2 refused
class P, because no unconditional model is there. NOT RUN: a batch above one, a LoRA on
the picture model, the slab and low-RSS levers and more than two GPUs.

<a id="evidence-flux-1-dev"></a>

### Flux 1 Dev

BF16 Ulysses matched DP2 latents exactly at 1024 and 1448,
including odd/even image rows and 313/316 text rows. The template probe also
matched one GPU exactly. The 1448-square 20-step run took 40.74 seconds;
stock token ordering added no material cost in that comparison.
BF16 FSDP matched resident output exactly. A two-LoRA FSDP test with
`lora_low_rss` baked 76 keys and also matched its resident bake; this does
not cover arbitrary LoRAs. Use CFG 1 for the distilled model and converted
LoRAs rather than XLabs format. Padded ring/hybrid keeps its refusal.
On cfg2, with a prompt and a negative of different length, BF16 was bytes equal
to one GPU on 2026-12-27
([record](#cfg2-uneven-pairs-2026-12-27)).

<a id="evidence-flux-1-schnell"></a>

### Flux 1 Schnell

BF16 at 1024 square measured one-step NRMS 0.048 on Ulysses and
0.057 on ring2; a four-step render completed. FSDP output
matched resident output exactly. Use CFG 1. Schnell shares Flux's padding
implementation but has no separate padded-stream or stock-ordering comparison.

<a id="evidence-flux2"></a>

### Flux2

Resident FP8-mixed Ulysses matched DP2 latents exactly at
1024 and padded 1040 square. The older 1536 comparison read 0.022 and
completed 20 steps. An earlier Ulysses+FSDP comparison read one-step NRMS 0.007 against an
independent stock one-GPU reference.

Three campaign BF16 LoRA/FSDP cold and warm renders completed, but their
resident references refused for capacity. No LoRA/FSDP fidelity result
follows. Comfy-kitchen quantized-shard LoRA and incompatible FP32 island
bakes refuse. The FP8-mixed first-use FSDP proof was inconclusive because its
quantized wrapping transient did not fit beside the driver. On 2026-10-13 the
BF16 first-use FSDP proof refused at its initial price with the text encoder
resident; [FSDP calibration](#fsdp-calibration) has the figures. The credit
that followed has not been rerun on this file.

The 60.02 GiB BF16 artifact needs a stock-load price of about 131.0 GiB
(2.1 times the file plus 5 GiB), beyond one Spark in this test pair. Use
supported slab residency, explicit FSDP, or a smaller checkpoint. CFG2 and
DP2 still place a full copy on each rank. FP8-mixed stock placement was
measured after the placement repair: 77.0 seconds cold, 34.7 warm and a
20.0 GiB available-memory minimum.

**Addition, 2026-12-27.** FP8-mixed on cfg2, with a prompt and a negative of
different length, was bytes equal to one GPU
([record](#cfg2-uneven-pairs-2026-12-27)).

<a id="evidence-flux-3-klein"></a>

### FLUX.3 Klein

**2026-10-15 and 2026-10-16, dgx-monarch `70fb8997e3ea`, ComfyUI `29e28e2b4`
on both Sparks.** The hardware ladder ran the release that added the family,
with torch 2.12.0+cu132 and NCCL 2.32.3, on two NVIDIA GB10 GPUs with
TORCH_FLASH; stock ComfyUI on the first Spark ran comfy-kitchen 0.2.37. The
first Spark was capped at 2100 MHz, with a highest sampled SM clock of
2093 MHz; the second was uncapped. Support follows ComfyUI 20b46065e
("Support Flux3-image"), first released in ComfyUI 0.41.0. The six DiT
files matched the manifest's SHA-256 on both Sparks, and the BF16 encoder
matched its pinned hash on the first Spark, which encodes the text. This
record covers both checkpoints;
[FLUX.3 Klein Base](#evidence-flux-3-klein-base) adds the base model's cfg2
and auto-table readings.

The ladder compared each candidate with stock ComfyUI on one GPU, which ran
on the first Spark in fresh processes of one or more graphs each, and with
batch row 0 of a same-build dp2 render of batch 2, which carries one-GPU math.
All 17 dp2 references scored against stock equaled their stock renders, so
the two references agree. Legs used the shipped recipes unless a row says
otherwise: the step-distilled model at 16 Euler/simple steps and CFG 1, the
base model at 25 steps and CFG 3.5, seed 42, the BF16 Qwen3-VL encoder and
the Flux 2 VAE. Three prompts set the text rows: the shipped step-distilled
prompt (80 rows, one block, which batches with the empty negative), the
shipped base prompt (160 rows) and a 355-word vendor-length caption (480
rows). One-step comparisons use the 0.10 NRMS floor. Multi-step comparisons
across topologies are recorded, not gated.

| Phase | What ran | Verdict |
|---|---|---|
| 0, preparation | Header audits, the header gate scan of the 77 files in each Spark's model directories, pin-stripped INT8 copies, encoder and VAE identity | Every check matched the design; of those 77 files the gate refused one, the diffusers-layout `fp8r` |
| 1, first numbers | 2 stock references, 3 candidate cells, 4 regression cells | uly2 identical to one GPU and stock; Anima, Kandinsky 5 and Wan 2.1 latents unchanged from dev `6f2b199a3ada`, and Kroma's `uly2+fsdp` equal to its resident twin |
| 2, stock references | 18 stock jobs, 44 graphs, first Spark only | 42 rendered; the two diffusers-layout NVFP4 files loaded with their scales dropped and failed at the first step |
| 3, run_matrix candidates | 15 cells | Every gated comparison passed or refused as expected; a batch-2 second row and two first-use readings read CHECK, below |
| 4, API legs | 76 legs in three driver sessions | Every leg rendered or refused as expected; four readings are CHECK, below |
| 5, auto-table measurement | 27 cells: 15 base, 10 step-distilled at CFG 1 and 2 step-distilled at CFG 3.5 | uly2 identical to one GPU in every BF16 and NVFP4 cell; no cfg2 row ([FLUX.3 Klein Base](#evidence-flux-3-klein-base)) |
| 6, scoped sweep | The four public templates: a local session of 36 one-GPU reference cells, then a cluster record of 228 cells. 114 are the scoped cells, every preset and quant on Torch Flash with default levers; the other 114 are cells a stopped full run had finished, on cuDNN and Sage attention and with lever variants | Local 36 PASS. Scoped 109 PASS, 3 CHECK and 2 FINDING, below; the other 114 PASS |

The final scoring of 2026-10-16 read 349 comparisons: 299 PASS, 18 RECORDED,
17 harness controls equal to stock, 2 second batch rows equal to their
references, 7 CHECK, 2 MISSING and 4 FAIL. The four FAILs are verdicts on
vendor files, below, and the two MISSING rows are the diffusers-layout NVFP4
files, which left no render to compare. The first base cfg2 cell lost its
one-GPU full-schedule case to a Worker restart (below) and reran on
2026-10-16 with the five base INT8 auto-table cells. In the rerun both rows of
the base model's full 25-step dp2 render equaled stock: row 0 its batch-1
render, and row 1 row 1 of its batch-2 render.

| Comparison | Checkpoints | Result |
|---|---|---|
| uly2, one step, 1024 and 1536 square, BF16 | Both | Identical to one GPU and to stock |
| uly2, one step, odd 1040 and 1552 square grids, BF16 | Both | Identical to one GPU and to stock |
| uly2, one step, 1024 and 1536 square, NVFP4 | Both | Identical to one-GPU NVFP4 and to stock NVFP4 |
| uly2, one step, 1024 and 1536 square, INT8 ConvRot | Both | Identical to stock on the pin-stripped copy; against stock with the pins, NRMS 0.020 to 0.021 (base) and 0.149 to 0.160 (step-distilled), recorded |
| uly2 and cfg2 against a pinned one-GPU render, 1024 to 1536 square, INT8 ConvRot | Base | uly2 one step NRMS 0.020 to 0.022 (one-block prompt) and 0.027 to 0.031 (vendor length), and no full schedule matched; cfg2 identical on the vendor-length prompt, one step 0.015 to 0.016 on the one-block prompt, recorded |
| uly2, full schedule, 1024 to 1536 square, BF16 and NVFP4 | Both | Identical to one GPU at every size, on every prompt |
| uly2, the shipped text-to-image graphs, full schedule | Both | Identical to stock |
| uly2 with the INT8 Qwen3-VL encoder, one step | Base | Identical to stock with that encoder |
| ring2, one step, 1024 square | Base; step-distilled | NRMS 0.0108; 0.0520. Under the floor, not identical |
| ring2, odd 1040 square grid | Both | Refused in the Worker; a base-model API leg showed class K with the ring-pad waiver card |
| `mode=local` on one GPU | Base one step and full, step-distilled one step, base square edit | Identical to stock |
| uly2 edit, one step, one 4:3 or square reference | Base; step-distilled | NRMS 0.019 to 0.021; 0.053 to 0.055. Under the floor, not identical; the fused-norm parity change closes it (below) |
| uly2 edit, one step, two references | Both | Identical to stock |
| dp2 edit, one step, one 4:3 reference, row 0 | Base | Identical to stock |
| cfg2 edit, one step, one 4:3 reference | Base | NRMS 0.020 |
| uly2 edit, four references (20,155 joint rows) and keep resolution (24,656) | Base | Rendered, finite |
| uly2, the shipped edit graphs, full schedule | Base; step-distilled | NRMS 0.028; 0.066, recorded; the same cause as the one-step edit row |
| dp2 batch 2, full schedule | Base | Row 0 identical to stock; row 1 identical to stock's batch-2 row 1 |
| dp2 batch 2, full schedule | Step-distilled | Row 0 identical to stock; row 1 NRMS 0.0083 against stock's batch-2 row 1 (CHECK, batch shape) |
| Determinism, uly2, one step | Step-distilled | Identical across a Recycle and across two driver sessions |
| Comfy-managed residency, one step | Step-distilled uly2 BF16; base uly2 BF16 and INT8; base single | The step-distilled render equaled the resident one; on the base cases a second sample after a prompt change equaled the same prompt rendered fresh |
| `uly2+fsdp`, one step and full schedule | Both, BF16 | Identical to resident uly2 |
| `uly2+fsdp`, one step | Both, INT8 ConvRot | Identical to resident uly2 |
| `cfg2+fsdp`; `dp2+fsdp`, both rows, one step | Base, BF16 | Identical to resident cfg2; identical to resident dp2 |
| `cfg2+fsdp` and `dp2+fsdp`; `uly2+fsdp` | Base INT8; base NVFP4 | Refused class K (the pins); refused class P (no shard layout for block-scaled weights) |
| Pinned INT8 file, one step | Step-distilled | uly2 dropped the pins and asked nothing; dp2 refused class K with the Sol-Attn card, and under the grant row 0 equaled stock's pinned render |
| Probe LoRA pinning the ten early blocks, one step | Step-distilled BF16 | uly2 ignored the pins and equaled the render without it; dp2 refused class K, and under the grant row 0 equaled stock's probe render |
| Synthetic rank-4 LoRA at 0.5, then 0.8, uly2, one step | Both, BF16 and INT8 | Every 0.8 step hot-swapped with no load; the first BF16 use at 0.5 passed the first-use Gate with the LoRA loaded; at 0.8, NRMS 0.0096 (base) and 0.0499 (step-distilled) against stock's LoRA loader |
| The same LoRA on `uly2+fsdp` with `lora_low_rss` | Base BF16; base INT8 | At 0.8, identical to the resident bake, including keys on the replicated early blocks; INT8 refused class P |
| Removing the LoRA (un-bake) | Both on the resident rung; base on the slab and FSDP rungs | The next render equaled the render without a LoRA on every rung; only FSDP restored in place, and the resident and slab rungs reloaded (CHECK) |

The first-use Gate for INT8 dp2 ended on the class K guard and changed no
lever. Two other first-use readings read CHECK and wait on a reading of the
ledger: uly2 BF16 base gained no new row, and `uly2+fsdp` BF16 base logged
first-use PASS rows that do not name the clean-reload proof. The first
two-Spark cells, run earlier on 2026-10-15, recorded the expected LoRA-free
reading, INCONCLUSIVE `no_material`. The slab rung's first use with a LoRA
left no Gate row (CHECK), so the slab rung is not vouched for FLUX.3.

**Quantized files.** The NVFP4 files are a capacity choice. Against stock BF16
at one step, stock NVFP4 read NRMS 0.0589 (base) and 0.4988
(step-distilled); that is the quantization's own difference, recorded and
not a fidelity claim. The INT8 files pin comfy-kitchen's INT8 attention on 33
blocks; stripping those 33 config tensors left every other tensor
byte-identical, and the stripped copy is the exact reference for uly2, which
drops the pins. INT8 renders on a topology without sequence parallelism only
under the Sol-Attn waiver, so INT8 walls and comparisons there are recorded,
never granted. (Correction, 2026-12-28: since 2026-11-11 a world of one GPU runs a
file's own pins as stock does and asks for no waiver,
[the record](#own-pins-one-gpu); `cfg2` and `dp2` still ask.) The vendor's diffusers-layout `variants/fp8r` file loaded in
stock ComfyUI with its scales dropped and rendered a non-finite or black
latent. dgx-monarch's header gate refuses it before any load, finding 234
layers with no ComfyUI quantization record
([TROUBLESHOOTING #120](TROUBLESHOOTING.md#120-a-render-refuses-because-comfyui-would-drop-the-checkpoints-weight-scales)).
The diffusers-layout `variants/nvfp4` files carry no ComfyUI quantization
record either: stock ComfyUI loaded them with their weight and input scales
dropped, and the first step failed with a matrix shape error. The header gate
refuses both by the same rule, finding 198 packed 4-bit layers in each with no
record. The 77-file scan did not cover them, so that reading comes from a
header read with the release's gate code on 2026-10-16. They hold 557 of 953
(step-distilled) and 555 of 951 (base) tensors byte-identical to the
ComfyUI-layout NVFP4 files, so they are distinct files, not another layout of
the same bytes.

**INT8 on uly2 after the INT8 dispatch fix.** On 2026-10-21, at dgx-monarch
`9caa6aae660b` with ComfyUI `d52a7a5ef` and the first Spark capped at
2100 MHz, the [MOSS-Image](#evidence-moss-image-sft) re-measurement rendered
both INT8 ConvRot checkpoints on uly2 again. Against the pin-stripped
one-GPU render in the same cell, dp2 row 0, uly2 was bit-identical at 1024
and 1536 square, one step and full schedule (16 steps at CFG 1; 25 steps at
CFG 3.5), 8 of 8, and the pinned files dropped their 33 pins and equaled the
pin-stripped renders, 16 of 16. No stock FLUX.3 render exists on that
ComfyUI, so the reference is the one-GPU render; on MOSS-Image that render
equaled stock at every INT8 size measured. No FLUX.3 INT8 uly2 render ran
between the fused-norm parity change and the fix, so that window is
unmeasured.

**The prompt upsampler.** The vendor's upsampler ran on the driver ahead of
CLIP Text Encode for a step-distilled uly2 render and a base cfg2 render; both
were finite. During the uly2 leg the first Spark's lowest sampled available
memory was 44.6 GiB, and it was still falling when sampling stopped, against
54.9 GiB for the shipped step-distilled graph on uly2 without it.

**Incidents that changed the evidence.** The first run of the API
legs, on 2026-10-15, refused 62 of 74 legs with `ComfyManagedResidencyError`.
The leg order changed the `comfy_managed` policy four times without a Recycle,
which the product refuses by design
([TROUBLESHOOTING #62](TROUBLESHOOTING.md#62-comfy-managed-residency-what-the-comfy_managed-widget-does-and-everything-it-refuses)).
The rerun recycled before each change and replaces that run's records, which
are kept apart and not scored. In phase 5, every INT8 one-GPU and cfg2 row read
N/A: under the waiver the KSampler node returns a stamped result that
`benchmark/run_matrix.py` could not unpack. Commit `3244f29` fixes the tool.
The five INT8 cells reran with the fixed tool on 2026-10-16: every one-GPU and
cfg2 row rendered under the waiver and records its waiver run ids. uly2 drops
the pins and runs the exact kernel, so against the pinned one-GPU render it
read one-step NRMS 0.020 to 0.022 on the one-block prompt and 0.027 to 0.031
on the vendor-length prompt, under the floor, while no full 25-step render
matched. The two sides run different attention kernels, so that difference is
by construction. cfg2, which runs the pinned kernel on both ranks, was
bit-identical to one GPU on the vendor-length prompt and read 0.015 to 0.016 at
one step on the one-block prompt, the batch-fold difference BF16 shows
([FLUX.3 Klein Base](#evidence-flux-3-klein-base)). In phase 1, the Worker
refused the first case of the first base cfg2 cell, its one-GPU full
schedule, with `WorkerProcIdError`: it was the first render after a Worker
restart, the fault that
[issue #47](https://github.com/Deen-Media/dgx-monarch/issues/47) tracks and
commit `071c985` fixes. The cell's other cases ran, and the rerun rendered
that case.

**The scoped sweep.** Both FINDING rows were a label gap in the sweep matrix,
which pull request [#53](https://github.com/Deen-Media/dgx-monarch/pull/53)
closed: the matrix predicted an untyped refusal for `cfg2+fsdp` on the
step-distilled graphs at CFG 1, and the runtime refused with class P. The three
CHECK rows are step-distilled NVFP4 cells over the 0.10 floor at one step,
each against the local session's one-GPU render of the same graph: the edit
on uly2 and on auto, which picks uly2, read NRMS 0.117, and text to image on
ring2 read 0.183. The base model's NVFP4 edit read 0.019 on uly2 and auto,
within the floor. So step-distilled NVFP4 edits were told to run on single. (Correction,
2026-12-28: that no longer stands. After the change of the fused-norm calls below,
one was bytes equal to one GPU on uly2 on 2026-12-27.) And ring2 on
the step-distilled model is measured, never granted: across the ladder and
the sweep its one-step readings ran from 0.026 (BF16 text to image) to 0.183,
so use uly2.

**Why uly2 edits differed, and the fused-norm parity change.** A probe on
2026-10-16, at the same release and ComfyUI, found the cause of the uly2 edit
readings above and of a gap the ladder never met, uly2 text to image at 704
square and below. FLUX.3's blocks normalize the whole stream in one call to
comfy-kitchen's fused AdaLN and then redo each later span in a call of its
own. comfy-kitchen 0.2.37 takes one CUDA kernel for calls of 1024 kernel rows
(batch times rows) or fewer and another above, and the two round a few
outputs one bf16 step apart. A uly2 rank normalized its piece of a span in a
call sized to the piece, while stock normalizes the same rows in a call sized
to the whole span. In a one-reference edit the first rank holds the first 40
reference rows, so its call took the small-call kernel where stock's took the
other, and attention spread that difference to every token. One rule
predicted all 11 probe geometries and every ladder leg: rows differ whenever
their uly2 call holds 1024 kernel rows or fewer while stock's call for them
holds more. An op-level probe at FLUX.3 Klein's widths found no other
row-count effect: the Linears, Torch Flash attention on half the heads and
the fused q and k norm with rotary embedding kept stock's bits at every rank
and stock row pair it tried.

| Geometry, BF16, one step, step-distilled unless named | Short call on uly2 | uly2 against one GPU, before the change |
|---|---|---|
| One square reference (the ladder's square edit) | 40 reference rows | NRMS 0.0545 |
| One 1152-square reference, 1024 target | 584 reference rows | NRMS 0.0538 |
| Two references, 1024 target | 680 reference rows | NRMS 0.0240 |
| Text to image, 512 square | 552 joint rows | NRMS 0.0336 |
| Text to image, 704 square | 968 image and 1008 joint rows | NRMS 0.0364 |
| Base, text to image, 512 square | 1024 kernel rows in the image phase | NRMS 0.0098 |
| Text to image at 736 square, base at 704; one 1408-square or 1 MP 4:3 reference; the ladder's two-reference edit | None | Identical |

The change runs every fused-norm call of the 33 sharded blocks at stock's row
count for its span: zero rows fill the piece's call to stock's size, and the
rank keeps its own rows. The op is row-local, so those rows carry stock's bits
wherever comfy-kitchen puts its branch. On the first Spark's GPU, padded
pieces of 40 and 1024 rows of a 4096-row span, and a batch-2 piece of 512
rows a sample, matched stock's call in every output, while the same pieces in
calls of their own differed in 4, 64 and 44 outputs
(`tests/test_flux3_adaln_parity.py`). A CPU test drives ComfyUI's own blocks
and checks that every fused-norm launch on every rank holds stock's rows.
After the change, BF16 and NVFP4 edits on uly2 and uly2 text to image at 704
square or below are bit-identical to one GPU, confirmed on 2026-10-16 on
release `dab81e3`: the five edit legs (E1, E1sq, E2, both checkpoints, and the
base E1 on dp2) read bit-identical to stock ComfyUI, and text to image at 512
and 704 square (step-distilled) and 512 square (base) read bit-identical to
one GPU where they had differed. The NVFP4 edit readings
are inferred to be the same switch, larger after 4-bit rounding; the probe
rendered BF16 only. (Correction, 2026-12-22: the five edit legs on `dab81e3`
all loaded BF16 files and ran one step, four on uly2 and the base E1 on dp2,
and matched stock BF16. An NVFP4 edit first ran after the change on 2026-12-27:
the step-distilled file, 2 steps on uly2, was bytes equal to one GPU, on dev
`6f90cb91` and ComfyUI 0.50.0. The base model's NVFP4 edit has not run
since.) The base model's cfg2
edit reading of 0.020 has another
cause: each of its calls stays on the same side of the branch as stock's, and
it reads like the batch-fold difference under
[FLUX.3 Klein Base](#evidence-flux-3-klein-base).

**CPU and file checks.** The CPU evidence builds ComfyUI's own FLUX.3 model
at toy size in float32 and runs the two-rank sharded forward against stock's:
every kernel call gets stock's q, k and v for its heads in stock order with no
pad row, and the output equals stock's. The cases cover an even grid, an odd 5
by 5 grid that pads both phases, one reference with the shard boundary inside
it, two references, batch 2, the step-distilled flow map with a real two-row
`sample_sigmas`, the fused q, k and v layout the INT8 files use, and cached
against uncached text states. Seam 33 holds the class-scoped census of modules
the base model runs outside its forward, seam 39 the attention pins and the
stock attention of the early text and reference blocks, and seam 41 the branch
that computes the base model's text and reference streams once per
conditioning, each against the installed ComfyUI.

On 2026-10-15 the pinned encoder and VAE were read against the vendor's
copies. The Comfy-Org `qwen3vl_4b_bf16.safetensors` (SHA-256 `36f3ff44`) and
the vendor's file of that name (`f0b24fc5`) hold the same 713 tensors with the
same names, dtypes, shapes and bytes, and differ only in 24 bytes of header
metadata. The pinned `flux2-vae.safetensors` (`d64f3a68`) and the vendor's
`vae/flux2-vae.safetensors` (`868fe7b3`) hold the same 250 inference weights
in two key layouts; each also carries a batch-norm step counter, with
different values, which inference never reads. One latent decoded through
both VAE files in one stock process gave equal pixels.

Records: the private evidence directory, record `70fb8997e3ea` of
2026-10-15 and 2026-10-16: the ladder state, the comparison summary and pairs,
the auto-table summary, the operator notes, the stock job records, the
sweep summaries and the edit probe of 2026-10-16 with its op-level results.

<a id="evidence-flux-3-klein-base"></a>

### FLUX.3 Klein Base

The [FLUX.3 Klein](#evidence-flux-3-klein) record covers this checkpoint's
uly2, ring, edit, FSDP, LoRA and quantization results. Its own cfg2 and
auto-table readings follow.

cfg2 splits the conditional and unconditional calls across the two GPUs. When
the prompt encodes past one 80-row block, stock ComfyUI on one GPU also runs
them as two batch-1 calls, and cfg2 matched it exactly: the shipped base
prompt (160 rows) and the vendor-length caption (480 rows) were identical to
stock at one step and to one GPU over the full schedule. When the prompt fits
one block, it has as many rows as the empty negative, and one GPU runs both in
one batch-2 call. cfg2 still runs two batch-1 calls, so it differs: at 1024
square the one-step latent read NRMS 0.0094 against one GPU and stock, and
the full 25-step render failed the same-math bar. A second reading points at
batch shape. On the step-distilled model at CFG 1, which has no uncond call,
dgx-monarch's dp2 render runs batch 1 on each rank: its row 0 equaled stock's
batch-1 render, and its row 1 read NRMS 0.0083 after the full schedule against
row 1 of stock's batch-2 render. Both readings suggest that ComfyUI's batch-2
math differs from its batch-1 math on GB10. That is an inference: no run
scored a stock batch-1 render against a stock batch-2 render. Chroma's
equal-length prompts read the same way ([Chroma](#evidence-chroma)).

The base model's auto-table cells ran 1024, 1152, 1216, 1280 and 1536 square,
BF16 and NVFP4, each with the 80-row and the 480-row prompt, head capped at
2100 MHz. uly2 was identical to one GPU in every cell. cfg2 was 1.88x to 1.98x
faster than one GPU and 1.23x to 1.41x faster than uly2. It was identical on
the 480-row prompt at every size; on the 80-row prompt the one-step NRMS read
0.009 to 0.010 (BF16) and 0.023 to 0.031 (NVFP4), and no full render matched.
Campaign K's bar asks a cfg2 row to be identical on both prompts at each size
([cfg2 crossover rows](#campaign-k-cfg2)), so no size qualified and FLUX.3 has
no cfg2 row; auto takes uly2. INT8 was recorded only, never a candidate. Both
checkpoints share one family, so a base-model cfg2 row would also reach the
step-distilled model at CFG other than 1. Two cells measured that case, the
step-distilled model at CFG 3.5: cfg2 read one-step NRMS 0.061 at 1024 and
0.059 at 1536 on the 80-row prompt.
[Benchmarks](BENCHMARKS.md#flux3-klein-one-gpu-uly2-and-cfg2-2026-10-15-to-2026-10-16-head-capped)
lists every cell's walls.

At CFG 1 the step-distilled model gives cfg2 nothing to split, and an explicit
cfg2 refused class P.

<a id="own-pins-one-gpu"></a>

**A checkpoint's own pins in a world of one GPU, 2026-11-11.** From this
release a Worker in a world of one GPU runs a checkpoint's own attention pins
as stock runs them and asks no waiver
([TROUBLESHOOTING #117](TROUBLESHOOTING.md#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel)).
The record is on dev `4180679` (torch 2.15.0+cu132, ComfyUI `4d64a8bc072b`),
with the first Spark capped at max 2100 MHz and reading 2067 to 2099 MHz under
load and the second uncapped, on the two pinned INT8 ConvRot test graphs at
seed 42 and one step: the step-distilled FLUX.3 Klein file, which pins
comfy-kitchen's INT8 attention on 33 modules, and MOSS-Image SFT, which pins
it on 42 (its Skip Layer Guidance node left out on every side).

| Cell | Result |
|---|---|
| A world of one GPU under the first-use gate and automatic slab, against stock ComfyUI on one GPU with the pins running on both | Identical for both files (524,288 elements). The record's line reads `render pinned: comfy_kitchen_int8 x 33 modules, kept` and `x 42 modules, kept`. No card was pending after any queue. The gate read INCONCLUSIVE, nothing to gate, so residency stayed stock |
| The same with `slab_weights` on | Identical to stock for both files. The gate ran three proof renders with the cross-residency check and passed (`proof_kind: slab_cross_residency`, 7.3 s and 8.5 s); the loads read slab residency and the pin line still read kept |
| The pair: a `single` preset (dp2 on the Workers) at latent batch 2 on both files, and explicit cfg2 on MOSS-Image SFT, the one file it ran on without a waiver | Each refused with the class K card of guard `sol_attn:checkpoint_pin`, which names the 33 or 42 modules and the two remedies. At latent batch 1 a `single` preset refuses class P first, for its batch |
| cfg2 under the headless waiver `DGXM_WAIVE_KNOWN_WRONG=sol_attn`, against the pinned one-GPU render of the same graph, on the two pinned files that sample above CFG 1 (MOSS-Image SFT at CFG 3, FLUX.3 Klein Base at CFG 3.5), each on its shipped prompt and on a short one | Measured, not a shipped path: MOSS-Image SFT identical on both prompts; Klein Base identical on its shipped prompt and different on the short one (NRMS 0.01945, max abs 0.1484, 432,737 of 524,288 elements). Every render logged the waiver's stamp |

The Klein Base short-prompt gap is the one the cfg2 paragraphs above record,
which is why cfg2 keeps the card for a checkpoint's own pins. The records are
`out/review_round_2026-11-07/final_v045/rC_pins/` in the validation tree.

<a id="evidence-moss-image-sft"></a>

### MOSS-Image SFT

**2026-10-21, dgx-monarch `ff8dab8300aa`, ComfyUI `d52a7a5ef` on both
Sparks; re-measured on 2026-10-21 and 2026-10-22 at `9caa6aae660b`.** The
hardware ladder ran the release that added the family, with comfy-kitchen
0.2.39, torch 2.12.0+cu132, NCCL 2.32.3 and torchmonarch 0.7.0, on two NVIDIA
GB10 GPUs with TORCH_FLASH. The first Spark was capped at 2100 MHz, with a
highest sampled SM clock of 2093 MHz; the second was uncapped. ComfyUI
`d52a7a5ef` is a master commit that carries the control LoRA support of
e3bee7ffc. The 11 manifest files in the table below matched their SHA-256 on
both Sparks. Release `9caa6aae660b` adds the INT8 dispatch fix and the #129
refusal; the re-measurement ran on it with the same ComfyUI and the same cap:
the INT8 set, BF16 spot checks, the scheduler record, the #129 legs, a stock
LoRA probe and the two INT8 Campaign K cells. This record covers all three
checkpoints; [MOSS-Image Base](#evidence-moss-image-base) and
[Kromoss](#evidence-kromoss) add their own readings. The Studio lifecycle
pass ran on the first release as well
([Studio acceptance](STUDIO_ACCEPTANCE.md)).

The ladder compared each candidate with stock ComfyUI on one GPU, which ran
on the first Spark in fresh processes of one or more graphs each, and with
batch row 0 of a same-build dp2 render of batch 2, which carries one-GPU math.
Every dp2 reference scored against stock equaled its stock render, so the two
references agree. Legs used the shipped recipe unless a row says otherwise:
50 Euler steps on ComfyUI's `simple` scheduler, CFG 3, layer 22 skipped on
the negative pass over the whole schedule, the vendor's tag negative, the
BF16 Qwen3.5-9B encoder and the FLUX.2 small decoder. A salt on the prompt
set the parity of the joint stream, the image rows plus the text rows: at
1024 square the template's prompt gives 4,233 rows (odd) and the salted one
4,234 (even). One-step comparisons use the 0.10 NRMS floor. Multi-step
comparisons across topologies are recorded, not gated.

| Phase | What ran | Verdict |
|---|---|---|
| 0, preparation | The release slot on both Sparks, the SHA-256 of 14 files on both, pin-stripped copies of the three INT8 files, the CPU suite and the canaries | Every check matched; the import canary, which needs a visible GPU, has no GPU-visible run at this release |
| 1, regression null and first numbers | The five regression cells from the FLUX.3 ladder (Anima, Kandinsky 5, Wan 2.1, Kroma `uly2+fsdp` and FLUX.3 Klein uly2), run on the previous dev release and again on this one, and 7 candidate cells: 12 cells at this release | 10 of 10 null latents equal across the two releases; the uly2, skip and cfg2 readings below |
| 2, stock references | 21 stock jobs, 71 graphs, first Spark only | All finite and non-black; two stock processes gave identical output |
| 3, run_matrix candidates | 20 cells | Every gated comparison passed or refused as expected; INT8 uly2 read CHECK, below |
| 4, API legs | 68 legs in three driver sessions, then a per-key bake probe | 66 as expected; two failed twice, below; the probe found 0 of 378 keys different from stock's |
| 5, auto-table measurement | 15 Campaign K cells | 26 of 26 BF16 rows identical, one step and full schedule; INT8 recorded only |
| 6, scoped sweep | The 14 MOSS-Image templates: 28 local cells and 224 cluster cells | 252 of 252 PASS, no finding |
| 7, re-measurement at `9caa6aae660b` | 22 cells (INT8 identity, FLUX.3 Klein INT8, BF16 spot checks, the scheduler record and two INT8 Campaign K cells), 6 API legs, the 36 sweep cells of two of the four LoRA templates and a stock probe on one GPU | INT8 uly2 bit-identical; every BF16 latent unchanged; #129 refused every INT8 + LoRA cell that ran, as labelled |

The final scoring at `ff8dab8300aa` read 507 comparisons: 393 PASS, 39
harness controls equal to stock, 34 RECORDED, 35 CHECK, 3 MISSING, 1 second
batch row identical to its reference and 2 FAIL. Of the CHECK rows, 25 are
INT8 uly2 readings, the kind the dispatch fix closed, and 3 the BF16 LoRA
renders against stock, below. Six are LoRA legs whose journals explain the
reading: a first-use load before the hot swaps, or a residency change before
a reload.
The last is a batch-2 second row. The two FAILs are below. The three MISSING
rows are pinned-kernel record rows at 1536 that no stock job rendered. The
rescore at `9caa6aae660b` read 240 comparisons: 191 PASS, 28 harness
controls, 18 RECORDED and 3 MISSING, with no CHECK and no FAIL. The 24 INT8
uly2 comparisons it shares with the first release moved from CHECK to
identical, and no shared comparison moved the other way.

| Comparison | Checkpoints | Result |
|---|---|---|
| uly2, one step, 1024 square, both joint parities, and without the skip, BF16 | All three | Identical to one GPU and to stock, 18 of 18 |
| uly2, one step, 512, 640, 704 and 768 square, both parities at 512 and 768, and a long prompt of 6,347 joint rows, BF16 | SFT | Identical to one GPU and to stock, 16 of 16 |
| uly2, one step, odd 1040 square grid and 1456 square, BF16 | SFT and Kromoss at 1040 with both parities, Base at 1040, SFT at 1456 with both parities | Identical, 14 of 14 |
| uly2, one step, 1536 square, and batch 2 at 1024, BF16 | All three; SFT batch 2 | Identical, 7 of 7, both batch rows against stock's batch-2 render |
| uly2, one step and full schedule, 2048 square (16,521 joint rows), BF16 | SFT | Identical |
| uly2, full schedule, Campaign K | SFT at 1024, 1152, 1216, 1280, 1408, 1536 and 2048 square, also with an empty negative at 1024 and 1536; Base and Kromoss at 1024 and 1536 | Identical to one GPU at every size, one step and full schedule, 26 of 26 |
| uly2, full schedule, with the skip and without it | SFT | Both identical to one GPU and to stock; skip on against skip off read NRMS 0.558 (max abs 5.64), as two different recipes must |
| auto, 1024 and 1536 with and without the skip, CFG 1, and 2048 | SFT | Resolved uly2 (row 99) in all six cases, identical |
| The shipped graphs through the graph rewrite path, auto, full schedule | All three at 1024; SFT at 1040, at 1536 and with the skip off | Identical to stock |
| The layout graph | SFT | uly2 and single identical to stock at one step (4,238 joint rows); auto identical to stock over the full schedule |
| `mode=local` on one GPU | SFT one step and 50 steps; Kromoss one step | Identical to stock |
| The INT8 Qwen3.5-9B encoder on the cluster | SFT | Identical to stock with that encoder; stock with the INT8 encoder against the BF16 one read NRMS 0.0276, recorded |
| dp2 batch 2, full schedule | SFT | Row 0 identical to stock's batch-1 render; row 1 NRMS 0.129 against row 1 of stock's batch-2 render (CHECK, batch shape) |
| Determinism | SFT | Identical across a Recycle, a second driver process and a respawn, and between two stock processes; renders after each `comfy_managed` policy change identical |
| `uly2+fsdp`, prefetch depth 1 | SFT BF16: one step and full schedule with the skip, one step without it; Kromoss BF16: one step and full schedule; SFT INT8: one step | Identical to resident uly2 |
| `uly2+fsdp`, prefetch depth 2, full schedule | SFT BF16 | Identical to resident uly2 |
| `cfg2+fsdp` dispatch pair; `dp2+fsdp`, both rows | SFT BF16 | Identical to resident cfg2; identical to resident dp2 |
| `uly2+fsdp` against its resident twin in the sweep, full schedule | All three | BF16 14 of 14 and INT8 10 of 10 identical |
| cfg2 on the shipped graphs, which carry the skip | All three | Refused class P (#126) at the driver preflight, before dispatch; the next render ran with no Recycle |
| cfg2 with the skip off, a prompt and negative of different lengths (the dispatch pair) | SFT | Identical to one GPU and to uly2, one step and full schedule |
| cfg2 with the skip off, a pair of equal length (the fold pair) | SFT | 1024: one step NRMS 0.0229 (max abs 0.125), full schedule 0.0775 (2.31); 512: one step 0.0258 (0.141), full schedule 0.0307 (0.551). Measured, not identical |
| cfg2 at CFG 1, the 8-step DMD graph | Kromoss | Refused class P before the render, inside the first-use Gate |
| ring2, odd joint stream | SFT and Kromoss | Refused class K with the ring-pad card |
| ring2, one step, even joint stream, against stock | SFT; Kromoss | NRMS 0.0264; 0.0233. Under the floor, not identical |
| ring2 in the sweep, one step, BF16 | All three | Without a LoRA, NRMS 0.0025 to 0.031 against one GPU on ten padded graphs rendered under the ring-pad waiver. With a LoRA, 0.0034 to 0.0041 on the three unpadded 8-step graphs, rendered after their first-use Gate ceremonies failed, and 0.045 on the padded SFT LoRA graph |
| uly2, one step, 1024 and 1536 square, INT8 ConvRot on the pin-stripped copy | All three | At `ff8dab8300aa` NRMS 0.0268 to 0.0363 against the pin-stripped one-GPU render and stock (CHECK); at `9caa6aae660b` identical to both, 12 of 12 |
| uly2, full schedule, 1024 square, INT8 ConvRot on the pin-stripped copy | All three | At `9caa6aae660b` identical to one GPU, 3 of 3 |
| uly2 on the pinned INT8 file, one step | All three | Dropped the 42 pins and equaled the pin-stripped uly2 render at both releases; at `9caa6aae660b` also the pin-stripped one-GPU and stock renders, 18 of 18 |
| The pinned INT8 file on dp2, cfg2 and single | SFT | Each showed the Sol-Attn card (class K); under the grant, dp2 row 0 equaled stock's pinned render |
| INT8 `cfg2+fsdp` and `dp2+fsdp` | SFT | Refused class K (`FsdpGateProofError`) |
| BF16 with a DMD LoRA at 0.8 and 1.0, uly2 against single | Kromoss; Base and SFT in the sweep | Identical on uly2 and auto in every sweep template |
| The same, against stock with the same LoRA | Kromoss | One step NRMS 0.0365 (DMD2 at 0.8), 0.0489 (DMD at 1.0) and 0.0635 (DMD2 at 1.0); 8 steps 0.36 to 0.44. Recorded: stock applies the LoRA at cast time |
| INT8 ConvRot with the DMD2 LoRA, uly2, one step | Kromoss | At `ff8dab8300aa` NRMS 0.985 against stock, twice (FAIL); at `9caa6aae660b` refused class P (#129) |
| The color and depth control LoRA | SFT | Both ranks refused class P (#127) at load; the next render ran with no Recycle |
| `MOSSImageControl` with the color map and no control LoRA | SFT | No refusal: stock ComfyUI drops the map without the LoRA, and the Workers matched stock |
| The scheduler record: `normal` against `simple`, full schedule, 1024 square | SFT | uly2 identical to one GPU and to stock on each scheduler; `normal` against `simple` at the same seed read latent NRMS 0.140 (max abs 4.33) and pixel NRMS 0.116 (max abs 235), PSNR 31.3 dB |

**Addition, 2026-12-28: the INT8 file against its own pinned kernel.** On
2026-10-22 at `9caa6aae660b` the SFT INT8 ConvRot file ran 50 Euler steps on
`simple` at CFG 3 with the skip, first Spark capped at 2100 MHz, TORCH_FLASH, 137
text rows for the prompt and 23 for the negative. One GPU, row 0 of dp2, ran the
approximate attention kernel the file pins, under the Sol-Attn waiver, and uly2
the exact one, so the two are not expected to be equal. At 1024 square one step
read NRMS 0.0396 and the full schedule 0.166 (max abs 3.76), at 1536 square 0.0344
and 0.250 (5.21).

**The INT8 dispatch fix.** At `ff8dab8300aa` INT8 ConvRot on uly2 read
one-step NRMS 0.0268 to 0.0363 against the pin-stripped one-GPU render at
1024 and 1536 square, under the floor and not identical. A CPU reproduction
found the cause: since the fused-norm parity change, the rows
`at_stock_rows` kept carried the filled call's leading stride at batch 1, and
outside inference mode, where a Worker samples, ComfyUI sent the next linear
on an INT8 weight, `qkv` and `ffn_up_gate`, down a route that dequantizes the
weight and skips activation quantization. Release `9caa6aae660b` gives the
kept rows a fresh tensor's strides. On 2026-10-21 at that release INT8 uly2
was bit-identical to the pin-stripped one-GPU render and to pin-stripped
stock at one step, at 1024 and 1536 square for all three checkpoints, and to
one GPU over the full 50 steps at 1024. Every BF16 latent rerun at that
release, 42 of them, equaled its latent from the first release, and so did
every INT8 one-GPU latent. INT8 uly2 also got faster: 0.78 to 0.79 s a step
at 1024 against 1.01 to 1.03 s before
([Benchmarks](BENCHMARKS.md#moss-image-one-gpu-and-uly2-2026-10-21-to-2026-10-22-head-capped)).

**Quantized files.** Each INT8 ConvRot file pins comfy-kitchen's INT8
attention on its 42 blocks with a `layers.N.comfy_attention.config` tensor.
Removing those 42 tensors left the other 715 byte-identical, 5,413,693,208
bytes, and that copy is the exact reference for uly2, which drops the pins.
These copies are test inputs, not manifest rows. Stock ComfyUI on the pinned
file against stock on the copy, one step at 1024, read NRMS 0.0404 (SFT),
0.0401 (Base) and 0.0357 (Kromoss): the pinned kernel's own difference.
Against stock on the pinned file, uly2 read 0.0402, 0.0400 and 0.0356 at
`9caa6aae660b`, that same difference. INT8 renders on a topology without
sequence parallelism only under the Sol-Attn waiver, so INT8 walls and
comparisons there are recorded, never granted. (Correction, 2026-12-28: a world of
one GPU asks for no waiver since 2026-11-11, [the record](#own-pins-one-gpu).)

**LoRA.** ComfyUI maps the separate q, k and v keys of the Kromoss DMD LoRAs
onto slices of the fused `qkv` weight, so each rank bakes 168 keys: `qkv`,
`o`, `ffn_up_gate` and `ffn_down` on 42 blocks. A per-key probe on one GPU
read the store's bake against stock ComfyUI's merge at four stages, the base
weights, DMD2, the hot swap to DMD and the un-bake: 0 of 378 keys differed at
any stage, and 0 of the 42 `qkv` keys. The FSDP bake and the hot swap each
gave the resident bake's render, and the un-bake gave the render without the
LoRA. A hot swap took 1.1 to 1.8 s on one GPU, 1.6 to 1.8 s resident on the
pair and 3.2 to 3.4 s under FSDP, and the un-bake captured 168 keys as
checkpoint references instead of 8.86 GiB of backup. Inside dgx-monarch, uly2
with a LoRA equals one GPU. Against stock with the same LoRA it read one-step
NRMS 0.0365 to 0.0635 at strengths 0.8 and 1.0, because under DynamicVRAM
stock applies a LoRA at cast time and dgx-monarch then baked it the classic way,
as on FLUX.3 Klein. (Correction, 2026-12-28: since 2026-11-05 it bakes stock's
cast-time weight; [Kromoss](#evidence-kromoss) has a reading of it.) The slab rung with a LoRA was not exercised: the first-use Gate kept
that leg on stock residency. ring2 with a LoRA is not supported. In the
sweep's cluster session on 2026-10-21, every first-use Gate ceremony of ring2
with a LoRA that reached a verdict failed, six in all, three of them on BF16
files with a largest latent difference of 1.02 to 2.35, and each quarantined
the low-RSS LoRA residency for its pair; the renders then ran without it. The
SFT LoRA graph's ceremony met the ring-pad guard first and reached no verdict.
The cause has not been investigated. Every other LoRA ceremony read 0.0, on
uly2, auto, `uly2+fsdp` and single. (Addition, 2026-12-28: on `ring2` such a
difference is not special to a LoRA, see [later ring renders](#ring2-later-render).)

**INT8 with a LoRA (#129).** At `ff8dab8300aa` the Kromoss INT8 file with the
DMD2 LoRA at 1.0 on uly2 read one-step NRMS 0.985 against stock ComfyUI with
the same file and LoRA, twice, and the sweep's SFT INT8 graph with DMD2 at 0.8
read 0.277 on uly2 against dgx-monarch's own one-GPU render on the pinned
kernel. Release `9caa6aae660b` refuses a LoRA on any `moss_image` INT8 file,
class P. On 2026-10-21 the API leg refused at the driver preflight with the
#129 text, before dispatch, so no lease existed to read; the next renders ran
on the same driver and fleet with no Recycle. The sweep ran two of the four
LoRA templates again, the SFT LoRA graph and the Kromoss DMD graph, and all 18
of their INT8 + LoRA cells refused: 9 with #129 (single in `mode=local`, auto,
uly2, ring2, and cfg2 on the CFG 1 graph), 7 with an older class P guard that
answers first (dp2 at batch 1, cfg2 on the skip graph, `uly2+fsdp` and
`cfg2+fsdp`) and 2 with the class K guard of `ring2+fsdp`. Their 10 BF16 +
LoRA cells rendered with the readings of the first release. The other two LoRA
templates, the shipped Kromoss Turbo graph and the Base DMD2 graph, carry the
new label and have not run again. The Workers' own #129 check in the model
store was not reached: every shipped path runs the driver's check first.

A probe of stock ComfyUI alone on one GPU found the cause upstream. With its
default DynamicVRAM loader, stock applies the LoRA at cast time. With
DynamicVRAM off it loads the INT8 file in full and bakes the LoRA into the
INT8 weights, and that render read NRMS 0.9977 at one step and 0.9894 at 8
steps against the DynamicVRAM render of the same graph. Without the LoRA the
two loaders gave identical output, and on the BF16 file with the LoRA they
read 0.066 apart. The cluster render belongs with stock's classic bake: both
moved the latent about 2.8 NRMS from the render without the LoRA (2.80 and
2.81), where every other LoRA path moved it 1.52 to 1.59, and they sat 0.28
apart. On the GPU every one of the 168 keys baked to within 0.0061 of the
exact sum, in the store and in stock's own bake, the bake changed no other
weight, no cast-time LoRA remained after it, and DMD2 at 2.0 sat 0.91 from
the classic bake at 1.0, so it is not a doubled LoRA. The DMD2 delta is 13 to
29 times smaller than the requantization noise each INT8 bake adds, and the
mechanism inside the classic INT8 render is still open. dgx-monarch's store
baked classically on every topology, `mode=local` included, so #129 refuses
on every topology. (Correction, 2026-12-28: since 2026-11-05 a Worker bakes the
weight that stock's cast computes
([#145](TROUBLESHOOTING.md#145-a-lora-render-on-a-worker-differs-from-stock-comfyui)).
The pack still refuses an INT8 MOSS-Image file with a LoRA, because no hardware run
has measured the new bake on one.)

**cfg2.** cfg2 refuses on the shipped graphs: inside the skip's window ComfyUI
runs the two passes as separate calls, and cfg2 can split only a call that
carries both. The refusal came from the driver preflight before dispatch,
from `benchmark/run_matrix.py` and from the API, and the next render needed
no Recycle. With the skip off, a pair of different lengths splits one call
per rank with stock's math, and a pair of equal length folds into one
batch-2 call on one GPU, which cfg2's two batch-1 calls do not reproduce, as
on FLUX.3 Klein Base and Chroma. At 1024 square the dispatch pair ran 47.0 s
against 93.5 s on one GPU and 62.4 s on uly2. The fold pair misses Campaign
K's bar, so MOSS-Image has no cfg2 row
([DESIGN 5.4](DESIGN.md#54-topology--auto-mode)). At CFG 1 the 8-step graph
leaves cfg2 nothing to split, and it refused class P.

**Refusals on hardware.** Observed: #126 at the driver, #127 on both ranks
while the model loaded (the lease read CONSUMED), the ring-pad card on the
Workers (CONSUMED), the Sol-Attn card on dp2, cfg2 and single (CONSUMED)
and #129 at the driver. Not observed: the Workers' own #126 check, which a
Fleet KSampler with the skip on under cfg2 would reach, and the Workers' own
#129 check. With the shipped nodes, no graph reaches a Worker-side refusal of
a non-identity block replacement. `MOSSImageControl` with its color map and
no control LoRA does not refuse: stock ComfyUI adds the control channels
only when a control adapter has widened `video_embedder`, so without one it
drops the map, the Workers match stock, and with one #127 refuses first.

**The scheduler record.** The four CFG 3 public graphs run ComfyUI's
`normal` scheduler. On 2026-10-21 at `9caa6aae660b` the shipped SFT graph at
1024 square, 50 steps, CFG 3, with the skip and seed 42, rendered on both
schedulers in one process. On each, uly2 was identical to one GPU and to
stock. `normal` against `simple` at the same seed read latent NRMS 0.140
(max abs 4.33) and pixel NRMS 0.116 (max abs 235, mean abs 2.70), PSNR
31.3 dB: a different render of the same prompt. ComfyUI's own
`calculate_sigmas` on MOSS-Image's sampling, shift 5 and multiplier 1, puts
`normal` within 0.0005 of the vendor pipeline's schedule at 4, 8, 25 and 50
steps, while `simple` sits 0.0686 off at 50 steps, 0.148 at 25, 0.393 at 8
and 0.601 at 4. The Base and Kromoss graphs were not rendered on `normal`.
Every other reading in this record ran on `simple`. The 8-step Kromoss graph
keeps `simple`, the Kromoss card's ComfyUI recipe.

**Incidents that changed the evidence.** No power cut, wedge, abort or
fault-driven Recycle occurred at either release. Two API legs failed twice,
and their reruns were bit-identical to the first attempts. The Kromoss INT8 +
LoRA render (0.985) led to #129 and the stock probe above. The control node
leg expected a refusal that stock's behavior makes unreachable, as above. The
INT8 uly2 CHECK rows led to the dispatch fix and the re-measurement. The
first release had no scheduler record; the re-measurement added it.

**CPU and file checks.** Support follows ComfyUI e087d8f6c ("feat: Add
MOSS-image support", 2026-10-16), first released in ComfyUI 0.42.0 together
with the fused feed-forward activation of a639f187a. On 2026-10-20 the RoPE
scaling options (b9b290e43, 2026-10-19) and the color and depth control
(e3bee7ffc, 2026-10-20) were on ComfyUI master only, in no release. ComfyUI
0.42.0 requires comfy-kitchen 0.2.39. On 2026-10-20 the forward, LoRA and
guidance tests of `tests/test_moss_image_comfy_exactness.py`, the tests in
`tests/test_skip_layer_guidance_comfy.py`, `tests/test_lora_shape_guard.py`
and `tests/test_moss_image_skip_end_to_end.py`, and the custom-node
entrypoint canary passed on a `git archive` export of ComfyUI v0.42.0
(355cd6b14) with comfy-kitchen 0.2.39. Four cases skip there: the
`rope_options` case, because that release's `rope` reads no options; the two
widening "set" patch cases of the shape guard, because that release's
`calculate_shape` counts no set patch, so that release's own merge fails on
such a patch instead; and the on-disk
SD3 graph case, because the export holds no model files.

The CPU evidence, `tests/test_moss_image_comfy_exactness.py`, builds
ComfyUI's own MOSS-Image model at toy size in float32 and runs the two-rank
sharded forward against stock's. Only the all-to-all, the gather and the
attention kernel are stubbed, and the stub kernel runs ComfyUI's own
attention on the full gathered rows. Every kernel call gets stock's q, k and
v for its heads in stock order with no pad row, and the output equals
stock's. The cases cover an even stream; odd streams whose rank boundary
falls inside the image rows or inside the text rows; an odd stream whose pad
row, if kept, moves the output; four ranks with one rank of pads only;
batch 2; the fused and the separate q, k and v layouts; `rope_options`
reaching stock's table, and the four-argument `rope` of the 0.42 releases
called without them; ComfyUI's own Skip Layer Guidance skip; a marked
row-local block patch, honored, and the same patch unmarked, refused class
P; every fused-norm launch on every rank against stock's launch; one sharded
attention per block, with the text embedder on ComfyUI's default backend;
stock's prefetch order with no malloc graph; a padded ring, refused class K,
and a waived ring, which attends the pad; and each guard refusing class P
before the first exchange. The file's LoRA half shows ComfyUI's key map
putting separate q, k and v keys on slices of the fused `qkv` weight, and the
store's bake, un-bake and FSDP bake equal to ComfyUI's merge on every patched
key. Its guidance half shows the prompt and the negative published as
`CONDRegular`, which folds only at equal length, and ComfyUI's own
`SkipLayerGuidanceDiTSimple` making two calls inside its window, the second
with the layer-22 identity, which the sharded forward admits and honors with
stock's bits. `tests/test_moss_image_skip_end_to_end.py` carries the skip
from the Skip Layer Guidance (DGX Monarch) node through the request to a
two-rank sharded skip on a tiny real model and matches stock; the same
request on cfg2 refuses class P before any model call.

On 2026-10-20, with comfy-kitchen 0.2.39 and torch 2.12.0 on one GB10 (the
first Spark, under its 2100 MHz cap), kernel probes and
`tests/test_moss_image_parity.py` read every rank's window at 1047, 1031,
4119 and 16420 joint rows, batch 1 and 2, two and four ranks. The fused
`rms_adaln` norm filled to stock's rows, with the window at the front,
returned stock's bits in every window. Called unfilled, it differed in 15 to
27 elements, only where a piece fell below 1024 kernel rows at batch 1, so
the adapter fills both of a block's calls. The fused q and k norm and RoPE
and the BF16 GEMMs of the four block shapes (q, k and v 3072 to 9216, the
output 3072 to 3072, the gated feed-forward input 3072 to 16384 and its
output 8192 to 3072) returned stock's bits on every window with no fill, and
so did the INT8 ConvRot linears, the SiTU activation of the feed-forward
output included. These kernel results made uly2 exact by construction; the
hardware legs above confirm it on renders.

Canary seams 42 to 46 (`moss_image conds`, `moss_image block surface`,
`skip layer guidance simple`, `lora shape-changing set` and `dynamic prompt
asymmetry`) hold, against the installed ComfyUI, the conditioning (the empty
negative encodes to 10 tokens and the vendor tags to 23), the block and
forward surface the sharded forward reruns, the Skip Layer Guidance call
pattern, the LoRA shape predicate, and the schema fact the layout graph's
JSON prompt rests on: CLIP Text Encode's `text` declares dynamic prompts and
Text (Multiline)'s `value` does not.
Seam 26 (`nvfp4 activation scale`) also pins that an INT8 ConvRot weight
takes comfy-kitchen's fused path, which never calls the module, while an
NVFP4 weight calls it once, and seam 39 (`attention keyword handoff`) that a
tiny real MOSS-Image's attention pins drop under sequence parallelism.

On 2026-10-20 the pinned files were read from their headers. The three BF16
DiT files hold the same 379 tensors, 378 BF16 and the F32 `rope.bands` that
ComfyUI drops at load, with no header metadata; the three INT8 ConvRot files
hold the same 757, with 168 INT8 Linears and an attention config tensor on
each of the 42 blocks. ComfyUI's own detection named all six `MOSSImage` with
ratio 16. Kromoss's `qwen3.5_9b_bf16.safetensors` (SHA-256 `7e6e9f08`) and
`flux2-vae_small.safetensors` (`d8d52ba0`) are the same files as Comfy-Org's,
and the VAE is the same file as `diffusion_pytorch_model.safetensors` in
`black-forest-labs/FLUX.2-small-decoder` at `a3efc24f`, by size and SHA-256.
No decode has compared the VAE files.

Tested files and SHA-256 identities, matched on both Sparks:

| Artifact | SHA-256 |
|---|---|
| `moss_image_sft_bf16.safetensors` | `f96738d8116d78b7316b57c663d8c98591ddafab7488f48e3099b7655e34ab6f` |
| `moss_image_base_bf16.safetensors` | `cacd158728a1fb9e57c408a922b54752ec71fceb566b3821269927964e62b41f` |
| `kromoss_bf16.safetensors` | `54c863b9392f7b6a02f557d32a416b22765b4ffbee322ade9945e379f09adaba` |
| `moss_image_sft_int8_convrot.safetensors` | `b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f` |
| `moss_image_base_int8_convrot.safetensors` | `f601c1e1161915fb3fea003da0c1782e374dd960fbb3978bc0e4e3fa1f2d8e6f` |
| `kromoss_int8_convrot.safetensors` | `cacff0dd25cd2cf531e1f5ddae7872c3d57a54dbf66f1a1279f2f118514e7905` |
| `qwen3.5_9b_bf16.safetensors` | `7e6e9f08d598f829cb940e60ac0c698e1f1c27a47daffd7e598cd78c78b4cc53` |
| `qwen3.5_9b_int8_convrot.safetensors` | `32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a` |
| `flux2-vae_small.safetensors` | `d8d52ba036475f5fb07c8b435e176d3d97ebfa82f0d1a1c317f9cc1e25bd013b` |
| `kromoss_8-steps-dmd2-lora.safetensors` | `7683fe1fb51f73f5d690f24dd6b7f46f31ab9a9873729a854ac5c9a420ffe6f2` |
| `kromoss_8-steps-dmd-lora.safetensors` | `f0e6cd07f222dfaea798afe3b796e2c2995cadfd44ad56e02ca616f0467aec28` |

The control LoRA leg used the MOSS-Image color and depth control LoRA, a
community file of 313,063,368 bytes, matched on both Sparks; no template or
manifest row names it.

Records: the private evidence directory, record `ff8dab8300aa` of 2026-10-21
with its re-measurement at `9caa6aae660b` of 2026-10-21 and 2026-10-22: the
ladder state, the comparison summaries and pairs of both releases, the
auto-table summaries, the API leg records, the matrix cell results, the stock
job records, the per-key bake probe, the sweep summaries, the operator notes
and the INT8 investigation with its stock probe.

<a id="moss-image-on-comfyui-a071826fd"></a>

**ComfyUI a071826fd and the edit reference cache, 2026-10-22.** ComfyUI
commit 60aade0bb added MOSS-Image edit LoRAs and moved the model's forward. A
verified update then put both Workers on dgx-monarch `de36a06a6d3d`, which
follows that forward and refuses reference images off one GPU, at Gate
protocol 14, and `dgxm doctor` reported 44 checks with 0 failures. Both Sparks
ran ComfyUI 0.42.0 at `a071826fd` with comfy-kitchen 0.2.40, torch
2.12.0+cu132 and torchmonarch 0.7.0, with TORCH_FLASH. The first Spark was
capped at 2100 MHz in every leg, with a highest sampled SM clock of 2093 MHz,
and the second was uncapped. Stock references were rendered again on
`a071826fd`; no candidate was scored against a render from another ComfyUI
commit. Identity means equal float32 sampler latents and, where a leg decodes,
equal uint8 pixels. The SFT checkpoint ran every leg at 1024 square unless the
row says otherwise. A step's wall is the full render at seed 43 minus the
one-step render at seed 42, divided by 49.

| Leg | Compared with | Result | Seconds a step |
|---|---|---|---|
| BF16 uly2, one step, both joint parities, skip and plain | One GPU (dp2 row 0) and stock | Identical, 3 of 3 against each | One step only |
| BF16 uly2, 50 steps | One GPU | Identical over the full schedule | uly2 1.217, one GPU 1.849 (1.52x) |
| INT8 ConvRot pin-stripped uly2, one step, 1024 and 1536 square | One GPU and stock | Identical, 2 of 2 against each | One step only |
| INT8 ConvRot pinned on uly2, pins dropped, one step, 1024 and 1536 square | The pin-stripped references | Identical, 6 of 6 | One step only |
| INT8 ConvRot pin-stripped uly2, 50 steps | One GPU | Identical over the full schedule | uly2 0.839, one GPU 1.058 (1.26x) |
| One-GPU edit: ai-toolkit format with and without the KV cache, and Moss-Image-Edit; one step and 50 steps | Stock | Identical latents and pixels | 3.136, stock 2.142 |
| One-GPU render with no reference, one step and 50 steps | Stock | Identical latents and pixels | 1.769, stock 1.784 |
| Edit graph on uly2 | None | Refused class P (#130) at the driver before dispatch | None |
| uly2 render with no reference, before and after that refusal on the same fleet, no Recycle | Stock, and each other | Identical latents and pixels | One step only |

The comparison made 80 comparisons: 71 identical, 5 dp2 rows equal to stock,
3 recorded without a bar and 1 missing, with no CHECK and no FAIL. The
recorded rows are uly2 against stock running the pinned kernel at 1024, NRMS
0.0402, the stock kernel delta, NRMS 0.0404, and the edit refusal's lease row,
which holds no lease because the refusal came before dispatch. The missing row
is the pinned-kernel reading at 1536, which no stock job renders, as at every
earlier release. The Gate wrote INCONCLUSIVE `no_material` rows and
quarantined nothing.

The one-GPU edit matched stock at 1.46 times stock's time a step, because
stock caches the reference images' keys and values only in inference mode,
which a Worker's sampling thread is not in. The reference cache change,
dgx-monarch `812d011547a7` on the same stack, ran the same nine one-GPU legs
from a local-mode driver whose Workers import the driver's source. Its
review round later added the refusal off one GPU, which a one-GPU leg does
not reach. Every latent and decoded image equaled stock's: 43 comparisons, 42
identical and the stock kernel delta recorded. The edit ran 2.119 s a step
against stock's 2.142 (0.99x), and the render with no reference 1.798 against
1.784 (1.01x).

Records: the private evidence directory, record `de36a06a6d3d` of 2026-10-22
with its update receipt, comparison summaries, leg records and operator
notes, the stock records on `a071826fd`, and the reference cache record with
its comparison log.

<a id="moss-image-bias-on-comfyui-426f5eea"></a>

**The text attention bias on ComfyUI 426f5eea, 2026-10-27.** ComfyUI commit
9fe7ef764, released in v0.43.0, added `image_strength` to the Text Encode
MOSS-Image Edit node. When the text encoder sees the images, a strength other
than 1.0 attaches a bias, the log of the strength, to the images' tokens in
the prompt
([TROUBLESHOOTING #135](TROUBLESHOOTING.md#135-a-moss-image-edit-with-an-image-strength-other-than-10-refuses-under-sequence-parallelism)).
Both Workers ran dgx-monarch `3438874fbf6c`, which refuses that bias under
sequence parallelism, and `dgxm doctor` reported 44 checks with 0 failures
before and after the legs. Both Sparks ran ComfyUI 0.43.0 at `426f5eea52a7`
with comfy-kitchen 0.2.40, torch 2.12.0+cu132 and torchmonarch 0.7.0, with
TORCH_FLASH. The first Spark was capped at 2100 MHz in every leg, with a
highest sampled SM clock of 2093 MHz, and the second was uncapped. Stock
references were rendered again on `426f5eea`; no candidate was scored against
a render from another ComfyUI commit.

The edit legs ran the SFT BF16 checkpoint at 1024 square, 50 Euler steps on
`simple` at CFG 3 with no skip, so cfg2 can split the passes. The edit node
encoded both the prompt and the negative with ComfyUI's bundled example
image, the ai-toolkit format, `image_strength` 0.5 and no VAE. Without a VAE
the node attaches the bias and no reference images: a CPU probe of the node's
own code found 144 entries at log 0.5 on the image's tokens of each prompt
and no reference latents, and at strength 1.0 it found no bias. Identity
means equal float32 sampler latents and equal uint8 pixels. A step's wall is
the full render at seed 43 minus the one-step render at seed 42, divided by
49; on dp2 the full render ran at seed 42, right after the one-step render.
The 50-step text-to-image row divides the warm full render by 50.

| Leg | Compared with | Result | Seconds a step |
|---|---|---|---|
| Text-to-image BF16 uly2, one step, both joint parities, skip and plain | One GPU (dp2 row 0) and stock | Identical, 3 of 3 against each | One step only |
| Text-to-image BF16 uly2, 50 steps | One GPU | Identical over the full schedule | uly2 1.205, one GPU 1.843 (1.53x) |
| Edit with the bias on uly2, after a uly2 render with the same Init | None | Refused class P (#135) at the driver before dispatch; the Workers logged nothing | None |
| Text-to-image uly2 after that refusal, same fleet, no Recycle | Stock, and the render before the refusal | Identical latents and pixels | One step only |
| Edit with the bias on ring2 | None | Refused class P (#135) at the driver before dispatch, after the Workers set up the ring2 mesh and loaded the model | None |
| Edit with the bias on `single` (`mode=local`, `gpus_per_host=1`), one step and 50 steps | Stock | Identical latents and pixels; at one step it differs from the edit at strength 1.0, NRMS 0.166 | 1.941, stock 1.934 |
| Edit at `image_strength` 2.0 on `single`, one step and 50 steps | Stock | Identical latents and pixels; at one step it differs from strength 1.0, NRMS 0.170 | Not measured |
| Edit with the bias on cfg2, one step and 50 steps | Stock on one GPU | Identical latents and pixels; at one step it differs from strength 1.0 | 0.979, stock 1.934 (1.98x) |
| Edit with the bias on dp2, batch 2, one step and 50 steps | Stock on one GPU, for row 0 | Row 0 identical latents and pixels; row 1 against row 1 of stock's batch-2 render, NRMS 0.030, recorded | 1.939 for two images, one on each GPU |

The run made 83 comparisons with no CHECK and no FAIL: 24 identity
comparisons, every one identical; 3 dp2 rows equal to stock; 4 bias renders
that differ from strength 1.0, as they must; 49 status, finiteness, refusal
and Gate checks that passed; and 3 recorded without a bar. The recorded rows
are the two refusals' lease rows, which hold no lease because each refusal
came before dispatch, and dp2 row 1. Stock shows the same batch effect: its
own batch-2 row 0 read NRMS 0.029 against its batch-1 render. The Gate wrote
INCONCLUSIVE `no_material` rows for single, uly2, dp2 and cfg2 and
quarantined nothing. ring2 had no Gate grant on this ComfyUI, so its first-use
ceremony began, stopped on the same refusal and wrote no verdict; the cfg2
and dp2 renders after it ran on the same fleet with no Recycle.

The node cannot attach an all-zero bias: at strength 0 or 1.0 it attaches
none, and at any other strength the log is not 0. The sharded forward's
handling of an all-zero bias therefore rests on CPU tests only. No leg
reached the Workers' own refusal, which needs a checkpoint header the driver
cannot read.

Records: the private evidence directory, record `3438874fbf6c` of 2026-10-27
with its comparison summary, leg records, conditioning probe and operator
notes, and the stock records on `426f5eea`.

<a id="evidence-moss-image-base"></a>

### MOSS-Image Base

**2026-10-21, as [MOSS-Image SFT](#evidence-moss-image-sft).** That record
covers this checkpoint's skip, cfg2, INT8, LoRA and scheduler results. Its own
readings follow, from the same ladder, release and cap. uly2 was identical to
one GPU and to stock at one step at 1024 square with both joint parities and
without the skip, at 1040 square with the template's prompt and at 1536
square. In Campaign K uly2 was identical to one GPU over the full 50 steps at
1024 and 1536 square, 1.48x and 1.52x faster than one GPU, and the shipped
graph through the rewrite path equaled stock over the full schedule. FSDP
rests on the sweep only: BF16 and INT8 `uly2+fsdp` equaled their resident uly2
twins, and no run_matrix FSDP cell ran Base. The INT8 file at `9caa6aae660b`
was identical on uly2 to its pin-stripped one-GPU render and to pin-stripped
stock at 1024 and 1536 square; stock's pinned kernel against the copy read
0.0401. With the Kromoss DMD2 LoRA at 8 steps, Base rendered and read NRMS
0.449 against stock with the same LoRA, recorded, and its ring2 first-use
ceremonies with that LoRA failed in the sweep, BF16 with a largest latent
difference of 2.35. Support follows ComfyUI e087d8f6c, first released in
ComfyUI 0.42.0.

<a id="evidence-kromoss"></a>

### Kromoss

**2026-10-21, as [MOSS-Image SFT](#evidence-moss-image-sft).** That record
covers this checkpoint's skip, cfg2, INT8, LoRA and #129 results. The ladder
ran `lodestones/Kromoss` at revision `7f9bb7b06d7b` (update 11000,
2026-10-20); the vendor publishes new weights under the same file names. On
2026-10-20 both LoRAs read as 756 FP32 tensors in `lora_down`, `lora_up` and
`alpha` keys on every block's q, k, v, o and feed-forward projections, rank
128 and alpha 128, and hold the same bytes as `lora.safetensors` and
`lora_dmd2.safetensors` in `lodestones/MOSS-Image-Base-8-steps-dmd`.

uly2 was identical to one GPU and to stock at one step at 1024 square with
both joint parities and without the skip, at 1040 square with both parities
and at 1536 square. In Campaign K uly2 was identical to one GPU over the full
50 steps at 1024 and 1536 square, 1.48x and 1.52x faster than one GPU, and the
shipped graph through the rewrite path equaled stock over the full schedule.
`uly2+fsdp` at prefetch depth 1 equaled resident uly2 at one step and over the
full schedule. `mode=local` equaled stock at one step. ring2 at an even joint
stream read one-step NRMS 0.0233 against stock, under the floor, and an odd
stream refused class K. cfg2 at CFG 1 on the 8-step DMD graph refused class P.

With the DMD2 and DMD LoRAs the store baked 168 patched keys per rank, and a
per-key probe found each equal to stock ComfyUI's merge at the base, DMD2, hot
swap and un-bake stages. On uly2 the 8-step graph with DMD2 at 1.0 ran 0.60 s
a step at 1024 square against 0.91 s on one GPU, and with the LoRA uly2
equaled single inside dgx-monarch. Against stock with the same LoRA it read
one-step NRMS 0.0365 (DMD2 at 0.8), 0.0489 (DMD at 1.0) and 0.0635 (DMD2 at
1.0), and the 8-step graphs, shipped and testing, read 0.36 to 0.37 after 8
steps, recorded, because stock applies the LoRA at cast time. The ring2
first-use ceremonies with either LoRA failed in the sweep, BF16 with a largest
latent difference of 1.02 and 1.69. The INT8 file with DMD2 at 1.0 read 0.985
on uly2 against stock at the first release and refuses class P (#129) from
`9caa6aae660b`; stock ComfyUI with DynamicVRAM off renders that pair 0.9977
from its own default.

**Addition, 2026-12-27.** On ComfyUI 0.50.0 and dev `6f90cb91` the BF16 file with
its 8-step DMD2 LoRA at 1.0, all 8 steps at 1024 square and CFG 1, gave latents
bytes equal on uly2, on one GPU and with ComfyUI's own nodes. So did the same
render without the LoRA. So the 0.36 to 0.37 above does not hold on this build and
this ComfyUI. Between the two runs the Workers' bake changed: since 2026-11-05 they
bake the weight stock's cast computes
([#145](TROUBLESHOOTING.md#145-a-lora-render-on-a-worker-differs-from-stock-comfyui)). DMD2 at 0.8 and the DMD
LoRA were not read again.

<a id="evidence-p-h3-image"></a>

### p-h3-image

**2026-11-05, dev `91fd15f`, then `7c3eecb`.** The cells below ran on the pair
and on one Spark (Init `mode=local`, `gpus_per_host=1`), ComfyUI `8a98ecf58`,
torch 2.12.0+cu132, with the head's 2100 MHz cap applied once and its unit
off, SM 2080 to 2093 MHz under load, and the sibling uncapped. Each stock
reference is the stock twin of its graph: every DGX Monarch node replaced by
the stock node it wraps, the Init node dropped, every other input byte for
byte. PrunaAI's own `p-h3-image_text_to_image` workflow, converted with its
upsampler switch false, the template's two lines and seed 42, rendered
pixel-identical to the BF16 twin, so the twins stand for the vendor recipe.
Images were compared as RGB arrays and none was viewed. Cells 1 to 3 passed
for all three DiT files, so the row is HW. On `7c3eecb` the cells that #142
to #146 changed ran again: the LoRA route is now exact, and the shipped
template, which then named the BF16 upsampler, refuses at the loader before anything loads, as designed, and renders
each way the refusal names but the INT8 ConvRot DiT beside the BF16 upsampler,
which has not run.

p-h3-image is a MiniMax H3 DiT on the H3 adapter. The CPU tests, against ComfyUI 0.44.0, hold
three things. ModelSamplingMiniMaxH3 (DGX Monarch) gives each Worker's clone
the sampling object and the two shift keys a stock graph gets
(`tests/test_h3_sigma_shift_comfy.py`). The one-frame latent of
`PH3ImageConditioning` is the one the driver's shift check reads, and no H3
video latent is. And the H3 sharded forward at world 1 returns the stock
forward's bits on the image graph: text to image, an odd latent, and edits
with one and two references, at shifts 1.0 and 1.0 and at 12.0 and 3.0
(`tests/test_p_h3_image_comfy_exactness.py`). The three DiT files read as
`minimax_h3`, and as `bf16`, `int8` and `w4a8`
(`tests/test_p_h3_image_support.py`). None of it runs a GPU.

Each cell renders at 2912 square, seed 42. `bf16` is `dgx-monarch-p-h3-image.json` with
the If/Else switch set to false, so the box's text reaches the model as it
is and no cell depends on the upsampler. Set every graph's seed control to
`fixed` before any comparison cell, the vendor's and ComfyUI's included: the
templates ship `randomize`, so only the first queue renders at the shipped
seed. `int8` is
`dgx-monarch-test-p-h3-image-int8.json` and `w4a8`
`dgx-monarch-test-p-h3-image-w4a8.json`, each with the matching text
encoder and VAE. One step means ManualSigmas `1.0, 0.0`.

| cell | settings | a pass shows | status |
|---|---|---|---|
| detection, each file | topology `auto` on the pair | the driver logs `auto: uly2; minimax_h3 bf16 at 8.48 MP, world 2, table row 53`, with `int8` or `w4a8` for the other files, and `minimax_h3: one-frame image latent (p-h3-image) at shifts 1.0 and 1.0` | PASS for all three files on `91fd15f`; the W4A8 file reads `w4a8`, not `fp8` |
| one rank against stock, each file | Init `mode=local`, `gpus_per_host=1`, one step, against the stock twin at the same seed and files, its upsampler switch false and the template's request in its request box | the decoded image is pixel-identical to stock's, and the actor log shows the stock forward (no `minimax_h3 USP injected` line) | PASS for all three files on `91fd15f`: pixel-identical to stock, no USP line; samples 8.61 s for BF16, 4.79 s for INT8 ConvRot and 5.08 s for W4A8, each with its load |
| uly2 against one rank, each file | topology `auto` on the pair, one step, then 8 | the actor log shows `minimax_h3 USP injected: 50 blocks, sp=2`, both ranks report identical latents, and the image matches the one-rank cell at one step; the 8-step image is recorded beside it | PASS for all three files on `91fd15f`: the USP line on both ranks, `cross-rank latent identity: 2 comparisons across 1 DP groups bit-identical`, and each one-step image pixel-identical to its one-rank image; 8 steps recorded, sampling 29.15 s for BF16 with the model resident, 23.89 s for INT8 ConvRot and 25.36 s for W4A8, each with its load |
| ring2 | topology `ring2`, one step, `bf16` | an odd packed total refuses class K with the H3 ring-pad text (#49) before any block runs; an even one completes with identical latents on both ranks | PASS on `91fd15f`: the total was odd, the refusal came with its waiver card and no rank sampled. On `7c3eecb` the prompt error opens with the tag, the sentence and the card, with no wrapper and no traceback |
| cfg2 and dp2 | topologies `cfg2` and `dp2`, `bf16` | both refuse class P before dispatch with the packed-latent text: "packed multi-modality latents cannot use cfg-parallel" for cfg2, "packed multi-modality latents cannot be data-parallel" for dp2 | PASS on `91fd15f` |
| uly2+fsdp | topology `uly2+fsdp`, one step, `bf16` after an Identity Gate (DGX Monarch) PASS on `uly2+fsdp`, then `w4a8` | `bf16` completes with identical latents and its image recorded against resident uly2; `w4a8` refuses class P at launch with the grouped 4-bit layout text | PASS on `91fd15f`. Before the gate PASS, `bf16` refused with `automatic FSDP execution requires an exact clean-reload Gate PASS (ledger=unknown, process=None)` and no proof ran. Identity Gate (DGX Monarch) on `uly2+fsdp` at two steps wrote `identity gate PASS (explicit): independently loaded FSDP shards render bit-identically`, and the render then sampled in 5.45 s with the shards resident, both ranks identical, its image pixel-identical to resident uly2. `w4a8` refused class P at launch |
| W4A8 kernels | `w4a8` on one rank, with a one-line probe or a profiler trace that records which W4A8 path ran (comfy-kitchen's `_W4A8_CHUNKED` and the chunked kernels' `used` flag, or the kernel names), then again with `[worker_args] int8_gemm = "cutlass"` | the render completes on GB10 on comfy-kitchen's own W4A8 kernels, and the record names the path; the `int8_gemm` toggle changes only the 40 `int8_tensorwise` layers and any fallback calls, so the two images match; a missing kernel shows here as a load or first-step error, which MODELS then records | PASS on `91fd15f`, with a gap: both renders completed, and the CUTLASS render was pixel-identical to the Triton render and to stock. No probe could attach to the actor, so the record names the path by construction, not by trace: the file's 168 grouped layers store their scales in the layout comfy-kitchen 0.2.40 sends to its chunked W4A8 kernels, and whether each call's `used` flag came back true is not recorded |
| no shift node | `bf16` with ModelSamplingMiniMaxH3 (DGX Monarch) removed, then the same model through Fleet KSampler (DGX Monarch) on the pair, wired with `model` from the UNET loader, `clip` from the text encoder's CLIPLoader, `positive` and `negative` both from p-h3-image Conditioning's conditioning output (the graph has no negative), `latent_image` from its latent output, one step, CFG 1.0, `euler` on `simple`, and its output into the template's VAE Decode | the driver refuses class P with the one-frame text (#144) before any Worker call, on both | PASS on `91fd15f`: both refused with the #144 text, Fleet KSampler in 0.3 s with no load, quote or sample line |
| upsampler | `bf16` as shipped then, with `p-h3-image_prompt_upsampler_bf16.safetensors`, switch on, one rank | the loader refuses, class C, before Generate Text and before anything loads, naming the INT8 ConvRot and W4A8 files on disk, the switch and `uly2+fsdp` after its gate, and offering the slab card; the slab card, a named file, the switch set to false and `uly2+fsdp` after its gate each render | PASS on `7c3eecb`: refused in 4.7 s, 119.8 GiB against 109.6 GiB, 10.2 GiB short, with no model loaded. Then each named way but the INT8 ConvRot DiT rendered: the slab card, its image pixel-identical to the same graph on stock residency; `p-h3-image_w4a8.safetensors` in the UNET loader; `p-h3-image_prompt_upsampler_w4a8.safetensors` beside the BF16 DiT, the first record of that file; the switch set to false, with no upsampler load; and on the pair `uly2+fsdp` after its gate, pixel-identical to one rank. The INT8 ConvRot DiT beside the BF16 upsampler has not run; it rendered on `91fd15f` with the switch false. On `91fd15f`, before the loader priced the upsampler, the same graph ran Generate Text and refused at the sampler 2.0 GiB short |
| edit | `bf16`, a Load Image wired to `image_1`, uly2 and one rank, one step | the reference rows reach the packed stream on both ranks, both report identical latents, and the image matches the one-rank cell | PASS on `91fd15f`: both ranks identical, and the uly2 image pixel-identical to one rank. No stock comparison ran |
| LoRA route | `dgx-monarch-test-p-h3-image-lora.json`, its slot mapped to `p-h3-image_lora_bf16.safetensors` at the 1.0 the graph holds and the sweep keeps, one rank, one step and 8, against ComfyUI's own `image_p_h3_t2i` recipe through its stock twin | the image pixel-identical to stock | PASS on `7c3eecb`: pixel-identical to stock at one step and at 8 (NRMS 0.0), and `auto` on the pair (uly2) pixel-identical to one rank. On `91fd15f`, with the classic bake, it read NRMS 0.0772 at one step and 0.2567 at 8 ([TROUBLESHOOTING #145](TROUBLESHOOTING.md#145-a-lora-render-on-a-worker-differs-from-stock-comfyui)) |

A fail is any other outcome in a cell: a refusal where the table expects a
render, a render where it expects a refusal, latents that differ across
ranks, or a uly2 image that differs from one rank at one step.

**Correction, 2026-12-22.** Three of these passes cover part of their row, and
the rest is NOT RUN. The ring2 row holds the odd-total refusal; no even total
has rendered. The W4A8 row holds two renders that match; no trace shows which
kernel each call took. The upsampler row holds the refusal and each named way
but one; the INT8 ConvRot DiT beside the BF16 upsampler has not rendered.

**Addition, 2026-12-28.** The shipped template names the W4A8 upsampler since this day.
Before, it named the BF16 one, so its refusals at the loader that this page records
need that file in the upsampler's CLIPLoader.

**Addition, 2026-12-28.** The LoRA row's classic bake was also measured layer by
layer, on 2026-11-05 on one GPU (torch 2.12, ComfyUI `8a98ecf58`), with the
pruned INT8 FL2VA file and `p-h3-image_lora_bf16`. In the three INT8 ConvRot
layers read, 10.3 to 15.0 percent of the INT8 values differed from the bake of
ComfyUI's default loader, and the outputs lay NRMS 0.0113 to 0.0125 apart. The
LoRA's own change is 0.0007 to 0.0011 of those weights' size, both as root mean
squares. In the two BF16 layers read, 2.8 and 3.8 percent of the values differed, with outputs NRMS 0.0010 and
0.0013 apart. The bake that dgx-monarch uses since equalled the default loader's.

**Addition, 2026-12-30.** The template ran with its W4A8 upsampler on and all 8
steps, seed 1031, on ComfyUI 0.50.0, xFuser 0.8.0 and NVIDIA driver 580.196.11: on one
Worker on the first Spark, then on both Sparks, where `auto` chose `uly2`. Earlier
that night, on dev `3aea2a9b`, it had stopped in Generate Text with "Writable weights
require prefetch". These two sessions had a test build with the correction of that
error, on top of `3aea2a9b` ([TROUBLESHOOTING #164](TROUBLESHOOTING.md#164-generate-text-fails-with-writable-weights-require-prefetch)).
In both, the log had the new line on the text model's cache, and the upsampler wrote
317 tokens.

| | One Worker | Both Sparks, `uly2` |
|---|---|---|
| Sampling, 8 steps | 48.55 s | 31.10 and 31.05 s |
| Lowest free memory | 18.9 GiB | 23.3 GiB on the first Spark, 39.6 GiB on the second |
| Latent of the picture, sha256 | `7f43ad8e234b43e4` | the same on both |
| Latent of the sound, sha256 | `34a235ad5f80b39a` | the same on both |

The first-use check had nothing to compare in either session and ended INCONCLUSIVE,
which is not an accuracy pass. The latents were not compared with ComfyUI's own nodes.

Both sessions ended with an error after sampling. The test script adds ComfyUI's own
Save Latent node, which cannot take a latent of picture and sound (`'NestedTensor'
object has no attribute 'contiguous'`). The shipped template has no such node. So
decoding and saving the picture did not run in these two sessions.

They ran later that morning, in the release test on the same test build
([record](#release-test-2026-12-30)). It sent the
template with its upsampler on, cut to one step, seed 1031, to both Sparks with
`uly2`, which the test sets itself. The upsampler wrote 317 tokens again, the two
Sparks sampled the step in 5.34 and 5.29 s, and one picture was decoded and saved. The
prompt took 75.1 s. The lowest free memory was 12.4 GiB on the first Spark, before the
sampling, while the model loaded, and 37.6 GiB on the second. This build has not
decoded and saved the picture after all 8 steps, or with one local Worker.

The three DiT files. The load and 8-step columns come from the head Worker's
journal on the pair, the one-step column from the one-rank sessions. Each 8-step
cell says whether its time includes the file's load; the 8-step INT8 ConvRot
render ran on a fresh fleet after an Old model in the way refusal beside the
BF16 and W4A8 files.

| file | file size | resident on each rank | stock price | load | one step, one rank | 8 steps, uly2 |
|---|---|---|---|---|---|---|
| `p-h3-image_bf16` | 40.5 GB | 37.69 GiB | 84.1 GiB | 26.5 s | 8.61 s | 29.15 s, resident |
| `p-h3-image_int8_convrot` | 21.2 GB | 19.60 GiB | 46.5 GiB | 9.1 s | 4.79 s | 23.89 s, with its load |
| `p-h3-image_w4a8` | 13.4 GB | 12.29 GiB | 31.1 GiB | 5.6 s | 5.08 s | 25.36 s, with its load |

<a id="evidence-longcat-image"></a>

### LongCat-Image

BF16 Ulysses matched DP2 latents at 1024 and padded 1448,
and the template probe matched one-GPU pixels exactly. The unchanged cfg2
control read NRMS 0.005598. FSDP matched resident output exactly.
Text is fixed-width, so a text-to-image pair needs no pad on cfg2. Odd canvases
exercise the padding path. Padded ring/hybrid remains refused. An edit whose
reference image reaches one prompt only makes the pair unequal: since
1.5.0 cfg2 runs one prompt on each rank there, without the pad and mask it
used before, which shifted the image's positions. CPU tests with a toy model
hold it to one GPU's calls; no hardware reading covers it.

<a id="evidence-hunyuanimage-2-1-refiner"></a>

### HunyuanImage 2.1 and refiner

FP8 Image Ulysses matched DP2 latents at 2048 and 2080,
with 52/169/172 text rows, empty negative and prompt-as-negative controls.
The ring2 control read 0.015144. This does not extend to the refiner.
BF16 Image FSDP had identical resident output with a 20-step 2048 render;
FP8 stored-byte FSDP also passed its recorded first-use comparison.

The campaign testing-only FP8 base/refiner graph has 12 Ulysses+FSDP
records with both checkpoints sharded (8.1 and 7.0 GiB per rank). Every
FSDP warm output matched its resident output. This is not an independent
native comparison. Twenty resident Flash/cuDNN records completed cold then
refused warm for capacity; four lacked reference frames. All 12 resident
SAGE_AUTO records passed. SR FSDP remains unmeasured.

On cfg2 a prompt and a negative of different Qwen row counts run one on each
rank, unpadded, since 1.5.0, ByT5 and other extended text included. Before
that the Worker padded the pair under a text mask (the 12/42 pair below was
aligned to 48), and ComfyUI's token refiner divides the text's sum by its row
count, so both prompts were modulated by a wrong pooled text: at 0.875 and 0.25
of one GPU's value for that pair. The cfg2 readings of unequal pairs below
predate the change. CPU tests with a toy model hold the new path to one GPU's
calls at latent batches 1 and 2, and on 2026-12-27 the FP8 Image file was bytes
equal to one GPU on cfg2 and on cfg2+fsdp
([record](#cfg2-uneven-pairs-2026-12-27)). No tested
ComfyUI-loadable LoRA passed a hot-swap comparison; the checked Diffusers/PEFT
artifact mapped zero patches. Earlier Image/refiner/Video/SR acceptance
included seven local-to-DP2 equal references and 16 topology probes below 0.10,
maximum 0.0825655; later records do not generalize those specific schedules.

<a id="hunyuanimage-lora-2026-12-30"></a>

**Addition, 2026-12-30: a LoRA on the FP8 file.** On dev `3aea2a9b` the FP8 base ran
at 1024 square, two steps and CFG 1 with a LoRA made only for this test: rank 4 and
random numbers on 100 layers. A Worker on one Spark and `uly2+fsdp` on two gave the
same bytes, so the split changes nothing. Both lay NRMS 0.0137 from ComfyUI's own
nodes on one GPU, with a largest difference of 0.156. This LoRA is very weak: it moves
ComfyUI's own latent by NRMS 0.0128, and the Workers' latent lies 0.0158 from ComfyUI's
without it.

The distance comes from the way the LoRA gets into the weights. This file stores its
weights in another dtype than the forward uses, so a Worker keeps ComfyUI's classic
bake for it, which rounds the changed weight back to FP8. ComfyUI's own first forward
adds the LoRA to the weight it has cast and does not round back
([TROUBLESHOOTING #145](TROUBLESHOOTING.md#145-a-lora-render-on-a-worker-differs-from-stock-comfyui)).
Eight of the 100 layers were worked out both ways on the CPU: each way kept the whole
change of the LoRA, 0.9997 to 1.0004 of it, and the rounding was 1.24 to 1.65 times as
large as that change. ComfyUI's latents are of 2026-12-28 and NVIDIA driver
580.196.07, the Workers' of driver 580.196.11.

<a id="evidence-qwen-image"></a>

### Qwen-Image 2512 and Edit-2511

Base-2512 FP8 Ulysses matched DP2 latents exactly at 1328
and 1024, with odd/even image and text rows and batch 2. CFG2 control was
exact; ring2 read 0.051838. The base FP8 FSDP comparison matched
resident output. CFG2+FSDP was identical; DP2+FSDP at batch 2 had identical
rank-0 output and rank-1 NRMS 0.000777. Batch 1 refuses DP divisibility.
Edit-2511 FP8 mixed matched DP2 exactly under cfg2 and completed 20 steps;
its default `index_timestep_zero` reference mode refuses sequence sharding.
These are separate from Qwen Image 2.1. See [automatic kernel choices](#qwen-image-auto-sage-off).

<a id="evidence-mage-flow-t2i-edit-quality-turbo"></a>

### Mage Flow

The [native precision comparisons](#mage-flow-t2i-precision-rows) cover
T2I, Edit, Turbo and Edit Turbo only at their stated settings.
BF16 T2I Ulysses matched DP2 latents at 1024/1040 with 27/28 text rows,
long/equal prompts, batch 2, plain FP8 casting and Ulysses+FSDP. Turbo INT8
ConvRot also matched. After full-row text projection, rebuilt MXFP8 native
views and FP8 mixed changed from NRMS 0.081165/0.028193 to 0.0; NVFP4 native
views and mixed NVFP4 remained 0.0. Those four rebuilt files were removed
after testing. CFG2 control was identical and ring2 read 0.065302.
The BF16 template probe matched one GPU; warm Ulysses/single times were
14.0/18.0 seconds. Edit/Turbo and quantized FSDP, LoRA-backed slab,
other reference inputs and any ring render but that one have no passing reference
comparison.

<a id="evidence-qwen-image-2-1"></a>

### Qwen Image 2.1

Twelve DiT formats plus a second NVFP4 seed matched independent native
references at 1024 square, batch 1, one Euler/simple step, CFG 1, cache off
and world-2 Ulysses, on full latents and decoded pixels.
Ten-reference controls at 512 and 1024 also matched.

Full 25-step T2I, masked editing and ten-reference controls matched native
latents and RGBA pixels. Three-step cache off/default/INT8/INT4 comparisons
were exact against the matching native cache policy, using BF16 DiT and the
classic driver with dynamic memory disabled. Each enabled policy recorded
one fill and two hits per worker. The ten-reference default/auto 25-step
case used normal dynamic memory and recorded one fill and 24 hits per worker.
INT8/INT4 caching is approximate relative to unquantized caching; same-policy
agreement does not cover every cache/DiT precision combination. FSDP and
unlisted workflows remain unmeasured.

**Addition, 2026-12-27.** The prefix cache is not exact. BF16 at 25 steps on dev
`e6f88045` and ComfyUI 0.50.0: with Qwen Image 2.1 Cache in the graph, two
renders on one GPU read NRMS 0.0200 and 0.0461 against the same renders without
it. The pair's latents with the cache were bytes equal to one GPU's with the
cache, and the second render sampled in 15.7 s on the pair against 24.7 on one
GPU. ComfyUI's own nodes with the cache were not run. On dev `6f90cb91` `auto` took
uly2 for a BF16 render of 4 steps, with 61.3 and 80.0 GiB left on the Sparks after
the load was charged. On cfg2,
with a zeroed copy of the prompt as the negative, CFG 4, 4 steps and the cache
on `auto`, the render read NRMS 0.0268 against one GPU without the cache.

<a id="evidence-ernie-image"></a>

### Ernie-Image

BF16 Ulysses matched DP2 latents at 1024/1040 for a
conditional call, the template pair and equal-length batch-2 conditioning,
and under Ulysses+FSDP at 1024. Ring2 control read 0.025483. Template pixels
also matched one GPU, with 32.0/48.0 second warm times. FSDP matched
resident output. Shape-equal cfg2 has a 0.000 comparison. Unequal cfg2
conditioning is dispatched separately; its specific hardware comparison
and timing after the dispatch repair remain unmeasured.

<a id="evidence-z-image-latent"></a>

### Z-Image latent

Ulysses measured one-step NRMS 0.000 and completed a fresh 1536 render. Equal-token cfg2 measured 0.028 with a 20-step render. Unequal
conditioning now dispatches separately, but that path has no family-specific
hardware comparison. Effective attention masks refuse under sequence
parallelism. BF16 and Turbo BF16 FSDP matched resident outputs in the recorded comparison.
On 2026-12-27 (dev `6f90cb91`, ComfyUI 0.50.0) Turbo BF16 at 1024 square, 2 steps
on uly2+fsdp, was bytes equal to one GPU with a prefetch depth of 1 and of 2.

<a id="evidence-z-image-dct-pixelspace"></a>

### Z-Image DCT PixelSpace

Tests measured Ulysses 0.000 and ring2 0.015 at 1536, with a
30-step render; equal-token cfg2 measured 0.013 at 1024. These historical results do not make the
current L2P artifact runnable. It is refused before allocation on every world:
current ComfyUI detection supplies no supported L2P contract and this release
has no L2P forward. The FP32 artifact also fails the FSDP precision contract.

<a id="evidence-lens"></a>

### Lens

Shipped BF16 Ulysses probe pixels matched one GPU exactly,
with 28.0/40.0 second warm times. The 1344 pad matrix could not complete:
its driver-side 20B text encoder left too little memory and workers were lost.
This is not a passing padded-matrix result.
Asymmetric Turbo BF16 cfg2 and auto probes measured NRMS 0.0086,
50 seconds cold and 20 warm. MXFP8 cfg2 probes read 0.0 across
the three requested kernels. Earlier Ulysses comparisons read BF16
0.060-0.061, MXFP8 0.050 and Turbo BF16 0.048. BF16 and Turbo BF16 FSDP
matched resident output in the recorded comparison. Padded ring/hybrid retains its refusal.
(Addition, 2026-12-28: on 2026-07-13, before the attention left the pad rows out,
BF16 on `uly2` with TORCH_FLASH read one-step NRMS 0.160 at 1328 square and 0.126
at 1344 square, against row 0 of a dp2 batch that equalled one GPU at both sizes.
cfg2 with two equal prompts at 1024 square read 0.088 then. The retest of
2026-07-28 with the pad rows out read 0.061 at 1328 square and 0.060 on two
prompts at 1344 square. `ring2` was in neither run.)
See [latent ratios](#auto-latent-ratio) for size and kernel selection.

**Addition, 2026-12-30: an empty negative.** On dev `7a168606`, on 2026-12-28, Lens BF16
with an empty negative ended with an error on `uly2` and on `cfg2`. On dev `3aea2a9b`
both rendered, at 1024 square, two steps and CFG 5, and both latents were bytes equal to
ComfyUI's own nodes on one GPU.

<a id="evidence-omnigen2"></a>

### Omnigen2

Ring2 measured one-step NRMS 0.002 against certified DP2; regular
dual-CFG completed. Its 21 heads cannot split over Ulysses 2.
The clean-reload check of the FSDP test on ring failed
([later ring renders](#ring2-later-render)), so ring+FSDP
refuses but the September campaign has three FP16 cfg2+FSDP records that
matched their resident outputs exactly. This does not cover ring+FSDP.
Unequal-prompt cfg2 dispatch matched the one-GPU probe exactly,
with 14.0 seconds warm versus 26.0 single. Equal-prompt timing after the
split repair was not remeasured. Two managed-residency ring cases failed
the first-use gate (maximum latent differences 0.141 and 2.08); fallback
then hit the bootstrap-policy refusal before rendering. The cuDNN case
passed with difference 0.0. This does not cover managed residency generally.
(Addition, 2026-12-28: `ring2` cases without managed residency read the same two
differences, see [later ring renders](#ring2-later-render).)

<a id="evidence-anima"></a>

### Anima

Ulysses matched a true single-GPU reference exactly; DP2 with
repaired raw T5 conditioning read NRMS 0.024 against Ulysses. FSDP matched
resident output with 118 auxiliary `llm_adapter` parameters replicated.
Explicit BF16 cfg2 at 1024, with 102/36-token prompts, matched
one-GPU probes on Flash, cuDNN and SAGE_AUTO: 12.0 seconds warm versus 20.0
single. Three cfg2+FSDP and twelve Ulysses+FSDP records matched their
resident legs. From 2026-10-14 auto took cfg2 for BF16 below 1.2 MP
(row 47, [Campaign K](#campaign-k-cfg2)) and Ulysses elsewhere. From
2026-11-07 row 47 took only a pair whose text rows differ: a pair of equal
rows read one-step NRMS 0.015 to 0.042 on cfg2 against one GPU, and no full
schedule matched ([equal pairs](#campaign-k-equal-pairs)). Every reference
above was the Worker's earlier one GPU, which ran the shipped pair unfolded,
and on 2026-11-10 that reference differed from stock ComfyUI. These records
are superseded, and row 47 was withdrawn the same day (below).

<a id="anima-text-branch-fix"></a>

**The text branch fix, 2026-11-10.** In the review round's cfg pair row
(sessions FR3 and FR3L, 2026-11-10, ComfyUI `8a98ecf58`, head capped at 2100
MHz, plateau 2093 MHz), the shipped Anima graph at one step and seed 42 read
largest difference 0.4086 and NRMS 0.0284 against stock ComfyUI on one GPU
for the Worker's `single` (`mode=local`, `gpus_per_host=1`), with 204483 of
262144 latent values apart, while the Worker's `single`, row 0 of its dp2
render and `run_matrix`'s single reference were bit-identical. The
cause is ComfyUI's `Anima.extra_conds`, which prepares the text once per conditioning
at 512 rows only in inference mode, which a Worker's sampling thread is not
in ([TROUBLESHOOTING #151](TROUBLESHOOTING.md#151-an-anima-render-on-the-workers-differs-from-stock-comfyui)).
On the CPU, against ComfyUI v0.45.0 and `8a98ecf58`, with a tiny Anima that
ComfyUI's own loader detects, the Worker's KSampler path made two batch-1
model calls a step on a pair of 14 and 9 Qwen3 rows where stock made one
batch-2 call at 512 rows, and ran the text adapter on every call where stock
ran it twice a render; inference mode alone switched the two. After the fix
the Worker's calls equal stock's, input for input
(`tests/test_anima_cond_branch.py`). The CPU latents matched before and after
the fix, because CPU kernels give one batch's bits at either batch size, so
only hardware could show the fix closes the 0.028, and on 2026-11-11 it did
(the legs below). With the fix one GPU folds
every Anima pair of at most 512 T5 tokens, as stock does, and cfg2's two
batch-1 calls are not that call, so `auto` table row 47 is withdrawn and
every Anima render under `auto` takes uly2 (row 48).

The hardware legs ran on 2026-11-11, on dev `4180679`, torch 2.15.0+cu132 and
ComfyUI `4d64a8bc072b`, with the first Spark capped at max 2100 MHz and
reading 2067 to 2099 MHz under load and the second uncapped: seed 42, the
shipped graph at 1024 square, 34 renders, all ending in success. Each latent
holds 262,144 elements. The equal pair uses the negative's own text as the
positive.

| Leg | Compared with | Bar | Result |
|---|---|---|---|
| The Worker's `single`, shipped graph, one step and the full 30 steps | stock ComfyUI on one GPU, same seed | bit-identical | Identical at one step and in full, on the shipped pair and on the equal pair; a warm repeat of the full render is identical too. This closes the 0.0284 of 2026-11-10 |
| dp2 batch 2, row 0, one step and full schedule | stock ComfyUI on one GPU | bit-identical | Identical, both pairs, one step and full |
| `auto` (uly2, row 48) on the shipped pair, one step and full schedule | stock ComfyUI on one GPU | bit-identical | Identical, one step and full. The driver named row 48 and its reason, and telemetry read `auto_row` 48 with no evidence row |
| `auto` (uly2) on the equal pair (`eqsame`), one step and full schedule | stock ComfyUI on one GPU | bit-identical | Identical, one step and full; explicit uly2 is identical on both pairs as well |
| Explicit cfg2 on the shipped pair and on the equal pair, one step and full schedule | stock ComfyUI on one GPU | measured: NRMS and largest difference recorded | Shipped pair: NRMS 0.02844 and largest difference 0.4086 at one step (204,483 elements differing), 0.04323 and 2.353 in full. Equal pair: 0.01481 and 0.0895 at one step, 0.00387 and 0.0430 in full. The shipped pair's one-step figures are the gap the Worker had against stock before the fix: cfg2's two batch-1 calls are what one GPU used to run |
| `uly2+fsdp` on the shipped pair, one step | resident uly2 | bit-identical | Identical |
| `cfg2+fsdp` on the shipped pair, one step | resident cfg2 | bit-identical | Identical |
| The shipped graph with a LoRA that has `llm_adapter` and DiT units, `single` and uly2, one step; then a strength change and the LoRA's removal on the same load | stock ComfyUI on one GPU with the same LoRA; after removal, the render without it | bit-identical; no error | NOT RUN: no Anima LoRA with `llm_adapter` units was on either Spark |
| The shipped template as shipped (`auto_gate` first_use, default slab), one render on a fresh fleet and an empty ledger | stock ComfyUI on one GPU | the gate reads INCONCLUSIVE, nothing to gate, and the render matches stock | As the bar says: `identity gate: nothing to gate on this graph`, INCONCLUSIVE in 16.2 s over two proof renders (`proof_kind: none`, `inconclusive_kind: no_material`); the render follows on stock residency and is identical to stock; a second queue renders without the gate |
| Explicit cfg2 on a pair where one side passes 512 T5 tokens, one step | stock ComfyUI on one GPU | bit-identical: stock does not fold that pair | Identical, on a positive of 701 words (the shipped positive repeated); the Worker's `single` on that pair is identical to stock too |
| Warm sampler walls for one GPU, uly2 and cfg2 on the shipped pair at 1024 square | each other, head cap noted | recorded | Full 30 steps, first Spark capped at max 2100 MHz, its 1-minute load 1.6 to 2.1. One GPU: 19.09 s of sampling, 20.0 s wall (warm repeat 19.14 s). uly2: 12.56 s and 12.55 s a rank, 14.0 s wall. cfg2: 9.59 s a rank, 10.0 s wall. The warm repeats queued at the end of the session read slower: uly2 14.26 s, cfg2 10.93 s |

Every leg's Worker log shows `anima text branch: preprocessed once
(extra_conds)` on every rank. The gate row's bar was first written "the gate
PASSes". That was wrong for this graph: with no LoRA stack and no engaged
slab the first-use gate has nothing to compare and records INCONCLUSIVE, as
it does for every such graph. The records are
`out/review_round_2026-11-07/final_v045/rB_anima/` and `r3_cfg/` in the
validation tree.

Every stock leg above is a record of dev `4180679`. After it the driver's
reading of free memory changed ([fixes of 2026-11-11](#fixes-2026-11-11)),
and stock ComfyUI in the driver joins the prompt and the negative into one
call only when its free-memory figure allows. On dev `dcdbc26`
(2026-11-11, the first Spark under its clock cap, max 2100 MHz,
highest reading 2093 MHz) the Worker's one GPU against stock ComfyUI on the
shipped pair, one step, is bit-identical again: 0 of 262,144 values differ.
So are two more pairs there, batch 4 at 1024 square and batch 1 at 2048
square, and both stay identical with the driver's reading switched off
([the passes of 2026-11-11 to 13](#release-build-passes)).

**Addition, 2026-12-27.** One step at CFG 4 on dev `6f90cb91` and ComfyUI 0.50.0, uly2
against one GPU, on canvases that pad: 1040 square was bytes equal. 1040 square with 9
frames, three latent frames, read NRMS 0.031 with a largest difference of 0.56, spread
evenly over frames and rows. Most likely it is rounding: Anima splits its picture by
height, so with several frames each Spark holds a part of every frame, and the attention
got its keys Spark by Spark where one GPU has them frame by frame. A later commit gives
them in one GPU's order ([ADAPTERS](ADAPTERS.md#anima-frame-order)). On 2026-12-28 dev
`7a168606`, which holds it, rendered the same 9 frames on the same ComfyUI, NVIDIA
driver 580.196.07: bytes equal to one GPU, and so was the single picture at 1040 square.

**Addition, 2026-12-30: a LoRA under `uly2+fsdp`.** The file keeps its tensors under
`net.`, and dev `7a168606` refused every LoRA on them there. On dev `3aea2a9b` the BF16
file with a LoRA made only for this test (rank 4, random numbers, on the blocks of the
diffusion model and not on `llm_adapter`) was bytes equal to ComfyUI's own nodes on one
GPU, in two sessions, at 1024 square, two steps and CFG 1. The LoRA moves that latent by
NRMS 0.080. The LoRA row of the table above, with `llm_adapter` units, stays NOT RUN.

<a id="evidence-boogu"></a>

### Boogu

FP8 Ulysses matched DP2 latents in all seven 1024/1040
controls after the instruct text layers used the full row set. The shipped
probe also matched one GPU, with 36.0/50.0 second warm times. Stored-byte FSDP matched resident output.
Unequal cfg2 prompts dispatch whole conditions independently; no padding is
used. The cfg2 comparison read 0.000, with 26.0 seconds warm versus
50.1 single. On 2026-11-07 a pair of equal text rows, which folds onto the
slice path, read one-step NRMS 0.014 to 0.025 on FP8 cfg2 against one GPU and
full-schedule NRMS up to 0.279, so row 79 takes only a pair whose text rows
differ ([equal pairs](#campaign-k-equal-pairs)). On 2026-11-11 (dev
`4180679`, ComfyUI `4d64a8bc072b`, the first Spark capped at max 2100 MHz) the
rule read as drawn, at seed 42, one step and the full schedule: the shipped
pair under `auto` took cfg2 by row 79 and matched one GPU exactly; the
equal pair under `auto` took uly2 by row 78, with row 79 named as skipped, and
matched one GPU exactly; and explicit cfg2 on the equal pair read NRMS
0.01369 at one step and 0.2785 in full against one GPU, the figures of
2026-11-07. The Anima fix of 2026-11-10 moved no Boogu latent. On 2026-12-27
(dev `6f90cb91`, ComfyUI 0.50.0) FP8 at 1040 square, which pads on uly2, was bytes
equal to one GPU at one step and CFG 4.

<a id="evidence-pixeldit-pid"></a>

### PixelDiT and PiD

World-2 BF16 exact-gather attention matched DP2 for all 20 PixelDiT
1024 steps under Ulysses and ring2, and for PiD's four-step 1024-to-4096
schedule with LQ features enabled. Auto chooses Ulysses.
Quantized sequence splitting and CFG parallelism refuse after MXFP8 read
NRMS 0.629 and BF16 cfg2 read 0.206. Larger worlds, PiD 1.5 and non-Flux
base checkpoints remain outside the tests.
(Addition, 2026-12-28: before the exact gather, on 2026-07-13, PixelDiT BF16 at
1024 square and CFG 4 read one-step NRMS 0.265 on `uly2` and 0.338 on `ring2`,
both with TORCH_FLASH, against row 0 of a dp2 batch that equalled one GPU. PiD was
not compared then.)
PixelDiT FSDP matched resident output in the recorded comparison. After scalar-parameter
replication, twelve campaign BF16 PiD FSDP records, four on each attention
kernel, completed cold, warm and
resident legs with identical decoded pixels. This supports those resident
comparisons, not a new native reference, quantized PiD, cfg2 or LoRA.

<a id="evidence-kandinsky5-image"></a>

### Kandinsky5 Image

Trim-forward cfg2 matched DP2 exactly and completed 50 steps. The official sampling shift is 3; auto selected Ulysses at
1024. FSDP matched resident output. Earlier family testing certified
local references against DP2 and measured Ulysses, ring, asymmetric cfg,
odd-token and Video Pro FSDP at maximum one-step NRMS 0.064. Those tests
also exercised a Video Lite LoRA, whose warm bake matched a fresh session.
On 2026-12-27 (dev `6f90cb91`, ComfyUI 0.50.0) the text to image file at 1040
square, which pads on uly2, was bytes equal to one GPU at one step and CFG 3.5.

## Video and audio models

<a id="evidence-ltx-2-3-t2v"></a>

### LTX 2.3 T2V

FP8-scaled auto/Ulysses completed cold and warm 121-frame renders. On
2026-09-27 (torch 2.12.0, ComfyUI `3216c62e`) a one-step probe of the template
on `auto`, which takes uly2, with the dev FP8-scaled checkpoint decoded to
frames identical to its one-GPU reference; that compared decoded 8-bit frames,
not latents. On 2026-11-07 (dev `a76e967`, torch 2.15.0+cu132, ComfyUI
`8a98ecf58`) the shipped template with the distilled FP8-scaled checkpoint was
compared at the latent level, one step, seed 1031: uly2 differed from a
one-GPU render at every geometry, under the 0.10 one-step floor but not
identical, while Wan 2.1 through the same method was identical at every
geometry. (Correction, 2026-12-28: that control shows nothing, because of its
sampler, [one step of `uni_pc`](#uni-pc-one-step). The cause rests on the op probe below.)

| geometry | uly2 against one GPU: NRMS / max abs / elements differing |
|---|---|
| 1280x704x121 (the template) | 0.0116 / 0.041 / 1,193,521 of 1,802,240 |
| 512x512x121 | 0.0125 / 0.043 / 370,741 of 524,288 |
| 512x512x57 | 0.0137 / 0.049 / 190,595 of 262,144 |

The difference spreads evenly over frames, rows, channels and both ranks'
halves, the mark of rounding rather than of a wrong row. The same day an op
probe on the head's idle GPU, at LTX 2.3's shapes, found its source, under
torch 2.15.0 with cuBLAS 13.4.1.3 and under torch 2.12.0 with cuBLAS 13.4.0.1
alike. The per-head gate projection, a GEMM 32 columns wide, rounded a row
differently at a rank's row count than at stock's at every geometry, and
comfy-kitchen's fused AdaLN did so at 1024 rows a rank only. Filled to stock's
row count, either call gave stock's bits. The wide q, k, v, out and FFN GEMMs,
the q and k norm and the RoPE call kept a row's bits at every row count.

| op, a rank's rows against stock's (the worse of the two rank windows) | 7040 / 14080 | 2048 / 4096 | 1024 / 2048 |
|---|---|---|---|
| gate projection, torch 2.15: outputs differing, max abs | 80,852, 0.031 | 42,240, 0.063 | 21,112, 0.063 |
| gate projection, torch 2.12 | 101,241, 0.031 | 42,634, 0.063 | 21,112, 0.063 |
| fused AdaLN, both builds, each window | identical | identical | 72 / 0.016 and 85 / 0.008 |
| either call filled to stock's rows | identical | identical | identical |

So the gate's row-count dependence predates torch 2.15, and the 2026-09-27
identity came from another checkpoint and a decoded compare. The fused AdaLN
switch alone, which the image families meet at 512 square, does not explain
the shipped size ([fused AdaLN switch](#fused-adaln-switch-other-families)).
From 1.5 the
sharded block launches both calls at one GPU's row count, and the sharded
self-attention applies RoPE through the call stock makes
(`adapters/ltx_parity.py`).

<a id="ltx-2-3-latent-reread"></a>

**The latent re-read, 2026-11-11.** On dev `4180679` (torch 2.15.0+cu132,
ComfyUI `4d64a8bc072b`), with the first Spark capped at max 2100 MHz and
reading 2067 to 2099 MHz under load and the second uncapped, the shipped
template with the distilled FP8-scaled checkpoint ran again at one step, seed
1031, by the same method. Every compare is of saved latents.

| leg | result |
|---|---|
| uly2 against one GPU at 1280x704x121 (the template), a retake of it, 512x512x121 and 512x512x57 | identical (1,802,240, 1,802,240, 524,288 and 262,144 elements, none differing) |
| Wan 2.1 at 832x480x81, the control | identical (2,096,640), which shows nothing: [one step of `uni_pc`](#uni-pc-one-step) |
| uly2 against row 0 of the same session's dp2 batch-2 render, all four | identical |
| batch 2 (512x512x121 at CFG 3), padded (480x352x65, 1485 rows a call) and padded batch 2 (480x352x65 at CFG 3), uly2 against a true one-GPU render | identical (524,288, 190,080 and 190,080) |
| the packed I2V/AV template, uly2 against a true one-GPU render | not identical, and identity is not claimed: video NRMS 0.02354 (max abs 0.7676, 1,332,028 of 1,802,240 differing), audio NRMS 0.01478 (max abs 0.0625, 12,965 of 16,128) |

So the three geometries that read NRMS 0.0116 to 0.0137 on 2026-11-07 are
bit-identical to one GPU with both calls launched at stock's rows. The packed
I2V/AV figures are those of the pass before it on ComfyUI `8a98ecf58`, to the
digit. Sampling at 1280x704x121 on uly2 took 7.24 s and 7.08 s a rank for the
first render after the references and 5.55 s and 5.30 s for its retake, with
39.2 GiB left available on the first Spark and 69.1 GiB on the second; the
packed I2V/AV render took 10.16 s and 10.00 s. The first Spark's 1-minute load
was 0.9 to 1.7 throughout. No LTXV-class file was on disk, so that class has no
row. The records are `out/review_round_2026-11-07/final_v045/r4_ltx/` in the
validation tree. Native RDMA latent return for this LTX workload is separate
and remains NOT RUN / HOLD.

<a id="evidence-ltx-2-3-i2v-av-packed"></a>

### LTX 2.3 packed I2V/AV

Packed I2V/AV testing passed a local reference, direct video/audio
pair, Ulysses/ring/auto one-step comparisons below NRMS 0.10, three finite
renders, BF16 non-FSDP low-RSS rank-384 LoRA first-use checks, warm-versus-fresh
equality, lifecycle and typed guards. This is raw-latent evidence only:
no codec, decode-quality, media-output or performance claim.
Packed data parallelism refuses. FP8 FSDP is admitted as stored bytes but
has no measured fidelity. Campaign decoded AV attempts remained CHECK.

<a id="evidence-ltx-2-5-t2v-av-packed"></a>

### LTX 2.5 packed AV

World-2 tests on 22B dev/distilled INT8 ConvRot and distilled
BF16 compared one denoise step with stock one GPU. Ulysses video/audio
NRMS was 0.063/0.018 at 960x544x121 and 0.044/0.024 at 1920x1088x121;
ring2 measured 0.080/0.019. A Ulysses repeat after cache release and recycle
was identical. CFG above 1 was tested on dev; distilled LoRA was tested on
INT8 through first-use checks and a strength swap.

INT8 image-to-video, frame-zero guide and first/last-frame guides measured
video 0.058-0.099 and audio 0.019-0.054 on Ulysses/ring2, decoding denoised
output. Attenuated guides use pure Ulysses: strengths 0.7 and 0.4 measured
video 0.087/0.097 and audio 0.033/0.024 against stock. The null was identical;
strength 1 reproduced the earlier control. A dev CFG-4 guide case measured
0.048 video and 0.068 audio. Spatial masks use the same implementation, but
the campaign mask, multishot and two-stage upscaler attempts stayed CHECK.
An offline audio comparison did not change those verdicts.

Packed DP, cfg-parallel and `single` at world 2 refuse. Attenuated ring/hybrid
guides refuse. BF16 and INT8 files can pass the FSDP load checks, but no
FSDP render is recorded. BF16 LoRA could not complete its reload comparison;
two BF16 image-conditioning attempts refused after partial loading.
Duration-head and other workflows have no passing reference comparison. Stock MODEL-only guidance nodes cannot
be connected to DGXM_MODEL. LTX 2.3 results do not cover LTX 2.5.

On 2026-10-14 the four template shapes were rendered again at release 659f2bf
on ComfyUI e8665ca8 with the vendor's current Gemma 4 int8 encoder (revision
49b093a3, which replaced the encoder the August runs used). One-step Ulysses
NRMS of the video and audio latents against a stock single-GPU reference of
the same graph: text to video 0.062/0.019, image to video 0.097/0.047,
frame-zero guide 0.095/0.021, first and last frame 0.069/0.028, the same
bands as the August readings. Decoded frames and waveform were recorded but
not gated. The null pair was bit identical. Stock against stock, the encoder
change alone moved the first step by 0.25 video and 0.10 audio NRMS, so
renders made with the two encoders are not comparable.

<a id="evidence-wan-2-1-t2v"></a>

### Wan 2.1 T2V

FP8-scaled auto/Ulysses completed cold/warm 81-frame renders.
Its decoded one-step probe matched the local reference exactly, which proves
nothing about the split:

<a id="uni-pc-one-step"></a>

**Correction, 2026-12-28: one step of `uni_pc`.** The templates of Wan 2.1 text to
video and image to video, Wan 2.2 TI2V 5B and SCAIL Preview sample with `uni_pc`,
and one step of that sampler returns the scaled starting noise, whatever the model
computes ([Wan 2.2 TI2V 5B](#evidence-wan-2-2-ti2v-5b)). So a one-step reading of
these graphs says nothing about the split, here, in the September campaign, or as a
control beside other models. Where a one-step Wan 2.1 latent stands among regression
cells or identity controls on this page, the other models of that row carry it.
What is on record for the family, two Sparks against one GPU:

- Wan 2.1 text to video and image to video, at two steps of `euler`
  ([below](#wan-2-1-two-steps));
- Wan 2.2 TI2V 5B, at its 20 steps and at one step of `euler`
  ([record](#evidence-wan-2-2-ti2v-5b));
- SCAIL Preview in four steps, on a small synthetic test
  ([record](#evidence-wan-scail-preview));
- Wan 2.2 text to video and image to video 14B, at one step a stage of `euler`
  ([T2V](#evidence-wan-2-2-t2v-high-low), [I2V](#evidence-wan-2-2-i2v)).

Other precisions, FSDP and unlisted workflows have no comparison either.

<a id="wan-2-1-two-steps"></a>

**Addition, 2026-12-28: Wan 2.1 at two steps of `euler`.** On dev `7a168606` and
ComfyUI 0.50.0 the FP8-scaled 14B files of both templates ran on uly2 at 832x480,
9 frames, CFG 1 and seed 1031, against ComfyUI's own nodes on one GPU. The latents
were not equal: NRMS 0.0012 for text to video and 0.00092 for image to video. At
this size one GPU's stream holds 24.0 million numbers and each Spark's half 12.0
million, on the two sides of [ComfyUI's size switch](#wan-size-switch-2026-12-27).
That build did not fill the calls there.

**Addition, 2026-12-30.** On dev `3aea2a9b`, which fills them, both renders ran again
on uly2, now on NVIDIA driver 580.196.11, and both latents were bytes equal to those of
one GPU from 2026-12-28.

<a id="evidence-wan-2-2-t2v-high-low"></a>

### Wan 2.2 T2V

BF16 Ulysses high-to-low handoff at 832x480 with 21 latent
frames completed two physical updates with identical cross-rank output and
confirmed cleanup. This is separate from the later local-reference comparison.

FP16 high/low auto/Ulysses completed cold/warm 81-frame renders
and matched the local decoded one-step reference exactly. The FP8 T2V
high/low pair has not been compared; this FP16 result does not cover it.

**2026-11-04 and 05, the release-test cell.** `dgx-monarch-wan22-t2v.json`
loads both FP16 stages cast to bf16 at the loaders; one step per stage on
uly2 at seed 1031 sampled bit-identical latents for both stages on dev
`15b48c2`, `91fd15f` and `7c3eecb`. On `91fd15f`, where every rank batches
cond and uncond as the leanest rank does
([TROUBLESHOOTING #79](TROUBLESHOOTING.md#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency)),
the two stages sampled in 26.84 and 26.19 s against 26.46 and 26.40 s on
`15b48c2`, +1.4 and -0.8 percent, below what one-step samples resolve. At the
template's 10 steps per stage, with the head held near 12 GiB from about 60 s
to 180 s of stage 1's 277.6 s, lowest 10.6 GiB, and the sibling near 68 GiB,
both stages sampled with no stall, and both ranks
reported the same latents. Where the head fell from 92 to 10.6 GiB during
stage 1, both ranks took the other batch path alike: the stage's latent
changed, and stayed identical across the ranks. The head was capped, SM 2086
MHz median and 2093 MHz at most under load.

<a id="evidence-wan-2-2-i2v"></a>

### Wan 2.2 I2V

The lightx2v high/low FP8 testing covered the official four-step
0-to-2 / 2-to-4 split at 640 square: first-use difference 0.0, identical
rank latents, spatial one-step NRMS 0.000 against DP2 and identical 17-frame
LoRA warm-versus-fresh outputs. Six load/unbake legs and two fresh loads
survived one planned process restart. No general temporal-quality, performance
or FSDP claim follows. A separate no-LoRA FP8-scaled high/low
graph completed cold/warm renders and matched a local reference on all
81 decoded one-step frames. It does not extend the four-step LoRA settings.

<a id="evidence-wan-2-2-ti2v-5b"></a>

### Wan 2.2 TI2V 5B

**2026-11-04, dev `15b48c2`.** ComfyUI `8a98ecf58` on both Sparks, torch
2.12, `dgx-monarch-wan22-ti2v.json` at seed 1031 with the head's 2100 MHz cap
applied once and its unit off, SM 2080 to 2093 MHz under load. The stock
reference is ComfyUI's own `video_wan2_2_5B_ti2v` template at the same seed;
its loaders, shift, latent, sampler and prompts match the template's. One
step proves nothing for this model: ComfyUI's `uni_pc` at one step returns
the scaled starting noise without using the model, so the one-step cells
agreed with stock whatever the model computed, and the evidence is at the
shipped 20 steps. Render the stock reference without `--use-sage-attention`:
the actors compute attention with PyTorch attention (`USP attention kernel:
TORCH_FLASH`) whatever the driver's flag says, and a stock render with Sage
sits at NRMS 0.426 from both. The CPU tests check the template against the
stock node definitions, the Wan adapter's exact class match and its per-frame
timesteps, and split a real `wan2.2_vae.safetensors` decode
byte-identical to the stock tiled decode.

| cell | settings | a pass shows | status |
|---|---|---|---|
| one GPU against stock | Init `mode=local`, `gpus_per_host=1`, 20 steps; against ComfyUI's own template at the same seed, rendered without `--use-sage-attention`, Load Image left bypassed | the decoded 121 frames pixel-identical to stock's | PASS: 121 of 121 pixel-identical. One GPU took 380.1 s, 292.9 s of it sampling; stock took 360.1 s |
| uly2 against one GPU | topology `auto` on the pair, 20 steps | the driver logs `auto: uly2` with table row 50, both ranks report identical latents, and the decoded frames match the one-GPU cell | PASS: `auto: uly2; wan fp16 at 0.90 MP, world 2, table row 50`, both ranks and one GPU on one latent sha256 (`edd6944571c3...`), and 121 of 121 frames pixel-identical. The pair took 230.1 s, 168.8 s of it sampling |
| image to video on uly2 | a Load Image wired to `start_image`, 20 steps, on `uly2` and on one GPU | the first decoded frame follows the image and the two renders' frames match | PASS: frame 0 against the still reads correlation 0.9999 and a mean absolute difference of 0.3 of 255 on one GPU, on the pair and in stock, where a text render's frame 0 scores 0.05; the pair equals one GPU, 121 of 121, on one sha256. The pair took 270.1 s, one GPU 370.1 s |

ring2, cfg2 and FSDP did not run on this model.

**Addition, 2026-12-27.** Image to video at one step of `euler`, which does use the
model, CFG 1 and shift 8, uly2 against one GPU on dev `6f90cb91` and ComfyUI 0.50.0:

| Size | Reading |
|---|---|
| 1280x704, 121 frames | Bytes equal |
| 1248x672, 17 frames, 4,095 rows, so one pad row | Bytes equal |
| 1280x704, 41 frames | NRMS 0.0014, largest difference 0.0066 |

<a id="wan-size-switch-2026-12-27"></a>

The difference at 41 frames most likely comes from a switch in ComfyUI and not from the
split's order or its pad row, since the other two sizes were bytes equal. By its
source, ComfyUI's `modulate` (`comfy/ldm/wan/model.py`) computes a stream of
16,777,216 numbers or more with comfy-kitchen's fused kernel and a shorter one
with torch, and the two can round differently. At 41 frames one GPU holds 29.7
million numbers and each of two Sparks 14.9 million, so they take different
paths. That reading was taken at CFG 1, where a call holds one prompt. Above CFG 1
ComfyUI usually puts prompt and negative into one call of twice the size, so the
lengths are others. By calculation from the source, the two take different paths at:

| Model and size | CFG 1 | Above CFG 1, both prompts in one call |
|---|---|---|
| TI2V 5B, 1280x704 | 25 to 45 frames | 13, 17 and 21 frames (its template has CFG 5 and 121 frames) |
| A 14B Wan model, 832x480 | 9 and 13 frames | 5 frames |
| A 14B Wan model, 1280x720 | one picture | none |

On a 14B model that is a whole stream of 3,277 to 6,553 rows for one prompt, and of
1,639 to 3,276 for two. Of these, the 41 frames at CFG 1 were measured, and on
2026-12-28 two 14B models at 9 frames and CFG 1 ([record](#wan-2-1-two-steps)).

**Addition, 2026-12-28.** At those sizes each Spark now runs `modulate` at one GPU's
rows, filled with zeros, so both take the same path. The readings above are from
before it.

**Addition, 2026-12-30.** On dev `3aea2a9b`, which holds this, the three image to video
renders of 2026-12-27 ran again, uly2 and one GPU both on NVIDIA driver 580.196.11: all
bytes equal, the 41 frames too. So were the two 14B models at 9 frames
([record](#wan-2-1-two-steps)). No length that meets the switch above CFG 1 has run.

<a id="evidence-wan-2-1-i2v"></a>

### Wan 2.1 I2V

FP8-scaled world-2 auto/Ulysses completed cold/warm 81-frame
renders and matched its local decoded one-step reference exactly. (Correction,
2026-12-28: that match proves nothing about the split, [one step of `uni_pc`](#uni-pc-one-step). The
comparison that counts is the one at [two steps of `euler`](#wan-2-1-two-steps).) Other
precisions, FSDP and other workflows have no passing reference comparison.

<a id="evidence-wan-flowrvs"></a>

### Wan FlowRVS

BF16 synthetic-clip auto/Ulysses completed cold/warm renders
and matched its local reference on 17 decoded one-step frames. A separate
CFG-1, no-added-noise source-latent test remains raw-latent evidence only.
Real-media segmentation quality, FSDP and other recipes have no passing reference comparison.

Correction, 2026-12-01: the shipped template and its testing graph now load
the checkpoint with `weight_dtype` bf16. Before that they left it at the
default, under which ComfyUI runs this family in fp16 on a DGX Spark, so the
runs above, and the FlowRVS rows of
[BENCHMARKS](BENCHMARKS.md#campaign-render-times-video-2026-09-27-to-2026-09-28-head-capped),
are of the earlier graph. The graph as it now ships has no hardware run.

**Addition, 2026-12-22.** The graph as shipped ran on two Sparks on dev
`30937bf` on 2026-12-15: under `auto` it rendered to the end on uly2 at its one
step, and its latent was bytes equal to one GPU's.

<a id="evidence-wan-bernini-r"></a>

### Wan Bernini-R

FP8-scaled high/low auto/Ulysses completed cold/warm 81-frame
renders and matched the decoded one-step local reference exactly. Each
stage starts fresh solver history. Continuous history, LoRA, other
precisions and FSDP have no passing reference comparison.

<a id="evidence-wan-scail-preview"></a>

### Wan SCAIL Preview

A BF16 SCAIL Preview checkpoint executed in FP16 on both
native ComfyUI and two-Spark Ulysses. The matched test used a synthetic
reference image with CLIP vision conditioning, 256x256 pixels, five frames,
one UniPC/simple step, CFG 5, shift 3 and seed 20261008. The DGX path used
explicit `uly2`, Torch Flash, stock residency, and no pose input, LoRA,
compilation or FSDP. Checkpoint and conditioning artifact identities matched
across both Sparks.

The raw latent shape was 1x16x2x32x32. Both outputs were finite and equal,
with NRMS 0.0 against the predeclared one-step limit of 0.10. Cross-rank
latents were equal. All five decoded 256x256 RGB frames were also equal;
that pixel comparison is separate from the latent acceptance. Mesh recycle and clean postflight checks were confirmed on both Sparks.
An earlier matching-output run lacked confirmed cleanup and does not count
as lifecycle acceptance.

A separate four-step control used the same geometry, seed, conditioning and
sampler settings. Its raw latents, all five decoded RGB frames and
cross-rank latents were equal. Its mesh recycle also completed. This is a
measured four-step equality result, not an extension of the one-step NRMS
limit or a general decoded-video quality threshold.

This result covers only the small synthetic one-step and four-step FP16 tests, and
of the two only the four steps say something about the split ([one step of `uni_pc`](#uni-pc-one-step)).
It does not establish accuracy for BF16 execution, other precisions, real pose-driven animation, LoRA,
ring, FSDP, warm reuse or the default workflow's 40-step, 81-frame recipe.

Campaign BF16-checkpoint auto/Ulysses cold, warm and probe runs each saved
81 decoded frames. Their local reference refused for capacity and saved no
frames. That historical comparison remains CHECK; the smaller synthetic test
does not supply its missing reference.

<a id="evidence-wan-scail2"></a>

### Wan SCAIL2

FP8-scaled synthetic-conditioning auto/Ulysses completed
cold/warm renders and matched the local reference on 81 decoded one-step
frames. Separate base-mode raw-latent testing used Turbo off, DPO strength 1,
Euler/simple, 40 steps, shift 5 and CFG 5, with warm/fresh DPO-LoRA equality.
The broader acceptance remains HELD. Arbitrary media, Turbo, FSDP and unlisted
LoRA settings have no passing reference comparison.

<a id="wan-scail2-degree-2-probe-2026-10-28"></a>

**Degree-2 probe, 2026-10-28.** A four-Spark owner reported SCAIL2 renders on
ring4, uly2+cfg2 and `auto` (uly2+ring2) outside the 0.10 one-step NRMS limit
at world 4 with no refusal, while uly4 passed
([community results](BENCHMARKS.md#community-four-node-results-2026-10-27)),
and the published video table lists only `auto` for this family. The pair ran
the sweep harness on a one-step copy of the testing-only SCAIL2 graph
(fp8_scaled, 896x512, 81 frames, TORCH_FLASH, one Euler step at CFG 5) at
world 2, with and without the DPO LoRA, scored against single-GPU references
rendered in the same run. Both Workers ran dgx-monarch `e11889da5986`; both
Sparks ran ComfyUI 0.43.0 at `426f5eea52a7` with comfy-kitchen 0.2.40, torch
2.12.0+cu132, NCCL 2.32.3 and torchmonarch 0.7.0. The first Spark was capped
at 2100 MHz and the second uncapped. The cold and warm legs ran at one step
too, so their times are not render times and no row above changes.

| Layout | Without a LoRA | With the DPO LoRA |
|---|---|---|
| uly2 | identical, NRMS 0.0 | identical, NRMS 0.0 |
| ring2 | identical, NRMS 0.0 | not scored, see below |
| cfg2 | NRMS 0.116, over the floor | NRMS 0.085, under the floor, not identical |

cfg2 renders differently from one GPU in both readings, with a largest pixel
difference of 255. Other cfg2 records differ from one GPU too: the measured
equal-length pairs on Chroma BF16, Kroma, FLUX.3 Klein Base and MOSS-Image SFT
read under the floor ([cfg2 crossover rows](#campaign-k-cfg2)), while PixelDiT
BF16 ([PixelDiT and PiD](#evidence-pixeldit-pid)) and Chroma NVFP4
([Chroma](#evidence-chroma)) read over it; PixelDiT refuses cfg2, and Chroma
NVFP4 runs it only under a waiver. SCAIL-2's reading without a LoRA is over
it too, so the family refuses cfg-parallel from this release
([TROUBLESHOOTING #136](TROUBLESHOOTING.md#136-a-scail-or-scail-2-render-refuses-cfg2-and-ring-beyond-world-2)).
The ring2 cell with the LoRA rendered its cold and warm legs in both of two
sessions and refused its probe leg class C both times: the cross-rank
capacity agreement priced the one-step re-load while rank 0 on the driver host
still held the resident it would replace
([#93](TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)),
so that cell carries no fidelity reading. On 2026-10-28 the four-Spark owner
published their world-4 probe frames and per-frame NRMS in
[issue #100](https://github.com/Deen-Media/dgx-monarch/issues/100): uly4
bit-identical to one GPU, ring4 at 0.117, uly2+ring2 at 0.153 and uly2+cfg2
at 0.116246, which equals the world-2 cfg2 reading without a LoRA above to six
digits; the ring difference images show a vertical seam and the cfg2 error
spreads over the frame. NOT RUN: SCAIL Preview on cfg2
(refused alike, since it shares the forward), every layout at world 4 (no
four-node rig here), and the 40-step recipe under cfg2.

<a id="evidence-wandancer"></a>

### WanDancer

The broader acceptance remains HELD. Global-to-local
world-2 FP8 two-pass `uly2` testing returned 298 healthy
frames using image/audio conditioning and the stock decode/keyframe bridge.
Recomputed segment counts covered all three sampler executions with identical
cross-rank latents. First-use checks were
INCONCLUSIVE/no-material, so residency remained unchanged. `reference_latent`
input refuses. FP8 FSDP admission is unmeasured. The separate campaign
testing-only sample rendered cold but refused warm/probe for capacity,
retaining FINDING. Neither test establishes other topologies or performance.

Correction, 2026-12-01: the shipped template and its testing graph now
append the global WanDancerEncodeAudio's frame-rate phrase (`fps_string`)
to the global prompt through Concatenate Text, as ComfyUI's own WanDancer
graph does, so the global stage encodes another text than these runs did.
The runs above are of the earlier graph; the graph as it now ships has no
hardware run.

**Addition, 2026-12-22.** The graph as shipped ran on two Sparks on dev
`30937bf` on 2026-12-15: under `auto` both stages rendered to the end on uly2,
and at one step each stage's uly2 latent was bytes equal to one GPU's.

**Correction, 2026-12-22.** Every CLIP Vision Encode node in the runs above
held crop `center`, which keeps the middle square of the picture (of a 480x832
one, rows 176 to 655 of 832), so the image embeddings left out the top and the
bottom of an upright reference. The template and its testing graph now hold
`none`, as ComfyUI's own WanDancer graph does. Both stages get other embeddings
than in these runs, and the graph as it now ships has no hardware run.

<a id="evidence-wan-animate-2"></a>

### Wan-Animate 2

See [native controls](#wan-animate-2-controls) and [warm iteration](#wan-animate-2-warm-iteration).
Base precision tests, Base/Distilled portrait tests and official INT8
ConvRot with LightX2V have separate comparisons. Ordinary-residency INT8
and BF16 three-queue workflows retained models through full native decode.
Cold outputs matched their earlier DGX results; changed seeds/prompts
produced distinct finite outputs with identical rank latents. These are
warm-execution observations, not new native-reference comparisons or a
long-duration memory soak.
Release-before-decode is an explicit alternative that reloads on the next
queue. Slab/low-RSS has one later cold first-use PASS, without warm-session testing.
FSDP, ring and caches have not been tested on hardware. Other inputs need their own comparisons.

**A LoRA change on a held base (2026-11-05).** On dev `91fd15f` the
memory-saver template's sampler changed the bare BF16 base its loader had
placed to base plus LoRA in place: 230 s of `gpu_load` on each rank at about
130 MiB/s, a 269.4 s sample, and the head down to 19.1 GiB. On dev `7c3eecb`
the same change drops the copy and loads base and LoRA fresh: a 14.8 s load
and 3.0 s of `gpu_load` on the head, a 41.4 s sample, and a latent
bit-identical to a fresh load of the same stack at the same seed. The INT8
template takes the same route and took 100.1 s against 240.1 s in the
2026-11-04 release test. On the pair, a strength change from 1.0 to 0.8 on
the BF16 warm template was refused 13.3 GiB short on the head with the Old
model in the way card: the first queue's load had left about 34 GiB of
anonymous memory in each actor, ComfyUI's backup of the patched weights.
Clear and retry cleared both Sparks in 4.45 s and the next queue rendered,
and with Always clear and retry on, a queue cleared once and rendered. On
one Spark, where no agreement prices the change, the same strength change
ran in place in 0.2 s in the store and 1.7 s of `gpu_load`, grew the actor by
0.8 GiB, and gave a latent bit-identical to a fresh load at 0.8. Every pair
render here kept identical rank latents. Since then the price credits that
held backup for a strength change, about 8.7 GiB where it charged 38.6
([TROUBLESHOOTING #93](TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)); no
hardware run has checked that yet. The head was capped, SM 2080 to 2093 MHz
under load.

**Addition, 2026-12-30: a longer clip.** On dev `3aea2a9b` the Distilled template rendered
two chunks of 41 frames in one queue, by the recipe in its note
([MODELS](MODELS.md#model-wan-animate-2)): 480x832, ten steps, `auto`, which took uly2 for
both chunks. The graph gave the 81 pictures it should, and both Sparks held equal
latents for each chunk. Sampling took 167.7 and 188.5 s, the whole prompt 452.6 s. It was
not compared with one GPU, and nobody looked at how the two chunks join.

<a id="evidence-hunyuanvideo-1-5-sr"></a>

### HunyuanVideo 1.5 and SR

FP16 Video Ulysses at 1280x720, 121 frames and 77 text
rows matched DP2 one-step latents exactly. The campaign decoded local-reference
probe read NRMS 0.049519. SR does not inherit either result. Earlier testing
included bounded 720p/1080p SR schedules, but SR FSDP remains unmeasured.
FP16 Video and stored-byte FP8 SR FSDP admission is not a measured FSDP
render. Since 1.5.0 cfg2 takes prompts of different length with extended
text too, one prompt on each rank; on 2026-12-27 FP16 Video was bytes equal to
one GPU there ([record](#cfg2-uneven-pairs-2026-12-27)). Split-custom SR needs
explicit topology.

<a id="evidence-cogvideox-1-5-t2v"></a>

### CogVideoX 1.5 T2V

An earlier Ulysses comparison measured one-step NRMS 0.082 against certified DP2;
an 832x480, five-latent-frame render completed. BF16
world-2 auto/Ulysses completed 48-frame renders and read decoded probe
NRMS 0.042457 against a local reference. Conditioning has 226 tokens.
The tested 1.0-layout LoRA skipped all 1,344 keys on 1.5, so it did not modify the model.

**Addition, 2026-11-24.** The readings above, and the I2V one below, predate
1.5.0's CogVideoX order descriptor: on pure Ulysses its attention now runs at
the full-axis point with stock's key order and the pad rows left out, where
before it ran xfuser's own call with the keys in rank-major order, at even
lengths too. Every uly2 render of CogVideoX changes; the descriptor is proved
on CPU against the unsplit forward at even and odd lengths
(`tests/test_cogvideo_pad_exclusion.py`), and no reading on the pair had been
taken by that date. The additions below give the first.

**Addition, 2026-12-22.** On two Sparks on dev `30937bf` on 2026-12-15 the
one-step uly2 latents of the T2V template (720x480) and the I2V template
(1360x768), 45 frames each, were bytes equal to one GPU's, and both templates
rendered their shipped 50 steps to the end under `auto` on uly2.

**Correction, 2026-12-25.** Every CogVideoX render recorded here and in
[BENCHMARKS](BENCHMARKS.md) used the old sampling, without the node Model
Sampling Discrete (DGX Monarch) that 1.5.0 adds, and that sampling gives noise
([TROUBLESHOOTING #160](TROUBLESHOOTING.md#160-a-cogvideox-render-is-noise-or-refuses-for-want-of-model-sampling-discrete-dgx-monarch)).

- Measured: both 50-step latents of 2026-12-15 (`30937bf`, ComfyUI 0.45.0) are
  noise. In every channel they correlate with their own starting noise by at
  least 0.949 (T2V) and 0.957 (I2V). Neighbouring values correlate by at most
  0.14 (T2V) and 0.11 (I2V), where the 1,249 real results on record have 0.58
  or more. These are numbers from the saved latents; nobody opened a picture.
- Measured on the CPU, with ComfyUI 0.45.0 and a small model whose right answer
  is known, at 50 steps of euler on simple: without the node the first input is
  about 4,500 times too large and the result is 12 times the answer's size away
  from it. With the node the result is 0.06 of that size away
  (`tests/test_discrete_sampling_comfy.py`).
- Read in the source, not measured: the cause, and that earlier releases did
  the same. ComfyUI added CogVideoX in 0.21.0 with a sampling class that hands
  the model its input unscaled, which its ordinary samplers do not allow for.
  The two templates have had the same sampler settings since 1.0.0.

The comparisons stand for what they compared: a split render and its reference,
both with the old sampling. They say nothing about the picture. The T2V template
now renders at 1360x768, so the 720x480 readings above are at its old size.

**Addition, 2026-12-27.** Both corrected templates ran as shipped on two Sparks, on
dev `e6f88045` and ComfyUI 0.50.0: `auto` took uly2, 1360x768, 45 frames, 50 steps.

| Reading | Text to video | Image to video |
|---|---:|---:|
| Sampling, and seconds a step | 587.6 s, 11.8 | 582 s, 11.6 |
| The whole prompt | 665 s | 671 s |
| Correlation of neighbouring values in the latent | 0.99 | 0.98 |
| After 4 of the 50 steps, NRMS against ComfyUI's own nodes on one GPU | 0.0016 | 0.0014 |

So neither result is noise. The small difference from ComfyUI is, for text to video, the
number type of the model's first two layers, and most likely for image to video too. With its dynamic memory on, ComfyUI computes them in the
file's bfloat16; a Worker computes them in float32, as ComfyUI does with
`--disable-dynamic-vram`. For text to video both forms were run on one GPU, and
each was bytes equal to its counterpart. The 4 steps move the latent only a little, so
against the work that the model did in them the difference is 0.089 for text to video
and 0.072 for image to video.

On dev `6f90cb91` one step at 720x496 and 53 frames with the text to video file,
an odd number of picture rows, was bytes equal to one GPU on uly2. That is the first
reading of the order descriptor above at an odd length.

A 1.4.0 graph without the node was refused class P, with the node and
[#160](TROUBLESHOOTING.md#160-a-cogvideox-render-is-noise-or-refuses-for-want-of-model-sampling-discrete-dgx-monarch)
named: by Fleet after 0.5 s, before it called a Worker, and by KSampler on a layout
named by hand only after the loader had loaded the file. KSampler with layout
`auto` was not run.

<a id="evidence-cogvideox-1-5-i2v"></a>

### CogVideoX 1.5 I2V

ComfyUI-layout BF16 auto/Ulysses completed cold/warm
45-frame renders. Its decoded one-step probe read NRMS 0.015932 against
the local reference. Diffusers-layout loading and inpaint are not covered.
These renders used the old sampling, which gives noise
([correction](#evidence-cogvideox-1-5-t2v)).

**Addition, 2026-12-25.** The renders above also gave the model its start image
about 2 times too weak: ComfyUI multiplies its latent by 0.7, where the vendor's
configuration divides by it. The template of 1.5.0 corrects this. It is shown on
the CPU with ComfyUI's own class (`tests/test_discrete_sampling_comfy.py`).

**Addition, 2026-12-27.** The template as it ships ran on two Sparks
([times and comparison](#evidence-cogvideox-1-5-t2v)). Its first decoded picture is
nearer to the start image than with the old strength: a mean absolute difference of
9.0 of 255 against 16.5, on otherwise equal graphs. The pattern of the picture
hardly changes, with a correlation to the start image of 0.996 against 0.999 with the
old strength.

<a id="evidence-cogvideox-1-5-inpaint"></a>

### CogVideoX 1.5 inpaint

Inpaint has no separate checkpoint/workflow accuracy comparison. I2V
evidence does not cover it; no inpaint template is supplied.

<a id="evidence-kandinsky5-video-lite"></a>

### Kandinsky5 Video Lite

The official sampling shift is 5. BF16 auto/Ulysses completed
cold/warm 121-frame renders and matched its local decoded one-step reference
exactly. Earlier Video Lite LoRA testing matched warm and fresh bakes.

<a id="evidence-kandinsky5-video-pro"></a>

### Kandinsky5 Video Pro

Testing of the 4096-dimensional model passed under explicit FSDP
with a full render and an exact one-step reference comparison. FSDP LoRA
is admitted under low-RSS but unmeasured. Campaign resident testing rendered
121 frames but stayed CHECK because the local reference had no frames;
that attempt does not extend the earlier FSDP result.

<a id="evidence-minimax-h3-t2va-fl2va-ref2va-av"></a>

### MiniMax H3

Carried-audio testing compared Ulysses t2va at 512x320x5:
even packed totals were identical and odd padded totals read NRMS 0.000
per stream. BF16, pruned INT8 ConvRot and FP8-scaled, both timestep
regimes, both parities, fl2va and ref2va had per-stream 0.000 comparisons.
Even-total ring2 read 0.023 video and 0.072 audio. T2I uses the same
five-frame grid floor; other shapes are not implied by that fact.

Pruned INT8 guide tests matched stock one GPU on both latent
streams: a still at frame 62, soundtrack at frame 24, both together, and a
five-frame 448x256 clip. A null pair was identical across processes and
CPU guide accounting matched 16 native cases. Even-total ring2 still-guide
NRMS was 0.028 video/0.055 audio. Odd totals refused. Chained guides,
clips beyond 39 frames, hybrid and guide decode fidelity have no passing reference comparison.

H3 packs text, references, audio and video into one sequence. CFG above 1
uses sequential conditional calls; cfg2 cannot split a batch and refuses.
Packed DP, including `single` at world 2, refuses. Auto chooses Ulysses;
a true one-GPU reference uses local mode with one GPU. Padded ring2
requires an explicit accuracy waiver; accepting it does not establish accurate output.

**uly4 at world 4 (issue #188, 2026-11-13).** No run here: this project has
two Sparks. `auto` folds H3 at world 4 into uly4 on what community
four-Spark users reported: one graph whose latent was bit-identical to their
pair's uly2, and three rows within the 0.10 one-step limit of one GPU
([community results](BENCHMARKS.md#community-four-node-results-2026-10-27)).
On CPU, `tests/test_usp_degree4_oracle.py` shards a stream four ways across
H3's 56 heads with yunchang's own all-to-all, drops one, two and three pad
rows, and matches attention over the real rows alone in float64; canary
seam 64 holds the driver's packed-total count to ComfyUI's `PackedLayout`
for every segment kind. Neither says anything about a GPU kernel's
accumulation order or about one GPU.

BF16 Ulysses+FSDP rendered in 141.8 seconds after the text preprocessing
modules stayed replicated: 31.6 GiB weights per rank, 19 auxiliary parameters
and 12 replicated FP32 islands. The render completed, but no reference
comparison or first-use check passed. Pruned INT8 FSDP
is admitted but unmeasured. Stacked/PDD output heads, Fun ControlNet model
patches and unlisted workflows have no pair comparison; Fun ControlNet
cannot be wired through the DGXM_MODEL interface.

Compatibility testing of xFuser 0.4.5 against
`0.7.0+dgxm.npuimport1` reproduced local and Ulysses Config-A outputs:
pruned FP8, 512x320x5, one step, CFG 1, TORCH_FLASH, no guides/LoRA/FSDP/
Sol-Attn. Both latent streams, five decoded frames and 32-kHz stereo PCM
(6400x2) matched. This is dependency compatibility, not a broader quality
result. Campaign H3 AV records remained CHECK even after offline audio
comparisons; see [campaign limitations](#campaign-summary).

A separate 1280x720x241, 20-step `res_multistep`/simple, seed-42, CFG-1
INT8 ConvRot recipe, on 2026-08-15 with ComfyUI 0.33.0 and neither Spark
capped, sampled in 41:55 in solo ComfyUI, 42:20 through one
Monarch worker and 23:07 on the exact-attention Ulysses pair. These are the
sampling times of first renders, without model load, text encoding and VAE
decode. Every byte of the single worker's video and audio latents equalled the
pair's. Sage took 17:21, with different
numerics. These timings belong to that recipe, not the small Config-A
comparison or the campaign AV CHECK records.

Sol-Attn stays off by default and requires an accuracy waiver at every named
tau (0.6, 0.7, 1.0). A pure-sparse diagnostic build measured one-step NRMS 0.223-0.290,
above the 0.10 limit. The shipped dense-first recipe keeps the entire one-step
probe on exact attention, so that instrument never reaches its sparse path.
`SOL_VALIDATED_TAUS` remains empty for both reasons; the diagnostic's failed
numbers are not measurements of the shipped one-step recipe. Recipe-faithful CuTe times at 1280x720x241
were 15:39-16:19, 2.57-2.68 times faster than solo and 1.42-1.48 times
faster than exact-attention pair timing on that one prompt/seed/shape.
A faster diagnostic used a different schedule and is excluded. Backend
identity matters: without CUTLASS DSL the optional package may use Triton.
See [H3 capacity](#h3-capacity) before choosing BF16 reference-to-video or guides.

<a id="h3-2026-12-27"></a>

**Addition, 2026-12-27**, on ComfyUI 0.50.0, text to video with sound, uly2 against one
GPU. Video and audio latents were bytes equal in every row:

| Render | Build | Frames |
|---|---|---|
| Pruned INT8 ConvRot, 512x320, 5 frames, one step, on both xFuser builds | `6f90cb91` | Not compared |
| Pruned NVFP4, 1024x576, 124 frames (21,312 rows), one step | `6f90cb91` | Not compared |
| Pruned INT8 ConvRot, 1344x768, 362 frames (15 seconds), 20 steps | `e6f88045` | Not compared with one GPU; 362 of 362 equal between the split and the unsplit decode of the pair |
| [Context windows and masks](#minimax-h3-masked-rows) | `6f90cb91` | In their table |

The 15 second clip sampled in 5,083 s on one Spark and in 2,733 s on two, 1.86 times
faster ([BENCHMARKS](BENCHMARKS.md#minimax-h3-a-15-second-clip-on-one-gpu-and-on-two-2026-12-27)).
On `e6f88045` one GPU was also compared with ComfyUI's own nodes, for a clip of 209
frames at 512x320 with context windows at 8 steps: bytes equal with `sequential_steps`
at 1 and at 8. On ComfyUI 0.45.0, on dev `7c0b56ef` on 2026-12-25, the latent with 0
sequential steps was bytes equal to the one on 0.50.0, and `sequential_steps` refused
class P, on one GPU and on the pair.

## Mage Flow T2I precision rows

Independent native comparisons used 1024 square, batch 1,
seed 20261003, one Euler/simple step, CFG 5 and Ulysses world 2. The latent
limit was NRMS <=0.10; pixel measurements are reported separately. Formats
ran across the applicable fixes, not as one final-build matrix.

| Format | Latent NRMS | PNG NRMS |
|---|---:|---:|
| BF16 | 0.048502 | 0.041023 |
| FP16 | 0.048090 | 0.040142 |
| Plain FP8 E4M3 | 0.047023 | 0.026964 |
| Plain FP8 E5M2 | 0.041977 | 0.034699 |
| Scaled FP8 E4M3 | 0 | 0 |
| FP8 mixed | 0.028193 | 0.065324 |
| INT8 | 0 | 0 |
| Official INT8 ConvRot | 0 | 0 |
| Mixed INT8 ConvRot | 0.071626 | 0.056535 |
| MXFP8 native views | 0.081165 | 0.067526 |
| NVFP4 native views | 0 | 0 |
| Mixed NVFP4 | 0 | 0 |

Full-recipe 1024-square native pairs were descriptive comparisons:

| Workflow | Steps / CFG | Latent / RGB NRMS |
|---|---|---|
| RL quality T2I | 30 / 5 | 0.029297 / 0.013133 |
| Edit, one reference | 30 / 5 | 0.017874 / 0.009655 |
| Turbo | 4 / 1 | 0.029181 / 0.015917 |
| Edit Turbo | 4 / 1 | 0.006628 / 0.005640 |

No multi-step threshold is claimed. Base BF16 T2I without LoRA passed two
independent FSDP clean reloads and the final render at latent/PNG NRMS
0.048502/0.041023, without fallback. Edit/Turbo FSDP, quantized FSDP and
LoRA-backed slab remain unmeasured. Later pure-Ulysses results are listed
in the [model entry](#evidence-mage-flow-t2i-edit-quality-turbo).

## Wan Animate 2 controls

Base tests used 320 square, five frames, batch 1, one
Euler/simple step, CFG 1, seed 20261003 and world-2 Ulysses against
independent native references. Every compared output had readable H.264
video and AAC stereo audio.

| Base format | Latent / PNG result |
|---|---|
| BF16, FP16, plain FP8 E4M3/E5M2, scaled FP8 E4M3, FP8 mixed, INT8, official and mixed INT8 ConvRot, mixed NVFP4 | Identical latents and all five frames |
| MXFP8 native views | NRMS 0.027134 / 0.019240 |
| NVFP4 native views | NRMS 0.089014 / 0.054633 |

Portrait tests used 480x832x81, batch 1, seed 20261003, CFG 1, shift 5,
world-2 Ulysses and ordinary residency with automatic first-use checks off:

| Recipe | Native comparison |
|---|---|
| Base BF16, 20 Euler/simple steps | Identical final latent and all 81 decoded frames |
| Distilled BF16, 10 LCM/simple steps | Identical final latent and all 81 decoded frames |
| INT8 ConvRot + LightX2V strength 1, one step at 320x320x5 | Latent NRMS 0.014074, below 0.10 |
| INT8 ConvRot + LightX2V strength 1, six LCM/simple steps | Latent 0.143221 / PNG 0.093584, descriptive only |

The LoRA was active on both accelerated legs. A BF16 accelerated control
stopped at an external 24-GiB available-memory limit and cleaned up normally;
it did not prove a product memory-pricing fault. Slab/low-RSS initially fell
back to stock and remained RETESTING. These tests do not cover arbitrary
continuations, caches, FSDP, ring or unlisted shapes and LoRAs.

## Wan Animate 2 warm iteration

Three queues ran the 480x832x81 six-step LCM/simple recipe
with official INT8 ConvRot or Base BF16 plus LightX2V rank64, strength 1,
CFG 1 and shift 5. Ulysses used TORCH_FLASH. Ordinary weight/LoRA residency
and campaign `auto_gate=off` were explicit. Actors and model weights stayed
resident through native full decode. Actor import sources were verified;
an earlier release-before-decode test had matching checkouts but a stale
peer import, so its cleanup observations are not uniform-source proof.

| Precision | Cold / changed seed / changed prompt wall | Minimum available RAM, first / second Spark |
|---|---|---|
| INT8 | 292.33 / 250.32 / 266.30 s | 45.16 / 67.58 GiB across the three queues |
| BF16 | 288.30 / 238.23 / 252.27 s | 18.45 / 36.41 GiB across the three queues |

INT8 used 24-GiB driver and Init reserves. BF16 used 8 GiB and
`ClearVRAM(level=soft, include_driver=true)` before full VAEDecode, retaining
30.54 GiB of weights per actor. All queues returned 81 H.264 frames with
AAC audio, distinct finite latents of shape `[1,16,22,104,60]`, and identical
rank latents. Cold latents/pixels matched the preserved earlier DGX output.
Changed-input queues establish reuse, not a fresh independent fidelity test
or indefinite soak. The public BF16 template leaves Init reserve at zero;
the measured 8-GiB control does not count as a run of that template unchanged.

Tiled BF16 decoding at spatial 256/64 and temporal 128/8 completed, but
pixels differed from untiled decode (NRMS 0.0044613). The full decoder
worked with soft cache cleanup, so the tiled diagnostic is not a promoted
workflow. Release-before-decode remains a measured explicit alternative,
with fresh setup/load on the next generation.

The INT8 template ran unchanged with both residency levers off,
Init reserve 0.0 and driver `--reserve-vram 2`. A cold queue took 294.1 s;
a new session's changed-seed queue took 302.0 s and its warm changed-prompt
queue 258.6 s. The first attempt lost the peer mid-render, so these are not
three uninterrupted warm queues. Cold latent output matched the earlier
control. With no risky residency/FSDP setting, first-use mode ran no proof.

A separate cold queue with slab and low-RSS both set to auto passed its
first-use identity check: 458.0 s total, including 185.7 s for two proof
renders; minimum available memory was 62.7/81.4 GiB. It recovered about
16 GiB on the driver host, but three consecutive warm queues remain untested.
The shipped INT8 template keeps those levers off.

## Ulysses comparisons

Ulysses preserves ComfyUI's joint-token order and attention inputs. Text
projections use full text rows before sharding where the model requires it.
Tests used TORCH_FLASH with SAGE off and same-build DP2 sample-0 references.
All eleven completed baselines were unchanged between the two comparison
rounds. Boogu was tested with its mixed-precision instruction layers, and
Mage Flow mixed formats included unquantized text layers. The model entries
list the tested shapes and exceptions.

<a id="ulysses-exactness-2026-10-06"></a>

**Addition, 2026-12-28: the readings before that work.** On 2026-10-06 eleven
shapes ran on the build before these changes (`a94fdcef`) and again after them
(`11949b3c`, and `7bc5a5e1` for Boogu). Each is one step on `uly2` on TORCH_FLASH
against row 0 of a `dp2` render of the same build, on both Sparks, with torch
2.12.0 and ComfyUI `a7169322` (0.37.0).

| Model file | Size, text rows | CFG, sampler | NRMS before | After |
|---|---|---|---|---|
| Qwen-Image 2512 FP8 | 1328 square, odd image and text rows | 4.0, euler | 0.047777 | Identical |
| Ideogram4 FP8, the conditional file alone | 1040 square, 284 | 1.0, euler | 0.087852 | Identical |
| Krea2 RAW INT8 ConvRot | 1536 square, the template's prompt | 1.0, euler_cfg_pp | 0.015695 | Identical |
| Krea2 Turbo FP8 | 1536 square, the template's prompt | 1.0, euler_cfg_pp | 0.034555 | Identical |
| Krea2 RAW BF16 | 1536 square, odd text rows | 1.0, euler_cfg_pp | 0.009848 | Identical |
| HunyuanImage 2.1 FP8 | 2048 square, 169 | 3.5, euler | 0.013841 | Identical |
| HunyuanVideo 1.5 720p FP16 | 1280x720, 121 frames, 77 | 6.0, euler | 0.055786 | Identical |
| ERNIE-Image BF16 | 1040 square | 1.0, euler | 0.015621 | Identical |
| Mage Flow BF16 | 1040 square, 28 | 5.0, euler | 0.049301 | Identical |
| Boogu FP8 | 1024 square, odd text rows | 1.0, euler | 0.012235 | Identical |
| Mage Flow Turbo INT8 ConvRot | 1024 square, 28 | 1.0, euler | 0.0 | Identical |

Boogu needed a second step. On `11949b3c` six of its seven shapes still read
0.011565 to 0.017659, the one of this table 0.011669, and the seventh was
identical. On `7bc5a5e1` all seven were. In all, 48 shapes on `uly2`, three on
`uly2+fsdp` and three on `cfg2` equalled their reference after the changes. The
five `ring2` controls did not: 0.012292 on Krea2 to 0.065302 on Mage Flow.

Template one-step decoded comparisons against same-build one-GPU graphs, with
warm full-render times from the same runs of 2026-10-06 on ComfyUI 0.37.0, the
first Spark capped at 2100 MHz:

| Model / format | Pixel result | Warm Ulysses / one GPU |
|---|---|---|
| Ernie BF16 | Identical | 32.0 / 48.0 s |
| HunyuanImage 2.1 FP8 | Identical | 56.1 / 80.1 s |
| Ideogram4 BF16 / FP8 / INT8 dual model | Identical on each | 34.0 / 56.1; 26.0 / 36.0; 28.0 / 44.2 s |
| Krea2 BF16 / INT8 | Identical on each | 48.1 / 74.1; 48.1 / 80.1 s |
| Mage Flow BF16 | Identical | 14.0 / 18.0 s |
| Qwen-Image 2512 FP8 | Identical | 216.2 / 268.3 s |
| Boogu FP8 | Identical | 36.0 / 50.0 s |
| Lens BF16 | Identical | 28.0 / 40.0 s |

Warm full-render times do not extend one-step equality to every denoise
step. Ring controls retained nonzero differences because these changes
apply only to pure Ulysses. Krea2 FP8 SAGE, Hunyuan refiner/SR and unlisted
formats have no new result from this matrix.

<a id="padded-ulysses-index-cache"></a>

### Padded Ulysses index cache (2026-10-14)

**October 14, 2026:** a back-to-back A/B timed the change that builds the
padded Ulysses path's index tensors once per layout and reuses them from a
small cache ([ADAPTERS.md](ADAPTERS.md#what-an-adapter-provides)). Before it,
the path read the device once per dropped row in the pad-row remap and once
more in each keep index's `nonzero`: about six host waits per attention call,
roughly six thousand in a 20-step Chroma render. `index_select` and the
scatter receive the same integers after the change, so the bar was speed with
identical pixels: the padded cell had to gain at least 1 percent beyond
noise, and the unpadded cell had to stay within noise.

Leg A ran the installed dev head `e436b53`, and leg B the candidate `0bfc6f0`
deployed through the verified update. The legs ran back to back in fresh
driver sessions, with both Sparks on ComfyUI `e8665ca8` and torchmonarch
0.7.0 and the first Spark capped at 2100 MHz. Both legs rendered Chroma1-HD
FP8-mixed on uly2 with Torch Flash, 20 steps and CFG 3.5, at 1152 square,
where the Ulysses path pads no rows, and at 1176 square, where it pads and
drops rows. Each cell took two warm-up renders, then seeds 101 to 105, then
one repeat render as an identity control. The sampler wall is the mean of the
five seeds, and the spread is the largest minus the smallest. The
whole-prompt wall adds text encoding and VAE decode.

| Cell | Sampler wall, A (spread) | Sampler wall, B (spread) | B against A | Last step, A / B (s per step) | Whole prompt, A / B |
|---|--:|--:|--:|--:|--:|
| 1152 square, no pad rows | 23.16 s (0.10) | 23.26 s (0.10) | +0.43% | 1.158 / 1.163 | 24.73 / 24.81 s |
| 1176 square, taken for padded | 25.00 s (0.20) | 24.44 s (0.10) | -2.24% | 1.250 / 1.222 | 26.54 / 25.98 s |

Leg A and leg B decoded identical PNGs for all ten seed pairs under numpy
equality, and each leg's repeat render equaled its first. Neither leg logged
a driver ERROR line. The padded cell gained 0.56 s against spreads of 0.20 s
and 0.10 s, which clears the bar, and the unpadded cell moved 0.10 s, inside
its spreads, so the change ships. An earlier run with the legs two hours
apart read -1.07% on the padded cell and +1.15% on the unpadded one; this
back-to-back run supersedes it. Other families that take the padded path,
and other kernels, have no timing.

(Correction, 2026-12-28: by the code no stream of the 1176 square render pads on
uly2. ComfyUI pads its 147 latent rows to 148, so the image has 74 x 74 rows, an even
number, and the text rows are even too, as the 1152 square cell shows. So neither
cell took the padded path, and the 2.24 percent says nothing about it. The equal
PNGs stand.)

<a id="auto-latent-ratio"></a>

## Latent ratios and automatic topology

Automatic topology uses ComfyUI's detected spatial downscale ratio instead
of a fixed 8-pixel estimate; megapixels mean each frame's
sampled spatial grid, not the compressed latent area.

| Ratio | Families checked in checkpoint headers |
|---:|---|
| 1 | Radiance, Z-Image DCT, PixelDiT |
| 8 | Chroma, Flux 1, LongCat, Qwen-Image, Krea2, Z-Image latent, Kandinsky5 Image, Wan 2.2 14B |
| 16 | Flux2, Lens, Ideogram4, Ernie, Mage Flow, Qwen Image 2.1, HunyuanVideo 1.5, H3, FLUX.3 Klein, MOSS-Image |
| 32 | HunyuanImage 2.1, LTX 2.3 |

Lens 1344 square is 1.81 MP; Flux2 1024 square is 1.05 MP. On 2026-10-15
ComfyUI's own detection named all six FLUX.3 Klein vendor files `Flux3` with
ratio 16 from their headers, and on 2026-10-20 all six MOSS-Image and Kromoss
DiT files `MOSSImage` with ratio 16.
These dimensions use the detected ratios; they do not imply new hardware tests.
Lens FP8 auto keeps SAGE off: at the tested size SAGE/Flash/cuDNN all passed
(NRMS 0.036869/0.026198/0.032733), with 20.3/20.0/20.1-second warm times,
so no SAGE speed benefit was measured. Explicit kernel choices still apply.
Lens and Mage Flow checkpoint detection is distinct despite shared modules.
This was analysis of existing records and headers, not a new hardware run.

<a id="qwen-image-auto-sage-off"></a>

## Qwen-Image automatic kernel choice

Base-2512 FP8 at 1328 square measured SAGE Ulysses NRMS 0.16219,
above 0.10, versus Flash 0.082111 and cuDNN 0.081765. Ring SAGE read 0.16633
and ring Flash 0.078691. CFG2 read 0.0 across all three requested kernels.
Auto therefore keeps the requested kernel on Ulysses instead of switching
to SAGE. The model entry also records the newer Flash comparisons.

The LoRA graph failed these comparisons: its probes read SAGE auto 0.311584,
Flash Ulysses 0.150059 and cuDNN Ulysses 0.146393, all CHECK. CFG2 read 0.0
on all kernels. Ring2 rendered cold and warm on all three kernels (238.3 to
244.2 s and 182.2 to 186.2 s), but its one-step probe then refused for capacity,
so it has no reading. Explicit SAGE remains selectable.

<a id="campaign-k-cfg2"></a>

## cfg2 crossover rows (Campaign K, 2026-10-14)

Campaign K compared cfg2 and uly2 with one GPU on 34 cells. Nine ran at
template sizes: the Krea2 template on four checkpoints plus a CFG 4.5
control, and the Qwen-Image, Kandinsky5, Boogu and Anima templates.
Twenty-four ran at 1152, 1216 and 1280 square: Chroma BF16, FP8-mixed and
INT8 ConvRot, LongCat, Krea2 Turbo FP8, RAW BF16 and RAW INT8 ConvRot, and
Qwen-Image. One more ran Krea2 Turbo FP8 at 1408. The cells ran
dgx-monarch `d549f10d` (Anima: `65d14333`) and ComfyUI `e8665ca8`, with the
first Spark capped at 2100 MHz. The reference is batch
row 0 of a same-build dp2 render of batch 2, which carries one-GPU math.
[Benchmarks](BENCHMARKS.md#campaign-k-cfg2-against-uly2-2026-10-14-head-capped)
lists every cell's walls, speedups and fidelity.

- **Bit-identical.** cfg2's full-schedule latent and its one-step latent
  equaled the reference exactly for Krea2 RAW BF16 and RAW INT8 ConvRot at
  1152, 1216, 1280 and 1536, Turbo BF16 at 1536, Krea2 Turbo FP8-scaled at
  1152, 1216, 1280, 1408 and 1536 (CFG 1 under `euler_cfg_pp`) and at 1536
  under CFG 4.5 Euler, Chroma1-HD BF16, FP8-mixed and INT8 ConvRot at 1152 to
  1280, Qwen-Image 2512 FP8 at 1152 to 1328, and Kandinsky5 Lite image and
  Boogu FP8 at 1024, and Anima BF16 at 1024 against the Worker's earlier one
  GPU (superseded on 2026-11-10, [Anima](#anima-text-branch-fix)). uly2 on
  Torch Flash was bit-identical in every cell.
- **Krea2 RAW INT8.** cfg2 was exact at every size but no faster than uly2
  below 1536: 0.97x at 1152, 0.98x at 1216, 1.03x at 1280 and 1.08x at 1536.
  Exact is not enough for a row, so row 15 grants FP8 and BF16 only and INT8
  keeps row 12.
- **LongCat.** cfg2 read 1-step NRMS 0.006 to 0.007 at 1152 to 1280, and its
  full-schedule latent differed from the reference (largest absolute
  difference 2.65 to 7.62). That is under the 0.10 one-step floor, but uly2
  read bit-identical on the same cells, so no LongCat cfg2 row covers 1.2 MP
  and up. Row 28 keeps its 2026-09-06 record below 1.2 MP.
- **SAGE on Ulysses.** The route auto took for Krea2 Turbo FP8 (row 11) and
  Chroma FP8-mixed (row 21) above 1.2 MP read 1-step NRMS 0.030 to 0.058 and
  0.057 to 0.078 against one GPU. Both are under the floor, and neither full
  schedule equaled the reference.
- **Rows.** The bit-identical bands that beat uly2 at every measured size
  became automatic rows: 15 for Krea2 FP8 and BF16 from 1.2 to 2.36 MP, 19 for
  Chroma BF16, FP8 and INT8 from 1.2 to 1.64 MP, 68 for Qwen-Image FP8 from
  1.2 to 1.77 MP, and 79 for Boogu FP8 and 47 for Anima BF16 below 1.2 MP.
  Since 2026-11-07, rows 79 and 47, and Chroma's rows 20 and 19, grant only a
  prompt pair whose text rows differ ([equal pairs](#campaign-k-equal-pairs)).
  Row 47 was withdrawn on 2026-11-10: its record was measured against the
  Worker's earlier unfolded one GPU and is superseded
  ([Anima](#anima-text-branch-fix)).
  Each record grants only the precisions that read bit-identical and beat
  uly2 at every measured size in its band. Kandinsky5 Lite image met that bar
  at 1024, but its image and video checkpoints share one family, so it has no
  row.

Not measured: MXFP8 and NVFP4 Krea2 files, Chroma
FP8-scaled and Radiance above 1024, Qwen-Image Edit-2511, equal prompt pairs on Krea2,
which fold onto the slice path, and world 4. Each can still reach a cfg2 row
through a shared family and precision class: MXFP8 and
NVFP4 Krea2 files reach row 15 (in September, RAW NVFP4 cfg2 read 1-step NRMS
0.0113), Chroma FP8-scaled and Radiance reach row 19, an Edit-2511 FP8 file
would reach row 68, and an equal pair took the slice path on row 15.
(Correction, 2026-12-28: equal pairs on Krea2 were measured on 2026-11-24, and since
then a BF16 one takes row 12 and an FP8 one keeps row 15,
[the record](#equal-pairs-krea2-qwen-2026-11-24).)
Kroma BF16 was measured on 2026-10-16 and row 15 excludes it
([Kroma cfg2](#kroma-cfg2)).
Where an equal pair was measured, the slice path stayed under the floor but
did not match one GPU: Chroma BF16 read NRMS 0.034 ([Chroma](#evidence-chroma)),
FLUX.3 Klein Base 0.009 to 0.031
([FLUX.3 Klein Base](#evidence-flux-3-klein-base)), Kroma BF16 0.009 to 0.011,
MOSS-Image SFT with its skip off 0.023 to 0.026
([MOSS-Image SFT](#evidence-moss-image-sft)), and Anima BF16 0.015 to 0.042 and
Boogu FP8 0.014 to 0.025 ([equal pairs](#campaign-k-equal-pairs)).

<a id="campaign-k-equal-pairs"></a>

**Equal prompt pairs on rows 47 and 79, 2026-11-07, dgx-monarch `a76e967`,
ComfyUI `8a98ecf58`, torch 2.15.0+cu132.** Issue #52 asked whether the Anima
and Boogu grants, measured on each template's pair, hold for a pair whose text
rows are equal, which one GPU folds into one batch-2 call where cfg2 makes two
batch-1 calls. `benchmark/run_matrix.py` ran in cluster mode on both Sparks,
one process per cell, with the settings of Campaign K's cells
`a09-anima-1024` (row 47, anima-base-v1.0 BF16, 30 steps, CFG 4) and
`a08-boogu-fp8-1024` (row 79, the fp8_scaled file, 25 steps, CFG 4): 1024
square, seed 42, one repeat, and the reference from batch row 0 of a
same-build dp2 render of batch 2. The first Spark was capped, its SM clock
peaking at 2093 MHz in every cell; the second was uncapped. Each row kept the
template's negative and ran three positives: the template's own (`unequal`),
the negative's text (`eqsame`), and another text that ComfyUI's tokenizers
encode to the negative's rows (`eqdiff`: 31 Qwen3 and 36 T5 rows on Anima, 66
Qwen3-VL rows on Boogu, where the empty negative takes the tokenizer's drop
template). Walls are warm sampler medians without text encoding or decode.

| Row, pair | cfg2 full schedule against one GPU (max abs, NRMS) | cfg2 one step (max abs, NRMS) | One GPU / cfg2 full wall |
|---|---|---|---|
| 47 Anima, `unequal` | Identical | Identical | 22.43 / 12.93 s |
| 47 Anima, `eqsame` | 0.0404, 0.0047 | 0.0662, 0.0150 | 26.87 / 16.35 s |
| 47 Anima, `eqdiff` | 2.4671, 0.0401 | 0.3575, 0.0419 | 22.21 / 13.39 s |
| 79 Boogu FP8, `unequal` | Identical | Identical | 50.37 / 27.38 s |
| 79 Boogu FP8, `eqsame` | 8.7038, 0.2785 | 0.1082, 0.0137 | 61.75 / 34.84 s |
| 79 Boogu FP8, `eqdiff` | 3.7493, 0.0770 | 0.4652, 0.0252 | 50.24 / 27.47 s |

Every equal-pair latent differed from the reference in all but one of its
262144 elements, or in all of them, over the full schedule. The one-step
readings stay under the 0.10 floor, so these are measured results, not
refusals, but they miss the
[cfg2 row bar](DESIGN.md#54-topology--auto-mode), which needs cfg2
bit-identical to one GPU. The template pairs stayed bit-identical on this
build. (The Anima rows were measured against the Worker's earlier unfolded
one GPU, which on 2026-11-10 differed from stock; they are superseded and row
47 was withdrawn: [Anima](#anima-text-branch-fix).) Rows 47 and 79
therefore granted only a pair whose text rows differ:
the sampler node tags the latent when the positive's and the negative's text
tensors differ in rows, and an equal or unread pair takes rows 48 and 78
(uly2). Chroma's rows 20 and 19 take the same scope on its earlier equal-pair
reading (BF16 NRMS 0.034, [Chroma](#evidence-chroma)): its text is a
`CONDRegular`, as Boogu's is, so rows that differ never fold on
one GPU, and an equal pair takes the uly2 fallback below 1.2 MP and rows 21
and 22 above it. Explicit `cfg2` on an equal pair still renders. The records are
`out/review_round_2026-11-07/c10_cfg2/` in the validation tree: one cell file
each, the saved latents, the token counts, both Workers' journals and the
first Spark's clock trace.
At world 4 a batch-1 render on a cfg row refuses class K. An evidence record
has no CFG field, so the Krea2 record covers every CFG other than 1, and CFG 1
under a CFG++ sampler that a DGX Monarch KSampler node names, on the strength
of the two regimes measured. A Sampler Custom graph names no sampler, so at
CFG 1 it keeps Ulysses.

**Addition, 2026-11-24.** By the rule the Krea2 and Qwen-Image record below
sets, an equal pair leaves cfg2 only where the row it falls to reads bytes
equal to one GPU; a reading against row 0 of a same-build dp2 render, the
one-GPU reference, counts. Chroma FP8 from 1.2 to 1.64 MP would fall to row
21's SAGE route, which Campaign K read at one-step NRMS 0.057 to 0.078 against
row 0 of a same-build dp2 render, the one-GPU reference, further than cfg2's
equal pair (0.034 on BF16), so row 19 keeps every FP8 pair, block-scaled and
cast files included. Chroma BF16 still falls to row 22, which read Chroma1-HD
BF16 in exact decoded pixels against a same-build one-GPU render at 1024 and
1536 on 2026-10-02, on a pair of 44 and 44 text rows as well as the shipped
one, with tensor bytes equal in the instrumented 1024 run. Chroma INT8 still
falls to row 22, which Campaign K read bit-identical against row 0 of a
same-build dp2 render, the one-GPU reference. Boogu FP8 still falls to row 78,
read bit-identical on 2026-10-06 against row 0 of a same-build dp2 render, the
one-GPU reference. Below 1.2 MP row 20 sends a BF16, FP8 or INT8 equal pair to
the uly2 fallback as before; on every scoped row an MXFP8, NVFP4 or cast
file's equal pair keeps cfg2.

**Correction, 2026-12-22.** Two limits apply to the addition above. An equal
pair of an MXFP8, NVFP4 or cast file keeps cfg2 only at the sizes the family's
cfg2 rows cover: below 1.64 MP on Chroma, where it takes Ulysses from there up,
and below 1.2 MP on Boogu. And the 0.034 reading of an equal pair on cfg2 is
BF16, so it does not show that FP8 cfg2 reads closer than the SAGE route. Row
19 keeps the FP8 pairs because no route they could take instead reads bytes
equal to one GPU; no Chroma FP8 equal pair has been measured on both routes.
One was read on a third route: on `7e0a3b0` on 2026-12-01 Chroma1-HD FP8-mixed
at 1024 square, CFG 3.5 and one step took the Ulysses fallback below 1.2 MP
(row 99, uly2 on Torch Flash) and read bytes equal to one GPU. Row 19 starts
above that size, so it changes no route.

<a id="equal-pairs-krea2-qwen-2026-11-24"></a>

**Equal prompt pairs on Krea2 and Qwen-Image 2.1, 2026-11-24, dgx-monarch
`c5d9084`.** One step, seed 4242, both Sparks, latents compared by number; no
quantizing attention kernel on either side (pytorch attention on one GPU,
TORCH_FLASH on the Workers). The pack's one-GPU render and stock nodes were
bytes equal in every row. Krea2 RAW BF16 at 1280 square and CFG 3.5, cfg2
against one GPU: a ConditioningZeroOut of the positive (104 rows against 104)
NRMS 0.010426; a real negative of the same 104 rows with its clauses reordered
0.038992, and with its last word changed 0.040491; a real negative of 101 rows
against 104, which the Workers pad, bytes equal. The zeroed positive read
0.015840 at 1024 square and CFG 3.5, 0.010405 at 1280 and CFG 2.0, and
0.013879 at 1024 and CFG 2.0, so the figure does not follow CFG. uly2 against
one GPU was bytes equal for both zeroed forms. Qwen-Image 2.1 BF16 at 1024
square and CFG 4.0 on a forced cfg2: two real negatives of equal rows on the
slice path 0.001711 and 0.001858, the zeroed positive 0.000438; a real negative
of other rows on the dispatch path, and the zeroed empty prompt, bytes equal.
Under `auto`, which takes uly2 for Qwen-Image 2.1, the zeroed positive was
bytes equal to one GPU.
Each entry was then rendered alone on one GPU (CFG 1.0) and the CFG step done
by number: at equal rows the two separate one-GPU calls agree with cfg2 to
about 1e-7 and differ from stock's one batched call by exactly the cfg2 figure;
at unequal rows all three agree. So at equal rows cfg2 equals stock's own
separate calls and differs from stock's batched call, zeros or not. The zeroed
empty prompt (5 rows against 104) agreed with stock's separate calls on one GPU
and differed on cfg2 by 0.0358: that one was cfg2's own pad fault, which 1.5.0
fixes by stamping each conditioning's row count. The rule since this reading:
an equal pair leaves cfg2 only where the row it falls to reads bytes equal to
one GPU. Krea2 BF16 falls to row 12, uly2 on the Init node's Torch Flash
kernel, bytes equal on the pair that day, so row 15 grants BF16 only a pair
whose rows differ. Krea2 FP8 would fall to row 11's SAGE route, which Campaign
K read at one-step NRMS 0.030 to 0.058 against row 0 of a same-build dp2
render, the one-GPU reference, further than cfg2's 0.0104 to 0.040, so row 15
keeps every FP8 pair on cfg2. Qwen-Image FP8 falls
to row 71, uly2 on the Init kernel, bit-identical to one GPU on 2026-10-06, so
row 68 grants an FP8 file only a pair whose rows differ, as rows 19, 20 and 79
already did. Row 71's reading was taken on the base 2512 fp8_e4m3fn file; an
MXFP8 or NVFP4 file reads fp8 to auto as well, but no sharded render of one is
bytes equal (Krea2 NVFP4 uly2 reads 0.025 to 0.034), so on every row that
takes only a differing pair (Chroma's and Boogu's too) such a file keeps every
pair on cfg2. So does a full-precision file the loader casts to fp8, which no
record measured. A render that runs cfg2 on an equal pair now
says so: every render in the log, and a hand-chosen cfg2 also in a browser
notice once per queued prompt; one `auto` kept (Krea2 FP8, an MXFP8 or NVFP4
file, or a cast file) only in the log.

**Correction, 2026-12-22.** That no sharded render of an MXFP8 or NVFP4 file is
bytes equal is too broad. Krea2 RAW NVFP4 on uly2 read NRMS 0.025 to 0.034 at
1008, 1024 and 1040 square (CFG 3.5, euler) on `c5d9084` on 2026-11-24, and
bytes equal to one GPU at 1536 square (CFG 1, euler_cfg_pp, one step, Torch
Flash) on `7e0a3b0` on 2026-12-01, where the reduced amax and scale of all 160
logged layers also equaled one GPU's. The two differ in size, settings and
build, so they do not show the cause. Row 15 still keeps such a file on cfg2,
because an equal pair would fall to row 11, the SAGE route, which the
bytes-equal reading did not use. FLUX.3 Klein's NVFP4 file,
which ships a static input scale, read bytes equal to one GPU on uly2 at 1008,
1024 and 1040 square on 2026-11-24. The Krea2 comparison above sets FP8 on the
SAGE route against cfg2 readings of 0.0104 to 0.040 that are BF16. No Krea2 FP8
equal pair has been measured on both routes, so it does not rank one above the
other; row 15 keeps the FP8 pairs because no route they could take instead
reads bytes equal to one GPU.

<a id="cfg2-uneven-pairs-2026-12-27"></a>

**cfg2 with prompts of different length, 2026-12-27, dgx-monarch `6f90cb91`,
ComfyUI 0.50.0.** Each graph rendered on one GPU and on the pair, 2 steps of `euler`,
latents compared as numbers:

| File and size | Prompts | CFG | Layout | Against one GPU |
|---|---|---:|---|---|
| HunyuanImage 2.1 FP8, 1024 square | A long prompt against a short negative, and against an encoded empty one | 3.5 | `cfg2` and `cfg2+fsdp` | Bytes equal, all four |
| The same | The encoded empty negative, and the template's zeroed one | 3.5 | `auto`, which took `uly2` | Bytes equal, both |
| FLUX.1 dev BF16, 1024 square | A long prompt against a short negative | 4 | `cfg2` | Bytes equal |
| FLUX.2 dev FP8-mixed, 1024 square | The same | 4 | `cfg2` | Bytes equal |
| HunyuanVideo 1.5 FP16, 832x480, 33 frames | The same | 4 | `cfg2` | Bytes equal |
| Krea2 RAW NVFP4, 1024 square | A prompt of 40 rows against a negative of 20 | 3.5 | `cfg2` | Bytes equal |
| The same | Two prompts of 40 and 20 rows against two negatives of the same lengths | 3.5 | `cfg2` | NRMS 0.0395 |
| The same | A prompt of 40 rows for the first 30 percent of the schedule and one of 20 for the rest, against a negative of 20 | 3.5 | `cfg2` | NRMS 0.0440 |

Two prompts of 40 and 20 rows against one negative of 20 refused class P on `cfg2`
([#97](TROUBLESHOOTING.md#97-a-cfg2-render-refuses-saying-the-model-call-does-not-split)),
and the next render rendered. The two rows above zero hold a prompt and a negative of
the same length, which one GPU computes in one call and cfg2 in two, as under
[equal pairs](#equal-pairs-krea2-qwen-2026-11-24). On HunyuanImage 2.1 the zeroed and
the encoded empty negative are two different inputs: their latents lie NRMS 0.436
apart on one GPU, and just as far on the pair.

<a id="dp2-noise-2026-12-27"></a>

**Data parallelism and samplers that add noise, 2026-12-27, dgx-monarch `6f90cb91`,
ComfyUI 0.50.0.** Krea2 Turbo FP8, a batch of two at 1024 square, CFG 1. With
`euler_cfg_pp`, 2 steps, each row on dp2 was bytes equal to the same row rendered alone
on one GPU. With a sampler that adds new noise at each step, 4 steps, dp2 was compared
with the batch of two on one GPU:

| Sampler | Row 0, NRMS | Row 1, NRMS |
|---|---:|---:|
| `euler_ancestral` | 0.157 | 0.164 |
| `dpmpp_2m_sde` | 0.231 | 0.400 |
| LCM Upscale | 0.022 | 0.022 |

The second Spark added the noise that belongs to its row: row 1 lies further, 0.61, 0.76
and 0.09, from the same row rendered on one GPU with the wrong noise that releases
before 1.5.0 gave it
([#159](TROUBLESHOOTING.md#159-a-data-parallel-render-of-an-earlier-seed-gives-another-picture-after-the-update)).
What is left is most likely rounding: one GPU computes the two rows in one call and each
Spark computes its row alone, and new noise at each step can make that small difference
grow. So such a batch on dp2 has the same prompt and noise as on one GPU, but the
pictures can differ. They were compared as numbers only, not looked at. A row rendered
alone on one GPU was not compared with dp2 for these samplers.

<a id="fused-adaln-switch-other-families"></a>

## Fused AdaLN kernel switch in other families (2026-11-07)

The FLUX.3 probe of 2026-10-16 found comfy-kitchen's fused AdaLN taking one
kernel for calls of 1024 kernel rows or fewer and another above
([FLUX.3 Klein](#evidence-flux-3-klein)). Issue #54 asked whether the other
families that call `adaln` or `rms_adaln` on sharded rows meet it. On ComfyUI
`8a98ecf58` those are Flux 1, Flux 2, Chroma, Radiance and HunyuanVideo 1.5
(through `modulated_norm` in `flux/layers.py`), Qwen Image 2.1, Wan 2.1 and LTX
2.3; MOSS-Image and FLUX.3 already fill their calls. Radiance and HunyuanVideo
1.5 did not run, nor did SeedVR, which has no adapter and no shipped template. Each leg rendered a shipped template twice at one step, seed
1031, on dgx-monarch `a76e967`, torch 2.15.0+cu132, both Sparks: Init dp2 at
batch 2, whose batch row 0 is the one-GPU reference, and Init uly2 at batch 1,
both with the automatic gate off and stock residency (Flux 2 with slab
residency, because its 33.0 GiB file does not fit a stock load beside its host
copy). A true one-GPU render (`mode=local`, `gpus_per_host=1`) of Flux 1 at 512
square and LTX 2.3 at 1280x704x121 and 512x512x57 equalled the dp2 row 0 bit for
bit. The first Spark was capped, its SM clock peaking at 2093 MHz; the second
was uncapped. The table compares saved latents.

| Family, template | Size | uly2 against one GPU (max abs, NRMS, elements differing) |
|---|---|---|
| Flux 1, `flux1-t2i` | 1024 square (shipped) | Identical |
| Flux 1 | 512 square | 0.1298, 0.0064, 36260 of 65536 |
| Flux 2, `flux2-t2i` (FP8-mixed) | 1024 square (shipped) | Identical |
| Flux 2 | 512 square | 0.0938, 0.0116, 106517 of 131072 |
| Chroma, `chroma-t2i` (FP8-mixed) | 1024 square (shipped) | Identical |
| Chroma | 512 square | 0.6058, 0.0620, 59833 of 65536 |
| Qwen Image 2.1, `qwen-image21-t2i` (BF16) | 1024 square (shipped) | Identical |
| Qwen Image 2.1 | 512 square | 0.1738, 0.0060, 40275 of 65536 |
| Wan 2.1, `wan-t2v` (14B FP8) | 832x480x81 (shipped) | Identical |
| Wan 2.1 | 512x512x81 | Identical |
| Wan 2.1 | 512x512x5 (1024 rows a rank) | Identical |
| LTX 2.3, `ltx-t2v` (22B distilled FP8) | 1280x704x121 (shipped) | 0.0410, 0.0116, 1193521 of 1802240 |
| LTX 2.3 | 512x512x121 | 0.0430, 0.0125, 370741 of 524288 |
| LTX 2.3 | 512x512x57 (1024 rows a rank) | 0.0488, 0.0137, 190595 of 262144 |

Flux 1, Flux 2, Chroma and Qwen Image 2.1 match one GPU at their shipped size
and miss at 512 square, the switch's pattern: at 512 square a single block's
joint call is 1536 rows on one GPU and 768 on a rank on Flux 2, whose text ComfyUI
pads to 512 rows, 1280 and 640 on Flux 1, whose text it pads to 256, and a little
over 1024 and half of that on Chroma, and Qwen Image 2.1's
prefix-plus-target call crosses the same line. The four text-to-image
templates measured ship at 1024 square, so none is affected; the Qwen Image
2.1 edit templates follow their input's size and did not run. From this release their sharded
blocks fill each fused-norm call to stock's rows
([parity rule](DESIGN.md#53-attention-adapters)); the hardware re-read of the
512-square cells is [below](#fused-norm-fill-reread). The three identical Wan 2.1
rows show nothing, because one step of its sampler returns the starting noise
([one step of `uni_pc`](#uni-pc-one-step), corrected 2026-12-28). LTX 2.3 differs at every size, the
shipped one included, where a rank's call holds 7040 rows, far over the switch,
so the switch does not explain it; an op probe the same day traced it to the
per-head gate projection, with the switch adding a term at 1024 rows a rank,
and from 1.5 both run at stock's rows ([LTX 2.3 T2V](#evidence-ltx-2-3-t2v)). The records are `out/review_round_2026-11-07/c09_adaln/` in the
validation tree.

<a id="fused-norm-fill-reread"></a>

**The re-read with the fill, 2026-11-11.** On dev `4180679` (torch
2.15.0+cu132, ComfyUI `4d64a8bc072b`), with the first Spark capped at max 2100
MHz and reading 2067 to 2099 MHz under load and the second uncapped, 26
renders in 13 cells, eight of them cells of the table above, ran at one step,
seed 1031: uly2 against row 0 of a
same-session dp2 batch-2 render. All 26 ended in success, at a 1-minute load
of 0.3 to 2.2 on the first Spark.

| Family, template | uly2 against one GPU |
|---|---|
| Flux 1, Flux 2 (slab residency), Chroma and Qwen Image 2.1, at 1024 square and at 512 square | Identical, all eight |
| LongCat, `longcat-t2i`, at 1024 square and at 512 square | Identical |
| Radiance, `radiance-t2i` as shipped under `auto`, at 1024 square, and on uly2 at 512 square | Identical; `auto` took uly2 by table row 99, since its prompt pair's text rows are equal |
| Qwen Image 2.1 edit, `qwen-image21-edit-mask-rgba`, at 1024 square with the demo input the pack now places | Identical |

The four 512-square cells that read NRMS 0.0060 to 0.0620 on 2026-11-07 are
bit-identical to one GPU with the fill. Against the uly2 latents saved on
2026-11-07, before the fill, the four 1024-square legs are identical and the
four 512-square legs differ by the figures first read there, so the fill
moved only the cells it was meant to move. Each one-GPU reference of the
eight equals the reference saved on 2026-11-07 on ComfyUI `8a98ecf58`. The
records are `out/review_round_2026-11-07/final_v045/r2_adaln/` in the
validation tree.

Wan has a switch of its own, which counts the numbers of a stream and not its rows
([Wan 2.2 TI2V 5B](#wan-size-switch-2026-12-27)).

**Addition, 2026-12-28.** HunyuanImage 2.1 and HunyuanVideo 1.5, which run the same
blocks as Flux, and Kandinsky 5, whose visual block calls the fused norm from ComfyUI
0.50.0 on, now fill these calls to one GPU's rows too. Without the fill, on
comfy-kitchen 0.2.45, uly2 read bit-identical to one GPU on 2026-12-28: HunyuanImage 2.1
at 1024 square, HunyuanVideo 1.5 at 512x320 and 5 frames, Kandinsky 5 at 704 square, 2
steps each. That is expected: from 0.2.42 on, comfy-kitchen takes one kernel for every
row count at a width of 512 or more on a GB10 (read from its machine code). The switch
above is that of 0.2.41 and older, which ComfyUI 0.46.0 and older pin.

**Addition, 2026-12-30.** With the fill (dev `3aea2a9b`, the same comfy-kitchen) the same
three renders were bytes equal to one GPU again, so the fill does no harm there. They do
not show that it corrects anything, and no render has measured the Hunyuan models on
ComfyUI 0.45.0 or 0.46.0.

## INT8 GEMM kernel comparison (2026-10-28 and 29)

The INT8 ConvRot checkpoints run their linears through comfy-kitchen's
`cutlass_int8_dequant` kernel. kan11's
[gb10-comfyui-tuning](https://github.com/kanthai/gb10-comfyui-tuning/tree/d68916bf06c7ab01e0c557c67c64a1a06eb0ceef)
replaces that one call with a Triton GEMM tuned for GB10, with the row and
column scales and the bias in its epilogue (comfy-kitchen#280 carries the same
proposal upstream). This leg measured that kernel on the pair as the basis for
the v1.5 option in #93: exactness first, then speed.

**Kernel equality.** 156 synthetic cases over 13 shapes (MiniMax H3 at 29184
rows per rank, Krea2 and Qwen stills, odd rows such as 127, 129, 1095 and 2049),
three output dtypes, with and without a bias, per-channel and per-tensor weight
scales: every case `torch.equal` against the CUTLASS result. The kernel leaves
on CUTLASS the fused-residual calls, rows under 128 and every call with K not a
multiple of 16 or a strided input. Upstream found CUTLASS declining the last
two; on comfy-kitchen 0.2.40 it takes them itself (the 2026-10-29 check below),
so they keep the stock route either way.

**Renders.** The sweep harness ran the INT8 ConvRot checkpoints of fifteen
templates twice on the same build (v1.4.0, ComfyUI 0.43.0, comfy-kitchen
0.2.40, torch 2.12.0, NCCL 2.32.3): once stock, once with the kernel installed
in every process (driver and actors) through the venv and switched on by its
mode file; the actors took it, as their journals and the sibling's fresh Triton
cache showed. Layouts: one GPU, uly2 and, where the template has a CFG, cfg2.
Legs: cold, warm and the one-step probe. Every output of the two passes was
compared file by file, in counter order per file type (an audio file saved
first shifts ComfyUI's frame counter by one), decoded pixels for PNG frames and
decoded samples for audio:

- 1530 of 1530 saved frames pixel-identical, in 24 of the 28 cells: every still,
  and every video frame of the MiniMax H3 guide and LTX 2.5, on one GPU and on
  uly2. The other four cells are the two mp4 templates, MiniMax H3 image to video
  and Wan Animate 2, whose save node the harness cannot rename. Their files were
  paired by counter as well: 12 of 12 pairs frame for frame identical.
- Audio: 19 of 24 tracks sample-identical. The five that differ are MiniMax H3
  tracks, in legs whose frames are identical.
  - Of the 12 FLAC tracks, nine are identical, and three H3 guide tracks differ by
    at most 1e-3 of full scale, in different legs each time.
  - Of the 12 AAC tracks in the mp4 pairs, ten are identical. Two of H3 image to
    video differ by 0.0271 (the probe on one GPU) and 0.0552 of full scale (the
    cold leg on uly2).
  - AAC can make a small difference that large. On 2026-12-29 the FLAC pairs of
    this run were encoded on the CPU as the video save node does it, at 128 kbit/s:
    pairs that differ by 2.4e-4, 5.5e-4 and 9.8e-4 differed by 0.187, 0.040 and
    0.032 afterwards, and identical pairs stayed identical. The two mp4 pairs were
    saved as AAC only, so how far their tracks differed before it is not known.
  - The cause is not shown. The audio decode is the likely source, but this
    comparison saved no audio latents, and audio is its own output beside the
    frames, so identical frames do not rule out a kernel difference in the audio
    stream. On 2026-11-04 identical H3 audio latents decoded to FLAC tracks that
    differed by up to 1.4e-3 of full scale
    ([MiniMax H3 context windows](#minimax-h3-context-windows)), which fits that
    reading without proving it for this run.
- Harness verdicts matched between the passes (PASS, or CHECK where a family's
  single-GPU INT8 reference is refused under the checkpoint pin and the uly2 cell
  has nothing to compare against: FLUX.3 Klein, MOSS-Image, Kromoss).

**Coverage.** 15 of the 17 INT8 ConvRot files on the rig. Not run: the unpruned
H3 fl2va file and the H3 ref2va file, which share the pruned H3 file's GEMM
shapes. The block-scaled files (MXFP8, NVFP4) are not INT8 and were not part
of the comparison.

**Speed.** The warm legs in docs/BENCHMARKS.md ("INT8 GEMM: CUTLASS against the
Triton kernel"): 16 to 25 percent faster on MiniMax H3 and Wan Animate 2, 5 to
9 percent on LTX 2.5, 4 to 14 percent on Ideogram4 and Chroma on one GPU and
`cfg2` and nothing on `uly2`, at most 2 percent on Qwen Image 2.1, and no change on
Krea2, FLUX.3 Klein, MOSS-Image and the small turbo stills. The harness times at 2 s granularity. A first stock pass had read
Krea2 on one GPU at 86 s against 94 s under the kernel; the stock re-render
read 94 s, so that was run-to-run variance, not the kernel. At the GEMM level
the kernel ran at 0.92 to 1.20 times CUTLASS at 1024 rows, the only point the
BENCHMARKS table lists below 4096: 8 percent slower at worst, on the Ideogram4
qkv linear, and 20 percent faster at best, on the H3 mlp-out linear. From 4096
rows up it is at or above CUTLASS in every reading but three: Ideogram4 adaln at
8192 rows (0.96), Chroma attn-out at 6144 (0.98) and Ideogram4 attn-out at 12288
(0.998). From 6144 rows up CUTLASS falls to 40 to 46 percent of its peak on the
H3 mlp-in linear and to 49 to 70 percent on the four other wide ones (Krea2 and
Qwen Image 2.1 mlp-in, Ideogram4 qkv, Chroma linear1), while the Triton kernel holds
165 to 186 TOPS there; on the 3072 x 3072 linears the two stay within 5 percent from 8192
rows up. The
small-M losses sit on calls that are a small share of a render, and one measured
render read slower, Kromoss on `uly2` at 42.0 s against 40.0 s, one step of the
harness's 2 s clock, so no M threshold or family gate is needed for speed. The head ran its 2100 MHz clock cap throughout; the kernel's upstream notes
report the same 18 percent H3 gain uncapped.

**What this does not cover.** The kernel ran as a process-wide patch, not yet
as a Monarch option; the option's wiring, its gate and its documentation are
#93 item 1. torch.compile paths were not exercised (compile_dit off). The
MXFP8 and NVFP4 single-GPU references rendered in the same stock pass as a load
test of their recast files and are not part of the kernel comparison.

**The option's GPU check (2026-10-29).** With the kernel vendored as
`src/dgx_monarch/kernels/int8_gemm_triton.py`,
`tests/test_int8_gemm_triton_equality.py` ran 240 cases over 20 shapes on the
head against its own CUTLASS kernel (comfy-kitchen 0.2.40, torch 2.12.0,
Triton 3.7.0, GPU idle, the 2100 MHz cap on): the 13 shapes above, M at
exactly 128, H3's odd 29221 rows per rank, the Ideogram4 adaln and qkv and
Chroma linear1 linears, and two shapes for the kernel's masked tiers, each in
three output dtypes, with and without a bias, per-channel and per-tensor
weight scales. All 240 were `torch.equal` called directly, and all 240 through
the proxy a render calls, which ran the Triton kernel on the 228 cases at 128
rows or more and left the 12 at 127 rows on CUTLASS. The same run's decline
check found comfy-kitchen 0.2.40's CUTLASS taking K = 1000 and a strided
activation itself; the proxy handed both calls to CUTLASS unchanged, and the
Triton kernel ran on neither. The option's wiring (the
knob, the install points in the driver and the actors, and the fallbacks) had
CPU tests only at that point; the smoke below ran it on hardware.

**The option's install points on hardware (2026-10-29).** With the merged
option (dev `7404677`) verified-installed on both Workers, one short render of
the H3 guide graph (pruned INT8 ConvRot DiT, NVFP4 AWQ text encoder, 29 frames,
4 steps, a fresh seed each time) ran per process kind, and the `INT8 GEMM:`
mode line was read from the driver log and both Worker journals:

- a local actor on the head, everything at the default: 102.1 s; driver and
  actor logged `Triton kernel on ... (int8_gemm=triton, from the default)`;
- uly2 on the pair at the default: 108.1 s; all three processes Triton on;
- uly2 with `DGXM_INT8_GEMM=cutlass` on the driver: 78.1 s; the driver logged
  `stock comfy-kitchen 0.2.40 CUTLASS kernel (int8_gemm=cutlass, from
  DGXM_INT8_GEMM)`, both actors Triton on;
- uly2 with `int8_gemm = "cutlass"` under `[worker_args]`: 138.1 s; the driver
  Triton on; on each Worker the root actor logged Triton on at service start
  and its GPUWorker then logged stock CUTLASS `from [worker_args]`, the
  in-place switch.

No fallback WARNING in any process. Every render ran on stock residency with
the identity gate INCONCLUSIVE (nothing to gate: no LoRA stack and slab
residency not engaged) and the artifact's accuracy waiver stamp, as the
kernel comparison's renders did. The cluster file was restored byte for byte
afterwards. One attempt is not counted: a local-layout render asked for 15 s
after the previous driver exited, while the head's MemAvailable was still
60.6 GiB, and the loader footprint preflight refused the DiT with its typed
class C message; the leg reran on uly2 after a memory wait. The walls are
whole renders of a 29-frame, 4-step cell and compare with nothing above.

**comfy-kitchen 0.2.41 (2026-11-05).** ComfyUI master moved its pin to
comfy-kitchen 0.2.41. The release adds a memmove kernel, a ray hit test on
meshes, window attention and a fused RMS-RoPE kernel, and rewrites the NVFP4
and MXFP8 quantizers; it changes no INT8 or W4A8 source file. In the aarch64
wheels every sm_120 kernel the two releases share is byte-identical, the INT8,
W4A8 and ConvRot kernels among them, and so is the host code that launches the
CUTLASS INT8 GEMM. The host code that launches the INT8 quantizers and the W4A8
kernels differs only in the addresses of static data, which moved because the
library grew. `cutlass_int8_dequant`, the call the kernel takes over, keeps its
name, its arguments and its callers.

`tests/test_int8_gemm_triton_equality.py` then ran on the head with the 0.2.41
wheel on the import path ahead of the venv's 0.2.40 (torch 2.12.0+cu132, CUDA
13.2, Triton 3.7.0, GPU idle). The head ran its 2100 MHz clock cap, applied
once that morning with its service off, and the SM clock peaked at 2093 MHz.
All 240 cases over the same 20 shapes were `torch.equal` called directly and
through the proxy. The proxy ran the Triton kernel on the 228 cases at 128 rows
or more and left the 12 at 127 rows on CUTLASS, and the decline check passed. A control
run on 0.2.40 that morning gave the same result case for case. 0.2.41 joined
the validated set on this check.

The render sweep above was not rerun on 0.2.41. It compared stock against the
kernel on one build, so its identical frames rest on two facts: the kernel
matches that build's CUTLASS, which the check above proves for 0.2.41, and
nothing else differs between the two passes. The second still holds, because
the quantizers that feed the GEMM, the CUTLASS kernel and the Python that
calls them are the same code in both releases. What 0.2.41 does change, such
as the NVFP4 quantizers, runs the same in a stock and a kernel pass.

**comfy-kitchen 0.2.45 (2026-12-26).** ComfyUI 0.50.0 pins it. For all 12 stock
kernels that the Triton kernel stands in for, 0.2.44 has other code than 0.2.41,
and 0.2.45 has that of 0.2.44. So the check and a render comparison both ran, with
torch 2.15.0 and Triton 3.9.0, the first Spark under its 2100 MHz clock cap.
On dev `7c0b56ef`, `tests/test_int8_gemm_triton_equality.py` matched 240 of 240
cases over the same 20 shapes, 228 of them on the Triton kernel. Then the layer
shapes of the INT8 files on the test machines that a render gives to the kernel,
72 of them at three row counts, matched in 2,592 of 2,592
cases. The renders ran on a build with the two versions added and the correction
for weights in the slab, stock against the kernel: 10 templates on one GPU, 17 on
the pair, Ideogram 4 also on cfg2, and MiniMax H3 at its 20 steps on the pair.
MiniMax H3 and Wan Animate 2 took 2 steps in the others. Krea 2 lay in the slab,
so its linears ran the stock kernel in both passes; its layer shapes are among the
2,592 cases. Every latent, sound included, and every frame was equal. Sampling
the 20 steps of MiniMax H3 took 453.6 and 452.8 s with the kernel and 452.4 and
454.4 s without it, two runs each, without loading, on the slower machine. So the
kernel brings this model no gain on 0.2.45. On 0.2.40 it did.

**comfy-kitchen 0.2.44 (2026-12-26).** ComfyUI 0.49 pins it. The same check
matched 240 of 240 cases on it, and the same layer shapes 2,592 of
2,592. No whole render ran on 0.2.44. Its 12 stock kernels, the kernels
that quantize for them and the Python functions that call them are those of
0.2.45, so it rests on the renders above.

## FP8 compute paths

**Status: the 17 core cells ran on 2026-10-31 and the other 32 cells of the
49-cell matrix on 2026-11-03.** The core cells ran on dev 7b5b59e, deployed
to both Workers, with ComfyUI 0.43.0 and torch 2.12.0+cu132. The head ran its
2100 MHz cap and the sibling ran uncapped. ComfyUI's FP8 matmul path,
`fp8_ops`, rendered plain FP8 as noise, in the actors and in the driver
alike. The one FP8 route that sampled faster than BF16 inside the 0.10 floor
was the Krea2 Turbo fp8_scaled file. The other cells
([below](#fp8-compute-paths-the-other-cells-2026-11-03)) found one plain FP8
file that `fp8_ops` does not turn to noise, HunyuanImage 2.1, and an
Ideogram4 kitchen pair past the floor against its BF16 pair.

ComfyUI 0.43.0 picks a model's operations class when it builds the model
([MODELS](MODELS.md#fp8-compute-paths)): a checkpoint with comfy-kitchen
metadata takes `mixed_precision_ops` whatever the flags say, and a plain FP8
file takes `fp8_ops` (`torch._scaled_mm`) only under `--fast fp8_matrix_mult`
or the loader's `fp8_e4m3fn_fast`, and `manual_cast` (dequantized to BF16)
otherwise. The actors start ComfyUI without its argument list, so the flag
reaches only the driver's own loads, and `fp8_matrix_mult` is the actors'
switch. On 2026-10-31 `tools/fp8_paths.py` read every candidate below from its
header on the head and confirmed its path, and its rule check passed against
the ComfyUI 0.43.0 checkout (426f5eea5). One of the candidates is no FP8
compute file at all: the Wan 2.1 T2V 14B fp8_scaled file marks all 406 of its
layers `full_precision_matrix_mult`, so it computes in BF16 under every
setting. The Krea2 fp8_scaled files mark 96 of their 256 layers so and compute the
other 160 in FP8.
Qwen-Image 2512, HunyuanImage 2.1 and Wan 2.1 T2V 14B have no BF16 file on
the head; their cells compare against the same file without the feature, and
the Krea2 BF16 cells give the FP8 paths a BF16 reference on the same weights.

**Method.** Each cell started one driver through the maintained launcher,
whose profile passes `--disable-pinned-memory --disable-async-offload
--reserve-vram 2 --bf16-vae --bf16-text-enc --dont-upcast-attention`. The
three cells that name the flag added `--fast fp8_matrix_mult` after `--`, and
no cell passed `--bf16-unet`, which upcasts FP8 at load. The harness read each
driver's argument list back from the running process, and all 17 matched
their cells. Each cell set `fp8_matrix_mult` in the cluster file for its
session and restored the file afterwards. A setting of "none" below means the
key unset (`auto`), the loader's default weight dtype and no flag. The
one-GPU cells ran a local actor on the head beside the driver, the uly2 cells
ran one rank on each Spark, and the stock cells ran a stock graph in the
ComfyUI process with no actor. `auto_gate`, `slab_weights`, `comfy_managed`
and `compile_dit` were off, so every actor loaded on stock residency. Each
cell rendered its template once cut to one step and once in full, at seed
1031: Qwen-Image 2512 at 20 steps, Krea2 Turbo and Wan 2.1 at their
templates' steps, Wan at 33 frames. Fidelity is the one-step latent NRMS (rms
of the difference over the reference's standard deviation, the 0.10 floor of
`benchmark/gates.py`) and the pixel NRMS of the full render (rms of the
difference over the reference's rms), against the same file and layout
without the feature and against the BF16 control where one exists.
"Identical" means every element equal. Sampling is the actor's own sample
time for the full render. Wall is the harness's time for the full render,
which it polls every 5 s; the stock cells have no actor, so they report wall
only. 1 Hz samplers recorded MemAvailable and each GPU process on both hosts,
under an 8 GiB watchdog that never fired. The `FP8 compute:` lines of the
driver log and both Worker journals named the class each build picked. The
head's SM clock read 2093 MHz at the start of every leg.

**Results (2026-10-31).**

| Cell | File | Setting | Layout | Class logged | Sampling, s | Wall, s | One-step NRMS | Pixel NRMS | Lowest MemAvailable, GiB, head / sibling | Actor GPU peak, GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| qA_1_unset | Qwen-Image 2512 FP8 | none | one GPU | `manual_cast` | 105.9 | 110 | reference | reference | 63.8 / 114.2 | 20.3 |
| qA_1_on | Qwen-Image 2512 FP8 | `fp8_matrix_mult = "on"` | one GPU | `fp8_ops` | 80.8 | 85 | 6.90 against qA_1_unset | 1.89 | 63.2 / 114.4 | 20.1 |
| qA_u2_unset | Qwen-Image 2512 FP8 | none | uly2 | `manual_cast` on both Workers | 80.4 | 85 | reference | reference | 62.3 / 82.5 | 21.6 each |
| qA_u2_on | Qwen-Image 2512 FP8 | `fp8_matrix_mult = "on"` | uly2 | `fp8_ops` on both Workers | 55.9 | 60 | 6.90 against qA_u2_unset | 1.89 | 62.5 / 76.4 | 21.6 each |
| qA_1_ldfast_off | Qwen-Image 2512 FP8 | loader `fp8_e4m3fn_fast`, `fp8_matrix_mult = "off"` | one GPU | `manual_cast` | 108.9 | 110 | identical to qA_1_unset | identical | 62.5 / 114.2 | 20.3 |
| qA_u2_drvfast | Qwen-Image 2512 FP8 | driver `--fast fp8_matrix_mult` | uly2 | `manual_cast` on both Workers | 79.9 | 85 | identical to qA_u2_unset | identical | 62.7 / 82.8 | 21.6 each |
| kB_1_bf16 | Krea2 Turbo BF16 | none | one GPU | `disable_weight_init` | 72.9 | 75 | reference | reference | 52.7 / 114.4 | 25.7 |
| kB_1_cast | Krea2 Turbo BF16 | loader `fp8_e4m3fn` | one GPU | `manual_cast` | 75.9 | 80 | 0.055 against kB_1_bf16 | 0.32 | 69.1 / 114.4 | 13.9 |
| kB_1_castfast | Krea2 Turbo BF16 | loader `fp8_e4m3fn_fast` | one GPU | `fp8_ops` | 59.8 | 65 | 0.206 against kB_1_cast, 0.191 against kB_1_bf16 | 0.41, 0.42 | 65.4 / 114.4 | 13.8 |
| kC_1_unset | Krea2 Turbo fp8_scaled | none | one GPU | `mixed_precision_ops` | 65.2 | 70 | 0.068 against kB_1_bf16 | 0.40 | 76.1 / 114.4 | 14.1 |
| kC_1_on | Krea2 Turbo fp8_scaled | `fp8_matrix_mult = "on"` | one GPU | `mixed_precision_ops` | 63.1 | 65 | identical to kC_1_unset; 0.068 against kB_1_bf16 | identical; 0.40 | 77.6 / 114.4 | 14.1 |
| wC_1_unset | Wan 2.1 T2V 14B fp8_scaled, 33 frames | none | one GPU | `mixed_precision_ops` | 301.6 | 310 | reference | reference | 77.7 / 114.4 | 16.9 |
| wC_1_on | Wan 2.1 T2V 14B fp8_scaled, 33 frames | `fp8_matrix_mult = "on"` | one GPU | `mixed_precision_ops` | 304.7 | 315 | identical to wC_1_unset | identical | 79.5 / 114.4 | 16.9 |
| qD_plain | Qwen-Image 2512 FP8, stock graph | none | the driver | `manual_cast` | no actor | 110 | reference | reference | 79.9 / 114.4 | no actor |
| qD_fast | Qwen-Image 2512 FP8, stock graph | `--fast fp8_matrix_mult` | the driver | `fp8_ops` | no actor | 85 | 6.90 against qD_plain | 1.89 | 79.9 / 114.4 | no actor |
| kD_bf16 | Krea2 Turbo BF16, stock graph | none | the driver | `disable_weight_init` | no actor | 75 | reference | reference | 75.0 / 114.4 | no actor |
| kD_bf16_fast | Krea2 Turbo BF16, stock graph | `--fast fp8_matrix_mult` | the driver | `fp8_ops`, its linears on the cast path | no actor | 75 | identical to kD_bf16 | identical | 75.3 / 114.4 | no actor |

What the core shows:

- Plain FP8 on `fp8_ops` renders noise on this GPU and build. Qwen-Image 2512
  sampled 24 percent faster than on the dequantizing path on one GPU and 30
  percent faster on uly2, but its one-step NRMS was 6.90 and its pixel NRMS
  1.89. The figures are the same in the actors on one GPU, in the actors on
  uly2 and in the driver under `--fast fp8_matrix_mult`. The maintainer
  checked the saved images by eye: each `fp8_ops` render is a full-frame
  speckle field where the reference shows the prompt's street scene. The knob
  is not the cause, since the driver's own stock path renders the same noise.
- A BF16 file cast to FP8 at load stays inside the floor only on the
  dequantizing path. `fp8_e4m3fn` read 0.055 against BF16 and cut the actor's
  GPU peak from 25.7 to 13.9 GiB, but sampled 4 percent slower.
  `fp8_e4m3fn_fast` sampled 18 percent faster and rendered a plausible image,
  but read 0.191 against BF16 and 0.206 against the cast, past the floor.
- The Krea2 Turbo fp8_scaled file sampled 11 percent faster than BF16, 65.2 s
  against 72.9 s, at 0.068 against BF16, inside the floor, with a 14.1 GiB
  actor peak. Its comfy-kitchen metadata sends 160 of its 256 quantized
  layers to comfy-kitchen's kernels and marks the other 96 full precision.
- The switches behave as built. `off` turned the loader's `fp8_e4m3fn_fast`
  back into the dequantizing path with identical output. The driver flag left
  the uly2 actors' output identical. `on` changed neither kitchen file, and
  their sampling times moved by 2.1 s and 3.1 s. On the BF16 file the driver
  flag picked `fp8_ops`, but its linears kept the cast path, with identical
  output and the same wall.
- Full-render pixel NRMS against BF16 was 0.32 to 0.42 for every FP8 route on
  Krea2 Turbo, the fp8_scaled file included. The floor applies to the one-step
  figure.
- The head's lowest MemAvailable was 52.7 to 79.9 GiB, lowest in the BF16
  Krea2 cell. The sibling moved only in the uly2 cells, to 76.4 to 82.8 GiB.

<a id="fp8-compute-paths-the-other-cells-2026-11-03"></a>

**The other cells (2026-11-03).** The core had decided the knob, and the
other 32 cells of the matrix then ran on dev `4b71822`, deployed to both
Workers, with ComfyUI `8a98ecf58` (v0.44.0 code) and torch 2.12.0+cu132, by
the same harness and method; the head's cap was applied once with its unit
off and its SM clock was not sampled under load, and the sibling ran
uncapped. Seven core cells ran again first in the same session, so every
compare below is between cells of that session. The references reproduced
every 2026-10-31 NRMS figure, and their sampling times moved by -1.1 to
+14.2 s.

| Cell | File | Setting | Layout | Class logged | Sampling, s | Wall, s | One-step NRMS | Pixel NRMS | Lowest MemAvailable, GiB, head / sibling | Actor GPU peak, GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| qA_1_unset (run again) | Qwen-Image 2512 FP8 | none | one GPU | `manual_cast` | 111.4 | 115 | reference | reference | 74.0 / 115.1 | 20.3 |
| qA_1_on (run again) | Qwen-Image 2512 FP8 | `fp8_matrix_mult = "on"` | one GPU | `fp8_ops` | 81.1 | 85 | 6.90 against qA_1_unset | 1.89 | 75.1 / 115.1 | 20.1 |
| kB_1_bf16 (run again) | Krea2 Turbo BF16 | none | one GPU | `disable_weight_init` | 74.2 | 80 | reference | reference | 59.3 / 115.1 | 25.7 |
| kC_1_unset (run again) | Krea2 Turbo fp8_scaled | none | one GPU | `mixed_precision_ops` | 64.1 | 70 | 0.068 against kB_1_bf16 | 0.40 | 79.4 / 115.1 | 14.1 |
| wC_1_unset (run again) | Wan 2.1 T2V 14B fp8_scaled, 33 frames | none | one GPU | `mixed_precision_ops` | 315.8 | 325 | reference | reference | 70.8 / 113.6 | 16.9 |
| qD_plain (run again) | Qwen-Image 2512 FP8, stock graph | none | the driver | `manual_cast` | no actor | 110 | reference | reference | 77.6 / 114.9 | no actor |
| qD_fast (run again) | Qwen-Image 2512 FP8, stock graph | driver `--fast fp8_matrix_mult` | the driver | `fp8_ops` | no actor | 85 | 6.90 against qD_plain | 1.89 | 79.4 / 115.1 | no actor |
| qA_c2_unset | Qwen-Image 2512 FP8 | none | cfg2 | `manual_cast` on both Workers | 53.0 | 55 | reference | reference | 63.1 / 77.4 | 21.4 each |
| qA_c2_on | Qwen-Image 2512 FP8 | `fp8_matrix_mult = "on"` | cfg2 | `fp8_ops` on both Workers | 40.4 | 45 | 6.90 against qA_c2_unset | 1.89 | 70.3 / 82.3 | 21.4 each |
| qA_1_ldfast | Qwen-Image 2512 FP8 | loader `fp8_e4m3fn_fast` | one GPU | `fp8_ops` | 80.7 | 85 | identical to qA_1_on | identical to qA_1_on | 73.2 / 115.0 | 20.1 |
| hA_1_unset | HunyuanImage 2.1 FP8 | none | one GPU | `manual_cast` | 76.6 | 80 | reference | reference | 72.0 / 115.0 | 17.8 |
| hA_1_on | HunyuanImage 2.1 FP8 | `fp8_matrix_mult = "on"` | one GPU | `fp8_ops` | 51.4 | 55 | 0.057 against hA_1_unset | 0.21 | 67.2 / 115.0 | 17.9 |
| hA_u2_unset | HunyuanImage 2.1 FP8 | none | uly2 | `manual_cast` on both Workers | 51.9 | 55 | reference | reference | 64.2 / 83.1 | 19.3 each |
| hA_u2_on | HunyuanImage 2.1 FP8 | `fp8_matrix_mult = "on"` | uly2 | `fp8_ops` on both Workers | 36.6 | 40 | 0.057 against hA_u2_unset | 0.21 | 63.8 / 86.0 | 19.3 each |
| hA_c2_unset | HunyuanImage 2.1 FP8 | none | cfg2 | `manual_cast` on both Workers | 40.1 | 45 | reference | reference | 65.2 / 87.4 | 18.7 / 18.9 |
| hA_c2_on | HunyuanImage 2.1 FP8 | `fp8_matrix_mult = "on"` | cfg2 | `fp8_ops` on both Workers | 25.9 | 30 | 0.058 against hA_c2_unset | 0.20 | 65.2 / 87.3 | 18.6 each |
| kB_1_bf16_on | Krea2 Turbo BF16 | `fp8_matrix_mult = "on"` | one GPU | `fp8_ops` | 72.6 | 75 | identical to kB_1_bf16 | identical to kB_1_bf16 | 53.5 / 115.0 | 25.7 |
| kB_u2_bf16 | Krea2 Turbo BF16 | none | uly2 | `disable_weight_init` on both Workers | 44.5 | 50 | reference | reference | 54.5 / 72.2 | 27.4 each |
| kB_u2_cast | Krea2 Turbo BF16 | loader `fp8_e4m3fn` | uly2 | `manual_cast` on both Workers | 47.0 | 50 | 0.055 against kB_u2_bf16 | 0.32 | 70.3 / 79.2 | 15.1 each |
| kB_u2_castfast | Krea2 Turbo BF16 | loader `fp8_e4m3fn_fast` | uly2 | `fp8_ops` on both Workers | 36.6 | 40 | 0.206 against kB_u2_cast; 0.191 against kB_u2_bf16 | 0.41; 0.42 | 69.1 / 84.5 | 15.5 each |
| kB_c2_bf16 | Krea2 Turbo BF16 | none | cfg2 | `disable_weight_init` on both Workers | 36.5 | 40 | reference | reference | 52.3 / 68.3 | 27.1 each |
| kB_c2_cast | Krea2 Turbo BF16 | loader `fp8_e4m3fn` | cfg2 | `manual_cast` on both Workers | 38.0 | 40 | 0.055 against kB_c2_bf16 | 0.32 | 64.9 / 78.3 | 15.0 / 27.1 |
| kB_c2_castfast | Krea2 Turbo BF16 | loader `fp8_e4m3fn_fast` | cfg2 | `fp8_ops` on both Workers | 29.6 | 35 | 0.206 against kB_c2_cast; 0.191 against kB_c2_bf16 | 0.41; 0.42 | 67.3 / 81.2 | 15.2 each |
| kC_1_ldfast | Krea2 Turbo fp8_scaled | loader `fp8_e4m3fn_fast` | one GPU | `mixed_precision_ops` | 63.4 | 65 | 0.063 against kC_1_unset; 0.063 against kB_1_bf16 | 0.36; 0.33 | 76.6 / 114.9 | 14.1 |
| kC_u2_unset | Krea2 Turbo fp8_scaled | none | uly2 | `mixed_precision_ops` on both Workers | 39.2 | 45 | 0.068 against kB_u2_bf16 | 0.40 | 73.6 / 90.6 | 16.0 each |
| kC_u2_on | Krea2 Turbo fp8_scaled | `fp8_matrix_mult = "on"` | uly2 | `mixed_precision_ops` on both Workers | 39.5 | 45 | identical to kC_u2_unset; 0.068 against kB_u2_bf16 | identical to kC_u2_unset; 0.40 | 73.6 / 90.4 | 16.0 each |
| kC_c2_unset | Krea2 Turbo fp8_scaled | none | cfg2 | `mixed_precision_ops` on both Workers | 31.9 | 35 | 0.068 against kB_c2_bf16 | 0.40 | 75.2 / 90.8 | 15.6 each |
| kC_c2_on | Krea2 Turbo fp8_scaled | `fp8_matrix_mult = "on"` | cfg2 | `mixed_precision_ops` on both Workers | 31.7 | 35 | identical to kC_c2_unset; 0.068 against kB_c2_bf16 | identical to kC_c2_unset; 0.40 | 74.5 / 90.3 | 15.6 each |
| cC_1_bf16 | Chroma1-HD BF16 | none | one GPU | `disable_weight_init` | 60.5 | 65 | reference | reference | 74.1 / 91.6 | 17.5 |
| cC_1_unset | Chroma1-HD fp8mixed | none | one GPU | `mixed_precision_ops` | 44.4 | 45 | 0.064 against cC_1_bf16 | 0.11 | 87.2 / 115.0 | 9.5 |
| cC_1_on | Chroma1-HD fp8mixed | `fp8_matrix_mult = "on"` | one GPU | `mixed_precision_ops` | 44.5 | 50 | identical to cC_1_unset; 0.064 against cC_1_bf16 | identical to cC_1_unset; 0.11 | 87.5 / 114.9 | 9.5 |
| cC_1_ldfast | Chroma1-HD fp8mixed | loader `fp8_e4m3fn_fast` | one GPU | `mixed_precision_ops` | 44.4 | 50 | 0.077 against cC_1_unset; 0.080 against cC_1_bf16 | 0.11; 0.14 | 88.1 / 114.9 | 9.5 |
| iC_1_bf16 | Ideogram4 BF16 pair | none | one GPU | `disable_weight_init` on both models | 53.3 | 55 | reference | reference | 51.9 / 114.9 | 35.8 |
| iC_1_unset | Ideogram4 fp8_scaled pair | none | one GPU | `mixed_precision_ops` on both models | 34.9 | 40 | 0.161 against iC_1_bf16 | 0.31 | 79.1 / 114.9 | 18.5 |
| iC_1_on | Ideogram4 fp8_scaled pair | `fp8_matrix_mult = "on"` | one GPU | `mixed_precision_ops` on both models | 35.0 | 40 | identical to iC_1_unset; 0.161 against iC_1_bf16 | identical to iC_1_unset; 0.31 | 74.1 / 115.0 | 18.5 |
| iC_1_ldfast | Ideogram4 fp8_scaled pair | loader `fp8_e4m3fn_fast` | one GPU | `mixed_precision_ops` on both models | 35.0 | 40 | 0.122 against iC_1_unset; 0.178 against iC_1_bf16 | 0.26; 0.27 | 79.0 / 114.9 | 18.5 |
| wC_1_ldfast | Wan 2.1 T2V 14B fp8_scaled, 33 frames | loader `fp8_e4m3fn_fast` | one GPU | `mixed_precision_ops` | 294.9 | 305 | identical to wC_1_unset | 0.41 | 77.0 / 114.9 | 16.9 |
| qD_ldfast | Qwen-Image 2512 FP8, stock graph | loader `fp8_e4m3fn_fast` | the driver | `fp8_ops` | no actor | 85 | 6.90 against qD_plain | 1.89 | 79.7 / 115.0 | no actor |
| qD_both | Qwen-Image 2512 FP8, stock graph | loader `fp8_e4m3fn_fast`, driver `--fast fp8_matrix_mult` | the driver | `fp8_ops` | no actor | 85 | identical to qD_fast | identical to qD_fast | 79.3 / 114.8 | no actor |

What the 2026-11-03 cells show:

- Qwen-Image 2512 on `fp8_ops` renders the same noise on cfg2, 6.90 against
  its dequantizing path, and the loader's `fp8_e4m3fn_fast` reaches
  `fp8_ops` too: in the actors its output is identical to `"on"`, and in the
  driver it reads 6.90 against the plain stock render.
- HunyuanImage 2.1, the other plain FP8 file, does not. On `fp8_ops` it read
  one-step NRMS 0.057 against its dequantizing path on one GPU and on uly2,
  and 0.058 on cfg2, inside the 0.10 floor, with pixel NRMS 0.20 to 0.21, and
  it sampled 33, 30 and 35 percent faster. The head holds no BF16 HunyuanImage
  file, so these figures compare two FP8 paths of one file. The noise is
  therefore not a property of every plain FP8 file on this build.
- The Krea2 Turbo BF16 file's two casts read the one-GPU figures on uly2 and
  on cfg2: `fp8_e4m3fn` 0.055 against BF16 and `fp8_e4m3fn_fast` 0.191,
  past the floor, the fast cast sampling 18 percent faster than BF16 on uly2
  and 19 percent on cfg2. `"on"` picks `fp8_ops` for the BF16 file, but its
  linears keep the cast path, with identical output.
- `"on"` changed no kitchen file's output on any layout. Krea2 Turbo
  fp8_scaled read 0.068 against BF16 on uly2 and cfg2, as on one GPU, and
  Chroma1-HD fp8mixed 0.064 against its BF16 file, inside the floor, sampling
  27 percent faster. The Ideogram4 fp8_scaled pair read 0.161 against the BF16
  pair, past the floor, sampling 35 percent faster.
- The loader's `fp8_e4m3fn_fast` on a kitchen file casts the layers
  comfy-kitchen leaves unquantized: Krea2 Turbo moved 0.063 and Chroma 0.077
  from their defaults, inside the floor, and Ideogram4 0.122, past it. The Wan
  2.1 file, every layer of which is full precision, was identical at one step,
  which shows nothing ([one step of `uni_pc`](#uni-pc-one-step)), and its full render's pixels moved by 0.41.
- The head's lowest MemAvailable was 51.9 to 88.1 GiB, lowest in the BF16
  Ideogram4 cell, and the sibling's 68.3 to 115.1 GiB.

**What the result changes.** A switch that sends every plain FP8 file down
`fp8_ops` is not a method on GB10, because Qwen-Image 2512 renders noise
there, so the knob stays at `auto`. The HunyuanImage 2.1 rows do not change
that: `"on"` reaches every plain FP8 file, Qwen-Image 2512's included.
[MODELS](MODELS.md#fp8-compute-paths) and
[CLUSTER](CLUSTER.md#worker_args-optional) mark `on` unsafe on GB10, the
[launch notes](../scripts/README.md#fp8-compute-flag) say
`--fast fp8_matrix_mult` is not recommended there, and
[TROUBLESHOOTING #141](TROUBLESHOOTING.md#141-fp8-renders-run-no-faster-than-bf16)
names the noise and its fix. The kitchen rows changed under neither switch, as
predicted. A later torch or ComfyUI build reopens the question: rerun the
Qwen-Image cells of groups A and D before any doc recommends `on`. The
2026-11-03 cells ran on a later ComfyUI build than the core, `8a98ecf58`
against 0.43.0, and Qwen-Image 2512 still rendered noise there, in the
actors and in the driver.

## Item 6 probes: NVFP4 GEMM and Sol-Attn (2026-10-31)

The two probes of #93 item 6 ran on the head on 2026-10-31, GPU idle and
capped at 2100 MHz (torch 2.12.0, comfy-kitchen 0.2.40, sol_attn 0.5.0). Both
closed the item with no feature. The probe scripts and their JSON records are
in the maintainer's validation tree.

**NVFP4 GEMM.** The MiniMax H3 block linears (fc1 28672 x 5376, fc2 5376 x
14336, qkv 21504 x 5376 and out 5376 x 7168) at 18,865, 19,456, 36,895 and
37,730 rows, on NVFP4 operands quantized as ComfyUI's NVFP4 linear quantizes
them:

| Path | TFLOPS | Against comfy-kitchen's own pick |
|---|---|---|
| comfy-kitchen's own pick, its cuda backend (a cuBLAS FP4 GEMM) | 294 to 353 | the fastest at every shape |
| comfy-kitchen's eager backend (torch's scaled_mm with block-wise scales) | 298 to 353 | identical output in the same time |
| torch._scaled_mm on the same operands | 196 to 291 | 0.6 to 0.8 times as fast; output NRMS 0.003 apart |
| a BF16 linear on the dequantized operands | 89 to 97 | 0.26 to 0.33 times as fast |

Every FP4 path landed within NRMS 0.0026 to 0.0039 of the FP32 product of the
dequantized operands, comfy-kitchen's the closest. Quantizing the activation
cost 3.9 to 20.5 ms per call at these shapes, the same for every path. The bar
for a feature was another path at least 1.3 times faster than comfy-kitchen's
own pick; none came close, because comfy-kitchen's CUDA path already is a
cuBLAS GEMM, so FastVideo's GB10 finding for another library does not carry
over. NVFP4 linears stay as they are.

**Sol-Attn.** Exact SDPA, the sol_attn package as the lever calls it and
comfy-kitchen's built-in kernel, at 21 heads (three quarters of the 28 that one
uly2 rank holds of MiniMax H3's 56, so the times below are those of 21 heads) with a 1024-row exact-key sink, on synthetic video-like q, k
and v. With the CUTLASS DSL and apache-tvm-ffi installed, the lever's dispatch
put GB10 on the package's CuTe sm120 kernel; its Triton reference gave the
same error against exact attention at about 1.9 times the time. At tau 0.7,
NRMS against exact attention:

| Tokens | Exact | Package (CuTe) | comfy-kitchen | Package NRMS | comfy-kitchen NRMS |
|---|---|---|---|---|---|
| 37,730 | 197.6 ms | 84.9 ms | 85.0 ms | 0.089 | 0.157 |
| 73,790 | 747.5 ms | 312.1 ms | 210.6 ms | 0.077 | 0.153 |
| 109,466 | 1642.8 ms | 697.3 ms | 669.0 ms | 0.066 | 0.141 |

comfy-kitchen's kernel ran as fast as the package's at 37,730 and 109,466
tokens and 1.5 times faster at 73,790, held about 1.4 times its memory, and
missed exact attention by 1.7 to 2.1 times the package's error at every tau
(0.6, 0.7 and 1.0) and length, because its CUDA kernel multiplies in INT8.
The bar for a switch was an error within 10 percent of the package's, so the
lever keeps the sol_attn package. The inputs were synthetic; a reading on q,
k and v captured from a render comes first if the question reopens.

## Worker-assisted VAE decode

The v1.5 option (#93, item 4; DESIGN.md section 5.6) splits a stock video VAE
decode over the Workers and must give the bytes of ComfyUI's one-host tiled
decode. CPU tests hold the orchestration: `tests/test_vae_decode_split_comfy.py`
replays ComfyUI's own `tiled_scale_multidim` and MiniMax H3's chunked decode
against real ComfyUI with simulated ranks and compares bytes for 1-D, 2-D and
3-D tiles, odd sizes and overlaps, the Wan and MiniMax H3 index formulas, a
batch of two, a single tile, more ranks than tiles, more tiles than ranks, and
ranks that raise, decline, time out or answer in the wrong dtype. Where the
files are on disk, the same file splits a real decode of
`wan_2.1_vae.safetensors`, `wan2.2_vae.safetensors`,
`wan21_flow_rvs_mask_vae_bf16.safetensors` and `qwen_image_vae.safetensors`
through a Worker's own decode body, byte-identical to the stock tiled decode.
On the pair, the byte compare passed for Wan 2.1 and LTX 2.5 on 2026-10-31,
for MiniMax H3 on 2026-11-01 (with SageAttention, under which this release does
not split it), for
HunyuanVideo 1.5 and for HunyuanVideo 1.0 through Kandinsky5 Video Lite on
2026-11-03, and for Wan 2.2 TI2V 5B on 2026-11-04. On 2026-12-08 it passed
again for MiniMax H3, Wan 2.2 TI2V 5B and HunyuanVideo 1.5 with torch's
attention. These compares ran on development builds.
On 2026-12-27 ten VAE files passed, those of LTX 2.3 and LTX 2.5's
convolutional VAE for the first time ([below](#least-size-of-a-split-decode-2026-12-27)),
and the split as this release has it passed for four families
([below](#split-decode-6f90cb91)).
The option stays off by default. (Correction,
2026-12-22: the CPU tests compare the decoder's float output byte for byte. The
checks on the pair compared the saved PNG frames pixel for pixel, which are
8-bit RGB, so they do not compare the float output.)

**Method.** Each graph rendered twice at seed 1031 on the pair, uly2: once
with `[worker_args] worker_vae_decode` absent, so the driver decoded alone,
and once with `"auto"`. ComfyUI restarted between the two renders. The driver
ran with `--use-sage-attention`, `--bf16-vae` and `--bf16-text-enc`, whose
attention and VAE dtype a Worker must adopt, and the head was capped at
2100 MHz. The driver logged the same latent sha256 for both renders of each
pair, MiniMax H3's audio latent included, and the MiniMax H3 rerun of
2026-11-01 sampled the same latents as the renders of 2026-10-31, so each pair
compares the decode alone. The Wan and LTX graphs save PNG frames, and their
checks compared those frames pixel for pixel as RGB arrays, because the PNG
files differ only by the prompt ComfyUI embeds. MiniMax H3 has two checks. On
2026-10-31 the shipped template saved its mp4, H.264 video at CRF 18 with AAC
audio, and the check compared the saved video's frames by ffmpeg framemd5 and
its audio as ffmpeg-decoded 32-bit float stereo samples. Both codecs are lossy
and could hide a small difference in the decoder's output, so on 2026-11-01
the same graph ran again with a SaveImage node on the VAE Decode output, which
saved the 124 frames as PNG straight from the decoder before any encoding.
That lossless rerun carries the byte claim, and the renders of 2026-10-31 give
the timing and the saved-output evidence. Each split decode was the first of
its session, so the sibling built its decode VAE inside it.

(Note, 2026-12-22: both MiniMax H3 rows, and the MiniMax H3 checks of
2026-11-03 and 04 below, come from development builds that shared the driver's
SageAttention function with the Worker. The release does not: a driver started
with `--use-sage-attention` decodes MiniMax H3 video alone. The other rows ran
with that flag too, but their VAEs do not use the package. The three rows of
2026-12-08 ran without the flag.)

| family, graph and node | build and time | frames compared | split line in the driver log | prompt wall, absent / auto |
|---|---|---|---|---|
| MiniMax H3 video, 1344x768x124, 20 steps, pruned INT8 ConvRot; `dgx-monarch-minimax-h3-mp4.json` with a SaveImage node on the VAE Decode output | dev `4b71822`, 2026-11-01 09:53 to 10:16 | 124 of 124 PNG frames pixel-identical | `7 units, 3 here, 4 on rank 1, 39.9 s` | 670.5 s / 535.2 s |
| MiniMax H3 video, saved streams; `dgx-monarch-minimax-h3-mp4.json` as shipped, VAE Decode | dev `746a229`, 2026-10-31 10:25 to 10:49 | saved streams: 124 of 124 H.264 frames identical by framemd5, and the AAC audio sample-identical | `7 units, 3 here, 4 on rank 1, 39.3 s` | 570.1 s / 530.1 s |
| Wan 2.1 T2V 14B fp8_scaled, 832x480x33; `dgx-monarch-wan-t2v.json`, VAE Decode (Tiled) swapped in for VAE Decode | dev `4b71822`, 2026-10-31 22:10 to 22:20 | 33 of 33 pixel-identical | `2 units, 1 here, 1 on rank 1, 3.7 s` | 260.1 s / 210.2 s |
| LTX 2.5 22B distilled INT8 ConvRot t2v, 1280x704x121; `dgx-monarch-ltx25-t2v.json`, VAE Decode (Tiled) as shipped | dev `4b71822`, 2026-10-31 22:21 to 22:27 | 121 of 121 pixel-identical | `18 units, 7 here, 11 on rank 1, 18.8 s` | 120.1 s / 110.1 s |
| Wan 2.2 TI2V 5B FP16, 1280x704x121, 20 steps; `dgx-monarch-wan22-ti2v.json`, VAE Decode (Tiled) swapped in for VAE Decode, and a SaveImage node on its output | dev `15b48c2`, 2026-11-04 | 121 of 121 pixel-identical | `18 units, 6 here, 12 on rank 1, 34.3 s` | 270.1 s / 240.1 s |
| HunyuanVideo 1.0 VAE, through Kandinsky5 Video Lite at 33 frames; `dgx-monarch-kandinsky5-video-lite.json`, VAE Decode (Tiled) swapped in | dev `4b71822`, 2026-11-03 | 33 of 33 pixel-identical | `2 units, 1 here, 1 on rank 1, 5.1 s` | 130.1 s / 115.2 s |
| HunyuanVideo 1.5 at 33 frames; `dgx-monarch-hunyuan-video.json`, VAE Decode (Tiled) swapped in | dev `4b71822`, 2026-11-03 | 33 of 33 pixel-identical | `6 units, 2 here, 4 on rank 1, 14.8 s` | 370.1 s / 335.1 s |
| MiniMax H3 video, 1344x768x124, 20 steps, pruned INT8 ConvRot; VAE Decode, and a SaveImage node on its output | `30937bf`, 2026-12-08 11:47 to 12:08 | 124 of 124 PNG frames pixel-identical | `7 units, 3 here, 4 on rank 1, 33.7 s` | 607.8 s / 579.9 s |
| Wan 2.2 TI2V 5B FP16, 1280x704x121, 20 steps; VAE Decode (Tiled), and a SaveImage node on its output | `30937bf`, 2026-12-08 11:25 to 11:35 | 121 of 121 pixel-identical | `18 units, 6 here, 12 on rank 1, 31.7 s` | 306.0 s / 249.7 s |
| HunyuanVideo 1.5 FP16, 1280x720x33, 20 steps; VAE Decode (Tiled), and a SaveImage node on its output | `30937bf`, 2026-12-08 11:35 to 11:47 | 33 of 33 pixel-identical | `6 units, 2 here, 4 on rank 1, 16.2 s` | 350.3 s / 312.7 s |
| LTX 2.3; `dgx-monarch-ltx-t2v.json` at 49 frames with VAE Decode (Tiled) swapped in, and `dgx-monarch-ltx-i2v-av.json` with VAE Decode (Tiled) as shipped | tried on dev `4b71822`, 2026-11-03 | NOT RUN: no split render completed. The text-to-video split render refused at the loader, 45.9 GiB to place against 45.6 GiB usable, and the image-to-video one failed Worker setup with EADDRINUSE on the rendezvous port ([TROUBLESHOOTING #3](TROUBLESHOOTING.md#3-next-render-hangs-at-nccl-rendezvous-after-a-crash)) | none | 65.0 s and 125.1 s for the references; no split render |

What the rows show:

- **Speed.** The two MiniMax H3 renders of 2026-10-31 sampled for 452.5 and
  452.3 s, and execution fell by 37.7 s with the split, so the driver alone
  took about 77 s against the split's 39.3 s. The head's 1 Hz memory trace
  agrees: the driver's GPU memory rose as the decode began and fell 77 s
  later in the absent render and 39 s later in the auto render. For LTX 2.5
  the record holds the prompt walls, 120.1 s against 110.1 s, and the split's
  18.8 s, but no driver-alone decode time. The Wan walls and the MiniMax H3
  walls of 2026-11-01 do not time the decode: each absent render ran the
  identity gate's two proof renders first, 43.3 s for Wan and 101.1 s for
  MiniMax H3, and the split decodes took 3.7 s and 39.9 s.
- **Audio.** The audio VAEs of MiniMax H3 and LTX 2.5 stay on the driver, and
  their decodes logged `not split`, as designed. In the MiniMax H3 renders of
  2026-10-31 the saved AAC track, decoded to samples, came out identical. The
  two mp4 files still differ in bytes, so compare the decoded streams, not the
  files.
- **Memory, MiniMax H3, 2026-10-31.** The sibling's lowest MemAvailable fell
  from 78.7 to 72.9 GiB with the split, for its decode VAE and the units in
  flight, and after the render it read 74.0 GiB against 78.8, which is the
  resident decode VAE. The head's lowest fell from 51.0 to 49.5 GiB, and each
  actor's GPU peak stayed between 26.8 and 27.1 GiB. The Wan, LTX and
  2026-11-01 MiniMax H3 legs ran no memory sampler.

The 2026-11-03 family rows and the checks below ran on dev `4b71822` with
ComfyUI `8a98ecf58`, the same launcher flags and the head capped, its SM
clock not sampled under load; the Wan 2.2 TI2V row ran on `15b48c2`, SM 2080
MHz median and 2093 MHz at most. Every row's two renders sampled the same
latent, so each compares the decode alone.

The three rows of 2026-12-08 ran on `30937bf` with ComfyUI 0.45.0, torch
2.15.0, comfy-kitchen 0.2.41 and NVIDIA driver 580.196.07 on both hosts, the
driver with torch's attention and DynamicVRAM, and the head capped at 2100 MHz.

**Checks of 2026-11-03 and 04, dev `4b71822`.** MiniMax H3 at 1344x768x124 on
uly2, the 2026-11-01 graph with its SaveImage node, against a reference with
the key absent (590.1 s):

- Fail-open. With the sibling's VAE file renamed, and again with that name
  pointing at other bytes, the driver logged `Worker-assisted VAE decode fell
  back to this driver for 2 of 7 units` with the sibling's reason (`not found
  on host`, then `artifact signature differs`), and all 124 frames were
  pixel-identical to the reference both times.
- A warm decode. Two split renders in one session decoded in 40.9 s and then
  in 36.7 s, the sibling loading its decode VAE once, and the first render's
  frames were pixel-identical to the reference.
- Clear VRAM. After those renders the sibling still held the decode VAE.
  ComfyUI's `/free`, which the panel's Free driver memory calls, left it
  there, and a DGX Monarch Clear VRAM node at `soft` released it (`VAE
  decode: released ... (4.9 GiB)`).
- Short of memory. With one rank on the sibling and `uma_reserve_gb` at 78.8,
  the sibling declined its units ("not enough memory to load the VAE: 10.2
  GiB plus a 78.8 GiB floor against 86.9 GiB available"), the driver decoded
  them, and all 124 frames matched a reference of the same layout.
- 362 frames. The split decode ran 21 units, 9 here and 12 on rank 1, in
  127.8 s, and all 362 frames were pixel-identical to the reference (prompt
  walls 3060.5 s with the key absent and 2960.5 s with `"auto"`). The
  telemetry row the check read carried no figures for this decode, so the
  record does not show how close the replies came to the 2 GiB budget.

<a id="least-size-of-a-split-decode-2026-12-27"></a>

**From which size a split is faster, 2026-12-27.** On the development build
`e6f8804` each graph rendered twice in one session with
`worker_vae_decode = "auto"`, and twice in another session without it. Both
hosts ran ComfyUI `908b255d8`, torch 2.15.0 and comfy-kitchen 0.2.45. In both
sessions the driver ran with `--bf16-vae`, `--bf16-text-enc`, torch's attention
and the two `MIMALLOC` settings of `scripts/comfy-driver.sh`, and the head was
capped at 2100 MHz. Both sessions sampled the same latents, and every frame of
both renders was pixel-identical. Times are seconds for the first and the second
decode of a session:

| VAE and clip | MP | one Spark | split | the split adds, first decode | splits from |
|---|--:|--:|--:|--:|--:|
| Wan 2.1, 832x480x33 | 13.2 | 6.3 / 5.3 | 5.9 / 4.4 | 3.9 | 17 MP |
| FlowRVS's mask VAE (the Wan 2.1 class), 832x480x17 | 6.8 | 2.3 / 2.5 | 4.2 / 3.3 | 3.3 | 21 MP |
| Qwen Image (the Wan 2.1 class), a still at 1536x1536 | 2.4 | 0.8 / 0.7 | 3.3 / 2.6 | 3.5 | 24 MP |
| Wan 2.2 TI2V 5B, 1280x704x121 | 109.0 | 63.4 / 63.2 | 41.6 / 38.7 | 6.5 | 37 MP |
| HunyuanVideo 1.0, 768x512x33 | 13.0 | 6.7 / 6.2 | 9.4 / 7.7 | 7.1 | 30 MP |
| HunyuanVideo 1.5, 1280x720x33 | 30.4 | 25.1 / 25.2 | 23.8 / 20.4 | 11.3 | 30 MP, measured |
| LTX 2.5, diffusion decoder, 1280x704x121 | 109.0 | 37.4 / 35.0 | 26.5 / 26.1 | 9.4 | 55 MP |
| LTX 2.5, convolutional VAE, 1280x704x121 | 109.0 | 10.4 / 10.4 | 13.5 / 12.6 | 7.7 | never |
| LTX 2.3, 1280x704x49 | 44.2 | 5.0 / 3.4 | 7.8 / 6.1 | 7.5 | never |
| MiniMax H3, 1344x768x124 | 128.0 | 40.4 / 37.7 | 34.9 / 31.9 | 18.9 | 121 MP |

- **One Spark.** No log line times a decode without a split. The figure is the
  time from the end of sampling to the end of the prompt, less what the split
  render needed there beside its decode.
- **What a split adds.** The checks before the first request to the Worker, the
  first call to it, and the time after the last unit. The checks begin up to
  1.3 s before the clock of the split figure, so a split gains that much less
  than the two columns say: for HunyuanVideo 1.5 nothing in the first decode.
- **The size.** It is worked out in two ways, and the larger one counts, rounded
  up. One is the size that takes one Spark twice as long as a split adds. The
  other starts from the gain or loss of the measured clip and moves it by half
  of one Spark's time per megapixel, as the second decode shows that time. Both
  use the first decode, which loads the VAE on the Worker and has the longest
  checks. A second decode gains from a smaller size on.
- **Measured or calculated.** The size of HunyuanVideo 1.5 is measured: at 30.4
  MP the first decode took the same time split and on one Spark, and the second
  one was 3.9 s faster split. So that clip splits, and its size is 30 MP. The
  other sizes are calculated from the clip in the table: MiniMax H3 from one
  close to its size, Wan 2.2 and LTX 2.5 from a larger one, HunyuanVideo 1.0
  and the three of the Wan 2.1 class from a smaller one.
- **What was held fixed.** VAE Decode (Tiled) ran with tiles of 512, an overlap
  of 64, and 64 frames at a time with an overlap of 8 (16 for LTX 2.5), and
  MiniMax H3 ran through VAE Decode. Each size rests on one clip or still, one
  per batch, and on a driver with `--bf16-vae` and the two `MIMALLOC` settings.
  Not measured, and able to move a size: other tiles or overlaps, a decode with
  few or uneven tiles, a batch of stills, a driver without `--bf16-vae` or
  without those settings, and a VAE file that is not in the Worker's page cache.
  A size that is wrong there costs seconds and changes no pixel.
- **Wan 2.1.** One size holds for every VAE of its class: the largest of the
  three in the table, 24 MP. It is Qwen Image's, and it is the weakest figure
  here. It is carried over tenfold from a still that decodes in under a second,
  so the rounding of the times alone moves it by 2 MP.
- **MiniMax H3, 362 frames at 1344x768 (374 MP).** On the same build the decode
  took 71.3 s split, 21 units with 11 on the driver and 10 on the Worker, against
  118 s on one Spark, worked out as above. The prompt took 47:22 against 48:06.
  All 362 frames were identical. The first decode of that session was a clip of
  39 frames at 512x320 (6 MP): 19.5 s split against 2.8 s on one Spark. This
  release decodes such a clip on the driver alone.
- **Older rows.** The decodes of Wan 2.1 and HunyuanVideo 1.0 at 33 frames in
  the tables of this section are under these sizes. This release decodes such
  clips on the driver alone.

<a id="split-decode-6f90cb91"></a>

**The split of this release, 2026-12-27.** Dev `6f90cb91` holds the least sizes of
the table above. The same graphs, two decodes in one session with `"auto"` and two
in another without it, sampled the same latents, and every frame was pixel-identical:

| VAE and clip | Split, seconds, first / second decode | One Spark, worked out as above | Frames equal, each decode |
|---|---:|---:|---:|
| Wan 2.2 TI2V 5B, 1280x704x121 | 43.0 / 38.8 | 63.4 / 63.6 | 121 of 121 |
| MiniMax H3, 1344x768x124 | 33.7 / 27.1 | 38.4 / 38.2 | 124 of 124 |
| LTX 2.5, diffusion decoder, 1280x704x121 | 26.5 / 26.1 | 35.9 / 35.0 | 121 of 121 |
| HunyuanVideo 1.5, 1280x720x33 | 32.6 / 20.6 | 26.0 / 25.3 | 33 of 33 |
| The same in a second session | 33.1 / 21.5 | 26.4 / 25.1 | 33 of 33 |
| LTX 2.3, 1280x704x49, and Wan 2.1, 832x480x33 | Not split, as the table says | | 49 of 49 and 33 of 33 |

- **A slow first decode.** On a Spark whose memory is full of cached files, the first
  split decode of a session can lose 6 to 10 seconds, most likely while the kernel makes
  room. Near the least size it is then a little slower than one Spark, and the next
  decodes are faster again. HunyuanVideo 1.5 showed it in both sessions: 32.6 and 33.1 s, where the
  same decode took 23.8 s on `e6f88045`. Decode and saving of the frames together took
  36.9 and 37.3 s, against 30.3 and 30.6 on one Spark, and at the second decode 24.4 and
  25.4 s against 29.1 and 29.0.
- **Memory refused in the middle.** A test node made ComfyUI's GPU memory run out once
  in the middle of a MiniMax H3 decode of 124 frames. ComfyUI started again in tiles and
  the second pass was split too. The decoder's output, before any saving, had the same
  hash in four decodes: whole and refused, with the split and without it.
- **A decoder that another node pack has changed.** On `e6f88045` a changed decoder class
  or function on the driver kept the decode there, and all 121 frames were equal.

<a id="split-decode-wan21-2026-12-30"></a>

**Addition, 2026-12-30: Wan 2.1 over its least size.** On dev `3aea2a9b` a Wan 2.1 latent
of 9 frames, scaled up in the graph to 2048x1344 (24.8 MP), went through VAE Decode
(Tiled) with tiles of 512 and an overlap of 64. It split into 15 units, 9 on the first
Spark and 6 on the second, and 9 of 9 frames were pixel-identical to one GPU's. An
upscaled latent has another memory order, which the split now keeps. The frames
were equal on `7a168606` too, before it did, so this clip does not show that the
order mattered.

<a id="split-decode-2026-12-30"></a>

**Addition, 2026-12-30: three of these splits again.** On dev `3aea2a9b`, with stock xFuser
0.8.0, two decodes in one session with `"auto"` and two in another without it sampled the
same latents, and every frame was pixel-identical. All times are seconds, first / second
decode. "Decode and saving" is the time from the end of sampling to the end of the prompt:

| VAE and clip | Split decode alone | One Spark, worked out as above | Decode and saving, split | Decode and saving, one Spark | Frames equal, each decode |
|---|---:|---:|---:|---:|---:|
| LTX 2.5, diffusion decoder, 1280x704x121 | 26.7 / 26.3 | 34.2 / 34.5 | 37.3 / 36.5 | 44.8 / 44.7 | 121 of 121 |
| HunyuanVideo 1.5, 1280x720x33 | 22.1 / 20.6 | 25.7 / 25.4 | 26.5 / 24.4 | 30.1 / 29.2 | 33 of 33 |
| MiniMax H3, 1344x768x124 | 35.7 / 32.4 | 40.5 / 37.9 | 49.5 / 41.8 | 54.3 / 47.3 | 124 of 124 |

The first split decode of HunyuanVideo 1.5 was not slow this time: it was faster than one
Spark, by 3.6 s. The second split decode of MiniMax H3 took 5.3 s longer than on
2026-12-27. In that decode the second Spark took four of the seven parts, and on
2026-12-27 the first one did. Whether that explains the seconds was not tested.

**Addition, 2026-12-30: no room for the VAE on the GPU.** On the same build a Wan 2.2 TI2V
5B clip of 1280x704x121 was decoded with ComfyUI started with `--vram-headroom 120`, so that
its loader found no room for the VAE. After the decode the VAE held 0 of its 1344 MiB on the
GPU. The decode was split all the same, 18 units with 6 on the first Spark and 12 on the
second, and took 42.4 s. All 121 frames were pixel-identical to those that one Spark decoded
on `6f90cb91` from the same latent.

Not run: a MiniMax H3 split with too little memory free
on the driver or on the Worker; and whether the 2 GiB reply budget binds, read
from the decode line's pauses and `render.vae_decode.peak_reply_gib`.
With less than 512 MiB free the MiniMax H3 VAE takes fewer tiles per call, and
in fp16 that changes the result. On one GPU on 2026-12-26, one tile per call
against calls of four and three gave other values in 56,470,835 of 86,704,128
places of a chunk at 1344x768, by about 0.019 at most. A single frame decoded
directly, one tile per call against a row of seven, gave 771,389 of 12,386,304,
by about 0.016 at most. The larger calls gave equal bytes twice. In bf16 the
same comparisons found no difference. Other numbers of tiles were not compared.
The driver now splits only with enough free memory for its largest calls, and
ends the split at the chunk where it would take smaller ones. A Worker declines
a chunk that it would decode in other numbers of tiles. These two rules have been
tested on the CPU only, with a stand-in decoder. The amounts of memory in the
guides are worked out from ComfyUI's code, not measured, and a GPU with memory
of its own has not been tested.
Neither the CPU tests nor the hardware checks show whether cuDNN and cuBLAS choose the same kernels
on both boxes at other shapes, how fast a 173 MB reply crosses Monarch
messaging, or how much the pre-touched return buffers save.

**NVIDIA's own variables.** A decode stays on the driver while
ComfyUI runs with a variable such as `NVIDIA_TF32_OVERRIDE=0`, which a Worker
does not get. This was measured on 2026-12-27 on dev `e6f88045`, with the variable
set on the first Spark alone: the Worker declined its unit and named the variable,
the driver decoded the Wan 2.1 clip, and all 33 frames equalled the decode without
it. That the driver's tiles would differ from a Worker's follows
from NVIDIA's documentation and this project's code. No GPU has shown that.
TF32 concerns float32 only, and the VAEs that split decode in half precision
unless ComfyUI starts with `--fp32-vae`.

**The test piece.** The driver and each Worker compare one small decode before a
Worker's first unit ([DESIGN.md](DESIGN.md), section 5.6). Two machines with
equal hardware, driver and software are expected to agree in every bit of it.
On 2026-12-26 two Sparks did, for ten VAE files
([record](#first-candidate-runs-2026-12-26)). The piece took 0.01 to 0.36 s on
the driver and 0.82 to 1.69 s on the second Spark. The CPU tests show the
comparison itself: a Worker that computes other values gets no unit, and an
equal one splits.

## ComfyUI 0.44.0 additions

ComfyUI 0.44.0, tagged on 2026-11-03, carries changes that touch this
project. The comfy canary runs the CPU checks against ComfyUI master and its
newest release tag, which were the same commit that day: the template widgets
with Create Video's new `chroma_subsampling`
(`tests/canary/template_widget_canary.py`), the native MP4 export, and the
decode split's declines for the Sol-H3-VAE decoder, the p-h3-image VAE and a
VAE whose compute dtype the VAE Compute Dtype node set
(`tests/test_vae_decode_split_comfy.py`). On ComfyUI 0.43 and older the tests
for these additions skip with a reason. On 2026-11-04 the FP8, VAE Compute
Dtype and context-window rows ran on dev `15b48c2` with ComfyUI `8a98ecf58`
(v0.44.0 code) on both Sparks, the Create Video row in a ComfyUI 0.43.0 clone
as its row says, and on 2026-11-05 the p-h3-image
and Sol-H3-VAE rows on dev `91fd15f`; the head was capped, SM 2080 to 2093
MHz under load.

| behaviour | upstream change | what a run must show | status |
|---|---|---|---|
| The FP8 fast loader dtype on a BF16 file | #16941: under dynamic VRAM, ComfyUI's FP8 linear reads the dtype a weight is cast to, not its file dtype, so `fp8_e4m3fn_fast` computes in FP8 there instead of falling back to BF16 | the `kB_1_castfast` cell of [FP8 compute paths](#fp8-compute-paths) on ComfyUI 0.44.0, in the actors and in a dynamic-VRAM driver, against its release figures (18 percent faster, NRMS 0.191 against BF16) | PASS in both. The actor logged `fp8_ops` and sampled in 59.36 s against 75.10 s for the plain cast, at one-step NRMS 0.1909 against BF16, the release figure to four places. The driver logged `fp8_ops` ("linears stored as float8_e4m3fn run torch._scaled_mm on FP8 tensor cores"), sampled at 7.50 s/it against 9.38 s/it for its cast, and moved away from the cast by NRMS 0.1909, which a fall-back to BF16 compute would not do |
| The VAE Compute Dtype node under Worker-assisted VAE decode | #17450: the node clones the VAE and computes in another dtype over the loader's weights | the decode logs `not split` with the VAE Compute Dtype reason and gives the one-host frames; with the node at `default` the decode splits as in [Worker-assisted VAE decode](#worker-assisted-vae-decode) | PASS on the Wan 2.2 TI2V graph at 33 frames on uly2: at `default` the decode split (`6 units, 2 here, 4 on rank 1, 8.6 s`); at fp32 it logged `not split` with the VAE Compute Dtype reason, and its 33 frames were pixel-identical to a one-host render with the key absent |
| MiniMax H3 context windows under sequence parallelism | #17425: a MiniMax H3 Context Windows node that patches a stock MODEL | the cells of [MiniMax H3 context windows](#minimax-h3-context-windows), which MiniMax H3 Context Windows (DGX Monarch) carries to the Workers | PASS for one rank, the pair and ring2; an old ComfyUI NOT RUN (see that section) |
| p-h3-image on the MiniMax H3 path | #17506: the p-h3-image text encoder, VAE and conditioning node; the DiT loads as MiniMax H3 | the cells of [p-h3-image](#evidence-p-h3-image), with ModelSamplingMiniMaxH3 (DGX Monarch) carrying the shifts to the Workers | PASS (see that section) |
| The Sol-H3-VAE decoder on an H3 template | #17411: a decoder that decodes the whole clip in one pass | `dgx-monarch-minimax-h3-t2va.json` at its shipped size with `sol_h3_vae.safetensors`, then `minimax_h3_sol_vae_fp16.safetensors`, on VAE Decode, with `minimax_h3_video_vae_fp16.safetensors` kept on the conditioning node, and `worker_vae_decode = "auto"`: the driver logs `not split` with the whole-clip reason, and the decode time, the driver's peak memory and the frames against the H3 video VAE's are recorded | PASS: both decoders logged `not split` with the whole-clip reason and saved 124 frames, each prompt 20.0 s for the decode alone, the driver's GPU memory peaking at 28.4 and 31.5 GB. Against the H3 video VAE, whose split decode took 57.0 s with the driver peaking at 19.9 GB, they read NRMS 0.0508 and 0.0511 (mean PSNR 38.9 and 38.8 dB), and against each other 0.0044 |
| The Create Video templates on ComfyUI 0.43 | #17463: `chroma_subsampling` between `color_space` and `codec` | `dgx-monarch-minimax-h3-mp4.json` loaded in a ComfyUI 0.43 frontend shows `codec` at `none`, and its MP4 matches one rendered on 0.44.0 frame for frame | PASS for the codec: in headless Firefox on a ComfyUI 0.43.0 clone with frontend 1.57.4 and this pack, the template loaded with `codec` at `none`; without the pack it read `auto`. The MP4 half is NOT RUN, because it needs a render submitted from the 0.43 frontend. The restore is also checked under node (`tests/test_stock_widget_drift.py`) |

<a id="minimax-h3-context-windows"></a>

### MiniMax H3 context windows

MiniMax H3 Context Windows (DGX Monarch) carries the stock node's widgets to
the Workers, and each applies ComfyUI's own node to its render clone. Windows
are cut above the forward and sequence parallelism splits inside it: each
window reaches the sharded forward as one call on a shorter clip, whose
payload holds no layout for it, so the forward rebuilds the packed sequence
per window. The CPU checks hold that contract against ComfyUI 0.44.0
(`tests/test_h3_context_windows_comfy.py` and the context-window seam of
`tests/canary/comfy_seam_contracts.py`): the widgets, the handler the stock
node installs, its static schedule, the audio split, and one recorded model
call per window. They run no H3 forward under sequence parallelism; the
hardware cells below do. They ran on 2026-11-04 on dev `15b48c2`, ComfyUI
`8a98ecf58` on both Sparks, with the pruned INT8 ConvRot DiT, the head
capped, SM 2086 MHz median and 2093 MHz at most under load, and the driver's
own sample deadline.

Each cell renders `dgx-monarch-minimax-h3-t2va.json` at 1344x768 with both
length widgets at 362 frames, seed 1031 and the shipped settings otherwise,
with MiniMax H3 Context Windows (DGX Monarch) between the loader and the
sampler at its defaults, 124 frames with 39 of overlap. That gives four
windows of 37 of the clip's 107 latents. Save the frames as PNG straight from
VAE Decode, as the decode check does.

| cell | settings | a pass shows | status |
|---|---|---|---|
| one rank | Init `mode=local`, `gpus_per_host=1`, beside the driver on the head | the actor log shows `Using context windows: Context length 37 with overlap 12 for 107 frames.` and `Context window 1/4` to `4/4` on each step; the driver's deadline line counts 150,838 rows plus four times the prompt's text rows, against 109,062 plus one times them unwindowed; the render completes | PASS: the four windows (frames 0-36, 25-61, 50-86 and 70-106 of 107) on each of the 20 steps and on each proof-render step, a deadline line for 152,442 packed rows (150,838 plus four times 401 text rows), and 362 PNG frames and a FLAC saved. The prompt took 3990.7 s, 3085.4 s of it sampling (about 154 s per step); the first-use gate's two proof renders, INCONCLUSIVE with nothing to gate, took 637.4 s. The head's lowest MemAvailable was 56.6 GiB |
| the pair | topology `uly2` | the same actor lines on both ranks, both ranks report identical latents, all 362 PNG frames are identical to the one-rank cell, and the audio latent is identical | PASS: the same four windows on both ranks on every step, `cross-rank latent identity: 2 comparisons across 1 DP groups bit-identical`, the video and audio latents those of the one-rank cell, and 362 of 362 frames pixel-identical to it. The prompt took 2080.4 s, 1799.8 s of it sampling (about 90 s per step); lowest MemAvailable 48.8 GiB on the head and 76.3 GiB on the sibling. The FLAC is not sample-identical to the one-rank cell's: 18 of 964,800 samples differ, by at most 1.4e-3 of full scale. Both audio latents are identical, so that is the driver's audio decode, not the windows; the [INT8 GEMM kernel comparison](#int8-gemm-kernel-comparison-2026-10-28-and-29) saw H3 track differences of the same size |
| ring | topology `ring2` | a window whose packed total is odd refuses class K with the H3 ring-pad text before any block runs; otherwise the render completes with identical latents on both ranks | PASS: the first window's total was odd, and both ranks refused class K with the ring-pad text at its entry, inside the gate's first proof render and again in the render, with the waiver card offered; no rank sampled, and the prompt ended in 30 s |
| an old ComfyUI | one Worker on ComfyUI 0.43 | the render refuses class P on both ranks with the ComfyUI 0.44.0 text (#142) and no rank waits out the group timeout | NOT RUN: it needs a Worker on ComfyUI 0.43 |

<a id="minimax-h3-masked-rows"></a>

### MiniMax H3 masked rows

The sharded MiniMax H3 forward gives a latent-masked row the time stock's
forward gives it. That covers a user's latent noise mask, and the frames and
audio that ComfyUI's sequential context window steps carry from one window
to the next. The CPU checks hold it to stock's forward on ComfyUI 0.45.0,
v0.49.1 and master (`tests/test_h3_sharded_masked_rows_comfy.py`, and the
minimax h3 masked rows and latent mask seams of
`tests/canary/comfy_seam_contracts.py`). The two-block model runs on CPU
threads with a simulated exchange. One rank, Ulysses 2 and unpadded ring 2
cover a user mask, carry, both, all ones, all zeros and audio alone. For
the user, carry, combined and audio masks the tests also compare block rows
and index forms at one rank, padded and odd-grid Ulysses 2, and ring 2.
Only the one-rank test checks exact segment boundaries. Ulysses 3 and 4
and ring degree 2 on four ranks cover user, combined and audio masks.
Ulysses 3 uses three synthetic heads. The shipped 56 heads cannot split
three ways. The four-rank ring test attends to the whole key axis without
simulating the physical hybrid exchange.

One rank requires equal output tensors. At higher ranks aarch64 requires
equality and other CPUs use relative and absolute tolerances of 2e-5.
These tests do not exercise FSDP or measure the masked peak. A padded ring
refuses before the first block unless the operator explicitly waives the
guard. A waiver admits known wrong attention and cannot count as a pass.
The Gate may run the first request's mask. Its key excludes masks, so a
PASS establishes neither mask coverage nor fidelity. A one-step schedule caps
four requested sequential steps at one.

The hardware cells below ran on 2026-12-27 on dev `6f90cb91` and ComfyUI 0.50.0, with
the pruned INT8 ConvRot DiT and TORCH_FLASH. The peak of a render that has both
windows and a user's mask has not been measured.

Each cell runs with the head capped (note its clock under load), the
sampler's seed at 1031 with control after generate `fixed`, PNG frames
saved straight from VAE Decode and the latents kept, as the context windows
cells above do. The sequential steps need ComfyUI's node with the
`sequential_steps` input on both Sparks (v0.49.1 or master; 0.45.0 lacks
it).

| cell | settings | a pass shows | status |
|---|---|---|---|
| carried window, one step | `dgx-monarch-minimax-h3-t2va.json` with both size widgets at 512x320 and both length widgets at 209 frames (62 latents), MiniMax H3 Context Windows (DGX Monarch) between the loader and the sampler at its defaults (124 frames with 39 of overlap, so two windows) with `sequential_steps` 4 and `carry_frames` 22, the sampler at 1 step; once with Init `mode=local`, `gpus_per_host=1`, then on topology `uly2` | both renders complete; on `uly2` both ranks report identical latents, and the video and audio latents and every PNG frame are those of the one-rank render | PASS: both ranks on one latent, video and audio latents bytes equal to the one-rank render's, 209 of 209 frames pixel-identical |
| carried window, 8 steps | the same graph with the sampler at 8 steps | the same | PASS: the same, 209 of 209 frames. Sampling took 51.8 s on one rank and 37.1 s on the pair |
| a user's mask | `dgx-monarch-minimax-h3-t2va.json` with both size widgets at 512x320 and both length widgets at 39 frames, the sampler at 8 steps, and Set Latent Noise Mask between Empty MiniMax H3 AV Latent and the sampler; its mask is Mask Composite (`multiply`, x 0, y 0) of a Solid Mask of 1.0 at 512x320 (destination) and one of 0.0 at 256x320 (source), which keeps the left half and generates the right; once with Init `mode=local`, `gpus_per_host=1`, then on `uly2` | the same as the carried window cells | PASS for the latents, frames not compared: the video and the audio latent that both ranks report have the hashes of the one-rank render, and other hashes than the same render without the mask. The graph then stopped in ComfyUI's Separate AV Latent, `tuple index out of range`: Set Latent Noise Mask puts one mask on the joint latent and that node asks for one per part. The node is ComfyUI's own, and its code does the same without dgx-monarch (read, not run) |
| peak and time | the carried window graph at 1344x768 and 209 frames, 20 steps, `sequential_steps` 8 and `carry_frames` 22, on `uly2`, against the same graph at `sequential_steps` 0 | each rank's lowest MemAvailable and its allocator peak against the activation preflight's price in the driver log, and each render's sampling time | Ran: 926.7 s of sampling with 8 sequential steps, 913.6 s with none. The render took 5.65 against 4.86 GiB on the second Spark after a small render had loaded the model, and 5.78 against 5.86 on the first. Lowest MemAvailable 77.9 against 78.8 GiB and 53.3 against 53.1. The driver log prints no price for a render that is admitted, so the peak was not held against it. `sequential_steps` is there for continuity between windows and saves no memory |

## ComfyUI 0.45.0

ComfyUI 0.45.0, tagged on 2026-11-10, is this release's floor. Its commit
ede4e5f (#17655) changed the MiniMax H3 output head: the last argument of
`FinalLayer.forward` is one sigma grid per stream where 0.44.x took the two
flow shifts, and a stacked PDD head picks its blocks by the nearest grid
point. The CPU checks run against ComfyUI 0.45.0 in the comfy canary, and
against the earlier tree by hand: `tests/test_h3_head_form_comfy.py` (a stacked head
at world 1 against stock on 0.45.0, with steps that span several head intervals, the adapter's grid against stock's
`pdd_grid`, a one-block head against stock and a stacked head's refusal on
0.44.0, and the block loop's prefetch calls on both), canary seam 25 and the
touchpoint manifest. Every hardware pass from 2026-11-11 to 2026-12-15 ran on
ComfyUI `4d64a8bc072b` (the later ones ran on 0.45.0 to 0.50.0,
[2026-12-25](#first-candidate-runs-2026-12-26) and
[2026-12-27](#candidate-runs-2026-12-27)), which reports version 0.45.0 and is five commits past its
tag, with the first Spark capped at max 2100 MHz and reading 2067 to 2099
MHz under load. Their records are under
the families they ran and in the section on the passes of 2026-11-11 to
13, and none of the
rows below was among them; the last ran later, in release test v5 on dev
`f297c70`.

| behaviour | upstream change | what a run must show | status |
|---|---|---|---|
| MiniMax H3 t2va on uly2 | ede4e5f: the head's grids | `dgx-monarch-minimax-h3-t2va.json` at one step, seed 1031, on uly2 against one GPU on the same ComfyUI 0.45.0 tree, latents compared | NOT RUN on 0.45.0. On 0.50.0 one step on uly2 was bytes equal to one GPU ([2026-12-27](#h3-2026-12-27)) |
| MiniMax H3 fl2va on uly2 | ede4e5f | `dgx-monarch-minimax-h3-guide.json` likewise | NOT RUN |
| p-h3-image on uly2 | ede4e5f | `dgx-monarch-p-h3-image.json` at its 8 steps on uly2 against one GPU on 0.45.0 | NOT RUN |
| The block-scope pops under the malloc graph | the scope stock passes on both trees | an H3 render on uly2 with comfy-managed residency on the Workers (the one Worker mode that turns ComfyUI's malloc graph on), once with exact attention and once with Sol-Attn; the Worker log's `Comfy model compiler graph breaks: N, rogues: M` line and peak memory against the same render before this change | NOT RUN |
| The release-test rows on 0.45.0 | the floor | the three templates above in the template release test | Ran in release test v5 on dev `f297c70` (ComfyUI 0.45.0, one step, seed 1031, uly2), 2026-11-14: the guide and p-h3-image templates rendered; t2va's graph equals mp4's up to the decode, so ComfyUI served it from cache after mp4's render and its own sampler did not run ([below](#release-test-v5-f297c70)) |

<a id="minimax-h3-image"></a>

## MiniMax-H3-Image

The adapter (`adapters/minimax_h3_image.py`) has its CPU proof against
ComfyUI 0.45.0: `tests/test_minimax_h3_image_comfy.py` gives stock's bits at
world 1 on text to image, an odd latent, and edits with one and three
reference pictures, on and off the head grid and down to sigma 0, and hands
every block stock's attention operands at world 2 through the threaded
two-rank harness, pad rows excluded, on references larger than the target,
text across the shard line with presentation tags, the off-grid table, a
payload without its layout and a refined context, with no attention pin
running on a rank. At world 2 it compares by bits on aarch64 (the Sparks, on
CPU) and within 2e-5 on the comfy canary's x86 runner; bit identity on GB10
is a hardware leg (the identity rows below). Canary seams 53 to 59 hold the
forward, the layout, the head, the build, the sampling grid, the edit node's
payload and the row-keyed calls. In a world of one GPU the record says
the header pins are kept; on uly2 it says they are dropped.

The first hardware record of this family is of 2026-11-11, on dev `4180679`
(torch 2.15.0+cu132, ComfyUI `4d64a8bc072b`), with the first Spark capped at
max 2100 MHz and reading 2067 to 2099 MHz under load and the second uncapped.
It ran the two shipped templates as converted, the expander switch false, at
seed 42 and one step unless a row says full. Each of the three published DiT
files carries 50 attention pin tensors, so the identity reference for uly2,
which drops the pins, is stock ComfyUI on a pin-stripped copy: a test input
made on each box from that box's own file, with the 50 pin tensors taken out
and every other tensor kept byte for byte, and deleted when the pass closed.

| behaviour | what a run must show | status |
|---|---|---|
| The row-keyed calls at a rank's rows | `tools/h3_image_row_check.py` on each DiT file at 1024, 2048 and 4096 square, every call equal on every rank | Equal on GB10 at all three sizes for INT8 ConvRot and W4A8, and for BF16 at 4096, with the tool's negative control firing in every run. The BF16 runs at 1024 and 2048 ran on the CPU and say nothing of GB10: NOT RUN there |
| Identity on uly2 | uly2 against stock on one GPU on the pin-stripped copy, text to image at 1024, 2048 and 4096 square for the BF16, INT8 ConvRot and W4A8 DiTs, latents compared | Identical at all three sizes for INT8 ConvRot and for W4A8 (98,304, 393,216 and 1,572,864 elements). BF16 against stock: NOT RUN, since a BF16 stock load on one GPU is priced at about 122 GiB on the first Spark and stock has no guard. BF16 against this pack's one GPU on 2026-12-30: identical at all three sizes over all 6 steps (below) |
| Edits on uly2 | one and three reference pictures at 2048, against stock on one GPU on the pin-stripped copy | Identical for both, INT8 ConvRot (385,440 elements) |
| A world of one GPU with the pins | each DiT file against stock with the pins, latents identical | Identical for INT8 ConvRot at 1024, 2048 and 4096, for W4A8 at 1024 and 2048, and for the INT8 ConvRot edits with one and three pictures; the record reads `render pinned: comfy_kitchen_int8 x 50 modules, kept`. BF16: the one-GPU load refused class C as priced (83.7 GiB needed on the box, 68.0 available), so NOT RUN |
| The first-use gate | in a world of one GPU and on uly2 | Levers as shipped, on an empty ledger: INCONCLUSIVE, nothing to gate, in 15.2 s on one GPU and 17.8 s on uly2; the render follows and a second queue skips the gate. The graph has no LoRA and no engaged slab, so there is nothing for the gate to compare |
| `uly2+fsdp` | BF16 and INT8 ConvRot against uly2 | Identical for both at 2048 |
| Speed and memory | 2048 and 4096 square; activation calibration; the driver's memory with each text encoder and with the prompt expander loaded | INT8 ConvRot on uly2 at 2048, the full 6 steps: 7.49 s and 7.46 s of sampling a rank, 10.0 s wall, at a 1-minute load of 1.8 on the first Spark, with 51.5 GiB left available on the first Spark and 82.0 GiB on the second; a repeat at another seed read 7.48 s. On dev `dcdbc26` (2026-11-12, the first Spark capped at max 2100 MHz and reading at most 2093 MHz, its 1-minute load 1.6 to 2.3): 2048 at 7.44 s and 7.41 s a rank, and 7.42 s and 7.40 s on a warm repeat; 4096, the full 6 steps, at 39.18 s and 39.13 s a rank, 42.0 s wall, and 39.16 s and 39.20 s on a warm repeat, 40.0 s wall. On dev `4180679` four 4096 renders read 39.6 to 46.7 s at a load of 1.3 to 3.9, and one repeat read 173 s at a load of 5.4, which is not timing evidence; its cause is not established and it has not come back. The activation calibration and the driver's memory with each text encoder: NOT RUN as a record yet |
| A public LoRA with a head-bank key | loads and renders on uly2 against one GPU | NOT RUN: no LoRA on either box holds head keys for this family |

**All six steps, two Sparks against one (2026-12-30).** Release 1.5.0 (`8c9891ee`) ran
on ComfyUI 0.50.0, torch 2.15.0, xFuser 0.8.0 and comfy-kitchen 0.2.45, with the first
Spark under its clock cap. Each published file pins an attention kernel on 50 modules.
A world of one GPU keeps those pins and two Sparks drop them, so the exact comparison
takes a copy of the file whose pins are emptied on the one GPU. The copies were test
files, not published ones. Every render used 6 steps, CFG 1, `euler` and `simple`.

BF16 without the pins, one GPU against `uly2`, at seed 1031. Every latent was
bit-identical. Seconds are the sampling.

| Case | One GPU | `uly2` | Speedup |
|---|---:|---:|---:|
| 1024 square | 4.3 | 4.9 | 0.87x |
| 2048 square | 15.5 | 9.8 | 1.58x |
| 2048 square, one reference of 2048 square | 39.7 | 24.7 | 1.61x |
| 4096 square | 82.2 | 50.7 | 1.62x |

The 1024 case came first in each session, so its time holds the first call's setup. The
text encoder was unloaded before the BF16 file loaded; the lowest memory available
was 39.1 GiB on one GPU and 31.5 GiB on the pair. The published BF16 file, with
its pins, was not run on one GPU.

The two templates as shipped, INT8 ConvRot, the switch false, under `auto`, at seeds
1031 and 1032. On the pair `auto` took `uly2`. A further picture is the second
seed on the same request, so its time holds the sampling, the VAE decode and the saving.

| Template | `uly2` against one GPU without the pins | `uly2` against one GPU as published, NRMS | A further picture, one GPU | A further picture, pair |
|---|---|---:|---:|---:|
| Text to image, 2048 square | Bit-identical, both seeds | 0.378 and 0.151 | 12.1 | 9.1 |
| Edit of one picture | Bit-identical, both seeds | 0.052 and 0.047 | 27.1 | 20.1 |

So the pinned kernel's own difference, 0.02 to 0.04 at one step, grows over the six
steps, and in text to image one seed ended as a clearly different picture. Without the
pins a further picture on one GPU took 12.0 s for text to image and 30.6 s for the edit.

With the expander switched on, both templates gave one latent on the pair and on one GPU
without the pins, at both seeds, and another one than with it off, so its caption reached
the model. The first picture, with the DiT loaded and the caption written, took 57 s on
the pair for text to image and 86 s for the edit, a further one 9.5 and 20.6 s.

On the published, pinned files uly2 differs from stock by the pinned kernel's
own difference, as for every pinned INT8 family here: the measured figures
are in the template table below. The records are
`out/review_round_2026-11-07/final_v045/rH3I/` in the validation tree.

On dev `dcdbc26` (2026-11-12, the first Spark under its
clock cap, max 2100 MHz, highest reading 2093 MHz) the same graphs ran again as a control. W4A8 at the
three sizes, the two `uly2+fsdp` cells and the two edits each gave the latent
of the 2026-11-11 record, and `uly2+fsdp` equals uly2 for BF16 and for INT8
ConvRot at 2048 again. An INT8 ConvRot load right after the BF16 file in the
same slot raised no card
([the passes of 2026-11-11 to 13](#release-build-passes)).

The testing graph has CPU checks only. The two shipped templates have hardware
runs too: a first pass on 2026-11-11 (above), and release test v5
([record](#release-test-v5-f297c70)).
`tests/test_minimax_h3_image_templates.py` holds each graph to ComfyUI's
recipe (the four files, 6 steps, CFG 1, `euler`, `simple`, the expander chain
wired as ComfyUI wires it), holds the task prompt and system prompt boxes of
the two shipped graphs to this project's tracked texts byte for byte and the
testing graph's boxes empty, holds the switch to the generator's one value
(off as shipped) and off in the testing graph, holds the wiring of the
caption read, the empty-caption fallback and the empty-request skip, holds
the testing graph's ManualSigmas to
the published header's grid, and holds each Note to the auto table, the
driver's cfg and dp preflight, the gate's proof request and the manifest's
byte counts. The template widget canary passes against ComfyUI 0.45.0 with
the three graphs. The sweep derives cells for the three graphs over the three
DiT files, which share one name stem, and labels cfg2, dp2 and `cfg2+fsdp`
`refuse:P` from the driver's own preflight. The template release test's
offline plan takes both shipped templates on uly2 at one step and skips
neither. None of this renders a picture.

The edit graph's two Resize Image/Mask nodes are the first committed nodes
whose dynamic combo reveals a child widget, so the sweep converter, which the
release test shares, learned to read them. `tests/test_sweep_convert_dynamic.py`
holds every node of every committed graph that reveals no child to the flat
reading it had before, and pins the nodes that do reveal one to five: the
edit graph's two, and Generate Text with sampling on in the
three graphs. The widget canary holds the generator's child lists to ComfyUI's
schema, and passes against ComfyUI 0.45.0.

A graph whose expander is on with an empty task prompt, or with one that
lacks the `{input text}` marker, refuses class P
([#153](TROUBLESHOOTING.md#153-a-render-refuses-because-the-prompt-expander-is-on-with-an-empty-task-prompt)).
`tests/test_expander_prompt.py` holds the sentence, holds it to the UNET
loader, the four samplers and Identity Gate ahead of each node's own price,
load and render, and holds that the loader answers for a Fleet render. It
holds that the empty-caption fallback, a switch driven
by Compare Text over the answer, does not quiet the refusal, that an empty
request refuses nothing, and that with the outer switch false nothing of the
expander runs. It holds that an expander which runs only for an extra Preview
as Text refuses nothing, as does one behind a switch whose choice the graph
does not state. And it holds that the shipped texts with the switch on refuse
nothing, and that no other committed graph meets the refusal, as shipped or
with every typed switch on, the testing graph's empty boxes apart.

With the expander switch true, a render of either template depends on text a
language model wrote on the driver, sampled at Generate Text's own seed
([MODELS](MODELS.md#model-minimax-h3-image)). So
every identity row here uses a graph with the switch false, as all three
ship, and a row with the expander on records its caption beside the picture.
The two shipped templates carry this project's own expander texts and its
settings for Generate Text: reasoning off, `max_length` 1024, `mtp` off,
temperature 0.7 and top_p 0.8. `tests/test_minimax_h3_image_templates.py`
holds those five values in both shipped graphs. It holds the caption read to
a table of fifty-six answers, kept in the widget canary. Forty-six give
the image stage a caption: a valid object, a code fence, text around the
object, escaped double quotes, an escaped backslash and an escaped slash;
inner double quotes, an inner JSON object, an inner object that holds the
answer's own key, a raw double quote before a closing brace or a comma, and
raw and escaped quotes in one caption; more keys before or after the
caption, a key with a hyphen or a space, a key that begins with the answer's
own and a number with an exponent among
them; a raw path, which stays as typed, and a raw line break, which is
kept; and eleven rows that pin the read's limits. Ten fall back to the
request: a cut answer, an empty value, a blank value, an object or `null` as
the value, a trailing comma, plain prose, another key, an empty answer, and
the one limit that loses a caption (a second key with a list as its value).
The test runs the table through stand-ins for the four stock nodes, written
from ComfyUI 0.45.0's code, and holds that a strict JSON read is wrong in
the shapes the texts invite. The widget canary runs the table through
ComfyUI's own nodes on 0.45.0. A CPU walk of
the text path, with If/Else evaluating only the branch its switch selects as
ComfyUI's lazy inputs do, holds that an empty request reaches no Generate
Text run. Both templates ship with the switch false. The expander rows
below say what a run with the switch true must show. The text stage has
three hardware probes, taken while the texts and the read were being settled
(next paragraph), and the record of the shipped graphs at five expander seeds
a request ([below](#expander-shipped-graphs)). The picture stage has no
judged record: 23 renders of 2026-11-11 with the switch on, on earlier
texts, were kept by file hash only.

<a id="expander-text-probes"></a>

**Probes of the expander's text stage, 2026-11-11.** Each ran the expander
chain alone, cut before the image stage, with the switch on in a copy, against
a driver on dev `4180679` and ComfyUI `4d64a8bc072b` (Generate Text is a stock
node) with `qwen3.5_9b_w4a8_gptq.safetensors`, reasoning off, `max_length`
1024, `mtp` off, temperature 0.7 and top_p 0.8. No picture was made. The first
Spark was capped at max 2100 MHz and read 1956 to 2099 MHz under load. Seconds
are ComfyUI's own execution time for the prompt; a row at a 1-minute load
above 3 is not timing evidence, and the load ran from 0.7 to 7.2 across the
three.

| probe | texts and read | runs | a caption on every counted run | median text stage | notes |
|---|---|---|---|---|---|
| First | an earlier draft of the texts, a strict JSON read | 62, the 38 requests of that draft's plan at one seed among them | 37 of 38. One request that holds a JSON object was copied with raw double quotes, the answer did not parse, and the image stage got the request | 7.8 s (7.1 s text to image, 12.9 s edit), longest 16.6 s | the miss that moved the read from a strict parse to a pattern |
| Second | the shipped texts, in graphs with a strict read first and the pattern read behind it | 139: 47 requests at seed 0, 22 with quoted words or marks at seeds 1 to 4, repeats of the shipped edit request | 135 of 135. The JSON-object request gave a caption at 5 of 5 seeds | 7.5 s (7.2 s and 13.0 s) | the two empty requests started no Generate Text run (0.009 s and 0.008 s); quoted words letter for letter in 70 of 70 runs; one seed gave one caption in five runs |
| Third | the shipped texts, read by pattern with one decode pass and no strict read | 128: the 22 quote and mark requests and three new ones at seeds 0 to 4, the two empty requests, one long request | 125 of 125, every one by the pattern read and none by the fallback. The JSON-object request at 5 of 5 | 6.9 s (6.7 s and 13.4 s) | the empty requests took 0.007 s and 0.005 s with no Generate Text run; each of the 113 rows the second probe also holds has the same raw answer and hands the same text on; no raw answer held an escaped line break, an escaped tab or a `\u` escape |

No answer reasoned in the second or third probe, and none reached the
1024-token cap. A request long enough to press against that cap, one of 912
words that the plan does not count, took about 32 s in each (31.7 s and
31.5 s) and still handed on a caption. With no picture wired into Generate
Text, a test wiring the shipped edit graph never has, the caption described a
shop front it could not see, in the first two probes; the third did not run
that wiring. The third probe's pattern is
the pull request's as it stood that hour; the shipped pattern was widened
once more afterwards, so the five-seed record on the shipped graphs is the
record for it. In all, the answers of these three probes and of the earlier
round's 196 runs, at most 521 (corrected 2026-12-28 from 523: the empty requests of
two probes gave none), hold no escaped line break, tab or `\u` escape. The records
are `out/review_round_2026-11-07/final_v045/rX_expander/` in the validation
tree.

<a id="expander-shipped-graphs"></a>

**The shipped graphs at five seeds, dev `dcdbc26`.** In the
pass of 2026-11-11 and 2026-11-12, the expander chain of each deployed
template ran alone, cut before the image stage, with the switch on in a
copy: 246 runs, with the settings read back from the graphs (reasoning off,
`max_length` 1024, `mtp` off, temperature 0.7, top_p 0.8, top_k 20) and the
same expander file. The first Spark ran under its clock cap (max 2100 MHz)
and read 2080 to 2093 MHz. No picture was made. The plan counts 44 requests
at five seeds, 220 runs; the rest are the two empty requests, the long
request and repeats.

| | text to image | edit |
|---|---|---|
| runs, and counted runs | 168, 150 | 78, 70 |
| counted runs that handed on a caption by the pattern read | 150 of 150 | 70 of 70 |
| counted runs that handed on the bare request | 0 | 0 |
| median text stage | 7.07 s | 12.89 s |
| longest | 31.5 s, the uncounted long request at 1014 tokens | 16.0 s |
| median tokens, and tokens a second | 218, 30.8 | 136, 10.8 |
| first Spark's 1-minute load over the runs | 0.3 to 2.8 | 1.0 to 1.9 |

Quoted words came through letter for letter in 55 of 55 text to image
captions and 15 of 15 edit captions. An edit named its picture `<Picture 1>`
in 67 of 68 scored captions. The two empty requests ran no Generate Text at
any of five seeds and took 0.004 to 0.008 s. The shipped request queued four
times at one seed gave one caption, on both graphs. No answer reasoned, and
no counted run reached the 1024-token cap. Each of the 143 rows the earlier
probes also hold has the same raw answer and hands the same text on. One edit
run's record was lost by the test's own reader of ComfyUI's history and was
taken again; its raw answer is byte-equal to the third probe's for the same
request and seed.

What the record also shows: a request whose quoted text is an object that
holds the answer's own key gave a five-word and a six-word caption at two
seeds of five, the second with the object kept as text, and full captions at
the other three. Two long requests gave captions of 398 to 870 words. No run
on the shipped read fell back to the request; the fallback last fired on
hardware on 2026-11-11, on the earlier texts and read, 18 times. The content of
the edit captions against their requests was not scored here. The records
are `out/review_round_2026-11-07/reverify_v1/rEX_expander/` in the validation
tree.

| template behaviour | what a run must show | status |
|---|---|---|
| The text to image template | `dgx-monarch-minimax-h3-image-t2i.json` as shipped, the switch false, 6 steps at 2048 square, on the pair under `auto` and in a world of one GPU | Ran on both on 2026-12-30 at two seeds: the pair equals one GPU without the attention pins; against one GPU as published NRMS 0.378 and 0.151 ([above](#minimax-h3-image)) |
| The edit template | `dgx-monarch-minimax-h3-image-edit.json` as shipped, the switch false, one picture, on the pair under `auto` and in a world of one GPU | On the pair, on dev `3aea2a9b` on 2026-12-30: rendered with its 6 steps, `auto` took `uly2`, and both Sparks had one digest of the latent; not compared with one GPU ([record](#candidate-runs-2026-12-30)). On release 1.5.0 the same day, on both, at two seeds: the pair equals one GPU without the attention pins; against one GPU as published NRMS 0.052 and 0.047 ([above](#minimax-h3-image)) |
| The expander on, text stage | each shipped template with the switch true, the shipped texts and the shipped Generate Text settings, a set of requests at five values of Generate Text's own seed: both outputs of Generate Text and the extracted caption recorded; every counted run returns a caption; quoted words are kept letter for letter; an edit names its picture `<Picture 1>`; the shipped request queued four times at one seed to see whether the caption repeats; the expander's median and longest time and the driver's memory with it loaded | On dev `dcdbc26`, on the text chain of each deployed template: 220 of 220 counted runs gave a caption, quoted words letter for letter in 70 of 70, `<Picture 1>` in 67 of 68 edit captions, one caption over four queues at one seed, medians 7.07 s and 12.89 s ([above](#expander-shipped-graphs)). The driver's memory with the expander loaded: NOT RUN yet |
| The expander on, picture stage | text to image and edit pairs with the expander on and off at the same KSampler seed, judged on the subject and, for an edit, on what lies outside the change | Rendered on 2026-12-30 with the expander on and off, on both layouts, the latents compared ([above](#minimax-h3-image)); the pictures were not judged |
| The caption read and its fallback | each shipped template with the switch true: a request that holds a JSON object or quoted words gives the image stage a caption, at five expander seeds; an answer that holds no caption, from a task prompt replaced with one that asks for plain prose, renders the request, and Preview as Text shows the request | The first half in the third probe, on its pattern: 22 requests with a JSON object, quoted words or marks, each at five seeds, gave a caption in 110 of 110 runs. On the shipped pattern, on dev `dcdbc26`: every counted run gave a caption by the pattern read, 220 of 220, the JSON-object request at 5 of 5 seeds ([above](#expander-shipped-graphs)). The fallback half: NOT RUN yet (no run fell back) |
| An empty request | each shipped template with the switch true and an empty request box: no Generate Text run starts, and the model gets the empty request as with the switch false | In the second and third probes, on the text chain: ComfyUI's node list for each empty request holds no Generate Text and no read, the text stage took under 0.01 s, and the text handed on is the empty request. The same on dev `dcdbc26` at five seeds, on both deployed templates (0.004 to 0.008 s). With the image stage attached: NOT RUN yet |
| The empty expander refuses | the testing graph with the switch true, its boxes empty as shipped, and a shipped template with its task prompt box emptied: the class P refusal of [#153](TROUBLESHOOTING.md#153-a-render-refuses-because-the-prompt-expander-is-on-with-an-empty-task-prompt) at the loader before the DiT loads, and at the sampler on a re-queue of a graph that first rendered with the switch false, after the expander has run and before the render | NOT RUN |
| The edit template in the browser | opened from Browse Templates on ComfyUI 0.45.0: the picture sockets `images.image_1` and `images.image1` keep their wires, each Resize Image/Mask node shows its child widget with the stored value, and Queue sends the API prompt the converter writes | NOT RUN |
| The release-test rows | both templates in the [template release test](#release-test-2026-11-04): one step, seed 1031, uly2 | Ran in release test v5 on dev `f297c70`, 2026-11-14 (one step, seed 1031, uly2): both rendered ([below](#release-test-v5-f297c70)) |
| The gate's two proof paths | the first-use gate on the text to image template, a two-step KSampler proof, and on `dgx-monarch-test-minimax-h3-image-grid`, the Sampler Custom proof on the grid's first two steps; each on uly2 and in a world of one GPU | NOT RUN |
| The published file on uly2 | uly2 on a published, pinned DiT against stock with the pins on one GPU: the difference recorded, not scored | Recorded on 2026-11-11, one step, uly2 with the pins dropped against stock with the pins. INT8 ConvRot: NRMS 0.0232, 0.0338 and 0.0321 at 1024, 2048 and 4096 (max abs 0.14 to 0.22). W4A8: 0.0153 and 0.0377 at 1024 and 2048. INT8 ConvRot edits: 0.0255 with one picture, 0.0299 with three |
| cfg2 and dp2 | each refuses class P at the driver before any load, on each DiT file | NOT RUN |
| The other text encoders | the NVFP4 AWQ and BF16 encoders in the text to image graph, a render each, with the driver's memory | NOT RUN |
| The sweep cells | the scoped sweep of the three graphs over the BF16, INT8 ConvRot and W4A8 DiTs; identity scored on the three graphs as shipped, which send the request as written | NOT RUN |

<a id="torch-2-15"></a>

## torch 2.15

torch 2.15 maps the `nccl` backend name to a new implementation that ends an
actor at its first process group under ComfyUI's cudaMallocAsync allocator
([TROUBLESHOOTING #143](TROUBLESHOOTING.md#143-under-torch-215-an-actor-dies-when-it-builds-its-first-process-group)).
On 2026-11-03 the pair's torch 2.15.0+cu132 ladder passed its first four steps
and failed that way at the first render of step 5, and both Sparks went back to
torch 2.12. A one-process check on the head, outside dgx-monarch, then showed
`TORCH_DIST_USE_NCCL2=0` bringing back the legacy ProcessGroupNCCL under
cudaMallocAsync: process group creation, an all-reduce, a subgroup, teardown
and xFuser's model-parallel setup all passed. Every actor now starts with that
setting, `dgxm doctor` reports it in its `actor NCCL backend` row, and each
Gate PASS names the driver's torch and CUDA build, so a torch change proves
each gated combination again on first use. The CPU checks
(`tests/test_monarch_launch.py`, `tests/test_doctor_actor_nccl_row.py` and
`tests/test_gate_runtime.py`) pass under torch 2.12.0+cu132 and 2.15.0+cu132.

**torch 2.15.0 ladder (2026-11-05 and 06).** The ladder below ran on the pair
with dev `7c3eecb` on the driver and both Worker hosts and ComfyUI
`8a98ecf58`; steps 1 to 10 passed and step 11 is not run; the release ships on
torch 2.15.0+cu132.
Both Sparks switched their Monarch environment to torch 2.15.0+cu132 at
20:44 on 2026-11-05, with cuDNN 9.26, Triton 3.9.0, torchvision 0.29.2,
torchaudio 2.11.1 and SageAttention 2.2.0 rebuilt against it, and NCCL 2.32.3
loaded through the kit's symlink in place of the 2.30.7 that torch 2.15 pins.
The torch 2.12 references for steps 6 and 8 are the 2026-11-03 FP8 cells of
the same graphs, on dev `4b71822`, and, for the sage launcher, the 1 MP cfg2
cell and the 1664 square cells, renders on this checkout that evening before
the switch. The head's 2100 MHz cap was applied once with its
unit off, SM 2080 to 2093 MHz under load in every render step; the sibling
ran uncapped. One-step figures are latent NRMS against the torch 2.12
render, with the 0.10 floor. Full-schedule pixels differ across the two
torch builds, pixel NRMS 0.0055 for BF16 to 0.33 for fp8_scaled, which the
[comparison method](#comparison-method) treats as descriptive. Two steps
failed once and passed on a rerun: step 9 at 21:44, whose head reading was
most likely taken while CPU test suites ran on the head (inferred from the
suite logs' times, not in the ladder record), passed at 22:00, and step 10 at
22:00, which started one second after a render ended and met the idle check,
passed at 08:11 on 2026-11-06. The rows below cite the passing runs.

| step | what a run must show | status |
|---|---|---|
| 1. Switch | both hosts import torch 2.15.0+cu132 from the ComfyUI environment, and both Worker services are active | PASS: both hosts on 2.15.0+cu132, both Worker services active from 20:44 |
| 2. Doctor | exit 0 with no FAIL row and no row worse than the torch 2.12 baseline; `actor NCCL backend` ok, naming torch 2.15.0+cu132 and `TORCH_DIST_USE_NCCL2=0`; `torch CUDA`, `torch version match` and both host env rows at 2.15.0+cu132; `NCCL library` at 2.32.3 on both hosts; both `INT8 GEMM` rows ok with Triton | PASS: 50 rows, 48 ok and the 2 WARN rows of the 2.12 baseline (unexpected shutdowns, and the clock check doctor does not run), 0 FAIL; the 8 rows that changed are details, all ok: `actor NCCL backend` names 2.15.0+cu132 and `TORCH_DIST_USE_NCCL2=0`, and `torch CUDA`, `torch version match` and both env rows read 2.15.0+cu132 |
| 3. torch on the GPU | on each host, capability (12, 1), the loaded NCCL at 2.32.3, and a bf16 GEMM and SDPA within NRMS 1e-2 and 2e-2 of fp32 references | PASS on both hosts: capability (12, 1), NCCL 2.32.3 loaded, bf16 GEMM NRMS 1.66e-03 and every SDPA backend 2.25e-03 to 2.26e-03, the 2.12 figures |
| 4. SageAttention | both kernels within NRMS 0.10 and cosine 0.99 of fp32 attention at head dims 128 and 64, all finite, and fp8 quantization with finite positive scales | PASS on both hosts: fp8 NRMS 0.038 and cosine 0.9993, fp16 0.011 and 0.9999, at both head dims, and fp8 quantization ok, the 2.12 figures |
| 5. INT8 ConvRot | comfy-kitchen's cuda backend on both hosts, then three INT8 renders, by a local actor, by the driver and by both Worker actors on the pair, each logging `INT8 GEMM: Triton kernel on` and no CUTLASS warning; every actor builds its process groups and Worker setup completes | PASS: comfy-kitchen 0.2.40 with Triton 3.9.0, its cuda and triton backends available on both hosts; the local-actor and driver INT8 renders and the MiniMax H3 INT8 render on the pair each logged the Triton line once per process with no warning, and Worker setup completed. On 2026-11-03, before `TORCH_DIST_USE_NCCL2=0`, this step had failed at its first render |
| 6. One GPU on the head | Krea2 Turbo BF16 and fp8_scaled at seed 1031, on the plain and the sage launchers, each within the one-step latent NRMS floor of 0.10 against the torch 2.12 references | PASS: BF16 identical to 2.12 at one step on both launchers, and fp8_scaled below 0.0001; samples 73.1 s against 74.2 s (BF16) and 65.3 s against 64.1 s (fp8_scaled) on the plain launcher, 72.6 s against 72.2 s and 63.3 s against 62.9 s on the sage launcher |
| 7. NCCL across the pair | the bench with both rails and `NCCL_P2P_DISABLE` unset: every size reduced correctly, the 1 GiB all-reduce at 90 percent or more of the 2026-10-06 record, and channels on both rails | PASS: NCCL 2.32.3 on both hosts, every size reduced to the record's bytes, the 1 GiB all-reduce at 19774 and 19762 MiB/s against 20011 MiB/s, about 99 percent, on both rails |
| 8. Mesh renders on the pair | Krea2 cells on uly2, cfg2 and topology auto with SAGE_AUTO, each within the 0.10 floor against its reference. Each gated cell runs the identity gate once on its first render and writes a PASS whose capability context names torch 2.15.0+cu132; where this release wrote a torch 2.12 PASS for the same combination, the gate notice names both builds; a second render of the cell skips the gate | PASS: BF16 on uly2 and cfg2 identical to 2.12 at one step, BF16 cfg2 at 1 MP 0.0036, fp8_scaled on uly2 below 0.0001, and fp8_scaled at 1664 square 0.0043 on one GPU and under `auto` with SAGE_AUTO. Every gated combination ran its gate again on 2.15 and wrote a PASS. Samples moved by -0.3 to +6.3 percent: 14.6 s against 14.3 s at 1 MP, 37.0 against 36.5 on cfg2, 44.4 against 44.5 on uly2, 40.2 against 39.3 for fp8_scaled on uly2, 70.0 against 69.9 and 43.2 against 40.6 at 1664 |
| 9. MiniMax H3 speed and memory | step 5's pair render within the ladder's bands of the 2.12 record: sampling time, wall time, each actor's GPU peak and each host's lowest available memory | PASS against the 2026-11-03 torch 2.12 render of the same graph: sampling 451.6 s against 448.4 s (+0.7 percent), wall 540.1 s against 660.1 s, each actor's GPU peak 26.8 GiB on both builds, the head's lowest MemAvailable 50.3 GiB on both and the sibling's 79.1 against 77.5 GiB. The 2.12 render read the head's SM clock at 2398 MHz at submit |
| 10. Sol | `dgxm sol-smoke --idle-maintenance` exits 0 | PASS: exit 0, the dense kernel control on `cute_sm120` at relative L2 0.00298337 on both hosts, the figure of 2026-10-11. It runs no render and says nothing of sparse-attention or model accuracy |
| 11. The way back | after the switch back to torch 2.12, doctor shows no new FAIL row, and a combination this release proved under torch 2.12 reads PASS again without a new gate | NOT RUN: the commands were printed and not run, because the release ships on torch 2.15; the torch 2.12 environment stays parked on both hosts |

**The template release test on torch 2.15:** release test v5 ran whole on dev `f297c70` on 2026-11-14 and passed ([below](#release-test-v5-f297c70)), and again on dev `07cc636` on 2026-11-15, where it passed ([below](#release-test-v5-07cc636)). On 2026-12-30 it ran on the release candidate ([below](#release-test-2026-12-30)).

<a id="fixes-2026-11-11"></a>

## Fixes after the hardware pass of 2026-11-11

The hardware pass of 2026-11-11 (dev `4180679`, ComfyUI `4d64a8bc072b`, torch
2.15.0+cu132; the first Spark capped at max 2100 MHz and reading 2067 to 2099
MHz under load, the second uncapped) found three faults and explained two
identity misses. Five
changes followed the same day. This section holds the records that explain
them, what each had to show on hardware, and the paths no hardware row
can show. The runs themselves are in
[the passes of 2026-11-11 to 13](#release-build-passes).

| Found | Change |
|---|---|
| An UltraTex render at 2048 a view refused on a pair with 75 to 111 GiB available on the first Spark and 81 to 115 GiB on the second: ComfyUI's sample-time estimate counts every latent cell and reference, 81.1 GiB at six views, where the forward holds less than half | A Worker prices the rows the forward holds ([TROUBLESHOOTING #79](TROUBLESHOOTING.md#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency)) |
| `uly2+fsdp` with the UltraTex LoRAs crashed in the Worker on a norm key the checkpoint names otherwise (`UnbakeError`); the Workers recovered without a restart | The sharded bake reads the key ComfyUI renames at load; a one-GPU partial load with a LoRA is made whole, or refuses |
| Two UltraTex identity misses at 1024, uly2 against one GPU and one GPU against stock, at one-step NRMS 0.0053 and 0.0051 | Neither was in a Worker. The driver's VAE encode of the views took batches sized from free memory, and another split gives other bits ([the conditioning rule](#conditioning-rule)). The driver now reads free memory as MemAvailable less a floor, and encodes a batch of images one image a call ([TROUBLESHOOTING #12](TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)) |
| A model change inside one session met the Old model in the way card with room on the box: an INT8 MiniMax-H3-Image load after the BF16 file in the same slot, 46.0 GiB needed against 34.1 GiB available, with a 37.5 GiB copy about to be dropped | The driver's own prices count the copy a Worker drops first, and on unified memory the drop moves no weight |

<a id="conditioning-rule"></a>

**The conditioning rule.** Two renders whose conditioning holds a driver VAE
encode of several images, as every UltraTex render does, test the Workers
only if they share one conditioning. In the pass's records the rule decided
every UltraTex compare at 1024: over 16 conditioning runs, equal batch splits
went with equal latents and different splits with different latents, and the
two misses were the two runs encoded with 4 to 7 GiB of MemFree. A probe of
the UltraTex VAE on the first Spark's GPU, with no render, showed it
directly: with six views at 1024 every split other than one batch (5+1, 4+2,
3+3, 2+2+2, one at a time) moved the latent, 1,766,147 of 3,145,728 values
with largest difference 0.0625 for 5+1; the same held for four views and at
2048; and one batch repeated exactly every time. The same graph as the
first render of a fresh session, encoded in one batch, matched the uly2
render it had missed. Stock ComfyUI on a GB10 has the same spread between its
own runs. From this release the driver encodes one image a call, so a graph
has one conditioning whatever memory reads, and a record made before it
compares only with a record that shared its conditioning or its split.

**Probes, 2026-11-11.** Both ran with no driver up and the Workers idle, on
the first Spark under its clock cap (max 2100 MHz; no clock reading was
logged for either probe), in the environment the
driver runs in (torch 2.15.0+cu132) and in a second one (torch 2.12.0+cu132).

| Probe | Result |
|---|---|
| Does the device's free figure follow MemFree? `torch.cuda.mem_get_info` beside `/proc/meminfo` under `cudaMallocAsync`, four rows: the rig as found in each environment, after the second probe, and after 30 GiB of file reads | The device figure equals MemFree to the MiB in every row (15.3 to 19.6 GiB) while MemAvailable read 108.1 to 109.0 GiB. So ComfyUI's free-memory reading on this GPU is about 90 GiB under what the box can give once the page cache has filled |
| What does one VAE call an image cost against one batch? The UltraTex VAE in BF16, 1, 4 and 6 images at 1024 and at 2048, encode and decode, best of three after a warm-up | **Encode:** one image a call equals stock's own encode of that image exactly and repeats exactly; every batch of several images gives other bits (largest difference 0.047 to 0.063). It took 0.86 to 0.96 of the batch's time under torch 2.12, the quieter run and the timing reference (0.87 to 0.94 under torch 2.15). Six 2048 images peaked at 2.28 GiB one at a time and 12.41 GiB in one batch. **Decode:** identical results either way; one image a call took 1.00 to 1.12 of the batch's time under torch 2.12; the torch 2.15 run's decode timings ran beside a file clean-up and are not used. No load sampler ran beside either run, so these seconds carry no reading of the box's load |

The second probe is why the rule wraps encode and leaves decode alone. It
timed the UltraTex VAE. The re-verify on dev `dcdbc26` ran the probe on
more: on FLUX.2's VAE, on the FLUX.1 and Chroma autoencoder and on Qwen
Image 2.1's VAE, one image a call equals stock's own encode of that image,
and on the autoencoder it took 1.115 and 1.142 of the batch's time at four
and six images at 1024. The probe stopped at the first encode on the Qwen
Image and MiniMax-H3-Image VAEs, so those two have no record.

**What the changes had to show on hardware.** Each row is the bar written
before dev `dcdbc26` ran. The result of each is in
[the passes of 2026-11-11 to 13](#release-build-passes).

| Change | What a run must show | Status |
|---|---|---|
| The held-rows price | UltraTex at 2048 a view renders on uly2, through `auto`, and on one GPU with a whole load, the journal's price line reading 37.4 GiB in place of 81.1 GiB at six views and 25.0 in place of 68.7 at four; uly2 equals one GPU and one GPU equals stock at 2048; a render with no masks logs no price line and keeps its latent; a true shortage still refuses, guard `partial_load_divergence` | PASS; one GPU against stock at four views NOT RUN |
| The FSDP bake and the partial-load route | `uly2+fsdp` renders the UltraTex stack and equals uly2; dropping and adding back the LoRA with the renamed keys restores them; a one-GPU partial load with a LoRA logs the low-RSS route and equals the same render loaded whole, on BF16, INT8 ConvRot, plain FP8 and scaled FP8 files | The bake: PASS. The route: PASS on BF16, on INT8 ConvRot Wan-Animate 2 and on plain FP8 (Qwen Image, `2864a7b`); INT8 ConvRot p-h3-image and scaled FP8 NOT RUN ([below](#release-build-not-run)) |
| The driver's reading | every identity row that shared one conditioning keeps its latent; doctor's `driver memory reading` row reads the box as it is, and warns under the switch; the driver encodes and decodes under a memory hold with no out-of-memory error | PASS |
| One image a call | one latent a graph at 1024 and at 2048 across memory states; with the rule switched off the latents of 2026-11-11 come back at 1024; uly2 equals one GPU and one GPU equals stock in one driver | PASS |
| The swap credit and the drop | the two pairings above render with no card; a load that does not fit even after the drop still refuses, with no card; the drop shows as a rise in available memory with no fall before it; a model in the other slot stays loaded and renders the same bits afterwards | PASS; the other slot's model on `e77694c`, after the template change that keeps one setup |

<a id="held-by-cpu-tests"></a>

**Paths held by CPU tests only.** Six paths of these changes have no
hardware row, and the five passes that followed did not give them one.
Each is named so that no row above is read as covering it.

| Path | Why no hardware row | Held by |
|---|---|---|
| The swap credit's set-aside for the other slot (a graph that loads a second diffusion model while its own slot's credit is counted) | No pass reached it. On those builds no driver price that takes a credit covered Ideogram 4, the one family with a second diffusion model. The render memory price takes one from this release on, so an Ideogram 4 graph can now reach it; no hardware run has | `tests/test_loader_swap_credit.py`, `tests/test_render_swap_credit.py`, `tests/test_render_memory_rank_share.py` |
| A swap of both slots of a dual-model graph for a larger pair | Only one Ideogram 4 pair was on either box. The single-slot swaps have hardware rows | The same two files, and `tests/test_resident_ledger.py` for the drop |
| The `driver unload:` line where ComfyUI holds no model and only its allocator cache is released | It needs a driver-priced loader to run while ComfyUI holds no model and still keeps a tenth of a GiB of cache. After any encode ComfyUI holds a VAE, so no render can be sized into that state | `tests/test_loader_driver_unload.py` |
| The Worker switch `DGXM_DISABLE_COPY_FREE_DROP` | No pass set it. On the builds that ran it reached a Worker only through the Worker's unit, and the unit a verified update writes clears what a drop-in sets. From dev `45e07cc` a Worker reads it from its `worker.env` at a recycle ([CLUSTER](CLUSTER.md#setting-a-worker-side-variable)) | `tests/test_resident_ledger.py` |
| The drop of a model ComfyUI holds only partly, and the credit beside it | No partly loaded model could be kept on hardware. In 24 held renders on six formats a model that had loaded whole stayed whole, except the BF16 FLUX.2 Klein load, which a 23 GiB hold made partial; every partial load of the passes was made whole by the low-RSS route before a swap could run | `tests/test_resident_ledger.py`, `tests/test_loader_swap_credit.py` |
| The step time of a partial load with a LoRA before the route existed | Given up: no record holds it, and no pass redeploys the earlier build to take it | none |

**Notes for upstream ComfyUI.** Three things measured here are ComfyUI's own
behaviour on a GPU that shares the host's memory. None is filed upstream yet.

- `torch.cuda.mem_get_info` follows MemFree, not MemAvailable, on an
  integrated GPU, so `comfy.model_management.get_free_memory` falls as the
  page cache fills and every choice sized from it moves: VAE batch counts,
  cond with uncond in one forward, the classic loader's unloads (first probe
  above).
- The VAE encode estimate is about six times the measured peak on this VAE:
  13.80 GiB priced for one 2048 image against 2.28 GiB used in the driver's
  environment (3.23 GiB under torch 2.12, about four times), and 82.8 GiB
  priced for six against 12.41 GiB used in one batch (second probe).
- The sample-time memory estimate ignores the UltraTex token drop: six 2048
  views count 212,992 latent cells, 81.1 GiB on FLUX.2 Klein Base 9B in BF16,
  where the masked call holds about 90,600 rows. On a pair with 75 GiB or
  more available on each box that estimate left less than the 17,316 MB model
  on each rank.

The records are `out/review_round_2026-11-07/final_v045/rD_ultratex/` and
`rP_probes/` in the validation tree.

<a id="release-build-passes"></a>

## Dev builds on hardware, 2026-11-11 to 2026-11-14

Five passes ran on the pair after the five changes above merged. The first ran
dev `dcdbc26` (ComfyUI `4d64a8bc072b`, torch 2.15.0+cu132) from the evening
of 2026-11-11 into 2026-11-12: 33 sessions and 195 renders, with `dgxm
doctor` at 51 checks and no failure before it. It found three more faults,
and three changes followed ([below](#found-on-the-release-build)). The second
ran dev `e77694c`, which carries those three, on 2026-11-12: 13 sessions. The
third ran dev `45ffb36`, which adds the classic LoRA bake's price and the
bake in place, the same day: 13 sessions. A fourth pass ran dev `2864a7b`,
which sizes the bake's charge by format, on 2026-11-12. A fifth ran dev
`48e0509` from the evening of 2026-11-12 into 2026-11-13: 24 sessions. In
all five, the first Spark ran under its stability clock cap, max 2100 MHz;
its highest reading under load was 2093 MHz in every pass but the fourth,
where it read 2099 MHz once. The second Spark was uncapped. Neither box has
swap. Each record below names its build. None of the five is the commit
that ships. The pull request that answers what the fifth found merged into
dev on 2026-11-13 as `45e07cc`, and its proof block ran the same day
([below](#proof-block-45e07cc)). That block found three more faults, which
one more pull request answers ([below](#found-on-dev-45e07cc)); it merged
into dev the same day as `fd03947`, so `45e07cc` is not the commit that
ships either. The second proof block ran on `fd03947` the same day
([below](#proof-block-fd03947)) and found two more things
([below](#found-on-dev-fd03947)). The first is answered in dev `0f133d8`,
which part A of a third block read ([below](#proof-block-0f133d8)); the
second in dev `40af2d7`, which part B of that block read
([below](#proof-block-40af2d7)). Release test v5 then ran whole on
`40af2d7` and found one regression ([below](#release-test-v5-40af2d7)), so
`40af2d7` does not ship either. Its fix merged as `f297c70` (#192), and
that fix's proof block passed the next morning
([below](#proof-block-f297c70)), and v5 then passed whole on `f297c70`
([below](#release-test-v5-f297c70)). The apex review's fixes then merged as
`07cc636` (#195), and v5 passed whole on it on 2026-11-15
([below](#release-test-v5-07cc636)). The records are
`out/review_round_2026-11-07/reverify_v1/`,
`blockA_v1/`, `blockB_v1/`, `blockC_v1/` and `blockD_v1/` in the validation
tree.

**Controls.** Twelve prompts, one a family and one a re-queue, ran in one session with no reset
between them, so that each model change went through the new drop: FLUX.1,
Chroma, Qwen Image 2.1, LongCat, Radiance, LTX 2.3, Wan 2.1, Anima, FLUX.2
Klein 9B at six views with no masks, Boogu under `auto` and its
re-queue (answered from ComfyUI's cache, so it gives no latent of its own),
and FLUX.2 last. On `dcdbc26` each latent equals its fresh-fleet
record of dev `4180679`, with no refusal, no driver unload and no price line
in the session, and on `e77694c` and on `45ffb36` each equals it again. On
`45ffb36` the Ideogram 4 latent, the `model store [uncond]: reuse` line after
a render of another template, and the decode relief's line and latent from a
fresh fleet came back as well.
Kandinsky 5 Pro
and LTX 2.5 kept their latents on `dcdbc26` as well, and the first-use gate
read INCONCLUSIVE, nothing to gate, on both and on the shipped LTX 2.3
graph, as it had on dev `4180679`.

**The changes above, on `dcdbc26` unless a row says otherwise.**

| Change | What the run showed | Status |
|---|---|---|
| The held-rows price | UltraTex at 2048 a view rendered on uly2 and through `auto`, which resolved uly2, where dev `4180679` refused it. Both ranks logged the price line and loaded whole: 37.4 GiB in place of 81.1 at six views, 25.0 in place of 68.7 at four, 34.5 in place of 81.1 where the negative shares the conditioning, and 9.4 and 6.2 in place of 20.3 and 17.2 at 1024. One GPU loaded whole at 2048 and gave the uly2 latents at four and six views, one step and the full schedule. One GPU against stock at six views, 2048: bit-identical, one step and full (dev `4180679` read NRMS 0.00519 there). The render with no masks logged no price line and kept its latent. A true shortage still refused: with 50 GiB left on the first Spark, class C from the activation preflight before any load (37.4 GiB plus 2.8 against 30.2 available); with 60 GiB left, class C `partial_load_divergence` with nothing sampled; a 1024 render then ran on the same fleet and gave its latent | PASS. One GPU against stock at four views, 2048: NOT RUN, no four-view stock graph |
| The FSDP bake | `uly2+fsdp` rendered the UltraTex stack at 1024 and at 2048 and equals uly2, one step and full. Each rank logged `LoRA on FSDP shards: baked 148 key(s)` with no `UnbakeError`. Dropping the distill LoRA logged `baked 80 key(s) ..., restored 68` on both ranks, which is right as logged: the two LoRAs share 80 weights, so the stack that remains bakes them again. Adding it back gave the first latent. On `e77694c` the UltraTex LoRA alone, from a fresh load on `uly2+fsdp`, gave the same latent as that drop left (`baked 80 key(s) ..., restored 0`) | PASS |
| The partial-load route | A one-GPU load that ComfyUI made partial with a LoRA stack and `lora_low_rss` off logged the route line and gave the latent of the same render loaded whole, on two formats. BF16 (FLUX.2 Klein Base with the UltraTex stack, four views at 2048, 23 GiB left on the box, `dcdbc26`): `Unloaded partially: 1188.02 MB freed`, then 54 layers baked under a full load with 1.2 GiB of room; and again on `45ffb36`, 41 layers with 2.6 GiB of room, the whole load's latent. INT8 ConvRot (Wan-Animate 2, 45.7 GiB left before a fresh load, `e77694c`): `loaded partially; ... 1175.25 MB offloaded`, then 268 layers baked with 1.1 GiB of room; and again on `2864a7b` at a reading of 44.6 GiB, `loaded partially; ... 340.57 MB offloaded`, 34 layers baked with 2.6 GiB of room, low 10.97 GiB. Plain FP8 (Qwen Image, `2864a7b`, 2026-11-12, the first Spark under its clock cap, max 2100 MHz, highest reading 2099 MHz), with two stacks: at a reading of 47.8 GiB against a price of 47.7, `loaded partially; ... 64.52 MB offloaded`, 5 layers baked with 2.1 GiB of room, low 9.82 GiB; and with a second stack at a reading of 50.0 against 47.0, `2352.40 MB offloaded`, 19 layers baked with 2.3 GiB of room, low 10.74 GiB. No class C refusal in either | PASS on BF16, on INT8 ConvRot Wan-Animate 2 and on plain FP8 (Qwen Image). INT8 ConvRot p-h3-image and scaled FP8 (LTX 2.3): NOT RUN ([below](#release-build-not-run)) |
| The driver's reading | Every control above kept its latent. With a driver up, doctor's row read `reads the box as it is: 11.6 GiB free on the device, which is the 19.2 GiB available less a 7.6 GiB floor`, 51 checks and no failure; with the switch off it warned. Anima and the two pinned INT8 ConvRot graphs ([FLUX.3 Klein and MOSS-Image SFT](#own-pins-one-gpu)) each equal stock on one GPU, with the pins kept and no card. With 35 GiB left on the first Spark the driver encoded a 2048 view (its GPU figure rose 2.3 GiB) and a 1280x704, 121 frame LTX 2.3 render ran with its decode: the box's low was 16.3 GiB, with no out-of-memory line and no tiled decode. With the reading switched off the UltraTex and Anima latents and their stock twins were the same bits | PASS |
| One image a call | One latent a graph, at 1024 and at 2048, four and six views: on uly2, `uly2+fsdp` and one GPU, against stock, after a memory hold, with the reading off, and with 50 GiB left and the model already loaded. With the rule switched off the four 1024 latents of 2026-11-11 came back. Stock in the same driver equals one GPU at six views, 1024 and 2048. The driver's GPU figure peaked at 2.6 GiB across a six-view 2048 conditioning, one image's encode, where dev `4180679` peaked at 10.7 GiB. An encode of 32 images at 256 square took 0.8 s with the rule (1-minute load 0.8) and 0.4 s without it (load up to 1.8) | PASS |
| The swap credit and the drop | FLUX.1 and then the shipped LTX 2.3 template: no card, rendered, with `fits on the head once the Worker there drops flux1-dev, which frees at least 22.2 GiB; MemAvailable read 51.6 GiB`. MiniMax-H3-Image INT8 right after BF16: no card, the line naming 37.5 GiB with 33.9 GiB read. A load that does not fit after the drop (p-h3-image BF16 after FLUX.1: 119.8 GiB needed, 76.3 available) refused class C, named the 22.2 GiB drop, said it was still 21.3 GiB short and that a clear would not make room, and raised no card. After a slab-resident FLUX.1 the refusal named no drop and offered the slab card. After Ideogram 4 the line named the one model in the slot, 8.6 GiB. With the driver unload switched off the credit still admitted; with the credit switched off the load refused 4.8 GiB short and raised the card; with both off, Studio's Clear and retry cleared both Sparks and the retry rendered the first row's latent. The drop showed as a rise in available memory with no fall by a model's size before it: at a swap to Anima the box fell 1.05 GiB, the small text encoder's load, before it rose, where the dropped model is 8.64 GiB. A model in the other slot stayed loaded on `e77694c` ([below](#found-on-the-release-build)) | PASS |

The driver's reading and the one-image encode rule both stay on by default.
The reading is not what takes a box low in a video render
([below](#release-build-low-memory)), and with the encode rule each graph
gave one latent in every memory state the passes put it in.

**UltraTex, FLUX.2 Klein Base 9B in BF16 with the distill LoRA and an
UltraTex LoRA (`dcdbc26`).** Every compare here is by latent bits, and each graph has one
conditioning ([the rule](#conditioning-rule)).

| Compare | Result |
|---|---|
| uly2 against one GPU, six and four views, 1024 and 2048, one step and full | identical in seven of the eight; four views at 1024, full, ran on uly2 only |
| One GPU against stock ComfyUI in the same driver, six views, 1024 one step and 2048 one step and full | identical |
| `uly2+fsdp` against uly2, six views at 1024 and 2048, one step and full | identical |
| `lora_low_rss` on against off, one GPU and uly2 | identical |
| `auto` on the pair | resolves uly2 and gives the uly2 latent |
| cfg2, dp2 and `single` on the pair | each refuses class P before dispatch; the next render gives the uly2 latent |

Sampling time for the full schedule, uly2 a rank against one GPU, at a
1-minute load of 1.1 to 3.6 on the first Spark, the render's own processes
included: six views at 2048, 169.5 s
against 306.2 s; four views at 2048, 81.9 s against 142.9 s; six views at
1024, 23.1 s against 38.5 s. Stock on one GPU took 306.2 s wall at six views,
2048. At 2048 on the pair each Worker peaked at 27.8 GiB on its GPU at four
views and 33.0 GiB at six, and the lowest available memory was 43.3 GiB on
the first Spark and 51.8 GiB on the second. On one GPU with `lora_low_rss`
on the Worker peaked at 36.1 GiB at six views, 2048.

<a id="release-build-low-memory"></a>

**Low memory in a one-GPU video render.** The passes read available memory
on both boxes at least once a second, and ten times a second in the sessions
built to press on memory. The bar: no freeze, no out-of-memory line,
no forced tiled decode, never under 5 GiB, and every reading under 8 GiB
reported with its cause. An earlier bar, never under 8 GiB, was the test
plan's own figure and stricter than anything the product holds: a Worker
keeps 8 GiB at load time, the driver's floor is 7.6 GiB, and the prices keep
5 GiB. No reading in any of the first three passes went under 5 GiB. On dev
`48e0509` two readings went under 5 GiB
([below](#found-on-dev-48e0509)), and none in the proof block of dev
`45e07cc` went under 8 ([below](#proof-block-45e07cc)). In the first three passes five went
under 8 GiB:

| Build | Render | Low on the first Spark | Cause |
|---|---|---|---|
| `dcdbc26` | LTX 2.3 22B scaled FP8 on one GPU with a LoRA that patches every weight, `lora_low_rss` off, 121 frames, the driver still holding 7.7 GiB of the previous graph's text encoder | 6.7 GiB when the test's own watchdog, set at 8 GiB, stopped the Worker; the render had saved its frames. The third row is the same state left to run | The driver's video decode. ComfyUI logged `0 models unloaded.` and the decode ran beside the loaded Worker (34.5 GiB on the GPU, and 27.2 GiB of host memory for the backup the classic bake keeps), with 32 GiB of text encoders idle in the driver |
| `dcdbc26` | Wan-Animate 2 INT8 on one GPU, a test hold leaving 12.2 GiB | 7.8 GiB, where the same watchdog stopped the Worker after the render ended | The driver's decode under the hold |
| `e77694c` | The first row's render with the decode relief switched off | 6.2 GiB, under 8 for 5.7 s | The driver's decode: its GPU figure rose from 31.8 to 39.3 GiB, then held near 37. The watchdog was set at 4 GiB here, so this is the whole dip |
| `e77694c` | p-h3-image INT8 ConvRot with a LoRA, `lora_low_rss` off, a test hold leaving 51.9 GiB before a fresh load | 7.7 GiB, under 8 for 12 s | The Worker's load: its host copy for the classic bake rose to 22.7 GiB beside 20.8 GiB on the GPU |
| `45ffb36` | The LTX 2.3 file with its stack, `lora_low_rss` off, a test hold leaving 12.1 GiB, in the cell where neither bake fits | 7.6 GiB for 0.3 s | The Worker read the stack's 7.1 GiB into host memory beside the loaded base, just before its refusal dropped the slot |

The first row's render, taken apart on `dcdbc26`:

| State | Low on the first Spark |
|---|---|
| As above, from a fresh fleet (the driver holding no earlier encoder) | 11.63 GiB |
| The same with the driver's reading switched off | 11.41 GiB |
| The same with `lora_low_rss` on, a Spark's default | 34.47 GiB, with 7.9 GiB of anonymous memory in the Worker after the render in place of 27.2 |

All three gave the same latent. The two lows within a quarter of a GiB say
the driver's reading is not in the chain. The default LoRA setting leaves 23
GiB more.

<a id="classic-bake-memory"></a>

**What a classic LoRA bake holds (`dcdbc26`, 2026-11-12).** With
`lora_low_rss` off a Worker bakes a stack ComfyUI's classic way, and the
Worker's price had no term for it. Two short sessions read what the bake
takes, on one GPU of the first Spark under its clock cap (max 2100 MHz,
highest reading 2093 MHz): the LTX 2.3 scaled FP8 file (21.84 GiB of weights)
with its own 7.08 GiB stack and with a 0.305 GiB one, one step, cut at the
latent, each from a fresh fleet and each followed by a soft clear of the
Worker. The figures are the Worker's GPU memory in GiB, from a log written
once a second. "Rise" is the highest figure of the load and the step less the same
model's load with no stack, 22.11 GiB. With the switch on that was after the step,
at 24.36 and 30.39 GiB, above the load's end. "Stays" is what is left of the rise after the soft clear.

| Stack | `lora_low_rss` | Weights it patches | Load's end | After the soft clear | Rise | Stays | Lowest available on the box | Worker's anonymous memory after |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 7.08 GiB | off | 1660 | 34.45 | 32.76 | 12.34 | 10.65 | 20.92 | 27.18 |
| 0.305 GiB | off | 480 | 27.14 | 25.51 | 5.03 | 3.40 | 35.22 | 19.05 |
| 0.305 GiB | on | 480 | 23.76 | 22.73 | 2.25 | 0.62 | 39.29 | 1.58 |
| 7.08 GiB | on | 1660 | 30.29 | 22.58 | 8.28 | 0.47 | 39.31 | 7.88 |

Each stack gave one latent with the switch off and on. On this file the held
memory follows the number of weights a stack patches and not its size: the two
stacks are 23 times apart on disk, and their classic bakes leave 6.6 MiB a
patched weight for the large one and 7.3 MiB for the small one, about 7. With the switch on a soft clear returns
nearly all of it, though the load still rises by 2.25 and 8.28 GiB on the
way. All four loads were priced at 50.9 GiB, the price with no term, and
the first row's load took 8.7 GiB more than that price allows above its
floor. On a
p-h3-image INT8 ConvRot file, a MiniMax H3 DiT (19.53 GiB of weights), a 1.8 GiB stack that
patches 208 weights, switch off, ended its load at 21.01 GiB and read 19.92
GiB after the soft clear.

The third pass (`45ffb36`, 2026-11-12, the first Spark under its clock cap,
max 2100 MHz, highest reading 2093 MHz) read the other formats, each on one
GPU with the switch off unless a row says otherwise. "Rise" and "stays" are
as above, and are given where the record states them.

| Checkpoint and stack | Weights it patches | Load with no stack | Load's end | After the soft clear | Rise | Stays |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 Klein Base 9B in BF16 (16.91 GiB of weights), its two LoRAs, 2.27 GiB | 148 | 17.17 | 18.17 | 17.26 | 1.00 | 0.09 |
| Wan-Animate 2 in BF16 (30.54 GiB of weights), the shipped memory saver template on the pair, 0.69 GiB | 1261 | one load, not read apart | 37.92 | not read | 7.4 over the weights | not read |
| p-h3-image INT8 ConvRot, its stack | 208 | 19.77 | 20.76 | 19.92 | | |
| the same, `lora_low_rss` on | 208 | | 23.45 | 20.42 | | |
| Qwen Image plain FP8, its stack | 720 | 18.52 | 20.26 | 19.39 | | |
| the same, `lora_low_rss` on | 720 | | 20.70 | 19.36 | | |

The two BF16 rises are both under the line the price charges for them: 2.89
GiB for the first, whose stack the price counts at 121 weights from the
headers where the Worker's line reads 148, and 11.24 GiB for the second.
The INT8 ConvRot and plain FP8 rows give the readings and no rise: the
first session above and this pass read those two loads from different
baselines (the INT8 ConvRot load ended at 21.01 GiB there and at 20.76
here), so their rises do not compare, and [DESIGN](DESIGN.md)'s first table
carries earlier readings (1.21 and 0.84 GiB). The INT8 ConvRot pair and
the plain FP8 pair each gave one latent with the switch off and on. After the classic load of the LTX 2.3 stack the Worker
read 22.5 GiB allocated and 34.2 GiB reserved, and after a soft clear 21.8
and 32.5: the 10.7 GiB that stays is the allocator's reserve, not live
tensors. After the bake in place it read 21.8 allocated and 28.8 reserved,
with no weight backup in its host memory.

A price for the classic bake, and a bake in place where that price does not
fit and the identity gate has passed the combination, are built on these
rows ([DESIGN](DESIGN.md), "A LoRA stack's classic bake has a price";
[TROUBLESHOOTING #12](TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).
The charge was sized by format on dev `2864a7b`, from what each load on
record took from the box, and corrected on dev `4cc1286` after the proof
block below came up short on three rows
([found and fixed](#found-on-the-release-build)). DESIGN's second table
gives every load it rests on, each of 2026-11-12 on the pair, the first
Spark under its clock cap (max 2100 MHz, highest reading 2099 MHz).

| Format | What the price adds for the stack, from `4cc1286` | Read on `2864a7b` at the price's edge | On dev `48e0509` | Owed to a measured pass after the release |
|---|---|---|---|---|
| Scaled FP8 (LTX 2.3) | 2 GiB plus 7.5 MiB for each weight the stack patches | With the base held: the large stack at a reading of 66.8 GiB against a price of 65.1, whole, the classic latent, low 11.68 GiB; the small one at 58.2 against 56.4, whole, low 10.46 GiB. Both lows are above what the price promises (6.7 and 6.8) | Into a Worker that held no model, the file charged: 72.1 GiB asked against 73.1, whole, the classic latent, low 10.19 GiB. With the file listed twice: 79.2 against 80.3, whole, low 11.16 GiB. On a held base the file is not charged: 65.1 against 66.8, whole, low 12.33 GiB, and no second copy of the file stayed in the Worker. A tighter hold was refused at 65.1, and the same prompt queued again, which then loads base and stack in one step, at 72.1 | A file with a patched weight above 64 MiB |
| INT8 ConvRot | 2 GiB plus 4 MiB a patched weight, which covers the whole load. One recorded exception: Wan-Animate 2's INT8 ConvRot file, with any stack, is charged the 2 GiB alone while the Worker's reserve is the default 8 GiB or more, because there ComfyUI's own rule for placing a model whole kept the floor under the load | p-h3-image at a reading of 51.5 GiB against a price of 49.9: whole, both latents, low 9.25 GiB. Wan-Animate 2's whole load at a reading of 46.7 against 40.3: its latent, low 7.29 GiB, which is 4.1 under what that price promised and above the floor; the exception and the covering share both come from this row | The recorded model at the default reserve, three fresh Workers, each priced 39.6 GiB after its file against readings of 46.0 to 46.6: whole, its latent, lows 7.51, 7.68 and 7.01 GiB. At a reserve of 3 the covering share applies: 44.5 asked; refused in words against 42.8; admitted against 45.0 and 44.8, whole, lows 5.88 and 5.50 GiB. Under the edge ComfyUI loaded the model partly and the route carried it (39.6 against 44.2 and 40.3 against 44.2, lows 11.68 and 11.62). Longer clips and the same load on the pair are [below](#found-on-dev-48e0509), with what dev `45e07cc` changed for both: the exception stays in the price, and the Worker gives ComfyUI's backup up before the first step where the room left is short of what the sampler may ask | A whole load of every other INT8 ConvRot model against ComfyUI's condition. p-h3-image pays the covering share from `4cc1286`, and its edge at that price was not read |
| Plain FP8 | 2 GiB, whatever the count of patched weights | Qwen Image at a reading of 48.9 GiB against a price of 47.7: whole, its latent, low 11.16 GiB. A second stack (240 patched weights by the Worker's line) raised the Worker's host memory by 2.6 GiB with room and its GPU figure not at all; at a reading of 50.0 ComfyUI loaded it partly and the route ran in its place | Qwen Image with its stack priced 47.0 GiB after its file, whole, its latent. No load at the price's edge was read on this build | A second stack's whole classic load at its own edge |
| BF16, FP16 and FP32 | 2 GiB plus 7.5 MiB a patched weight | Not run again: the two BF16 rows above stand. Their rises on the GPU sit under the line. Read the other way, as what the whole load took from the box, the second (the Wan-Animate 2 template, on the second Spark's Worker) took 1.3 GiB more than the price covers | | Whether that 1.3 GiB is the bake or the render's own activations, which a load price does not claim |

To each of these the price adds the stack's own LoRA files, each as often
as the stack lists it, when it is read before the Worker has read them (a
load into a Worker that holds no model, and every fleet quote), and not
when it is read after (a LoRA change on a held model).

`tests/test_classic_bake_records.py` holds the price to every load in
DESIGN's table, on the reading it was priced at: it must admit the reading
on record and cover what the load took plus the floor, and for the
Wan-Animate 2 INT8 stack's whole load at the default reserve, one GPU at
81 frames as on record, it shows instead that ComfyUI's rule leaves the
floor; on the pair it did not ([below](#found-on-dev-48e0509)). The third column is of
2026-11-12, on one GPU of the first Spark under its clock cap (max 2100
MHz, highest reading 2099 MHz), each load made under a hold placed before
it. The fourth column is of dev `48e0509`, 2026-11-12 and 13, one GPU of
the first Spark under its clock cap, max 2100 MHz, highest reading 2093
MHz. On `2864a7b`, with room, the INT8 ConvRot Wan-Animate 2 file read
22.52 GiB on the GPU with no stack and 22.58 GiB with its stack of 1261
patched weights, a rise of 0.06 GiB, and the Worker's host memory rose 16.2
GiB: ComfyUI's backup of the patched weights, which by the files' headers
are 15.50 GiB.

<a id="in-place-bake-rows"></a>

**The bake in place under the gate's permission (`45ffb36`, 2026-11-12).**
The LTX 2.3 scaled FP8 file with its 7.08 GiB stack and `lora_low_rss` off,
on one GPU unless a row names the pair, the first Spark under its clock cap
(max 2100 MHz, highest reading 2093 MHz). Each row began with the base
loaded bare, unless it says otherwise.

| Cell | What the run showed |
|---|---|
| No permission: the gate holds no PASS for the combination, 30 GiB left on the box | Refused class C at the Worker's own check, naming the classic bake's share and saying `baking it in place was not tried: no identity-gate PASS for this combination's in-place bake came with this load; render it once with lora_low_rss on so the gate can prove it`. No bake in place |
| The PASS | One render with `lora_low_rss` on ran the first-use gate: PASS in 50.1 s over two proof renders, bit-identical |
| The permission present, 30 GiB left | `in-place bake permission:` in the driver log; the Worker logged `LoRA bake: the classic bake of this stack needs ... and 23.2 GiB is available, so the Worker baked it in place on the loaded model and kept no weight backup`, in 5.5 s. The latent is the classic bake's. Low 17.6 GiB. Taken twice, the same both times |
| A second stack change on the baked slot, 35 GiB left | The slot was dropped, the base loaded bare again and the new stack was baked in place, in 5.4 s |
| The permission taken away, the baked slot loaded | No permission line and no reuse of the baked slot: it was dropped and the load refused, saying no PASS came with it |
| Room for the classic bake, no hold | Admitted with no bake in place, the classic latent, low 20.3 GiB |
| An empty slot, 55 GiB left | The base loaded bare, then the stack was baked in place, in 6.0 s. The classic latent. With 60 GiB left the classic bake fitted and ran |
| Neither bake fits, 12 GiB left | Refused class C, naming both prices and the reading. Nothing sampled, and the slot was empty after |
| The pair, 30 GiB left on each box | The fleet admitted the load, and each Worker baked in place. The classic latent |
| The pair, 12 GiB left on each box | The fleet refused before dispatch for both ranks, naming both prices |
| A dual-model graph, both models loaded, a LoRA change on one (Ideogram 4) | The gate passed the pair (20.2 s). No bake in place: ComfyUI's own hot swap took the change, in 147 s on the first Spark and 140 s on the second, and the other model was reused. The latent is the gate render's |
| The same graph with the stack on the second model, 50 GiB left on each box | The fleet admitted the second model's load; each Worker had room and took the classic bake. The latent is the same as with room to spare |

The first Spark's 1-minute load inside these renders, the driver beside its
Worker: 1.09 at the gate's 50.1 s; 1.12 and 1.11 at the two bakes of 5.5 s,
1.02 at the 5.4 s one and 1.10 at the 6.0 s one; 1.41 at the pair's gate
(20.2 s) and 1.53 at the hot swap of 147 and 140 s.

Not run: a strength change on a quantized file as a hot swap on the pair
(the first Spark never had room for it beside the text encoder each new LTX
prompt builds; the refusal showed the swap's price), and a loader option
changed on a held file (the driver's loader refused for capacity before any
Worker priced it). (Addition, 2026-12-28: the first ran on
[2026-12-27](#candidate-runs-2026-12-27).)

**The decode relief (`e77694c`).** The first fault's fix has the driver free
idle text encoders before a decode that ComfyUI prices above its free memory
([TROUBLESHOOTING #12](TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)).

| Render | Low on `dcdbc26`, before the relief | Low on `e77694c` | The line |
|---|---|---|---|
| The LTX 2.3 render of the table above, the driver holding the earlier graph's encoder | 6.7 GiB | 13.0 GiB, and that low came in the Worker's load: through the decode the box stayed at 22 GiB or more | `ComfyUI priced this VAE decode at 16.1 GiB (18.1 GiB with its reserve) against 6.8 GiB free ... MemAvailable read 14.4 GiB before that and 33.4 GiB after it` |
| The Wan-Animate 2 render under its 12 GiB hold | 7.8 GiB | 10.6 GiB | `... priced this VAE decode at 5.2 GiB (7.2 GiB with its reserve) against 4.8 GiB free ... 12.4 GiB before that and 14.9 GiB after it` |
| The same LTX 2.3 render with the relief switched off | | 6.2 GiB | no relief line; doctor's row warns that the relief is off |

Each render gave the latent it gave before. On `2864a7b` (2026-11-12, the first Spark under its clock cap, max 2100 MHz, highest reading 2099 MHz) the first row's state ran again
with the classic bake's charge in the price: the load was admitted at 65.1
GiB against 67.9, the line read `priced this VAE decode at 16.1 GiB (18.1
GiB with its reserve) against 6.4 GiB free ... MemAvailable read 14.0 GiB
before that and 33.6 GiB after it`, the latent was the same and the low was
13.04 GiB, as before. On `e77694c`, after the first row's render, the next
render at another seed reused its cached conditioning and ran in 29.6 s
(the first Spark's 1-minute load 1.14, the driver beside its Worker); a
render with one word changed encoded again with the encoder the relief had
partly freed, logged a second relief line, and ran in 42.4 s, 12.8 s more
(load 2.03). The shipped LTX 2.3 template on a roomy box logged no relief
line and sampled in 39.2 s a rank, as before (load 1.77). A stock render
with a preview at every step, with 20 GiB left on the box, logged one line
saying the driver kept what it held because a sampler was running, freed
only at the final decode, and gave the bits of the same render with no
preview.

<a id="worker-context-starts"></a>

**A Worker's CUDA context when free memory is short (`2864a7b`,
2026-11-12).** A Worker makes its CUDA context at its setup, and on a Spark
the NVIDIA driver needs free memory for it: memory the page cache holds does
not count. The Worker starts on record, the first Spark under its clock cap, max 2100 MHz, highest reading 2099 MHz:

| Worker start | Free | Available | Outcome |
|---|---:|---:|---|
| One GPU, under a test hold of memory | 1.52 GiB | 44.7 GiB | The context failed |
| The same, a smaller hold | 4.61 GiB | 47.4 GiB | The context failed |
| A fresh Worker on the pair, both boxes under holds | 8.85 GiB | 50.8 GiB | The context failed, and the error took 610 s to show |
| One earlier start, on dev `45ffb36` | 8.87 GiB | | The context was made |
| After 260 GiB of files were read with nothing held | 10.6 to 11.5 GiB | 98 GiB | The context was made |
| Every held start of that block | 12.75 GiB or more | | The context was made |

At each failure the kernel log read `NV_ERR_NO_MEMORY` from the driver's
allocation of the context's main buffer, and the setup ended in `CUDA error:
out of memory` from `cuDevicePrimaryCtxRetain`. Nothing loaded, and no box
went under 5 GiB. Reading files does not by itself bring the box there:
260 GiB of model files read with nothing held took free memory from 67 GiB
to between 26 and 28 and no lower. Each failure came while a program held
tens of GiB. An ordinary GPU allocation recovers where the context does
not: a Worker that was already up began a model load with 2.4 and then 1.8
GiB free, the kernel logged `NV_ERR_NO_MEMORY` once with no context line,
and the load went on. On the pair the Worker that failed answered at once;
the other one went on waiting for it to join the group, and the driver's
clean-up of the failed setup ended only at its own limit.

From dev `48e0509` a Worker makes room for its context before its first
CUDA call, and refuses in words where the context still cannot be made
([DESIGN](DESIGN.md), "A Worker makes room for its CUDA context before it
creates one"). On that build (2026-11-12 and 13, the first Spark under its clock cap, max 2100 MHz, highest reading 2093 MHz) every Worker start with under 16 GiB free was lifted to
about 16 GiB free and made its context: eighteen starts, thirteen on one
GPU and five on the pair, from 1.1 to 15.8 GiB free, each touching 16.0 GiB
in 3.8 to 4.2 s and leaving 16.1 to 16.8 GiB free. The rows below name eleven
of them. No start took a box under 5 GiB, and no start that made room
failed.

| Cell | On dev `48e0509` |
|---|---|
| The failed one-GPU start again, under the same hold: the make-room line, free memory before the step, after the release and at the context, no context line in the kernel log, and the whole render | PASS, twice. With 4.8 GiB free and 45.1 available the Worker logged `free memory was 4.8 GiB with 45.1 GiB available, so the Worker made room for its GPU context: 16.0 GiB touched and released in 4.0 seconds; 16.1 GiB is free now`; 16.1 GiB was free at the context, which it made at once; no context line in the kernel log; the render ran and gave its latent, low 11.33 GiB. Again from 4.3 GiB free: 16.0 GiB touched in 3.8 s, the render ran. Available memory fell to 29.2 GiB at the lowest while the step held its writes |
| The same at the tightest state the step still takes | PASS for the step: from 9.8 GiB free with 22.6 available, 16.0 GiB touched in 4.2 s, 16.7 free after, and the lowest available memory inside the step was 6.83 GiB, never under 5. The model load that followed was refused at its price, as it should be with that little |
| A start under comfy-managed residency: the room, then ComfyUI's own start makes the context | The context part PASSES, three times (12.5, 9.3 and 13.0 GiB free before): the make-room line, then `16.7 GiB is free as the bootstrap makes the Worker's GPU context` (16.8 in two of them), so nothing measurable was taken back in between. Of the three renders, one was refused for a LoRA the test graph carried and two stalled for another cause ([below](#found-on-dev-48e0509)) |
| The step switched off in the failing state: the typed refusal in place of the traceback, then a plain render with no reset | NOT REACHED: with the step off the context was made every time it was tried on this build (the table below), so the typed refusal has no hardware row and is held by CPU tests. The plain render with no reset after each ran |
| A roomy start: no line and no cost | PASS: 88.9 GiB free at the start, no line, status `roomy`, the latent and the wall as before |
| An ordinary start with a full page cache: what the step costs | No hold, 6.6 GiB free with 98.2 available after many files were read: 16.0 GiB touched and released in 4.0 s. The render took 98.1 s against 90.1 and 94.1 s for two starts without the step (the first Spark's 1-minute load 1.78, 1.46 and 1.04, the driver beside its Worker) |
| A fresh pair under holds on both boxes | PASS for the context: at three pairs of holds every fresh Worker with under 16 GiB free made room and made its context at once (8.7 GiB free on the second Spark; 9.1, 1.7 and 1.1 on the first), with no kernel line and no wait. The renders took 78 to 84 s (the first Spark's 1-minute load 1.55 to 2.76, the driver beside its Worker) |

Without the step the failure is intermittent, and no figure here is a
threshold. `2864a7b` had no step: three of its starts failed (the first
table); every held start of that block made its context from 12.75 GiB
free up, and the start after 260 GiB of file reads made it with 10.6 to
11.5. On
`48e0509` with the step switched off, no start failed in four tries under
holds like the ones that had failed:

| Start with the step off, dev `48e0509` | Free | Available | Page cache | Outcome |
|---|---:|---:|---:|---|
| One GPU under a hold | 5.13 GiB | 44.83 GiB | 40.40 GiB | The context was made |
| The same, a larger hold | 10.25 GiB | 43.05 GiB | 33.52 GiB | The context was made |
| The same under comfy-managed residency, after files were read | 4.25 GiB | 44.8 GiB | 41.4 GiB | The context was made |
| The same, a hold and more reads | 14.84 GiB | 44.55 GiB | 29.61 GiB | The context was made |

The first failure on `2864a7b` read 1.52 GiB free, 44.7 available and 42.3
of page cache. In one try that state could not be built again: under a
hold, reading more files raised free memory (to 15.7 GiB), and the two
further tries were not run. So the failure needs more than little free
memory, the typed refusal has no hardware row, and CPU tests hold it.

<a id="found-on-the-release-build"></a>

**Found on `dcdbc26`, fixed, and run again on `e77694c`.**

| Found | Change | On `e77694c` |
|---|---|---|
| A one-GPU video render's decode took the box to 6.7 GiB with 32 GiB of text encoders idle in the driver ([above](#release-build-low-memory)) | The driver frees idle text encoders before a decode priced above its free memory | The same state read 13.0 GiB, and 6.2 GiB with the relief switched off |
| A loader 50 s after a finished render refused 0.1 GiB short and kept 16.0 GiB of ComfyUI's models "because a call to the Workers is still in flight". No call was: a reset earlier in the session had left its mark on the mesh the graph still carried | The busy check reads the fleet attached now ([TROUBLESHOOTING #56](TROUBLESHOOTING.md#56-minimax-h3-render-refused-activation-footprint-preflight)) | The same session, reset kept. The loader read 30.4 GiB and admitted the held MiniMax H3 load with the credit alone. The render-time check that follows, which reads the same cached mesh, then logged `driver unload: ... fits after unloading the 2 models (MiniMaxH3TEModel_, VideoVAE) ...; MemAvailable went from 30.4 GiB to 69.6 GiB, a gain of 39.2 GiB`, and the render ran. The busy sentence appeared nowhere. So the render-time unload after a reset has its row, and the loader's own unload after a reset does not. On `45ffb36` the session ran twice more, with 44.1 and 43.9 GiB left before the held load: the loader fitted both times, the render-time check unloaded the two models again (30.3 to 69.5 GiB and 30.1 to 69.3 GiB), and both renders ran with no busy sentence. On `2864a7b` twice more, with 44.1 and 43.9 GiB left: the same unload line (30.2 to 69.4 GiB and 29.4 to 68.6 GiB, a gain of 39.2 each time), both renders ran, no busy sentence |
| After one Anima render between two Ideogram 4 renders, both Ideogram 4 models loaded from disk again. The Ideogram 4 template was the one template with `sync_ulysses` off, so each move rebuilt the setup, and a rebuild unloads every model | The template leaves `sync_ulysses` on ([Ideogram4](#evidence-ideogram4)) | The Ideogram 4 latent is the one recorded with the setting off. No `topology change` line and one `setup complete` a rank. At the Anima render each Worker's GPU figure fell from 19.65 to 10.37 GiB, one model and not two, and the journal read `adopt resident` for both Ideogram 4 models across the policy switch. The next Ideogram 4 render logged `model store [uncond]: reuse` and gave the same latent |

**Found on `45ffb36`, fixed on `2864a7b`.**

| Found | Change | On `2864a7b` |
|---|---|---|
| The classic bake's charge, as first built, was one line drawn through the two LTX scaled FP8 loads and applied, with the stack's files, to every format. On `45ffb36` it refused four states that had rendered. The shipped INT8 ConvRot Wan-Animate 2 template's model and LoRA at a tight reading: 49.5 GiB asked against 44.8 available, where `e77694c` had rendered it through the partial-load route. The LTX 2.3 load with an earlier graph's text encoder held, which is the state the decode relief was proven in: 72.1 GiB asked against 68.5 available, where the load needs 60.6. And the plain FP8 Qwen Image and INT8 ConvRot p-h3-image loads near the readings where they had loaded whole on `e77694c`: 53.0 and 51.4 GiB asked, where the price before the charge asked 45.0 and 46.0 | The charge is sized by format from what each load on record took ([above](#classic-bake-memory)), and a table test holds every one of those loads under its price | All four rendered again (2026-11-12, one GPU of the first Spark under its clock cap, max 2100 MHz, highest reading 2099 MHz). The Wan-Animate 2 template's load: 40.3 GiB asked against 44.6, loaded partly, the route line, the whole load's latent, low 10.97 GiB. The LTX 2.3 load with the earlier encoder held: 65.1 against 67.9, the relief line, its latent, low 13.04 GiB. Qwen Image: 47.7 against 48.9, whole, its latent, low 11.16 GiB. p-h3-image: 49.9 against 51.5, whole, both latents, low 9.25 GiB. On the pair with room the template priced 40.3 GiB on each Worker and gave the same latent. The same block found the second charge short on three loads (next table). The template on the pair under holds ran on dev `48e0509`, where it took the first Spark under the floor ([below](#found-on-dev-48e0509)) |

**Found on `2864a7b`, fixed on `4cc1286` and `48e0509`.** The proof block of
2026-11-12 on `2864a7b` (the first Spark under its clock cap, max 2100 MHz, highest reading 2099 MHz).
The last column is of dev `48e0509`, 2026-11-12 and 13, the first Spark
under its clock cap, max 2100 MHz, highest reading 2093 MHz.

| Found | Change | On dev `48e0509` |
|---|---|---|
| The second charge left INT8 ConvRot with a fixed 2 GiB. A whole classic load of the Wan-Animate 2 file with its 1261 patched weights, at a reading of 46.7 GiB against a price of 40.3, took 39.4 GiB where that price promises 35.3. The box read 7.29 GiB at its lowest, 4.1 under the promise and above the 5 GiB floor: ComfyUI's classic bake keeps a host copy of every patched weight (the Worker's host memory was 17.8 GiB, against 1.5 after the bare load) | INT8 ConvRot is charged 2 GiB plus 4 MiB a patched weight, which covers that load. The one recorded model keeps the 2 GiB alone at the default reserve of 8 GiB or more, where ComfyUI's own condition for placing a model whole left the box 5.7 GiB at the least ([above](#classic-bake-memory); `4cc1286`) | The whole load three times at the default reserve: priced 39.6 GiB, lows 7.51, 7.68 and 7.01 GiB. At a reserve of 3 the covering share kept the floor at its own edge: 5.88 and 5.50 GiB ([above](#classic-bake-memory)) |
| The same charge left the stack's files out for scaled FP8 on every reading. Measured from the reading taken before the Worker read the file, the LTX 2.3 stack's load took 62.5 GiB against the 60.1 that its price promises from there (the load itself was priced after the file, where it passed). With the same 7.08 GiB file listed twice, loaded into a Worker that held no model, it took 69.5 against 64.8, and the Worker held both copies | The files are charged, each as often as the stack lists it, on a reading taken before the Worker reads them, and not on one taken after (`4cc1286`) | Into an empty Worker: 72.1 GiB asked against 73.1, low 10.19 GiB. The file twice: 79.2 against 80.3, low 11.16 GiB. On a held base, the file not charged: 65.1 against 66.8, low 12.33 GiB |
| The count of patched weights read from a LoRA's header missed five of ComfyUI's spellings of a LoRA pair, so one Qwen Image LoRA was counted as 1933 patched weights where the Worker counts 240. Plain FP8's charge does not use the count, so no price moved | The mapping knows those spellings (`4cc1286`) | Held by CPU tests |
| A Worker that started with little free memory could not make its CUDA context, three times ([above](#worker-context-starts)). On one GPU the render ended at once in a raw `CUDA error: out of memory` traceback; on the pair, after 610 s with no message, in the same traceback | Before its first CUDA call a Worker makes room for the context, and where the context still cannot be made the render ends in a typed refusal that names the box and both memory figures (`48e0509`; [TROUBLESHOOTING #12](TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)) | Every start with under 16 GiB free made room and made its context, on one GPU and on the pair ([above](#worker-context-starts)). The failure did not come back with the step off either, so the refusal has no hardware row |

<a id="found-on-dev-48e0509"></a>

**Found on dev `48e0509`.** The same block (2026-11-12 and 13, the first Spark under its clock cap, max 2100 MHz, highest reading 2093 MHz) found three faults that the fixes above did not
cause and do not cover. One more pull request, #186, answers them. It merged
into dev on 2026-11-13 as `45e07cc`. Its proof block ran on that commit the
same day ([below](#proof-block-45e07cc)), and the last column gives what it
read.

| Found on dev `48e0509` | Change, in dev `45e07cc` | On dev `45e07cc` |
|---|---|---|
| On the pair, the shipped INT8 ConvRot Wan-Animate 2 template at its defaults took the first Spark under the 5 GiB floor. With both boxes held to readings near 53 GiB (53.1 and 52.9), each rank priced the load at 40.3 GiB and placed the model whole; the first Spark read 4.40 GiB in sampling and 4.29 at the decode, the second 6.87. The latent was right and the render finished. At readings near 60 and 56 the lowest lows were 9.68 and 9.61 GiB. A rank on the pair takes more than one GPU does (46 to 50 GiB in sampling against 39), and each rank's Worker holds 5.35 GiB of shared buffers that one GPU does not. It is older than this release by the code: 1.4.0 priced the same load lower (37.6 GiB) and would have admitted it; 1.4.0 was not run in this state | After the cross-rank guard has found every rank whole, the ranks decide once, on the guard's own exchange. Where any rank's room above the floor is under 1.5 times ComfyUI's full estimate for the latent and no rank is unable, every rank frees ComfyUI's weight backup before the first step and trims the C library's arenas. After a free, a rank still short of 1.15 times ComfyUI's single estimate plus 1 GiB makes every rank refuse together before the first step (class C, guard `pair_backup_room`). `DGXM_DISABLE_BACKUP_FREE=1` on any rank turns the rule off for the fleet, and a pair whose Workers run two builds is refused before its first load ([DESIGN](DESIGN.md), section 5.5). Where the driver's decode is still priced above its free memory once the driver's own text encoders have given up what they can, or where it holds none, the driver also asks the Workers for their idle device pools ([DESIGN](DESIGN.md), "Before a decode priced above free memory") | Read in [the proof block](#proof-block-45e07cc): both Workers stated one build. Held to readings near 58.5, both ranks freed and the first Spark's low read 22.28 GiB, and 22.42 with only it held, where `48e0509` read 9.68 near 60 with the backup kept; in the bare-first form no rank freed at 58.3 (low 15.61) and both freed at 55.5 and 55.3 (low 12.74). Readings near 53 were not run again. The switch on one box turned the rule off for both. A fault on one rank stopped every rank 1.3 s after the load, before the first step, though that rank's own refusal reached no one. The two decodes read, Q1's and Q6's, each met their price after the driver's own free, so the Workers' pools were not asked for, and the first Spark read 10.34 and 9.99 GiB through them with the backup kept. Each Worker's GPU figure rose 7.01 and 6.76 GiB from the vote to the sampler's peak, against the need of 8.1, and a fresh rank maps more shared memory than the need counts. The first held, freed render sampled in 89.5 s against about 38 ([the proof block](#proof-block-45e07cc)), and the three faults are [below](#found-on-dev-45e07cc). No rank waited on another, every latent equals its reference, and no box went under 5 GiB |
| What a whole classic load of that template takes grows with the clip, and no price knows the clip. One GPU, the load with its stack: 36.3 GiB at 41 frames, 38.8 to 39.1 at 81, 42.2 to 42.4 at 121 (the shipped driving video's own length) and 50.5 to 52.4 at 241. The lowest reading taken was 7.06 GiB, at 241 frames from a reading of 59.4; no clip was run at its own edge, where 241 frames projects to between 4.4 and 6.3 GiB. On the pair at 241 frames with room, the ranks took 61.6 and 57.4 GiB in sampling, against 50.0 and 46.2 at 81 | On one GPU, where a whole load leaves less room above the floor than 1.5 times ComfyUI's full estimate for this latent, which grows with the clip, the Worker frees ComfyUI's backup and its patches before the first step, trims the C library's arenas, and logs MemAvailable before the free, after it and after the trim. No weight moves, and the next stack change on that model reloads it from disk. No price changes, so no price knows the clip yet. `DGXM_DISABLE_BACKUP_FREE=1` on the Worker keeps the backup and logs what the step weighed ([DESIGN](DESIGN.md), "No price knows the clip") | Read in [the proof block](#proof-block-45e07cc): at the reading where three whole loads on `48e0509` read 7.0 to 7.7 GiB, the free gave a low of 15.82; at 241 frames, at a reading of 61.5, the low read 25.07 where the backup kept projected 9.06; the BF16 warm template at its price's edge read 18.54. Each one-GPU free of the INT8 file came after two load lines of it, the form that had kept memory in the arenas, and gave back 16.1 to 16.3 GiB with its trim; no one-GPU cell read the one-load form. With the switch the backup was kept and the low read 8.97. On the LTX 2.3 load the step logged nothing and freed nothing with about 5.5 GiB of room above the floor, which is above its ask for that model, and the low read 10.51. Every latent equals its reference |
| A render with comfy-managed residency on the Worker (the Init node's widget, off in every shipped template) can stop after its model is staged and make no progress. With no status reads of the Worker, 0 of 6 renders stopped; with one read every 3 s, 3 of 6; with one every second, 3 of 6. Free memory did not decide it (one stop came with 58.5 GiB free), nor did the context step. The stall guard ended each in words; after one of them the next render was queued with no reset and ran. No stack of a stalled Worker was caught ([NOT RUN](#release-build-not-run)) | The cause as read from source: the dynamic loader called Python from inside torch's allocator lock at every device allocation, while a status read held the interpreter's lock and waited for the allocator's. The Worker now sets the loader's native log level to INFO, as ComfyUI's own process does, before the loader's hooks go in, and reads it back; and a status read touches the device only while the Worker's GPU lock is free, answering otherwise with the figures it last read, marked stale with their age ([DESIGN](DESIGN.md), "The loader's log level, and who may read the allocator") | Read in [the proof block](#proof-block-45e07cc): twelve of twelve comfy-managed renders ran on fresh Workers with status asked once a second, where the same polling stopped 3 of 6 on `48e0509`, and 9 of 19 polled renders stopped there over that night; one ran on the pair. Every bring-up read the loader's level back as INFO, no status ask timed out, and 88 of 1672 answers were stale, marked with their age |

Also recorded on that build; none of these took a box under the 5 GiB
floor:

- Readings under 8 GiB and their causes, beside the pair's above: 5.88 and
  5.50 GiB at a reserve of 3 (ComfyUI's backup of the patched weights, at
  the covering share's own edge); 5.97 (below); 6.83 inside the context
  step's own writes; 7.06 at 241 frames; 7.01, 7.51 and 7.68 in the three
  whole INT8 ConvRot loads (ComfyUI's backup of the patched weights); and
  7.31 GiB while the test itself wrote 18 GiB to wake a stalled Worker.
- The partial-load route's room rule declined once, 0.3 GiB short (8.4 GiB
  needed while baking 371 layers, 8.1 above the floor). The render ran from
  the cast-time weights, gave its latent, and read 5.97 GiB at its lowest.
  That try sat at a reading 3.3 GiB under the one planned, because the
  driver rebuilt its conditioning inside the hold; at the planned reading
  the route ran (low 11.68 GiB). That rule charged every pending layer the
  scaled FP8 share, 7.5 MiB. From dev `45e07cc` it charges each layer its
  own format's share, 4 MiB for an INT8 ConvRot layer. On that build, at a
  looser hold, the same template loaded partly and the route ran: 187
  layers with 4.9 GiB of room asked, low 11.23 GiB, the latent of the whole
  load ([the proof block](#proof-block-45e07cc), G5).
- Three rows above are second tries after a staging fault of the test: the
  LTX 2.3 load on a held base (the first hold was refused, 64.8 GiB against
  65.1), one of the three whole INT8 ConvRot loads (its first try loaded
  partly for the same rebuilt conditioning), and the route's run in the
  charge table (39.6 GiB against 44.2, low 11.68 GiB), whose first try is
  the decline just named.
- After a bare base and then its stack in one Worker, about 10 GiB of the
  second host copy stayed in the C library's per-thread arenas through a
  soft and a hard clear. The next file read used it again (a peak of 17.2
  GiB where two copies would be about 25), so it is the allocator's and not
  a leak; but it is not returned to the box. A refused load's stack, once
  released, also left its 7.6 GiB in the Worker for the 60 s it was read;
  nobody read where that memory sat. From dev `45e07cc` the Worker trims the
  arenas after it frees a backup and after every drop of a slot, the hard
  clear among them; a load's placement and a soft clear are not followed by
  a trim. On that build the same two-prompt form gave everything back: each
  free returned 16.2 to 16.3 GiB with its trim, the Worker held 1.5 to 2.1
  GiB of anonymous memory two seconds after, and the bare load that
  `48e0509` refused after a hard clear was admitted at the same hold. On the
  memory-saver template the drop's trim took 0.00 s
  ([the proof block](#proof-block-45e07cc), G2, G3, G12 and G13).

**The controls and each fix's key row on dev `48e0509`** (2026-11-12 and 13, the first Spark under its clock cap, max 2100 MHz, highest reading 2093 MHz). Dev `45e07cc` followed. Its proof block reran
three of the identity controls on the pair (FLUX.1, LTX 2.3 and Wan 2.1);
the other rows were not in its plan.

| Row | On dev `48e0509` | On dev `45e07cc` |
|---|---|---|
| The identity controls: every recorded latent | PASS: every recorded latent was met | PASS for the three it reran, FLUX.1, LTX 2.3 and Wan 2.1 at one step on both ranks, of which [the Wan 2.1 one shows nothing](#uni-pc-one-step) ([the proof block](#proof-block-45e07cc)) |
| The Ideogram 4 render after a reset, and `model store [uncond]: reuse` at the next one | PASS: its recorded latent before and after an Anima render, and the reuse line on both ranks | Not in the proof block's plan |
| The decode relief from a fresh fleet: the relief line and the latent | PASS: `ComfyUI priced this VAE decode at 16.1 GiB (18.1 GiB with its reserve) against 14.2 GiB free ... MemAvailable read 21.8 GiB before that and 25.8 GiB after it`, the latent as before | Not in the proof block's plan |
| The driver unload after a reset, the admit branch | PASS: `fits after unloading the 2 models ...; MemAvailable went from 30.1 GiB to 69.3 GiB, a gain of 39.2 GiB`, the render ran, no busy sentence | Not in the proof block's plan |
| The bake in place under the gate's permission, and its refusal without it | PASS: refused with no PASS on record, saying so; the gate then passed with no difference; with the permission `the classic bake of this stack needs 43.2 GiB here and 22.9 GiB is available, so the Worker baked it in place`, the classic latent | Not in the proof block's plan |
| The LTX 2.3 load with an earlier graph's encoder held, admitted at the new price | PASS: 65.1 GiB asked against 68.1, the relief line, its latent, low 12.70 GiB | Not in the proof block's plan |
| One UltraTex pair: six views at 1024, uly2 against one GPU | PASS: one latent on both | Not in the proof block's plan |

<a id="proof-block-45e07cc"></a>

**The proof block of dev `45e07cc`** (2026-11-13, 06:50 to 09:34 MST, both
Workers on the merged commit; the first Spark under its clock cap, max 2100
MHz, highest reading 2093 MHz under load in every render, its 1-minute load
at most 3.46 in a render, the driver beside its Worker; the second Spark
uncapped). Every held cell was staged so that, with ComfyUI's backup kept,
the last like cell's own figures projected a low of 8.0 GiB or more. The bar
is the one above, and nothing broke it: no freeze, no out-of-memory line or
Worker traceback in any saved Worker journal (16 sessions, both boxes), no
forced tiled decode, no box under 5 GiB, and no reading under 8 GiB over
every session's whole trace on both boxes, hold placements and bring-ups
included. The lowest were 8.97 GiB (G11, the backup kept by its switch),
9.99 and 10.34 (the decodes of Q6 and Q1, the backup kept) and 10.51 (G10);
the second Spark read 13.04 or more. Every latent equals its reference and
both ranks equal each other. The one-GPU cells ran the INT8 ConvRot
Wan-Animate 2 template at 81 frames with its decode taken out and its latent
saved, the form of the `48e0509` readings their projections are worked from,
unless a row says otherwise; the pair cells ran the shipped template with its
decode. A switch was set in the Worker's `worker.env` for its cell alone and
removed after it. In each free below the three figures are MemAvailable
before the free, after it and after the host trim, with the trim's seconds.
The records are `out/review_round_2026-11-07/proof_v1/` in the validation
tree.

| Cell | What it staged | What it read on dev `45e07cc` |
|---|---|---|
| G1 | One GPU: a fresh Worker after a warming bring-up, the template queued once, under a hold that left the box short of what the sampler may ask | PASS. The load came in two lines, the bare base (37.6 GiB against 49.0) and then the stack (39.6 against 46.8), so this cell read the two-load form as well, not the one-load form it was planned for; the model loaded whole. Freed: 15.8, 21.5 and 32.0 GiB (0.53 s), and the Worker held 2.06 GiB of anonymous memory two seconds after. Latent `ed026ae5dcf8`. Low 15.82 GiB, where three whole loads on `48e0509` read 7.0 to 7.7 at about this reading with the backup kept |
| G2 | The same reading, with the bare base rendered first and the stack in a second prompt in one Worker: the form in which a free on `48e0509` left about 10 GiB in the arenas | PASS. Bare 37.6 GiB against 50.0, the stack 39.6 against 47.7, whole. Freed: 16.4, 24.2 and 32.6 GiB (0.38 s), so the trim gave back 8.4 of the 16.2. Latent `ed026ae5dcf8`. Low 16.61 GiB |
| G3 | After G1, a small render of another model, then G1's graph again | NOT RUN as planned: no render left the slot held. The small render dropped the Wan slot (its trim returned 3.7 GiB, MemAvailable 42.1 to 45.8, 0.20 s), so G1's graph loaded again, whole (the stack 45.1), and freed again: 13.3, 19.9 and 29.6 GiB (0.49 s). Latent `ed026ae5dcf8`, low 13.58 GiB |
| G4 | Roomy, then the LoRA strength changed to 0.9 | PASS. Roomy: no free line, latent `ed026ae5dcf8`. At 0.9 the change swapped in place in 0.5 s with no load line; latent `d154614084cf`, the pair's latent at that strength (Q4) |
| G5 | The bare base, then its stack, under a hold looser than the route's one decline on `48e0509`, the stack queued only where the route's own sum left it 1.5 GiB | PASS. Bare 37.6 against 43.7, so the sum passed; the stack 39.6 against 42.9 loaded partly (2243.55 MB offloaded), and the route ran: 187 layers baked with 4.9 GiB of room asked by format, where the decline on `48e0509` asked 8.4. Freed: 11.2, 19.0 and 27.4 GiB (0.39 s). Latent `ed026ae5dcf8`. Low 11.23 GiB, where the decline read 5.97 |
| G6 | The BF16 warm template, roomy, on a fresh Worker | PASS. One load line, 81.1 GiB against 96.1, whole, no free. Low 24.76 GiB, so the template took 71.3. Latent `4b66125811b0` |
| G7 | The same template under a hold, at a reading of the larger of its price plus 0.3 GiB and what G6 took plus 8.0 | PASS. At a reading of 81.4 (the take plus 8.0 is 79.3): 81.1 against 82.0, whole. Freed: 18.5, 49.8 and 50.5 GiB (0.05 s). Low 18.54 GiB. Latent `4b66125811b0` |
| G8 | G7's queue again, unchanged | PASS. Reuse, no load, no free line; latent `4b66125811b0` |
| G9 | 241 frames on one GPU, under a hold | PASS. The stack 39.6 against 61.5, whole; with the backup kept that projected a low of 9.06 GiB, a projection. Freed where the sampler may ask 52.2: 29.1, 34.8 and 45.2 GiB (0.45 s). Latent `b4e0135ef7ce`, the 241-frame reference. Low 25.07 GiB. The Worker's GPU figure was 16.36 GiB at the free and 35.87 at the sampler's peak, a rise of 19.51 against the 21.0 that the pair's rule, 1.15 times ComfyUI's single estimate plus 1 GiB, gives for that latent, a margin of about 1.5 GiB (corrected 2026-12-28: the first text said 41.0, worked out from the doubled batch). Sampling took 264.53 s |
| G10 | The LTX 2.3 scaled FP8 load with its stack, under the hold of its `48e0509` row | Not as planned: no free. One load line, 72.1 GiB against 73.1, whole, and no line of the step at all, though at the load's end the box read 10.51 GiB, about 5.5 above the floor. Read after the block, from the code: the step logs nothing where the room is at or above its ask, and ComfyUI's estimate for this model puts the ask well under 1 GiB, so 5.5 GiB was room enough and the backup stayed ([DESIGN](DESIGN.md), section 5.5). Latent `77ea0385058e`. Low 10.51 GiB, where the same state on `48e0509` read 10.19 with the backup kept. So a second family has no free reading |
| G11 | G2's state with `DGXM_DISABLE_BACKUP_FREE=1` from the driver's environment (a local mesh): the same build with the step off | PASS. The switch's line read `(environment)`. The stack 39.6 against 47.8, whole, and the line said ComfyUI's weight backup is kept through the render because the step is off. Latent `ed026ae5dcf8`. Low 8.97 GiB with the backup kept. Then a hard clear: the Worker's anonymous memory went from 17.70 to 1.45 GiB two seconds after, and the trim after the store-wide drop returned 8.4 GiB (MemAvailable 42.8 to 51.2, 0.37 s) |
| G12 | The probe of `48e0509` again under its hold: the bare base, then the stack, a hard clear, then the bare prompt at the same hold, which `48e0509` refused | PASS. Bare 37.6 against 44.4; under the re-placed hold the stack 39.6 against 44.5 loaded whole, not on the route as it had on `48e0509`, and freed: 13.5, 21.3 and 29.7 GiB (0.36 s). The Worker's anonymous memory read 1.47 GiB before the hard clear and 1.46 after, where `48e0509` read 10.35 both times, and the clear's trim returned nothing. The bare prompt at the same hold was then admitted, 37.6 against 46.0, where `48e0509` refused it, asking 37.6 GiB with about 37.1 there |
| G13 | The memory-saver template as shipped, roomy, queued twice | PASS. First queue: the bare base at 69.1 GiB, the drop's line with the trim returning 0.0 GiB in 0.00 s, then the stack at 80.4. Second queue: one load at 81.1 and no drop line. Latent `4b66125811b0` both times; walls 124.1 and 106.1 s. So the trim costs no measurable time a render there |
| The controls | FLUX.1, LTX 2.3 and Wan 2.1 on the pair, one step | PASS. `5387ad6c3fb2`, `7ee1c5622a2e` and `d8426b9d527e` on both ranks, each the hash of `48e0509`. The Wan 2.1 one shows only the same starting noise ([one step of `uni_pc`](#uni-pc-one-step)), so FLUX.1 and LTX 2.3 carry this row |
| Q0 | The first pair bring-up | PASS. Both Workers stated one build, `dc057e1cf69a847b`; latent `ed026ae5dcf8` on both ranks |
| Q1 | The pair with `DGXM_DISABLE_BACKUP_FREE=1` on both boxes, both held, the third pair render of its session after a recycle | PASS for the switch: the stack 40.3 against 58.6 and 58.5; each rank said the rule is off for this fleet, set on this rank, and kept its backup. Latent `ed026ae5dcf8` on both. The first Spark's low 12.59 GiB in sampling and 10.34 at the decode. The decode relief freed the driver's one text encoder (MemAvailable 12.8 to 14.9 GiB), after which the decode met its price (7.3 GiB free against 7.2 with its reserve). On this build the relief asks the Workers only where the decode is still priced above the free reading, so their idle device pools stayed through the decode: a fault found here ([below](#found-on-dev-45e07cc)) |
| Q2 | Both boxes held, no switch | PASS. The stack 40.3 against 58.7 (first Spark) and 58.1 (second), whole, and both ranks freed, a rank's line saying it was short: 22.3, 37.7 and 38.4 GiB on the first Spark, 22.5, 38.0 and 38.7 on the second (0.03 s each), with 33.4 and 33.7 GiB of room against the 8.1 the sampler still needed. Latent `ed026ae5dcf8` on both. Lows 22.28 and 22.46 GiB, where `48e0509` read 9.68 at a reading of 59.4 with the backup kept. Each Worker's GPU figure rose from the vote to the sampler's peak by 7.01 GiB on the first Spark (16.10 to 23.11) and 6.76 on the second (16.34 to 23.11), against the need of 8.1. No decode relief line came in Q2 to Q4. Sampling took 89.52 and 89.44 s (below) |
| Q2b | The same, after the fleet rendered the bare base first | At readings of 58.3 and 58.5 no rank freed and the agreement logged nothing, as it does where no rank votes short; the record does not say whether a rank held no backup there or had the room; latent `ed026ae5dcf8`, the first Spark's low 15.61 GiB (its take 42.7 against Q2's 36.4). Held tighter, at 55.5 and 55.3, both ranks were short and freed: 23.5, 30.4 and 39.9 GiB on the first Spark and 22.7, 29.6 and 39.1 on the second (0.42 and 0.41 s), the trim giving back 9.5 of the 16.4 on each. Low 12.74 GiB, latent on both, and the same latent from its reuse at those holds |
| Q2w | Q2's queue again, unchanged | PASS. Reuse on both ranks, no load and no exchange beyond the guard's; latent `ed026ae5dcf8`; the first Spark's low 23.76 GiB. The GPU figure read 23.11 GiB at the vote and at the peak on both ranks: the warm Worker's pool already held what the forward takes. Sampling took 55.23 and 55.14 s |
| Q3 | Only the first Spark held | PASS. The first Spark (40.3 against 58.6) was short and freed: 22.4, 37.9 and 38.6 GiB. The second, roomy at 113.0, said a peer was short and freed too: 76.8, 91.9 and 92.5. Latent `ed026ae5dcf8` on both. The first Spark's low 22.42 GiB |
| Q4 | After Q3, the LoRA strength changed to 0.9 | PASS. A fresh load on both ranks and no card; the first Spark was short again and freed (19.4, 25.1 and 35.6 GiB, 0.44 s). Latent `d154614084cf` on both, the roomy pair's latent at 0.9 |
| Q6 | The switch on the second Spark alone, the first Spark held (40.3 against 58.6), the second roomy (112.4) | PASS. The first Spark's line said the rule is off for this fleet, set on a peer; the second's, set on this rank. No rank freed and nothing stalled; latent `ed026ae5dcf8` on both. The first Spark's low 9.99 GiB, at the decode with the backup kept; the relief's line read as Q1's within 0.1 GiB, and the Workers were not asked, as in Q1 |
| QF | A roomy pair with the debug fault `DGXM_FAULT_BACKUP_RANK=1` and `DGXM_ACCEPTANCE=1` in the second Spark's `worker.env` | PASS for the fleet: both ranks freed, then the fleet stopped 1.3 s after the load's end, before the first step, nothing sampled and nothing stalled. With the file gone the same graph gave `ed026ae5dcf8` on both ranks. The words fell short, a fault found here ([below](#found-on-dev-45e07cc)): the prompt showed the first Spark's peer-load refusal (class P, "a peer rank could not load or verify the model"), which says that box's journal prints its own refusal, and the second Spark's journal held the fault's two warnings and its free line and no refusal |
| S1 | Twelve comfy-managed renders of the bare INT8 graph, roomy, each on a fresh Worker, with telemetry asked once a second beside the 3 s poll | PASS. 12 of 12 ran and none stalled. Walls 82.1 s, then 58.0 to 58.1 s; latent `25b70190419f` all twelve. Every bring-up read the loader's level back as INFO (4). Of 1672 status asks none timed out and the longest took 0.447 s; 88 answers were stale, all in renders 1 and 4, their age rising to 43.9 and 45.0 s. On `48e0509` the same polling stopped 3 of 6: twelve clean by chance is about 1 in 4096 at that rate, and about 1 in 4.5 at its 95 percent lower bound of 0.12 |
| S2 | One comfy-managed render on the pair, roomy, polled once a second | PASS. It ran with no stall and no refusal; both Workers logged `native log level INFO (read back as 4)`; latent `25b70190419f` on both ranks |
| S3 | S1's polls | A stale block during the first render: `{"free_gib": 59.2, "total_gib": 121.6, "allocated_gib": 0.0, "reserved_gib": 0.0, "stale": true, "age_s": 1.8}`; a fresh one after it: `{"free_gib": 20.0, "total_gib": 121.6, "allocated_gib": 0.0, "reserved_gib": 7.6}` |
| The switches file | Each cell that set a switch wrote `worker.env` on its box, recycled, ran, removed the file and recycled again | PASS. Every check named exactly the switches set, every check after the removal found the line gone, and at the block's end no `worker.env` was on either box |
| The pair at the reading where `48e0509` read 4.29 GiB (53.1) | Both boxes held there | NOT RUN under the gate: with the backup kept the first Spark's takes at 58.6 were 48.6 (Q6) and 48.3 (Q1), which project 4.5 and 4.8 GiB at 53.1, under the 8.0 the gate asks; projections, not readings. With the free, Q2's take would project about 16.7 there, but the gate weighs the backup kept |
| Not in the block's plan | A pair refused for two builds (it needs two builds on the rig); the room check's own refusal, `pair_backup_room`, from a real shortfall (CPU tests hold it; QF drives a refusal through the same second exchange with the debug fault); a rank at its whole-load edge, and 241 frames, on the pair; the BF16 templates on the pair | Not run |
| The Workers' pool release at a decode | Planned in Q1: the relief's line with what the Workers' pools gave back | Not reached. The two decodes read on the pair, Q1's and Q6's, each met their price after the driver's own free, and this build asks the Workers only where the decode is still short ([found below](#found-on-dev-45e07cc)). Dev `fd03947` asks them whenever the relief acts, and proof block two read the release in that state ([P5-D](#proof-block-fd03947)) |

**A slow first forward after a free on a held pair: it can happen.** One
held pair render that freed its backup, Q2, sampled one step in 89.52 and
89.44 s on its two ranks, and its unchanged repeat, Q2w, in 55.23 and
55.14 s. The one later render with the second Spark held and the fleet
freeing, Q2b at readings near 55 in the bare-first form, sampled in 36.8 s.
The other held pair renders, where the backup was kept or only the first
Spark was held, took 35.0 to 41.7 s, and on `48e0509` the same template on
the pair held near 60, 56 and 53 sampled in 38.1 to 38.6 s (walls 78.1 to
84.1 s, against 132.1 for Q2). The latent was the same in every one. During
Q2 the second Spark's free memory fell to 0.8 GiB while its page cache fell
from 46.4 to 23.5 GiB. The block's own samplers took no GPU clock or power
on that box during Q2; a flight recorder that runs on both boxes read its
GPU at full clock but at 29 to 36 W through the slow phase, while the first
Spark waited for it. An analysis of the block's records after it reads the
slow phase as the kernel compacting that box's memory during the first
forward: seen directly on the first Spark in other renders, and an
inference on the second Spark in Q2.

Four staging faults of the test were found and rerun inside the
block, and the rows above are the reruns: Q2b's first try (its holds placed
with the bare model resident, so it read roomy), Q1's first run (no recycle,
so the held render reused the model), the controls' first run (their graphs'
own 20 steps), and QF's first switches file (written empty).

<a id="found-on-dev-45e07cc"></a>

**Found on dev `45e07cc`.** The proof block found three faults in the
changes it proved. One more pull request, #189, answers them; it merged into
dev on 2026-11-13 as `fd03947`, and its proof block, the second of this
release, read each change the same day ([below](#proof-block-fd03947)).

| Found on dev `45e07cc` | Change, in dev `fd03947` | On dev `fd03947` |
|---|---|---|
| When a pair refuses through its second exchange, the rank that caused it says nothing. In QF the second Spark found its model wrong after the free and raised its own refusal, but its journal shows no refusal and no one read it: the prompt carried the first Spark's generic peer-load text, which says the other box's journal prints its own refusal. The fleet itself stopped 1.3 s after the load, before the first step, with no wait | Where the fleet refuses there, the ranks share their own causes once more, so every rank's refusal leads with the words and figures of the rank that was short or wrong and names its box, and that rank logs the refusal at WARNING ([TROUBLESHOOTING #12](TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)) | Read in proof block two ([below](#proof-block-fd03947), P4): the refusal led with the second Spark's own words and the fault's cause, and that box logged it at WARNING; nothing sampled, no stall |
| The decode relief asked no Worker for its idle pool on the pair. At the decodes of Q1 and Q6 the driver's own text encoder gave the decode what its price asked (7.3 GiB free against 7.2), so the Workers were not asked for the device pool a sampler leaves reserved (6.4 GiB on record on `48e0509`), and the first Spark read 10.34 and 9.99 GiB through those decodes with the backup kept. The pair's room check carries no decode term because this ask was meant to cover it | The relief asks the Workers for their idle pools whenever it acts, and its line always says whether they released, were not asked and why, or no fleet was attached ([DESIGN](DESIGN.md), "Before a decode priced above free memory") | Read in proof block two ([below](#proof-block-fd03947), P5-D): in Q1's state two Worker actors released their idle pools (MemAvailable 14.8 to 21.0 GiB) and the first Spark's decode low read 16.08 GiB, where it had read 10.34 |
| The pair's need under-counts the first forward by the shared memory a fresh rank has yet to map. In Q2 each Worker's GPU figure rose 7.01 and 6.76 GiB from the vote to the sampler's peak against the need of 8.1, and read from the block's records after it, a fresh rank's Worker also maps about 2.7 GiB more shared memory in its first forward (of the 5.35 GiB a rank's Worker held on `48e0509`), which ComfyUI's estimate does not count | The need, and the room under which a rank counts as short, add the shared memory a rank has yet to map, worked from what its Worker maps at the vote ([DESIGN](DESIGN.md), section 5.5) | Read in proof block two ([below](#proof-block-fd03947), P5-B and P6): a fresh rank's line gave 2.8 GiB still to map, and its Worker's shared memory rose from 2.76 to 5.48 GiB seconds after; a warm rank's gave 0.1, with no rise |

<a id="proof-block-fd03947"></a>

**The proof block of dev `fd03947`** (proof block two, 2026-11-13, 13:58
to 15:53 MST, the driver and both Workers on the merged commit; the first
Spark under its clock cap, max 2100 MHz, highest reading 2093 MHz in every
render, its 1-minute load in each row; the second Spark uncapped). It proves
#189 on the merged commit: the three changes above, the still-guide price of
issue #187, and the driver's refusal of a padded H3 ring of issue #188.
Every held cell was gated as in the first block, at a projected low of 8.0
GiB or more with the backup kept. Every cell with a pass in its plan passed. No reading went under
8.0 GiB on either box; the lowest were 11.59 GiB on the first Spark, a
fresh Worker's context step (below), and 11.73 on the second, sampling with
the backup kept by the switch. No Worker traceback, no watchdog event and no
stall. The driver's figure below is its per-process device figure, read
every 100 ms; torch's own allocator figures were not read. The records are
`out/review_round_2026-11-07/proof2_v1/` in the validation tree.

| Cell | What it staged | What it read on dev `fd03947` |
|---|---|---|
| P1 | The shipped MiniMax H3 guide graph with a still guide, uly2, DynamicVRAM on, on the fleet the deploy leaves, roomy | PASS. Admitted with its 14.0 GiB guide encode and 15.9 GiB of render activations charged as alternatives, the still proved by its file. Across Add Guide's 0.89 s the driver's figure rose 0.60 GiB at most and stood 0.51 above its start when the next node began; the first Spark's MemAvailable fell 0.21 GiB at its lowest, against the 14.0 charge, and stood there, within 1 GiB of its start, when the next node began. Wall 338.3 s (load 3.42) |
| P2a | The same graph with a five-frame clip as its guide, 448x256, 121 frames, in a driver of its own, the first Spark held so the loader refuses | PASS. Held at 45.02, the loader refused, class C: 75.3 GiB needed on the first Spark against 40.8 available, the guide encode (17.0 GiB) and the render activations (11.6) charged together, and both clauses saying why in the code's words. No load or model store line on either rank. Before refusing, the driver unloaded its text encoder and video VAE (MemAvailable 26.5 to 40.8). Wall 32.0 s (load 0.97). Two earlier tries in P1's driver are readings: on a cached loader node nothing priced the clip's encode before Add Guide ran it (the driver rose 0.44 GiB, the box fell 0.58, low 45.23; [found below](#found-on-dev-fd03947)); and with only the Init node changed, so the loader ran again, it was admitted at 46.2 GiB with the guide and the activations charged together and the DiT and the text encoder not charged, why is not read, with Add Guide served from ComfyUI's cache |
| P2b | The clip graph admitted, roomy, on the warm fleet | PASS. Admitted with the guide (17.0 GiB) and the activations (11.6) charged together and no line saying "as alternatives". Across Add Guide the driver rose 1.16 GiB at most and the first Spark fell 1.22, against the 28.6 sum. Latent `92bfd3598c7f` on both ranks. Wall 16.0 s (load 1.95) |
| P3 | P1 with the driver started with `--disable-dynamic-vram` | PASS. Admitted with the two charged together because ComfyUI keeps the encode's memory until the decode. The driver's figure rose from 17871 to 22231 MiB inside Add Guide (4.26 GiB) and held that through the sampler to the decode. Wall 434.3 s (load 3.2) |
| PX | The issue's own shape (896x1152, 362 frames, a still guide, 6 steps, uly2), roomy, behind a watcher that stops it before the sampler where the projected low is under 8.0 | Admitted as alternatives, 14.0 and 25.0 GiB against 90.4 (a projected low of 65.4), and rendered. The first-use check ran two 2-step proof renders (285.85 and 286.96 s, the same latent) and then recorded INCONCLUSIVE, nothing to gate on this graph. The render sampled in 857.1 s, `86d6618d4b48` on both ranks; the first Spark's low 38.63 GiB, in the decode. Wall 1695.2 s (load 3.53) |
| P4 | The shipped INT8 Wan-Animate 2 template on the pair with the debug fault `DGXM_FAULT_BACKUP_RANK=1` and `DGXM_ACCEPTANCE=1` in the second Spark's `worker.env`, roomy | PASS. The refusal led with the second Spark's words: rank 1 found its model is not as a full load leaves it after the ranks freed their weight backup, the acceptance fault naming it ("nothing is wrong with the model"), with no "Fix the cause on that box". The second Spark logged "this rank refuses for the fleet" at WARNING. Nothing sampled, no stall, wall 48.2 s. With the file removed, a plain render gave `ed026ae5dcf8` on both ranks |
| P5-D | The same template in Q1's state: the switch on both boxes, two warm-ups, a recycle, both held for 58.6 | PASS. The relief freed the driver's text encoder (MemAvailable 12.8 to 14.8 GiB), then "2 Worker actor(s) then released their idle device pools" (14.8 to 21.0), and the decode started with 13.5 GiB free. The first Spark's decode low 16.08 GiB, where Q1 read 10.34 without the ask; sampling lows 12.64 and 11.73 with the backup kept. Latent `ed026ae5dcf8` on both ranks. Wall 106.1 s (load 2.28) |
| P5-B | The same template as a fresh fleet's first pair render, held at 59.9 and 59.8, no switch | PASS. Both ranks freed, each line giving 2.8 GiB of shared memory the rank had yet to map within a need of 10.9 (the first Spark: 23.0 GiB before the free, 38.4 after, 34.1 of room). Each Worker's shared memory read 0.04 GiB before the load, 2.76 at the line and 5.48 two to three seconds later. Lows 22.50 and 22.64. Sampling took 97.27 s. Wall 142.1 s (load 2.61) |
| P6 | After P5-B, a hard clear (the same Worker processes, 5.48 GiB of shared memory each), then the template again | PASS at the second try. At the same holds, 59.97 and 59.88 (a reading), the warm ranks were not short and kept the backup, with no line of the agreement: lows 16.72 and 21.09, sampling 39.27 s (wall 62.1 s, load 2.1). Held at 52.13 in a driver of its own, after a warm-up and a hard clear: both ranks freed with 0.1 GiB of shared memory still to map and a need of 8.2, the shared memory reading 5.48 before and after the vote; the fresh need less the warm one is 2.7, against the 2.8 the fresh ranks had to map. Lows 19.54 and 19.24; sampling 135.25 s; latent `ed026ae5dcf8` on both; the decode had room, so no relief line came. Wall 161.0 s (load 4.05) |
| P7 | The shipped MiniMax H3 text to video and audio template on the pair, forced to `ring2`, one step, 448x256, a prompt that makes the packed total odd, with no ring-pad waiver anywhere and the Sparks cleared | PASS. Refused 23.9 s after Queue, class K (`ring_pad:minimax_h3`): 4959 rows, 1 pad row, set the topology to uly2. The loader's line deferring the load came first, and neither rank logged a load, a model store line or the H3 injection line; the time was the text encoder and the mesh bring-up. Load 0.62 |
| P7b | P7's graph with the explicit Identity Gate node before the sampler | PASS. The gate node refused with the same words 0.01 s after Queue, before its proof render. Every node upstream came from P7's cache, so no mesh came up and both journals stayed empty; this did not exercise the loader deferring to a gate node downstream, which P7 carries. Load 1.24 |
| C1 to C3 | FLUX.1, the LTX 2.3 template and the Wan 2.1 template on uly2, one step | PASS. `5387ad6c3fb2`, `7ee1c5622a2e` and `d8426b9d527e` on both ranks, each its reference. The Wan 2.1 one shows only the same starting noise ([one step of `uni_pc`](#uni-pc-one-step)), so FLUX.1 and LTX 2.3 carry this row. Walls 38.0, 56.0 and 40.0 s (loads 2.46, 1.73 and 2.35) |
| Not in the block | The fold of MiniMax H3 to uly4 at four Sparks and the H3 adapter's head-count refusal (a pair cannot make either layout: CPU tests, a float64 four-way oracle and canary seam 64 hold them); Wan SCAIL's early ring refusal (a world above two); the slow first forward after a free (docs only) | Not run |

Seen on the way:
- **A fresh Worker's context step under a hold.** In P2a's own driver the
  first Spark's new Worker started during the mesh bring-up with 3.7 GiB
  free and 27.3 available, touched 16.0 GiB in 4.6 s, and the box's
  MemAvailable fell from 27.3 to 11.59 GiB and came back to 27.2. So a held
  cell that starts a fresh Worker must count that touch in its gate.
- **ComfyUI runs the loader node last in the guide graph.** On a first
  queue the text encoder loads and encodes, Add Guide runs, the mesh comes
  up, and the DGX Monarch loader runs after them. A short box pays for those
  before the loader's refusal, and "Nothing was loaded" covers the DiT
  alone.
- **The first sample after a free is slow on a held pair:** 97.27 s in P5-B
  and 135.25 s in P6's second try, against 39.27 s with the backup kept, as
  the first block read.

<a id="found-on-dev-fd03947"></a>

**Found on dev `fd03947`.** Proof block two found two more things. The
first is answered by #190, which merged into dev on 2026-11-13 as
`0f133d8`, and part A of proof block three read it the same day; the
second by #191, merged as `40af2d7` and read by part B the same day.

| Found on dev `fd03947` | Change | On the commit after it |
|---|---|---|
| Where the DGX Monarch loader node is served from ComfyUI's cache, nothing prices what a node spends on the driver's box before the sampler: P2a's first try encoded a clip guide the loader would have charged 17.0 GiB, with no price line before it. Older than #189 | In dev `0f133d8`: the driver prices such a spend where it happens (Add Guide, Reference to Video for a reference video, the stock loader nodes of a text encoder, checkpoint or model), at what the loader charges for it, and refuses before anything is spent where the spend would take the box under the loader's floor after its rescues ([TROUBLESHOOTING #82](TROUBLESHOOTING.md#82-a-minimax-h3-guide-refuses-at-the-loader-node-for-its-encode)) | Read in [part A of proof block three](#proof-block-0f133d8): a 39-frame clip refused at Add Guide under a hold with nothing encoded; stills and clips admitted live with their lines; the Init node's larger floor honoured |
| The first-use check ran two proof renders, 585.8 s at PX's shape, before it found nothing to gate on a graph with no LoRA and no slab residency | In dev `40af2d7` (#191): where the driver reads one model, no LoRA stack and no slab residency in play, the check runs no proof render and the Workers' swap cycle decides; a verdict that compared nothing no longer blocks a capacity rescue ([TROUBLESHOOTING #66](TROUBLESHOOTING.md#66-the-gate-says-inconclusive-on-a-graph-with-no-lora)) | Read in [part B of proof block three](#proof-block-40af2d7): four graphs ran no proof render and gave their reference latents; at PX's shape at one step the check took 9.6 s; the rows it wrote read clear three ways |

<a id="proof-block-0f133d8"></a>

**Part A of proof block three, on dev `0f133d8`** (2026-11-13, 18:05 to
18:45 MST, the driver and both Workers on the merged commit; the first Spark
under its clock cap, max 2100 MHz, highest reading 2093 MHz in every render,
its 1-minute load in each row; the second Spark uncapped). It proves #190:
the driver's price of a spend the loader did not charge, and the loader's
new charge for Load LTXV Audio Text Encoder. Every held cell was gated at a
projected low of 8.0 GiB or more, and no Worker was let start fresh under a
hold, so no context step could add to a held cell. No reading went under 8.0
GiB on either box; the lowest were 23.72 on the first Spark, at H3L's hold
by design, and 60.58 on the second. No Worker traceback, no watchdog event
and no refusal the block did not expect. The driver's figure is its
per-process device figure, read every 100 ms; a window runs from a node's
start to the next node's start, the rise is the driver's peak in it less its
start, and the drop is the first Spark's MemAvailable at the start less its
lowest. Torch's own allocator figures were not read. The records are
`out/review_round_2026-11-07/proof3a_v1/` in the validation tree.

| Cell | What it staged | What it read on dev `0f133d8` |
|---|---|---|
| H1 | P1's graph on a fresh driver, roomy, the loader running | PASS. The order ComfyUI ran: the text encoder's load, admitted live ("CLIPLoader loading qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors admitted: 16.8 GiB charged against 104.0 GiB of room above the 5.0 GiB floor"), then Add Guide, admitted live (14.0 GiB against 87.5), then the loader's own line. No refusal, and no line saying the loader priced the prompt. Its proof renders and render gave P1's latents, `874b94c0de7c` and `205b7951d44e`, on both ranks, so the price changes no render. Wall 340.3 s (load 2.76) |
| H2 | P1's graph again with the loader cached and Add Guide run again at the same charge | PASS. "Add Guide (MiniMax H3) for this still at 1344x768 admitted: 14.0 GiB charged against 45.9 GiB of room above the 5.0 GiB floor (MemAvailable 50.8 GiB, this process's free torch pool 0.0 GiB)", and the render completed. Across Add Guide the driver rose 0.09 GiB and the box fell 0.19. Wall 86.1 s (load 2.39) |
| H4L | A 39-frame clip at 448x256 after a recycle, roomy, priced live | PASS. Admitted at Add Guide, 49.0 GiB charged against 81.9 of room. Across its 1.24 s the driver rose 1.16 GiB and the box fell 0.68, against the 49.0 charged. Wall 38.0 s (load 1.42) |
| H3L | The same clip with the loader cached and Add Guide run again, the first Spark held at a reading of 24.0 (23.72 at Add Guide's start), placed so that the room after the rescues sits under the charge and a wrong admission would still leave more than 8.0 | PASS. Refused at Add Guide, class C (`driver_footprint_preflight`): 53.9 GiB needed on the driver's box (the 49.0 charge and the 4.85 GiB video VAE, added back after the unload) against 38.5 above the floor after ComfyUI's models were unloaded and the Workers' idle caches released; "The UNET Loader has not priced this prompt"; "Nothing was encoded". The refusal's tail named the unload of three models (MemAvailable 23.7 to 42.7 GiB) and the Workers' release (42.7 to 43.5). The driver's figure fell and the box rose across the node: nothing was encoded. Wall 2.0 s (load 1.23) |
| H4 | A 5-frame clip at 448x256, roomy | PASS. Admitted at Add Guide, 18.0 GiB charged against 71.0 of room. The driver rose 1.91 GiB, the video VAE paging back in after H3L's unload, and the box fell 1.79, against 18.0. Wall 8.0 s (load 0.82) |
| H3, 5 frames | The small clip refused under a hold | NOT RUN by the gate: a refusal needs a hold under about 6.3 GiB and the gate asks 9.8 or more, so no hold meets both. The small-clip refusal is held by CPU tests (`tests/test_driver_spend_price.py`) and canary seam 65, not by hardware |
| H5 | The p-h3-image prompt upsampler's load refused under a hold | NOT RUN by the gate: a refusal needs the room after the rescues under 25.7 GiB, and a wrong admission would read the upsampler's 18 GiB of weights, so the gate asks 26.6 or more; no hold meets both. The text encoder load's refusal is held by CPU tests and canary seam 65, not by hardware |
| H6 | The H3 image-to-video encode with a first frame and with a first and a last frame, Reference to Video with one and with two reference images, and the same with no frame, roomy, read only | Recorded, not judged (each window holds the prompt's encode too, 0.88 GiB on the driver and 0.94 on the box with the text encoder resident). First frame: +15.69 and 16.23, which includes the text encoder's reload after H3L's unload. First and last frames: +1.97 and 2.02. One reference: +1.00 and 1.02. Two references: +1.66 and 1.82. DynamicVRAM on. Walls 84 to 114 s (loads 1.81 to 2.21) |
| H7, bf16 Gemma | The LTX 2.3 template with Load LTXV Audio Text Encoder naming the distilled fp8 checkpoint and `gemma_3_12B_it.safetensors`, one step, roomy, a fresh driver, DynamicVRAM on | A reading, not a pass: charged 28.3 GiB; ComfyUI staged 25,440 MB; from 109.04 the box read 82.9 GiB at the load's end (a drop of 26.1), 79.89 at its lowest in the long prompt's encode (29.15) and 82.38 at the node's end (26.66); the driver rose 26.85 GiB. Latent `7ee1c5622a2e`, C2's. Wall 60.0 s (load 0.93) |
| H7, fp4 Gemma | The same with `gemma_3_12B_it_fp4_mixed.safetensors` | A reading, not a pass: charged 12.3 GiB; ComfyUI staged 11,200 MB; the box read 96.5 GiB at the load's end (a drop of 12.5), 93.68 at its lowest (15.37) and 96.16 at the node's end (12.88); the driver rose 12.75 GiB. Latent `83388125c98e`, another text encoder's and not compared. Wall 52.0 s (load 1.01) |
| H8 | H1's graph on a fresh driver with the Init node's `uma_reserve_gb` at 24 | PASS. Both live lines stated their room above the 24.0 GiB floor: 16.8 GiB charged against 85.0 (MemAvailable 109.0) and 14.0 against 68.8 (MemAvailable 92.7). The loader admitted; its line prints no floor. Wall 168.2 s (load 2.49) |
| H8b | P1's graph on H8's driver with `uma_reserve_gb` at 64 | PASS. The loader refused, class C, on a roomy box, its line reading 71.2 GiB MemAvailable "minus a 64.0 GiB reserve"; nothing loaded, and the box stayed at 50.8 GiB or more. The Workers kept the DiT across the Init change (adopted, not loaded). Wall 2.0 s (load 1.78) |
| H9 | A family forced on the Init node over a file whose header does not name it | PASS on CPU, not on hardware: the forced-family and header tests in `tests/test_driver_spend_price.py` on `0f133d8`, 4 passed |
| C1 to C3 | FLUX.1, the LTX 2.3 template and the Wan 2.1 template on uly2, one step | PASS. `5387ad6c3fb2`, `7ee1c5622a2e` and `d8426b9d527e` on both ranks, each its reference. The Wan 2.1 one shows only the same starting noise ([one step of `uni_pc`](#uni-pc-one-step)), so FLUX.1 and LTX 2.3 carry this row. Walls 36.0, 38.0 and 44.0 s (loads 2.39, 2.57 and 2.4) |

The ruling on H7: the load itself read at or within 0.2 GiB of its charge
with both files (26.1 against 28.3, 12.5 against 12.3), and the long
prompt's encode then added about 3 GiB on the box, which the loader charges
to no text encoder and which the 5 GiB floor is there to absorb. The charge
it replaced was the whole fp8 checkpoint, 27.5 GiB, and no text encoder:
under the bf16 file's lowest reading (29.15) and about 12 GiB over the fp4
file's (15.37). So the new charge stands, and both are recorded as
readings. (Correction, 2026-12-22: "at or within 0.2 GiB" holds for the fp4
file, which read 0.2 GiB over its charge. The bf16 file read 2.2 GiB under
its own.)

Seen on the way: the line saying the loader priced the prompt and nothing
was priced here never printed. On each first queue the loader ran last, and
on each re-queue it was cached, so every spend was priced where it happened
and that path of the code was not exercised on hardware.

<a id="proof-block-40af2d7"></a>

**Part B of proof block three.** It proves #191, the first-use check with no
proof render where there is nothing to compare, in two stages. Stage 1 ran
the graphs on dev `0f133d8`, the build without the change, as the "before";
stage 2 runs them on dev `40af2d7`, the merged commit. Every cell is roomy,
with no hold. The records are `out/review_round_2026-11-07/proof3b_v1/` in
the validation tree.

Stage 1, the "before" (dev `0f133d8`, 2026-11-13, 19:12 to 19:20 MST, the
first Spark under its clock cap, max 2100 MHz, highest reading 2093 MHz in
every render, its 1-minute load in each row; the second Spark uncapped):
each graph at seed 1113 on a fresh ledger, its own driver's output folder;
the rig's own ledger was not read or written. No reading went under 8.0
GiB, the lowest 23.53 on the first Spark in N4's check; no Worker traceback
and no watchdog event. T0 runs from Queue to the user's render's dispatch.

| Cell | What it staged | What it read on dev `0f133d8` |
|---|---|---|
| N1 | The quickstart FLUX.1 graph, 1024 square, 4 steps, on the pair under `auto` | The first-use check ran 2 proof renders in 30.0 s and recorded INCONCLUSIVE, nothing to compare (`no_material`), with no line saying no proof render ran. T0 39.27 s. Latent `0ba4e1c1d591` on both ranks. The first Spark's low 53.56 GiB across the check and 62.49 across the user's render. Wall 44.0 s (load 3.43) |
| N2 | The Z-Image Turbo template, 1024 square, 8 steps, on one Spark, in a driver of its own (a driver that has brought up a pair cannot switch to a local mesh) | The same: 2 proof renders in 17.8 s, INCONCLUSIVE. T0 25.66 s. Latent `34e76a5fc26b`. Lows 76.72 and 82.68 GiB. Wall 34.0 s (load 1.33) |
| N3 | The MiniMax H3 guide graph at 512x512 and 33 frames, 4 steps, on the pair under `auto` (Add Guide at frame 19, inside the clip) | The same: 2 proof renders in 14.6 s, INCONCLUSIVE. T0 22.93 s. The driver's latent hashes, video `c9b2992765397a05` and audio `5a38fe6d48615469`, on both ranks. Lows 34.85 and 47.83 GiB. Wall 34.2 s (load 3.05) |
| N4 | N1's graph with the Init topology set to uly2, through the loader's deferral | The same: 2 proof renders in 20.9 s, INCONCLUSIVE; the check ran because the topology had changed since N1. T0 24.13 s. Latent `0ba4e1c1d591`, N1's, since `auto` had resolved to uly2. Lows 23.53 and 41.18 GiB. Wall 30.0 s (load 3.6) |

In every cell the check wrote five ledger rows and one report row: a
RETESTING row as it began, then INCONCLUSIVE rows for the context the
render used, for the Fleet context and for the two slab siblings, the
explicit-on one and the Fleet one. The report row reads `proof_kind: none`
and `inconclusive_kind: no_material`. Each model loaded inside proof render
1, and proof render 2 and the user's render reused it.

Stage 2, on dev `40af2d7` (2026-11-13, 19:34 to 20:02 MST, the driver and
both Workers on the merged commit; the first Spark under its clock cap, max
2100 MHz, highest reading 2093 MHz in every render, its 1-minute load in
each row; the second Spark uncapped). Every cell passed. Each session was a
fresh driver on its own fresh ledger, except the restart of Leg B, which
kept Leg A's; the rig's own ledger was unchanged. Every template converted
on `40af2d7` equals its form on `0f133d8` in every graph's nodes and links.

**Leg A: the same four graphs at seed 1113 on a fresh ledger.** In every
cell no proof render ran and no cross-residency notice came; the INFO line
said the Workers' swap cycle stamped the verdict with no proof render, as
the driver read the graph (no LoRA stack, one model, a family that takes no
slab residency under `slab_weights=auto`); the closing notice said no proof
render ran and the render starts now. Between the check's start and the
user's render the Workers made the capacity agreement for the path's load,
unloaded, loaded the checkpoint once on each rank, and the driver logged
each rank's stamp (family, nothing to compare, no slab residency, setup
generation 1); the user's render reused the model. Each cell wrote one
ledger row, INCONCLUSIVE on the render's own context with the basis "worker
swap cycle, no proof render", and one report row with no proof render, where
stage 1 wrote five ledger rows. T0 runs from Queue to the user's render's
dispatch.

| Cell | Latent | T0, stage 1 against stage 2 | The check, stage 1 against stage 2 | The first Spark's low across the check, then across the render, stage 1 against stage 2 |
|---|---|---|---|---|
| N1 | `0ba4e1c1d591`, the reference, on both ranks | 39.27 against 30.10 s, 9.17 s saved | 30.0 against 20.9 s | 53.56 against 53.14 GiB; 62.49 against 62.65 (load 1.86) |
| N2 | `34e76a5fc26b`, the reference | 25.66 against 22.17 s, 3.49 s saved | 17.8 against 13.9 s | 76.72 against 76.34; 82.68 against 82.72 (load 1.1) |
| N3 | video `c9b2992765397a05` and audio `5a38fe6d48615469`, the reference, on both ranks | 22.93 against 20.43 s, 2.50 s saved | 14.6 against 11.6 s | 34.85 against 42.86; 47.83 against 55.43 (load 2.53) |
| N4 | `0ba4e1c1d591`, the reference, on both ranks | 24.13 against 23.69 s, 0.44 s saved | 20.9 against 22.1 s | 23.53 against 23.54; 41.18 against 41.48 (load 4.2) |

The saving is the two proof renders. N4 saved 0.44 s, and its check read
22.1 s against 20.9: there the path's unload and fresh load of the
checkpoint (21.6 s on the first Spark) dominate, so leaving out the renders
gains little. N4 printed no loader line at INFO, on either build; its file
loaded once and the render reused it. No low on the new path went under the
same cell's stage 1 low by more than 0.42 GiB.

**N5: block two's PX graph at one step** (the MiniMax H3 still guide,
896x1152, 362 frames, uly2, a fresh ledger). The price lines and the
loader's admission were block two's (14.0 GiB of guide encode and 25.0 of
render activations charged as alternatives). No proof render; one ledger
row and one report row, each with the basis. The check took 9.6 s, where it
took 585.8 s in block two, and T0 was 32.35 s against 608.5, 576.2 s
saved. The one-step sample took 154.2 s on the model the check had loaded;
latent video `f9f9c26b1d00ad82` and audio `4d3d72fc1e3c9096` on both ranks,
not compared, since block two ran 6 steps. The first Spark's lows 51.51 GiB
across the check and 38.88 across the render, in the decode, where block
two's read 38.63.

**Leg B: the same graphs again.** In the same driver with the ledger kept,
after a free of ComfyUI's models: N1 3.08 s from Queue to dispatch, N3 9.54
s, N4 20.52 s and N2 1.35 s, each with the line that the check keeps its
verdict, no check, no notice, no new row, and its reference latent; N3 and
N4 loaded only the model their render needs. After a driver restart on Leg
A's ledger, N1 took 16.27 s with one load on fresh Workers, no check and its
reference latent.

**Leg C: whether a verdict that compared nothing still blocks a capacity
rescue.** The ledgers were read, writing nothing, three ways: contextless,
under the row's own render context, and as the loader reads them for a
load, with a real load scope.

| Ledger | Reader | FLUX.1, MiniMax H3 and Z-Image Turbo |
|---|---|---|
| Stage 2's, written by `40af2d7` | `40af2d7` | clear, clear, clear for each |
| Stage 1's, written by `0f133d8` | `40af2d7` | unknown, unknown, clear for each: a row from an older build is not authoritative for this protocol, package version or source build, and the load's own scope clears it |
| Stage 1's | `0f133d8` | denied, denied, denied for each: an INCONCLUSIVE for a reason other than a stock reference that cannot load |
| Stage 2's | `0f133d8` | unknown, unknown, clear for FLUX.1 and MiniMax H3 |

**The controls, on a fresh ledger.** Each kept its full check:

| Control | What it read on dev `40af2d7` |
|---|---|
| C1, the Kromoss Turbo template with the template's public LoRA | The full check ran because the driver could not rule out material to compare (a LoRA stack): 2 proof renders, PASS in 24.0 s. Lows 67.78 and 68.13 GiB. Load 1.53 |
| C2, the Krea 2 template, `slab_weights` auto | The full check ran because the family takes slab residency under `auto`: 3 proof renders, the cross-residency check among them, PASS in 39.2 s, with its slab siblings. The user's render ran on stock residency, on the copy the check's stock leg left, by design (below). Lows 51.27 and 57.47. Load 1.98 |
| C3, the identity-gate template with its LoRA removed | The gate node ran its own legs and recorded INCONCLUSIVE, nothing to gate, every row marked explicit; no line about the full check. Low 43.05. Load 2.9 |

Not staged: a fall-through after the path has loaded, where a Worker
answers other than nothing to compare. It needs a fault no switch offers,
and CPU tests hold it: the last Worker call before the check stops is an
unload.

<a id="slab-pass-stock-copy"></a>

**After a slab PASS, the render on the stock copy.** In C2 the head Worker
held 3.2 GiB on the device, 17.7 GiB of shared memory and 2.3 GiB anonymous
through the check's slab proof renders, and 15.9, 5.5 and 2.4 GiB through
the stock render that followed: about 23 GiB either way, with nothing
retained after the stock load's 14.5 GiB transient. By a reading of the
code the same holds in 1.3.0 and 1.4.0, no document promised slab residency
on that render, and
the PASS proved the two residencies bit-identical, so it was recorded as
designed. (Correction, 2026-12-28: this release drops the stock copy after a slab
PASS where every rank's proof is whole, so the render loads the slab residency the
check proved ([DESIGN](DESIGN.md), "A swap over a stock resident is priced
after its drop").)

<a id="release-test-v5-40af2d7"></a>

**Release test v5 on dev `40af2d7`: a full pass that found one regression**
(2026-11-13, the main pass 20:23 to 23:19 MST and the second leg to 23:24;
both Workers on the commit; the first Spark under its clock cap, max 2100
MHz, highest reading 2093 MHz for the whole pass; the second Spark
uncapped). Every shipped template ran once on the pair, as in the release
tests before it, with the runner's own topology forced on every cell
(`uly2`, or `ring2` for Omnigen2); the second leg ran the two LoRA
templates with a public LoRA. `dgxm doctor`
read 51 checks and no failure before and after. The pass started from the
rig's own ledger, whose rows from older builds read unknown to this build,
and wrote 86 ledger rows and 57 report rows to it. The record is
`out/vetting_2026-11-03/acceptance_v5_40af2d7/` in the validation tree.

- **The result:** of 75 templates, 72 rendered, 1 ended in an error, and 2,
  the two LoRA templates, were skipped for the second leg, where both
  rendered. The error, the shipped p-h3-image template, is a regression
  against v4 (below); no other template refused, stalled or ended in an
  error where v4 rendered it.
- **Memory:** no reading under 8.0 GiB on either box. The lowest were 18.06
  GiB on the first Spark (`dgx-monarch-wan-animate2-bfloat16-warm`, which
  never runs the first-use check) and 35.92 on the second, where v4 read
  19.57 and 36.21.
- **Time:** on the 65 templates both passes rendered, v4 took 5386 s and v5
  3936 s, 1450 s less, and no template took more than twice its v4 wall.
- **The first-use check:** 44 templates ran it with no proof render, 9 ran
  the full check (a LoRA stack, a family that takes slab residency, a second
  model, or, for p-h3-image, a capacity rescue offer), 13 kept a verdict an
  earlier template of the pass wrote, 1 ran the explicit gate node, 1 held a
  PASS with no line, 1 was served from ComfyUI's cache, and 6 never run it
  (the Fleet template and the five Wan-Animate 2 templates with both
  residency switches off). On each template of a family that takes slab
  residency, the proof renders loaded slab and the user's render the stock
  copy, as that build did ([since changed](#slab-pass-stock-copy)); the next fresh load of that file loaded slab.
- **No other event:** no `driver spend price` refusal, no stall, no Worker
  traceback and no watchdog event.

**The regression: p-h3-image.** On `40af2d7` the loader deferred the
model's load to the first-use check. The driver first loaded the
template's text encoder (9.8 GiB charged) and its prompt upsampler (20.7),
each admitted with room; the check's load of the 37.7 GiB BF16 DiT was then
priced on the first Spark at 74.0 GiB available against the 84.1 a stock
load needs, 10.1 short, and a slab card was raised. The full check ran one
proof render and could not complete, and the render refused, class C
(`cross_rank_capacity`), with nothing loaded on either rank. The first
Spark read 100.1 GiB at submit, 74.08 at its lowest and 79.9 at the end.
In v4 (`79bb47e`, 2026-11-07) the DiT loaded at the loader node, before the
text models, against 106.9 GiB available, and the render succeeded in 110.0
s. The cause, as read from the records and the code: since #159
(`2eb856f`, 2026-11-07) a Sampler Custom render runs the first-use check,
so this template's model loads after about 25 GiB of text models, and the
driver's rescue that unloads its idle models runs at the render-site checks
and the check's stock leg but not at the fleet's load agreement, where this
shortfall is found. The same pass with #191 reverted fails the same way, by
that reading. So `40af2d7` does not ship, and this pass is not the
release's test.

| Found by v5 on dev `40af2d7` | Change, in dev `f297c70` (#192) | On dev `f297c70` |
|---|---|---|
| p-h3-image as shipped refuses for capacity, 10.1 GiB short on the first Spark, where v4 rendered it | Once the render site's refusing checks pass, it prices a model load still to come at the Workers' own price, and where the Worker on the driver's box would stop that load it unloads the models ComfyUI holds and asks the actors to release their caches; the Workers then decide the load as before. It refuses nothing and changes no refusal's words ([TROUBLESHOOTING #93](TROUBLESHOOTING.md#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)) | Read in [proof block four](#proof-block-f297c70): on the pair under `uly2` the driver unloaded its 2 text models before the first-use check (80.9 to 106.3 GiB) and the render completed with no card, low 31.15 GiB; on one Spark under `single` the same, 76.2 to 101.6 GiB, the Worker's stock load fitting, low 26.32 |

**Why #192.** Since #159 a Sampler Custom render runs the first-use check,
and the check defers an explicit preset's placement to its own load. So on
the first render of such a graph the model loads after the graph's text
models, and nothing freed those at that load: the driver's render-site
checks counted the deferred load as placed, and the driver's rescue did not
run where the Workers found the shortfall. Release test v5 on `40af2d7`
caught it on p-h3-image, whose text models are about 25 GiB. Putting the
rescue inside the ranks' load agreement was weighed and left out: it would
have needed an exemption from the rule that frees nothing while a render
runs, and it does nothing on one Spark, where there is no agreement. The
render-site step covers one Spark, a local mesh and a pair.

<a id="proof-block-f297c70"></a>

**Proof block four, on dev `f297c70`** (2026-11-14, 02:34 to 03:24 MST,
the driver and both Workers on the merged commit, `dgxm doctor` 51 checks
and no failure; the first Spark under its clock cap, max 2100 MHz, highest
reading 2093 MHz in every render; the second Spark uncapped). It proves #192
on the merged commit. Every cell was gated at a projected low of 8.0 GiB, and
each session ran on its own fresh ledger. R1, R4, S1, C1 and C2 passed, R2
and S2 refused as expected, and every latent with a twin in v5 equals it. No
reading went under 8.0 GiB; the lowest were 16.66 on the first Spark (C2)
and 27.26 on the second (A1). No stall, no Worker traceback, no watchdog
event. Some lows sit under their projections because those cells followed
another in the same driver with no clear between, where the projections
came from fresh drivers in v5. The records are
`out/review_round_2026-11-07/proof4_v1/` in the validation tree.

| Cell | What it staged | What it read on dev `f297c70` |
|---|---|---|
| R1 | p-h3-image as shipped on the pair under the runner's `uly2`, a fresh ledger: the regression's own cell | PASS. Before the first-use check and the first capacity line, the driver unloaded the 2 text models ComfyUI held, MemAvailable 80.9 to 106.3 GiB (`driver unload: the pending load of p-h3-image_bf16.safetensors fits after unloading the 2 models ...`); the ranks' agreement admitted the first Spark, the check took the path with no proof render, and no card was raised. The first Spark's low 31.15 GiB. Latent `4b50e17c6e04d340` on both ranks; v5 on `40af2d7` failed this cell, so it has no twin. Wall 98.5 s |
| R4 | After R1, the Sparks cleared and the ledger kept, one word added to the prompt so the text models run again, under `uly2` | PASS. An unload, MemAvailable 76.8 to 107.0 GiB, the image VAE among the models; the check kept its verdict; no card. Low 30.89 GiB. Latent `6f2cfb5c896b6586` on both ranks, a new prompt's. Wall 88.2 s |
| C1 | The LTX 2.3 image to video and audio template under `uly2` | PASS. No unload and no trim; the step's line said no Worker on this box would stop the load, so the driver frees nothing more. Latent `f74f14318e951a07`, v5's. Low 25.20 GiB. Wall 70.1 s |
| C2 | The quickstart FLUX.1 graph on the pair under `uly2` | PASS. No unload and no trim. Latent `ee70337c1ac5ff2f`, v5's. Low 16.66 GiB, after R1 to C1 in the same driver. Wall 114.1 s |
| R2 | p-h3-image under the template's `auto`, a fresh ledger | Refused as expected, at the loader: 119.8 GiB needed on the first Spark against 108.3 available, 11.5 short, with the slab card, as before; no pending-load or unload line. Low 108.13 GiB |
| R3 | The Kandinsky 5 Video Pro template under the runner's `uly2` | Passed with no unload: the first Spark had 9.0 GiB of headroom at the load and never read short. Latent `e13bad957bc8780e`, v5's. Low 21.69 GiB. Wall 138.1 s |
| A2 | The FLUX.2 template under `auto` | Passed with an unload of its text encoder, MemAvailable 64.7 to 97.7 GiB. Latent `d664f9c2c7ec4b3f`, v5's. Low 30.28 GiB. Wall 68.1 s |
| A3 | The MiniMax-H3-Image edit template under `auto` | Passed with an unload by the render-site check that predates #192, its line naming the model rather than a pending load. Latent `386c381ddaac6009`, v5's. Low 34.95 GiB. Wall 36.0 s |
| A1 | The Kandinsky 5 Video Pro template under `auto` | Passed: first the step's lines that no Worker on this box would stop the load, then the pending-load unload of the text encoder and a VAE (`driver unload: the pending load of kandinsky5pro_t2v_sft_5s.safetensors fits after unloading the 2 models ...`). Latent `e13bad957bc8780e`, v5's. Low 20.09 GiB. Wall 172.2 s |
| W1 | A1's graph at four steps, cancelled once the Workers had loaded the model, then queued again in the same driver | NOT READ. A cancel during sampling takes the heal of [TROUBLESHOOTING #87](TROUBLESHOOTING.md#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn): the interrupt took 55 s to land, and the re-queue healed the abandoned lease by recycling the mesh and loading the model cold, rendering in 312.2 s with the ranks' latents equal. The pending-load step did not act in either render. So the case it was to read, a re-queue after a cancel, stays held by CPU tests |
| L1 | The Kromoss Turbo template with its LoRA, on the pair under `auto`, a fresh ledger | PASS. No unload, trim or card; admitted with 66.3 GiB of headroom. Latent `0c23c7bdbcab5b6e`, v5's. Low 66.87 GiB. Wall 38.0 s |
| L2 | The Wan SCAIL 2 template with its LoRA, on the pair under `auto`, a fresh ledger | PASS. No unload, trim or card; the first-use check passed with 1 LoRA. Latent `fb5da80f65185e81`, v5's. Low 36.90 GiB. Wall 174.2 s |
| S2 | p-h3-image under `auto` on one Spark, a driver of its own | Refused as expected, at the loader: 119.8 GiB needed on this box against 108.3 available, 11.5 short, with the slab card; no unload line. Low 108.20 GiB |
| S1 | p-h3-image as shipped on one Spark with topology `single`, behind a hold at 104 GiB that left the render site short of the stock price | PASS. With the text models staged the render site read 76.2 GiB against the 84.1 price; the driver unloaded the 2 text models, MemAvailable 76.2 to 101.6 GiB, a gain of 25.4; the Worker's stock load fitted (`priced=84.1GiB against 101.6GiB`); no card. Low 26.32 GiB. Latent `4b50e17c6e04d340`, R1's on the pair. Wall 84.1 s |
| S3 | The quickstart FLUX.1 graph on one Spark under `auto` | PASS. No unload and no trim. Latent `ee70337c1ac5ff2f`, C2's. Low 46.59 GiB. Wall 24.0 s |

What hardware did not read for #192: the step's refusals to free where it
has no quote to ask, before the fleet's setup or after a reset with no
fleet attached, wherever a fresh Worker could price lower than the driver's
reading (a cast, a family memo, a forced family, an unread price, an
unknown family or spelling, slab possible and fitting). Tests on the real
function hold each of those; the hardware read the cases where the step
freed and where it had nothing to free.

<a id="release-test-v5-f297c70"></a>

**Release test v5 on dev `f297c70`: passed, before the apex review's fixes**
(2026-11-14, 03:29 to 06:33 MST; both Workers on the commit, ComfyUI
`4d64a8bc0`; the first Spark under its clock cap, max 2100 MHz, highest
reading 2093 MHz for the whole pass; the second Spark uncapped; neither box
rebooted). It ran right after proof block four, with the same runner as the
pass on `40af2d7`, every shipped template once on the pair with the
runner's own topology (`uly2`, or `ring2` for Omnigen2), and the second leg
for the two LoRA templates with a public LoRA, removed after. `dgxm doctor`
read 51 checks and no failure before the pass, after the main pass and after
the second leg. It started from the rig's own ledger, whose rows from the
pass on `40af2d7` read stale to this build, so every combination was checked
again. The record is `out/vetting_2026-11-03/acceptance_v5_f297c70/` in the
validation tree.

- **The result:** of 75 templates, 73 rendered and none ended in an error;
  the 2 LoRA templates were skipped in the main pass and both rendered in
  the second leg. p-h3-image, the one error of the pass on `40af2d7`,
  rendered. No template refused, stalled or ended in an error where v4
  rendered it, and the one `ring2` template rendered as before. Every
  template's first-use path matched what was written down before the pass
  but two, `dgx-monarch-kroma-t2i-upscale` and
  `dgx-monarch-minimax-h3-t2va`, written down as keeping a verdict, which
  logged no gate line, and no `driver spend price` refusal came. The record
  of the pass on `07cc636` gives the reason for each
  ([below](#release-test-v5-07cc636)).
- **Memory:** no reading under 8.0 GiB on either box, and no watchdog
  event. The lowest were 17.85 GiB on the first Spark and 35.76 on the
  second, both in `dgx-monarch-wan-animate2-memory-saver`; the pass on
  `40af2d7` read 18.06 and 35.92, and v4 19.57 and 36.21. The second leg's
  lowest were 52.96 and 72.64.
- **Against the pass on `40af2d7`:** on the 72 templates both rendered the
  walls came to 4786 s against 4647 (140 s more); Queue to the sampler node,
  on the 67 templates with both figures, 1222 s against 1233; and the
  first-use check's own seconds, on 46 templates, 632.0 against 542.6, of
  which `dgx-monarch-kroma-t2i` accounts for 84.2.
- **Against v4 (`79bb47e`):** on the 66 templates both rendered the walls
  came to 4141 s against 5496 (1355 s less), the largest drop
  `dgx-monarch-wan22-t2v`, 355.1 to 120.0 s, the largest rise 15 s, and no
  template took more than twice its v4 wall. Five templates v4 skipped for
  absent inputs, and the two MiniMax-H3-Image templates new since v4, all
  rendered.
- **The first-use check:** 45 templates ran it with no proof render, 7 ran
  the full check, 13 kept a verdict an earlier template of the pass wrote,
  and 10 logged no gate line, the two skipped templates among them. On
  FLUX.2, Krea 2, Kroma and Kroma INT8 the check passed on slab residency
  and the user's render then ran on the stock copy, as that build did (the C2
  control of part B, above; [since changed](#slab-pass-stock-copy)).
- **Two changes of path against `40af2d7`, both from #192:** p-h3-image went
  from the full check's one proof render and a refusal to no proof render
  and INCONCLUSIVE, and `dgx-monarch-flux2-t2i` from 4 proof renders to 3:
  on `40af2d7` its stock leg was first refused and ran again after the older
  render-site step unloaded the text encoder and the VAE, and on `f297c70`
  the pending-load step unloaded the same two first, so no leg was refused.
  Its wall stayed at 75 s.

**p-h3-image on `f297c70`.** Before the first-use check the driver unloaded
the 3 models ComfyUI held (the text encoder, the prompt upsampler and a
VAE), MemAvailable 74.0 to 105.4 GiB; the ranks' agreement admitted the
first Spark with 21.2 GiB of headroom, where `40af2d7` offered a rescue at
10.1 short; the check ran no proof render and recorded INCONCLUSIVE; the
user's render ran on stock residency. It rendered in 85.1 s, with 39.2 s
from Queue to the sampler node and 21.9 s of check; the first Spark read
100.2 GiB at submit and 33.38 at its lowest, the second 44.97. Its prompt
expander's Generate Text node ran. v4 rendered it in 110.0 s.

**Two walls that moved, read again after the pass.** Neither failed, and
both are recorded as readings:
- `dgx-monarch-hunyuan-video` sampled in 166.2 s on both ranks in the pass,
  where the pass on `40af2d7` read 94.8 s. Read twice more after it, each
  from a recycle and the second in a fresh driver, it sampled in 97.8 s
  both times, with neither box compacting or swapping during sampling. The
  pass's 166 s did not come back and its cause is not found: the pass ran
  no compaction, swap or disk sampler. v4 took 410.2 s on this template.
- `dgx-monarch-kroma-t2i` took 140.0 s against 55.0 on `40af2d7` (v4:
  290.1), its check 122.6 s against 38.4: the first Spark's stock load of
  the checkpoint in the cross-residency leg took 100.6 s, where its slab
  load took 11.5 s and the second Spark's loads 10.6 to 11.6 s. Read again
  after the pass, that load took 23.5 s, against 12.8 on the second Spark:
  the disk read 25.0 GB at up to 3267 MB/s with IO wait at 0.4 percent,
  while the CPU worked in the kernel and the kernel's compaction thread ran
  at a full core in 7 of 25 frames. So the load is bound by page allocation
  with compaction, not by the disk; that is a reading, not a proof, since
  the pass had no compaction sampler.

This pass cleared dev `f297c70` on 2026-11-14. The apex review's fixes then
merged as `07cc636`, and the release's test is the pass on that commit
([below](#release-test-v5-07cc636)). (Addition, 2026-12-30: that pass is a baseline.
The release's own test is the pass on the release candidate,
[below](#release-test-2026-12-30).)

<a id="release-test-v5-07cc636"></a>

(Correction, 2026-12-22: the pass below is a baseline, not the test of the
build this release ships, [above](#release-test-2026-11-04). Addition, 2026-12-30: the
release candidate's pass is [below](#release-test-2026-12-30).)

**Release test v5 on dev `07cc636`: the release's test, passed**
(2026-11-15, 16:40 to 19:46 MST; both Workers on the commit, ComfyUI
`4d64a8bc0`; the first Spark under its clock cap, max 2100 MHz, its highest
reading under load 2093 MHz and its highest of the whole pass 2099 MHz, read
twice, at 18:45:29 and 19:32:12, each with the GPU at 1 percent use, none
above 2100; the second Spark uncapped). `07cc636` is the release commit
`35bb775` with the apex review's fixes (#195). The fixes of the review of
2026-11-16 came after this pass. Both Sparks lost power at 15:06 MST
that day, came back, took a system upgrade that moved libc6 from
2.39-0ubuntu8.9 to 8.12 on both and left the kernel as it was, and
rebooted. When the pass began the first Spark had been up since 15:30:01
and the second since 15:31:40, so each file was read from a cold page cache
at its first touch. The main pass and the second leg sent the same graphs as
the pass on `f297c70`, byte for byte: every shipped template once on the
pair with the runner's own topology (`uly2`, or `ring2` for Omnigen2), then
the two LoRA templates with the same public LoRA, removed after. One added
cell for the fixes followed. `dgxm doctor` read 51 checks and
no failure four times: before the pass, after the main pass, after the
second leg and after the added cell. No row of the rig's ledger carried this
release, so every combination was checked again. The record is
`out/vetting_2026-11-03/acceptance_v5_07cc636/` in the validation tree.

- **The result:** of 75 templates, 73 rendered and none ended in an error;
  the 2 LoRA templates were skipped in the main pass and both rendered in
  the second leg. No template refused or stalled, the one `ring2` template
  rendered as before, and no `driver spend price` refusal came: the driver's
  ten spend price lines each admitted what it priced.
- **Memory:** no reading under 8.0 GiB on either box, and no watchdog
  event. The lowest were 20.98 GiB on the first Spark and 36.55 on the
  second, both in `dgx-monarch-wan-animate2-bfloat16-warm`; the pass on
  `f297c70` read 17.85 and 35.76. The second leg's lowest were 56.02 and
  70.26.
- **Against the pass on `f297c70`:** no template changed status, first-use
  path, proof render count or verdict. On the 73 templates both passes
  rendered the walls came to 4717 s against 4872 (155 s less), and no
  template took more than twice its `f297c70` wall. Six walls moved by more
  than 15 s, three each way: `dgx-monarch-kroma-t2i` 140.0 to 50.2 s,
  `dgx-monarch-hunyuan-video` 310.1 to 225.1, and
  `dgx-monarch-qwen-image21-edit-rgba` 145.1 to 110.0; and
  `dgx-monarch-quickstart` 35.0 to 60.0, `dgx-monarch-qwen-image-t2i` 40.0 to
  65.0, and `dgx-monarch-wan22-i2v` 105.0 to 140.1 (below).
- **The first-use check:** 45 templates ran it with no proof render, 7 ran
  the full check, 13 kept a verdict an earlier template of the pass wrote,
  and 10 logged no gate line. Every template's path matched what was written
  down before the pass but two: `dgx-monarch-kroma-t2i-upscale` and
  `dgx-monarch-minimax-h3-t2va` were written down as keeping a verdict and
  logged no gate line, as both did on `f297c70`. The t2va graph equals the
  mp4 graph up to the decode, so ComfyUI served it from its cache and its
  sampler did not run. `dgx-monarch-kroma-t2i-upscale` rendered on the PASS
  that `dgx-monarch-kroma-t2i`'s full check wrote earlier in the pass for
  the same model with no LoRA. The driver applies a ledger PASS without a
  gate line, and each Worker logged the grant for both sampler calls. The
  other 8 with no gate line are the two skipped templates, Fleet and the five
  Wan-Animate 2 templates, as written down.

**The walls that moved.** `wall_s` sits on a 5 s grid, so these are
execution times, split by the listener's node times, the driver's sampling
lines and the Workers' load lines, against the same records of the pass on
`f297c70`. Sampling times are the first rank's, by the driver's sampling
lines; the second rank's are within 0.1 s of them. Three got faster:
- `dgx-monarch-kroma-t2i`, 138.0 to 49.9 s, its first-use check 34.6 s
  against 122.6. The first Spark's stock load of the checkpoint in the
  cross-residency leg took 12.5 s against 100.6, so the slow load the
  `f297c70` record describes did not come back. Its slab load took 11.8 s
  against 11.5, the second Spark's two loads 11.6 s each, and each sampling
  within 0.03 s of its `f297c70` time.
- `dgx-monarch-hunyuan-video`, 305.5 to 224.6 s. Its sampler node's span was
  105.97 s against 178.38. It sampled in 95.01 s, against the 166.2 s and
  97.8 s the `f297c70` record holds for that pass and its two re-reads, so
  the slow sampling of the pass on `f297c70` did not come back here. The
  decode node took 91.10 s against 99.99; no cause was found for that 8.9 s.
- `dgx-monarch-qwen-image21-edit-rgba`, 142.6 to 108.6 s. Its sampler node's
  span was 40.45 s against 74.74. It sampled in 20.29 s against 52.17, where
  the pass on `40af2d7` read 29.97, and the first Spark's load took 4.8 s
  against 7.0. No cause found.

**Three walls that got slower, read again after the pass.** None failed,
and all three are recorded as readings. The re-read ran from 20:04 to 20:26
MST the same day, right after the pass, both Workers still on `07cc636`:
seven one-step renders in three driver sessions, each on a fresh or a
recycled mesh, wan22-i2v three times and the other two twice each, each
session starting with wan22-i2v. All seven rendered,
`dgxm doctor` read 51 checks and no failure before and after, and the first
Spark stayed under its cap, highest reading under load 2093 MHz. Samplers
read MemAvailable, the GPU's clock, power and use, and the kernel's reclaim
and compaction counters at 1 Hz on both boxes, and each RDMA rail's counters
were read before and after every render. The record is
`out/vetting_2026-11-03/acceptance_v5_07cc636/reread/`.
- `dgx-monarch-wan22-i2v`, 101.9 to 135.6 s. In the pass both experts loaded
  within 0.1 s of their `f297c70` times on both boxes. The high-noise
  expert's one-step sample took 56.11 s against 23.12 on `f297c70`, and the
  low-noise expert's 24.47 s against 22.91. Over the high-noise sampling the
  first Spark's GPU read 96.0 percent busy on average, against 95.5 on
  `f297c70`, at a mean draw of 31.1 W against 59.5 W. On each rank the cond
  batch exchange finished within 0.1 s of the start of that sampling, as in
  the other runs, so the extra seconds came after it, and both experts'
  latents were bit-identical across the pass on `f297c70`, this pass and the
  three re-reads. In the re-reads the high-noise expert sampled in 23.37 to
  23.52 s on both ranks, with the first Spark drawing 57.9 to 59.8 W on
  average and the second 78.1 to 79.1 W, no page reclaim or compaction
  during that sampling on either box, and the same RDMA byte counts in all
  three, 56.76 GB sent and received on each box. The 56.11 s did not come
  back and its cause is not found: the pass sampled the second Spark's
  memory but not its GPU's use, clock or power. It is the same kind of
  reading as hunyuan-video's on `f297c70`, which this pass did not repeat.
- `dgx-monarch-qwen-image-t2i`, 38.0 to 62.7 s, and
  `dgx-monarch-quickstart`, 33.8 to 56.4 s. In the pass the first Spark's
  load of the model file took 33.2 s and 33.1 s, against 11.2 and 11.7 on
  `f297c70`, inside a sampler node of 44.87 s against 19.93 and a loader node
  of 46.73 s against 24.71. The second Spark's loads held, 9.3 and 8.2 s
  against 9.6 and 10.5. Sampling held for quickstart, 2.95 s against 3.04,
  and took 9.28 s against 6.39 for qwen-image-t2i. The quickstart load was
  not the first Spark's first read of its file since the reboot: it had
  loaded the same file four times earlier in the pass, in 8.2 to 12.9 s. The
  qwen-image-t2i load was that box's first load of its file in the pass, but
  of the other 58 files the first Spark loaded in both passes, 53 took within
  1.3 s of their `f297c70` time at their first load. Read twice more each,
  the first Spark's loads took 11.3 and 14.8 s for qwen-image-t2i and 14.1
  and 18.0 s for quickstart, and sampling took 6.32 and 6.36 s, and 3.07 and
  3.06 s. Across each of those loads the first Spark's direct reclaim and
  compaction counters rose: across the 11.3 s load, `compact_stall` by
  19835, `pgscan_direct` by 5244180 and `allocstall_movable` by 5120. They
  did not move during sampling. The second Spark's counters rose across its
  loads too, which took 7.7 to 12.1 s. The `f297c70` record read
  kroma-t2i's slow load as bound by page allocation with compaction; here a
  sampler saw the reclaim and compaction during the loads. The pass itself
  ran no such sampler, so its 33 s loads stay readings.

**The added cell.** It stages one path of the apex review's fixes on the
pair. The shipped template
`dgx-monarch-flux3-klein-base-t2i`, as the runner sends it, changed only in
its Init node's preset (`dp2+fsdp`), its sampler (`dpm_adaptive`, a literal
`sampler_name` on the DGX Monarch KSampler) and a batch of 2, ran on the
pair; then the same graph with the template's own sampler, `euler`, as the
control.
- With `dpm_adaptive` the render refused class P at node 3, the DGX Monarch
  UNET loader, with the refusal of
  [TROUBLESHOOTING #156](TROUBLESHOOTING.md#156-dpm_adaptive-refuses-under-a-data-parallel-layout-with-fsdp),
  word for word the text the checkout's loader preflight raises on that
  graph. It took 17.6 s of execution, in a wall of 20.0 s. ComfyUI ran the
  VAE loader, the text encoder and the Init node first, and the Init node
  started the actors and set them up. The driver's log holds both ranks'
  `worker up` lines with the `dp2+fsdp` topology, which it writes when the
  Init node's setup returns, before the refusal. Each Worker's journal holds
  the Init node's setup lines and nothing after the refusal: no setup step of
  the loader's own, no model load, no sampling line and no traceback. Across
  the render MemAvailable fell from 112.1 GiB at submit to 102.2 GiB at the
  end on the first Spark, where the driver staged its 8463 MB text encoder
  and the VAE before the loader ran and an actor started, and from 114.9 to
  113.9 GiB on the second, where only an actor started.
- The control rendered in 33.0 s of execution, with the full first-use
  check, 2 proof renders and verdict PASS, and the model loaded on both
  Workers. Its Init node came from ComfyUI's cache, and the loader's own
  setup step set the actors up.
- So the cell read one path: a literal `sampler_name` refused at the UNET
  loader under `dp2+fsdp` on two Sparks. It did not read the Sampler Custom
  SAMPLER form, the refusal at the sampler or the Identity Gate node, or
  `dp2+fsdp`, `uly2+fsdp` and `cfg2+fsdp` on four Sparks or more; those stay
  NOT RUN ([above](#release-1-5-0-checks)).

<a id="release-test-2026-12-30"></a>

**The release test on the release candidate** (2026-12-30, 06:56:40 to 09:54:01 for
the main pass; a test build with the correction of text generation, on top of dev
`3aea2a9b`; ComfyUI 0.50.0, torch 2.15.0, torchmonarch 0.8.0, comfy-kitchen 0.2.45,
xFuser 0.8.0 and NVIDIA driver 580.196.11 on both Sparks, the first under its 2100 MHz
clock cap). It sent every shipped template once to both Sparks, each right after the
Workers were made new. The test changes five things in a template: the seed is 1031,
every sampler is cut to one step, the layout is `uly2`, or `ring2` for OmniGen2, the
Init node's mode is `cluster`, where the templates ship `auto`, and the four templates
that ship with `uni_pc` sample with `euler`, because one step of `uni_pc` shows nothing
of the model ([why](#uni-pc-one-step)). Those four are Wan 2.1 text to video and image
to video, Wan 2.2 TI2V 5B and SCAIL Preview. So this pass says nothing of the layouts
that `auto` chooses, of how the mode `auto` finds the Workers, or of `uni_pc`.

- **The main pass:** of 75 templates, 73 ended with success and none with an error. The
  other two, `dgx-monarch-identity-gate` and `dgx-monarch-lora-low-rss`, name LoRA
  files that a user supplies, and were skipped. 70 templates sampled on `uly2` and
  OmniGen2 on `ring2`. Fleet made its four pictures with one Worker on each Spark.
  `dgx-monarch-minimax-h3-t2va` came from ComfyUI's cache, as on 2026-11-15, because
  its graph equals the mp4 template's up to the decode.
- **The second leg**, 09:54:01 to 10:02:11 in a new ComfyUI: the two LoRA templates and
  `dgx-monarch-minimax-h3-t2va` again. All three sampled on `uly2` and ended with
  success. So every template has rendered once. The Identity Gate node read PASS
  with one LoRA, and the first-use check of `dgx-monarch-lora-low-rss` read PASS with
  two. The LoRA files were made up for this test and removed after it. They show that
  the two templates run, and say nothing about a real LoRA.
- **What it does not show:** no render was compared with one GPU, and nobody looked
  at the pictures. The script found every saved file, and no picture or
  frame that it read was of one flat colour. After its one step the picture of PixelDiT
  reads as noise. With all its steps it is one of the
  [still picture templates](#candidate-runs-2026-12-30).
- **Memory:** the lowest readings were 12.4 GiB on the first Spark, in
  `dgx-monarch-p-h3-image` while its model loaded, and 35.6 GiB on the second, in
  `dgx-monarch-wan-animate2-bfloat16-warm` and `dgx-monarch-wan-animate2-memory-saver`.
  On 2026-11-15 they were 20.98 and 36.55.
  The lowest of p-h3-image on the first Spark was 35.4 GiB then. The load of its model
  was the same: the Worker's resident memory rose to 74.3 GiB then and 75.0 GiB now,
  about twice the 37.7 GiB file. But the template then named the BF16 upsampler, and the
  driver unloaded its text models and VAE first, because the load did not fit beside
  them. With the W4A8 upsampler it fits, so the driver kept its models, with 20.1 GiB of
  GPU memory, and the reading stayed above the 5 GiB that dgx-monarch itself keeps free.
  The test's own memory watchdog was off in both legs. The second leg's lowest readings
  were 52.6 and 68.7 GiB.
- **The first-use check in the main pass:** 45 templates ran it with no proof render and
  ended INCONCLUSIVE, which is not an accuracy pass. 7 ran the full check: 6 read PASS
  and Ideogram4 INCONCLUSIVE. 13 kept a verdict that an earlier template of the pass
  wrote, and 8 logged no line of it. The record of 2026-11-15 says 10 there, because it
  counts the two skipped templates. Each template took the same path, with the same
  verdict, as on that day.
- **Against the pass of 2026-11-15:** no template of the main pass changed status. The
  times of its 73 templates came to 4701 s, against 4717 s. Between the two passes
  ComfyUI, xFuser, torchmonarch, comfy-kitchen, the NVIDIA driver and 21 of the graphs
  changed too. `dgx-monarch-cogvideox-t2v` took 105.0 s, against 45.0 s, with its
  corrected template.
- **Two warnings that the pass of 2026-11-15 did not log:** both are ComfyUI's notice
  that the test script calls addresses without `/api`. Both passes logged Fleet's notice
  that the build had no PASS of the first-use check for its model yet, so that Fleet kept
  slab residency and the low memory LoRA route off.
- **The added cell**, 12:02:21 to 12:06:43 in a third ComfyUI: a FLUX.3 Klein graph under
  `dp2+fsdp` with `euler` rendered in 37.4 s, with PASS from the first-use check. The
  cell should also show that `dpm_adaptive` is refused there, but it never asked for that.
  In a one-step graph the test now puts `euler` in place of a sampler that shows nothing
  of the model in one step, and `dpm_adaptive` is one of them. So its two graphs were the
  same, and ComfyUI took the second from its cache. CPU tests hold the refusal on this
  build. Two Sparks last showed it on 2026-11-15 on `07cc636`
  ([above](#release-test-v5-07cc636)), at the UNET loader after 17.6 s.

<a id="release-build-not-run"></a>

**NOT RUN, with the reason.**

| Row | Reason |
|---|---|
| The partial-load route on INT8 ConvRot p-h3-image | It never loaded partly. With the model already whole, holds leaving 20, 15 and 12 GiB kept it whole on `dcdbc26`, at two latent sizes, or a typed activation preflight refused first. With one hold placed before a fresh load on `e77694c`, it loaded whole with under 1 GiB to spare. One retry on `45ffb36` was refused at that build's charge (above), and on `2864a7b` the load at its price's edge was whole. Held by CPU tests. Plain FP8 Qwen Image shared this row until `2864a7b`, where it took the route twice ([above](#release-build-passes)) |
| The partial-load route on scaled FP8 (LTX 2.3) | Stayed whole under holds leaving 20, 15 and 12 GiB. A hold before a fresh load was not tried: that window is the one the classic bake does not fit in |
| An FP8-family file with a LoRA that has no room for the route and stops class C | No FP8-family load was partial with too little room for the route. The one decline on record is INT8 ConvRot Wan-Animate 2 on dev `48e0509`, which ran on ComfyUI's cast-time weights ([above](#found-on-dev-48e0509)) |
| A swap from a partly loaded model | No partly loaded model could be kept: in 24 held renders on six formats a whole model stayed whole, except the BF16 FLUX.2 Klein load under a 23 GiB hold, and the route made every partial load whole before a swap could run. Held by CPU tests |
| A swap of both slots of a dual-model graph for a larger pair | Only one Ideogram 4 pair was on either box ([held by CPU tests](#held-by-cpu-tests)) |
| The Worker switch `DGXM_DISABLE_COPY_FREE_DROP` | No pass set it: on the builds that ran it reached a Worker only through the Worker's unit. From dev `45e07cc` it is set in the Worker's `worker.env` ([held by CPU tests](#held-by-cpu-tests)) |
| The `driver unload:` wording for a released cache alone | The wording never printed in either pass ([held by CPU tests](#held-by-cpu-tests)) |
| The loader's own unload after a reset, on its admit and on its refuse-then-unload branch | NOT RUN: in five stagings on three builds the loader never refused. It fitted with the credit alone, then with no credit needed, the held prompt's conditioning being cached (above). On `2864a7b` two tries, the second with the hold 0.3 GiB tighter, both ended with the driver's unload making the load fit. A tighter hold cannot reach the refusal in this state: the unload gives back 39.2 GiB and the load asks about 30.4, so the cell needs a state where the driver holds less than the shortfall. Held by CPU tests |
| The 241 frame clip one step lower and below its edge, and the declined route at its own price's edge, dev `48e0509` | Not run: each one's projected low was under the gate set before the run (5.5 GiB for the first, 8.0 for the other two). The load at the price's own edge was refused at its reading, 39.5 GiB against 39.6 |
| The pair under readings near 53 GiB, dev `48e0509` | Not run: the block stopped at the first reading under the floor (4.29 GiB on the first Spark) |
| The two BF16 Wan-Animate 2 templates at their whole-load edge, on a pair | Not run on any build. On one GPU, dev `45e07cc` ran the warm template at its price's edge: whole, the backup freed, low 18.54 GiB ([the proof block](#proof-block-45e07cc)). The memory-saver template ran roomy only |
| The typed refusal of a Worker that cannot make its CUDA context | No hardware row: with the step off the context was made in every start tried ([above](#worker-context-starts)). Held by CPU tests |
| The step switched off in the state of the first failure, tries 2 and 3 | Not run: the one try could not build the state |
| A stack of a Worker stalled under comfy-managed residency | Not caught on dev `48e0509`: in the one session that stalled with the stack tool attached, the tool wrote no file before the session's stop ended it. Three more tries in another form, each render submitted as its driver came up, ran the same morning (2026-11-13, 04:51 to 04:58) with no stall, so they caught none. The stall's cause is read from source, not proven by a stack. On dev `45e07cc` no render of the proof block stalled, so none was taken there either |
| A second route free after a reload | Not reached: the stack loaded whole at its reading |
| The second Spark's Worker's failed setup reaching the prompt in its own words on the pair | NOT RUN. In 1.5 the driver reads the second Spark's failure between slices of its wait on the first, logs at once that the rollback waits, and raises that failure named after the rollback, still about ten minutes after the start; no pass had that Worker fail ([TROUBLESHOOTING #12](TROUBLESHOOTING.md#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)). Held by CPU tests |
| A comfy-managed pair render with no LoRA on a rank short of 1.5 times ComfyUI's estimate | NOT RUN. In 1.5 neither rank weighs ComfyUI's dynamic patcher's backup, as one GPU never did: no `pair backup` line and no `pair_backup_room` refusal. Held by CPU tests on stock ComfyUI's dynamic load |
| A warm Worker's next render where its idle device pool covers the ask its room alone does not | NOT RUN. In 1.5 the pool counts in the short test, on one GPU and on the pair: the backup is kept and no `freed ComfyUI's weight backup` line shows. Held by CPU tests |
| A classic LoRA stack change over a slot whose drop copies weights to the host first | NOT RUN. In 1.5 neither bake is chosen or priced with what that drop returns, so a higher reading never refuses what a lower one admitted. Held by CPU tests through the Worker's quote |
| A strength change on a quantized file as a hot swap on the pair; a loader option changed on a held file | The first ran on [2026-12-27](#candidate-runs-2026-12-27). Neither ran as staged in the third pass: the first was refused at the swap's price for lack of room on the first Spark, the second at the driver's loader before any Worker priced it ([above](#in-place-bake-rows)) |

## Memory calibration

GB10 host and GPU allocations share one physical pool. A CUDA-allocated
weight count is not total memory pressure: CPU LoRA backups, load staging,
driver text encoders/VAEs, activation storage and retained allocator memory
also consume it. CPU offload alone does not release this pool.

| Measurement | Result and use |
|---|---|
| Stock full placement | FP8-mixed Flux2 33.02 GiB reached 2.08 times file size during placement. The price rounds up to 2.1 times file plus 5 GiB. Older 1.85 pricing did not cover the full placement. |
| Partial-load margin | BF16 Flux2 (60.02 GiB) on slab, 512 px, 2026-09-03: batch 1 on one Spark rendered and ended with 12.5-13.2 GiB available; batch 2 on dp2 ended at 11.0 GiB on the first Spark and refused at the partial-load guard. The two do not bracket ComfyUI's threshold: the batch-1 loads were partial too (55-56 GiB counted as offloaded), because ComfyUI did not yet count slab weights as loaded, and one rank renders like that. The 5-GiB base floor does not replace per-render activation/driver pricing. |
| Low-RSS LoRA | A near-full-coverage Krea2 BF16 stack held 23.88 GiB CPU backup beside 23.88 GiB GPU weights. Merge-and-free removed the backup; lazy restoration/swaps took 14-16 s versus 90-157 s for reloads, with equal fresh-bake output. |
| Slab weights | Krea2 24.5-GiB load readiness was 20.1 s versus 26.0 s classic; retained dirty arena was zero versus 18-23 GiB, a reading from before the host trim after frees (#186). On 2026-11-13 (40af2d7), the shipped Krea 2 template on a pair (the first Spark under its clock cap, max 2100 MHz, highest reading 2093 MHz), its head Worker held 3.2 GiB on the device, 17.7 GiB of shared memory and 2.3 GiB anonymous through the gate's slab proof renders, and 15.9, 5.5 and 2.4 GiB through the stock render that followed: about 23 GiB either way, with nothing retained after the stock load's 14.5 GiB transient. INT8/FP8 LoRA first-use comparisons passed with maximum latent difference zero. |
| Managed pinned staging | A 39.13-GiB BF16 file cost 2.29 times file size with pinned staging. Removing the pinned budget reduced the measured cost to 1.27 times. The larger configuration killed a 60.02-GiB load; no safe capacity claim follows from that attempt. |
| Managed versus stock LTX 2.5 | World 1 BF16 960x544x121, one step: equal video/audio latents, decoded frames and waveform; available-memory minima 48.37 versus 17.31 GiB. BF16 activation casts explain equality despite 290 stored FP32 tables. World 2 and INT8 were not measured. |

Chroma FP8-mixed ran two one-step Euler renders at 128x128
on two ranks with Ulysses, 16 synthetic zero-conditioning tokens, a fixed
seed and no LoRA. Hard Clear VRAM separated the renders. Each residency's
fresh-load output matched its own first output exactly; this was not a
managed-versus-stock fidelity comparison.

Hard clear emptied both model stores and ComfyUI's loaded-model cache.
PyTorch CUDA allocations fell to about 0.03 GiB per actor. Process RSS
remained about 8.6 GiB under comfy-managed residency, from a 1.2-GiB
baseline; the stock control retained about 8.4 GiB after its first clear.
Separate diagnostics found no surviving tracked model, patcher, parameter
or aimdo buffer objects. The residual process memory was not specific to
comfy-managed residency, and these checks do not identify all its owners.
Resetting the attached mesh retires those actor processes when their retained
memory is needed. These small repeat/reload checks do not establish full
host-memory recovery, a sustained multi-prompt soak or other model scopes.

Capacity checks identified further limits. An injected Flux2 slab
cleanup failure kept its resource owned and refused a second load; a fresh
fault-off process loaded and unloaded normally. Flux2 BF16-to-FP8 casting
completed a load/unload with all live parameters slab-backed after annex
cache release: 171 FP8 and 128 BF16 parameters, 22.38-GiB sampled minimum
available memory and 90.69-GiB maximum RSS. This had no sampler or fidelity
comparison and is not an absolute peak or general capacity price.
A DP2 batch-2 FP8-mixed load completed without partial-load divergence in
55.76 s, with sampled minima 25.97/56.2 GiB; DP outputs are intentionally
different. A BF16 FSDP-to-auto transition rendered the predecessor then
refused the 131.0-GiB stock price before either new load, leaving no resident
model. It validates the guard, not the old crash or a stock-reference result.

Flux2 BF16 and FP8-mixed Ulysses+FSDP one-step controls
completed in 48.039/46.037 s, with prices 39.812/44.625 GiB and sampled
memory minima 24.859/64.409 and 41.96/81.90 GiB. The direct FP8 wrap retained
16.5 GiB per rank without host-row materialization; sparse traces cannot
refit the 1.20 full-copy bound. Separate campaign results include
61 passing no-LoRA INT8 FSDP cells on two ranks: 30 Krea2, 30 Chroma and
one Ideogram4. Worker journals confirm quantized parameters sharded as
stored bytes. The recorded decoded outputs matched their resident references.
This establishes execution for those configurations, not a measured peak
for the 1.20 full-file bound or acceptance at its floor.

Four direct production guard checks passed under real
anonymous-memory pressure. The tests used measured available memory, kept
at least 32 GiB available and loaded no model weights. Each refusal left
about 4.54 GiB of projected headroom, below the required 5 GiB.

| Guard | Available memory | Required memory | Result |
|---|---:|---:|---|
| Flux2 stock final wall | 73.884 GiB | 74.343 GiB | Initial resolution passed; the final wall refused after memory was allocated. |
| H3 BF16 managed, pinned staging disabled | 66.265 GiB | 66.729 GiB | Managed guard refused. |
| LTX driver load window | 94.799 GiB | 95.258 GiB | Driver guard refused. |
| H3 INT8 driver resident window | 46.755 GiB | 47.217 GiB | Driver guard refused. |

All pressure allocations were freed. The driver checks used a real owned
mesh, confirmed empty model slots before and after, and completed recycle.
These are hardware guard-integration results, not a full loader race or a
render under pressure. They do not fit a capacity coefficient or measure the
1.20 full-file bound. The live checkpoint-copy race and damaged real-ledger
capability-context tests remain CPU-only.

An earlier low-memory LoRA prototype let ComfyUI unload while its backup
dictionary contained sentinels; a sentinel reached a real weight and the
dtype/shape guard forced a clean reload. The implemented swap keeps ComfyUI
load management out of that operation. Rebuilding a baked quantized wrapper
from file metadata also failed identity (maximum latent difference 2.53);
the slab path preserves the live wrapper's layout and parameters instead.
These failures explain why those apparently simpler alternatives are absent.

A file-backed slab requires low-RSS mode and is disabled for FSDP. Real
compilation also disables it because compiled FP8 GEMM rejected host-backed
addresses. Known compile-no-op families retain their ordinary residency
policy. These measurements do not cover every model/LoRA/precision.

Slab LoRA baking temporarily allocates patched keys before reabsorption.
Header-based pricing matched Krea2's 271 targets at 23.88 GiB compute width.
Flux2 mapped 106 of 170 targets; unresolved fused names conservatively price
the whole file. Narrow quantized keys are charged at stored width. A same-base
stock resident adopted for a slab-auto hot swap receives the measured swap
credit; its controlled run completed with available memory never below 16 GiB.

MemAvailable already excludes shared-memory slabs on the tested kernel.
Across 544 retained samples:

```
MemAvailable - MemFree = 1.0054*(Cached - Shmem) + 0.0025*Shmem - 0.735 GiB
RMS residual 0.229 GiB; maximum 0.745 GiB; Shmem range 0.00-63.52 GiB
```

Subtracting Shmem again would count the same allocation twice. The
[retained corpus](../tests/fixtures/meminfo_credit_corpus.jsonl) and
[regression tests](../tests/test_capacity_memory.py) check the accounting.
A 33.10-GiB hidden pinned-staging delta is charged separately. Dirty/writeback
cost has no measured calibration yet; neither it nor a generic cache haircut
is inferred from these samples.

<a id="capacity-checks-2026-11-05"></a>

### Capacity checks (2026-11-05)

These ran on the pair with ComfyUI `8a98ecf58` and torch 2.12.0+cu132, one
step at seed 1031 from fresh fleets unless a line says otherwise, with the
head's 2100 MHz cap applied once and its unit off, SM 2080 to 2093 MHz under
load, and the sibling uncapped. Dev `91fd15f` ran the Old model in the way
card and dev `7c3eecb` the cast price, the same-slot swap credit and the box
names.

**Old model in the way, on `91fd15f`.** On a fresh fleet neither
qwen-image-t2i beside a held flux1-dev nor LTX 2.3 beside a held LongCat
image model on the head's local fleet refused, so those two checks held the
head short with a fixed balloon. wan-animate2-base-quality beside flux1-dev
needed none: it refused 4.4 GiB short on the head and raised the card. Each
time the card carried its title, risk, evidence, Clear and retry and Always
clear and retry; Clear and retry reset both Sparks in 3.8 s, or the local
fleet's one box in 1.8 s, and the next queue rendered. Always clear and
retry, set from the panel's toggle and from `DGXM_ALLOW_CLEAR_RETRY=1`,
cleared once inside the render and rendered, so the clear joined that
render's wall: 110 to 112 s, against 24.0 s for the refusal, 3.8 s for the
click and 84.1 s for the render by hand. On that build the card and the
refusal named a box by its configured host name or address. On `7c3eecb`,
after #143, every card, refusal and log line under the agreement's guard
said the head, the sibling or this box, and the only host name a user could read was
the Worker's own stock wall on a one-Spark fleet
([TROUBLESHOOTING #53](TROUBLESHOOTING.md#53-a-render-failed-and-the-panel-is-asking-for-one-click)),
which #147 has since changed to say "here", with the box's name in front of
it on the pair only.

**What a clear gives back.** The card credits a short box the stock
resident's file plus the actor's anonymous memory above what it held at its
first load. After one template a clear returned 33.3 GiB on the head against
about 24 GiB credited, the 22.2 GiB flux1-dev file and 1.7 GiB. After four
templates on one Worker generation, the head's figure by that rule read
6.0 GiB, from the 53.6 GiB its refusal printed for a cleared box; each actor's
RSS growth exceeded it
by the 6.0 GiB of shared memory every actor holds, and the clear returned
37.7 GiB on the head and 61.5 GiB on the sibling against 28.2 and 52.0 GiB
credited. The rule errs low, so the card shows less often, never wrongly.
(Correction, 2026-12-22: "never wrongly" says what these clears read, one after
one template and one after four on one Worker generation. No other load was
measured.)
After the same four loads the sibling's actor kept 29.9 GiB by that rule
against the head's 6.0 GiB.

**A slab resident in the way.** A stock load of the BF16 Wan-Animate 2 base
over a 33.02 GiB Flux 2 slab in the same slot was admitted with no refusal
and no card, twice, the second time with the head held at 20.1 GiB. The
first time the agreement admitted it with 19.1 GiB to spare over its
69.1 GiB price, where the 1 Hz reader had shown the head at 49.2 GiB just
before. Within 2 s the actor's shared memory, the slab and the 6 GiB every
actor holds, fell from 39.06 to 6.04 GiB, and within 4 s MemAvailable rose
from 49 to 88 GiB, before the host copy grew. The record does not show
whether the slab
was dropped before the quote read the box. No refusal priced over a slab
resident was reached.

**Cast loads and the same-slot credit, on `7c3eecb`.** The Wan 2.2
text-to-video release-test cell casts both FP16 stages to bf16 at the
loaders. Stage 2's load over stage 1's resident was priced as the credited
swap, 34.3 GiB, where `91fd15f` had admitted it with its headroom unstated;
the in-process drop returned 31.9 GiB within a second, and the Worker's own
ladder read 90.2 GiB after it. With the head held near 12 GiB, stage 2
refused before any rank loaded, class C, 11.5 GiB available and 22.8 GiB
short, and no watchdog fired; on `91fd15f` the same load had been admitted
unpriced and the vetting watchdog killed the head actor at 7.5 GiB. Two warm
re-queues, whose loaders ComfyUI cached, loaded each stage at its sampler over
the other's resident, each admitted at the credited price with no card.
wan-animate2-base-quality beside a held flux1-dev, which refused with the card
on `91fd15f`, was admitted with no card: the drop of flux1-dev returned
26.9 GiB within a second, more than its 22.2 GiB file. qwen-image-t2i beside
flux1-dev, with the head held short, no longer reaches the card either: the
swap over flux1-dev is credited the file, so wherever a clear would make room
the credited load already fits. Short of that it refused 4.1 GiB short with
no card and said a clear would not make room: 45.0 GiB needed on the head
against about 40.5 GiB on a cleared box.

**What a stock load keeps afterwards.** On `7c3eecb` a stock load with no
LoRA left its actor about 3 GiB of anonymous memory: one rank placing the
37.7 GiB p-h3-image DiT rose to 44.5 GiB during the load and held 3.1 GiB
after it, and on the pair the Wan 2.2 cell's actors held 3.5 GiB. On
`91fd15f` the same one-rank load had kept 34.5 GiB. A load with a LoRA kept
33.6 to 34.0 GiB, ComfyUI's backup of the weights its LoRA patches
([Wan-Animate 2](#evidence-wan-animate-2)).

**A cached loader on a re-queue.** In one driver, a second queue of the
p-h3-image template, its loader's inputs unchanged, ran no loader node:
ComfyUI's cache kept the node's output, so the loader's graph price did not
run. The upsampler loaded on the driver beside the resident DiT and the
replay rendered, because the head had 52.8 GiB free. On that build no node
priced the driver's models for such a queue; the sampler now runs the
loader's price for them
([TROUBLESHOOTING #52](TROUBLESHOOTING.md#52-driver-side-footprint-preflight-refused-a-render)),
which no hardware run has checked yet.

<a id="host-memory-2026-11-06"></a>

### Host memory after a load (2026-11-06)

These ran on the pair on dev `79bb47e` with ComfyUI `8a98ecf58` and torch
2.15.0+cu132, one step at seed 1031 on uly2 from fresh fleets, with the head's
2100 MHz cap applied once and its unit off, SM 2093 MHz under load, and the
sibling uncapped; a 1 Hz reader on each host logged MemAvailable and every GPU
process's anonymous, file and shared resident memory. They check the fix of
[TROUBLESHOOTING #146](TROUBLESHOOTING.md#146-a-worker-keeps-a-dropped-models-host-memory-and-the-next-load-is-priced-short),
which sets `MIMALLOC_PURGE_DELAY=0` for every actor and the driver.

| template | result | wall | head MemAvailable at submit, at the end, lowest | head actor anonymous memory: fresh, peak during placement, after the render | sibling actor after |
|---|---|---|---|---|---|
| kandinsky5-video-pro | rendered | 364.3 s | 110.6, 51.2, 24.3 GiB | 0.50, 77.5, 1.82 GiB | 1.80 GiB |
| flux1-t2i, then a second queue | rendered | 48.0 s, then 2.0 s | 110.7, 66.6, 58.2 GiB | 0.45, 45.5, 1.95 GiB | 1.96 GiB |
| wan-scail | rendered | 176.2 s | 110.7, 52.9, 39.5 GiB | 0.47, 62.6, 1.94 GiB | 1.92 GiB |
| wan-animate2-bfloat16-warm, a BF16 base plus its LoRA | rendered | 132.1 s | 110.5, 25.4, 19.7 GiB | 0.49, 61.7, 33.92 GiB | 33.91 GiB |

Every actor's `UMA posture` line on both hosts ended with `host_purge_delay=0`.
In each session the actor's anonymous memory fell back under 4 GiB within 3
to 6 s of its peak, as the placement finished, and sat at 1.8 to 1.95 GiB
through the render and after it, a fresh actor's floor being about 0.5 GiB;
with flux1-dev placed, the head actor had held 15.0 and 16.1 GiB on torch
2.15.0 before the fix (2026-11-06) and 2.5 GiB on torch 2.12.0 (2026-11-05).
The peak during the placement, 1.92 to 2.05 times the file, is the host copy the
loader reads and places from, which the loader's price charges; the fix does
not change it. The kandinsky5-video-pro cell is the 08:13 pass's error path:
the head journal shows the file loaded twice, the loader placed it, the stale
identity gate dropped it, and proof render 1 loaded it again, and the re-price
that had read 83.0 GiB against 89.9 GiB admitted the load with 11.0 GiB to
spare; the gate recorded INCONCLUSIVE, nothing to gate on a stock template,
and the render completed. The reload itself is the loader-time placement
meeting the first-use ceremony, a separate inefficiency. The Wan-Animate 2 row
keeps 33.9 GiB after the load on each box, the figure of torch 2.12 on
2026-11-05: ComfyUI's backup of the patched BF16 weights for the held base
plus LoRA, which the held-backup credit prices, not the allocator.

**The kroma-t2i load, checked twice (2026-11-07).** After the
[release test](#release-test-2026-11-04)'s one slow load, the same file loaded
through explicit stock residency on a fresh fleet in 13.4 s (the render
38.0 s) and, after a slab load of it in 11.3 s (the render 34.0 s), again in
12.4 s (the render 18.0 s), the actor at 1.8 GiB after each; the pass's
234.1 s was not reproduced. Records: `out/rss_retention_2026-11-06/`
(`kandinsky/K1`, `flux/F1`, `wan/W1`, `wan/L1`, `kroma/X1`, `kroma/X2`,
`REPORT_purge_legs.md`), with the sessions before the fix in `flux/R1b` and
`flux/R1c`, the allocator tests of 2026-11-06 under
`out/vetting_2026-11-03/rss_retention_2026-11-06/`, and the environment repair
that preceded the deploy under `env_repair/`
([TROUBLESHOOTING #155](TROUBLESHOOTING.md#155-a-verified-update-refuses-foreign-distribution-inventory-is-ambiguous)).

## FSDP calibration

Leave `NCCL_PROTO` unset. Forced LL failed FSDP on this platform. Sequence
parallelism and FSDP also need deterministic collective launch ordering:
`NCCL_LAUNCH_ORDER_IMPLICIT` is set during every worker setup because NCCL
reads it once per process. Explicit forward prefetch remains disabled.
Ring+FSDP refuses because its clean-reload check failed when it was measured
([later ring renders](#ring2-later-render)); a successful old render does not establish accuracy on the current path.


The BF16/FP16 streaming build commits each rank's share plus temporary work.
Its measured peak was 0.547 times a 60-GiB file at world 2: 0.5 share plus
0.047 transient. Worker pricing uses `1/world + 0.08` plus a 5-GiB floor.
Other types or unknown worlds retain the full-copy bound (1.2 times file
plus floor). Quantized wrapping is not covered by the floating-point
streaming measurement.

A copy test identified why a shard was held twice: transferring
1.6 GiB directly from private mmap rows left 1.61 GiB anonymous inside the
mapping; a pinned 256-MiB bounce buffer avoided that copy-on-write storage.
With the corrected copy path, the H3 render reported zero checkpoint copy-on-write
and at least 31.38 GiB available on the driver host. Its anonymous peak was
13.75 GiB, exceeding the planned 12-GiB criterion; the peer peak was 8.19.
Flux2 FP8-mixed rendered at 7.5 GiB anonymous versus the earlier 29.4-GiB
partial-load failure. These are memory/execution results, not independent
passing accuracy results. Other planned shard-build checks have not run.

Driver pricing for a single co-resident rank uses 1.05 times its share,
never less than half a file, plus a 256-MiB bounce buffer. This assumes the
copy-on-write repair. Multiple local ranks retain the whole-file price.
The 1.05 margin covers measured small FP32 islands, not the maximum permitted
5-percent island set plus allocator slack; the higher worker check remains
necessary. A near-cap family needs header-derived island pricing before
claiming that driver estimate as a measured bound.

Text preprocessing outside the diffusion forward must remain replicated:
H3 has 19 such parameters totaling 1.487 GiB (0.743 GiB above its world-2
share); the checked LTX 2.5 file has 258 connector tensors totaling 3.755 GiB
(1.878 GiB extra). Anima's auxiliary module is also replicated. H3's repaired
render proves execution only, as described in its model entry.

The no-LoRA first-use check must complete every clean reload and comparison. It prices
each load before it starts and again after the reference render, when the
driver stack is resident. Each price credits the shard pool the next unload
drops, and the check can finish INCONCLUSIVE if a load still cannot fit.
`auto` does not select FSDP. Explicitly disabling the gate does not establish
fidelity. A successful shard build or resident-memory ledger update cannot
substitute for comparison.

**Clean-reload memory probe, 2026-10-13.** Two first-use proofs ran at world 2
under `uly2+fsdp` on the tested pair, on code without the credit. The driver
host carried its 2100 MHz GPU clock cap.

- The proof on a 60.02 GiB BF16 Flux2 file refused at the initial price, with
  its 33.14 GiB text encoder resident on the driver host. That host read 39.1 GiB available,
  with its 30.0 GiB share resident, against a 39.8 GiB price. The worker-only
  host read 82.6 GiB. The ledger row was INCONCLUSIVE with
  `cross_mode: CAPACITY`. The Worker guard had admitted the first load at
  70.1 GiB available.
- The proof on a 24.48 GiB BF16 Krea2 Turbo file passed: two proof renders
  were bit-identical. One load was priced at 19.2 GiB. Both unloads returned the
  whole share to the host. On the driver host the baseline unload went from
  81.8 to 94.0 GiB available, 12.2 GiB back for 11.9 GiB of shards, and the
  cycle unload from 66.6 to 84.8 GiB, 18.2 GiB back with sampling reservations
  included. The worker-only host matched. The next build's first wrap read
  0.0 GiB of torch reserved, so the pool was not retained. The reload trough
  sat 17.6 GiB below the post-unload level, and render A's trough 18.8 GiB
  below it, both inside the price.

These figures support crediting the resident shard pool, capped at one share.
With the credit, the Flux2 preflight reads 39.1 plus 29.9 GiB against
39.8 GiB. The Flux2 proof has not been rerun on hardware with the credit.

## LTX calibration

A warm world-2 session with the 20.03-GiB INT8 ConvRot
transformer measured available memory every second on the worker-only host:

| State | Available memory |
|---|---:|
| Idle | 115.17 GiB |
| Stock-load minimum | 74.63 GiB |
| Settled load | 88.37 GiB |
| After 16,320 video rows per rank | 85.06 GiB |
| After 28,800 video rows per rank | 81.68 GiB |

The second shape loaded nothing. The 3.38-GiB difference over 12,480 rows
fits 290,797 bytes per row, representing the sharded term plus twice the
replicated term at world 2. Settled weights leave a 6.77-GiB per-worker
runtime floor. BF16 and INT8 use the same BF16 activation loop; the measured
sum does not independently identify each activation component.
Native 4K at 121 frames (130,560 video rows) completed; 3840x2176 at 361
frames (375,360 rows) is refused before load at world 2. These are memory
observations, not accuracy gates. Both shapes were text to video.

Where ranks share one render, by sequence or cfg parallelism, the loader adds
6.75 GiB to each rank's price. The floor above was read from a load, and a
Worker that shares a render holds more. On two DGX Sparks in November 2026,
with this release's development builds and without a LoRA, a fresh Worker held
this much beside its weights at its highest, private, shared and GPU memory
together:

| Render | Preset | Workers read | Held, GiB | Price before, GiB | Price now, GiB |
|---|---|---:|---:|---:|---:|
| LTX 2.3 FP8, text to video, 512x512, 57 frames | `uly2` | 8 | 10.45 to 10.51 | 7.07 | 13.82 |
| LTX 2.3 FP8, text to video, 1280x704, 121 frames | `auto` | 36 | 14.63 to 15.45 | 8.95 | 15.70 |
| LTX 2.5 INT8, text to video, 1280x704, 121 frames | `auto` | 6 | 14.51 to 15.03 | 8.95 | 15.70 |
| LTX 2.3 FP8, image to video, 1280x704, 121 frames | `auto` | 4 | 16.53 to 16.77 | 8.95 | 15.70 |
| LTX 2.5 INT8, image to video and guides, 1280x704, 121 frames | `auto` | 12 | 15.74 to 16.88 | 8.95 to 9.24 | 15.70 to 15.99 |
| LTX 2.3 FP8, text to video, 1280x704, 121 frames | `dp2` | 6 | 8.23 to 8.31 | 10.40 | 10.40 |

The term holds two things. One is shared memory that the first forward maps for
the exchange between the ranks. The other is private memory that a Worker keeps
after a load with `slab_weights` and `lora_low_rss` at `auto`: 4.5 to 5.3 GiB
in the text to video renders at 1280x704, against 1.8 in the `uly2` renders,
where both were off. Its cause is not known. The price is at or above all 50
readings of a Worker's own memory in text to video on shared renders without a
LoRA. Image to video and guide renders held up to 1.1 GiB more than the price
in the table, which leaves out the noise mask that they set. The loader now adds
0.6 GiB for that mask, and its 5 GiB reserve covers the rest. `cfg2` and a prompt
and its negative in one call pay the term too, and the table below reads both. More
than two Sparks pay it as an estimate: no record reads them. `dp2`, `single` and one GPU do not pay it, and neither does
a render whose model the Workers already hold, because free memory has it by
then. A model that ComfyUI manages does not pay it either.

On 2026-12-27 dev `6f90cb91` and ComfyUI 0.50.0 read six more renders, text to video,
121 frames, two steps, without a LoRA. The model was loaded first, and each Spark
rendered twice; the figure is the higher one of the two Sparks:

| Render | Preset | CFG | Held, GiB | Price, GiB |
|---|---|---:|---:|---:|
| LTX 2.3 FP8, 1280x704 | `uly2` | 1 | 12.47 | 15.70 |
| The same with `slab_weights` and `lora_low_rss` off | `uly2` | 1 | 12.40 | 15.70 |
| LTX 2.3 FP8, 1280x704, prompt and negative in one call | `uly2` | 3 | 13.68 | 17.90 |
| The same, one clip a Spark | `cfg2` | 3 | 11.85 | 17.15 |
| LTX 2.3 FP8, 1920x1088, prompt and negative in one call | `uly2` | 3 | 18.03 | 23.71 |
| LTX 2.5 INT8 with sound, 1280x704 | `uly2` | 1 | 12.01 | 15.71 |

Every price holds, by 3.2 to 5.7 GiB. The first two rows gave bytes equal latents, and
both held 1.9 GiB of private memory, not the 4.5 to 5.3 GiB above; these renders ran
without the first-use check. At CFG 3 the latents of `cfg2` and `uly2` lie NRMS 0.039 and 0.034 apart,
for two seeds; neither was compared with one GPU.

After changing models, a long 4K LTX render may need more memory than the price
says; recycle the Workers first. A Worker that loaded a second model in one
process kept up to 14.5 GiB of private memory where a fresh one kept about 5.

A noise mask that varies inside a frame is priced from a CPU reading: the peak
bytes alive on one rank in a whole forward of a toy model of ComfyUI's LTXAV
class (LTX 2.3 and 2.5), less the same clip with no mask, in hidden rows (8,192
bytes at the checkpoint's width) a video token. At sequence degree 1, 2 and 4
it read 15.0, 16.0 and 17.0, and on a padded clip 22.0 at degree 2 and 18.5 at
degree 4, the same on ComfyUI 0.45.0, 0.49.1 and master on 2026-12-23. The
loader takes 15 at degree 1 and 17 above it, and on a padded clip 25 at
degree 2 and 21 at degree 4. For a mask with one value in every frame it takes
5 at any degree: the widths that ComfyUI's code makes for every video token of
the clip before it keeps one row a frame.

On 2026-12-27 two DGX Sparks read what such masks take: LTX 2.5 INT8 ConvRot,
text to video with audio, CFG 1.0, `uly2`, three steps, latents only, ComfyUI
0.50.0. Each figure is how much lower the free memory of the Spark without the
driver fell than in the same render without a mask. The painted mask was 0 in one
quarter of every frame and 1 elsewhere, the solid one 1 everywhere:

| Render | Video rows | Mask | Taken, GiB | Taken, rows a token | Charged, rows a token | Charged, GiB |
|---|---:|---|---:|---:|---:|---:|
| 1920x1088, 121 frames | 32,640 | painted | 4.35 | 17.5 | 18.7 | 4.66 |
| 2560x1440, 121 frames | 57,600 | painted | 7.66 | 17.4 | 18.7 | 8.22 |
| 1952x1120, 113 frames, padded | 32,025 | painted | 6.39 | 26.2 | 26.4 | 6.45 |
| 1920x1088, 121 frames | 32,640 | solid | 1.05 | 4.2 | 5.5 | 1.37 |
| 2560x1440, 121 frames | 57,600 | solid | 1.87 | 4.3 | 5.5 | 2.42 |

The painted mask took more than the figures from the CPU, most likely because
torch's memory pool keeps more than the bytes alive. So the loader charges LTX
2.3 and 2.5 a tenth more than those figures, which covers all five readings of
that Spark. On the Spark with the driver the padded mask took 6.60 GiB, 0.15 more
than charged; the loader's reserve covers that. No reading backs degree 1, degree
4 or LTX 2.3. The video-only LTXV does not pay the tenth. Its rows are narrower: a
toy model of its class read 13 at degree 1, 10 at degree 2 and 9 at degree 4 on
the CPU, on ComfyUI 0.49.1 and master on 2026-12-23, at least 13 percent under what
is charged. With cross-attention AdaLN it read 19 at degree 1, which the 15 charged
do not cover.
No render of that model with a mask has been read.

The price also counts two clips where a sampler runs a negative beside
the prompt without audio: on the same three versions and date, one step of
ComfyUI's own CFG guider on a toy model of its LTXAV class made one call of two
clips at CFG 3 and at CFG 1.0 under `euler_cfg_pp`, and one of one clip at CFG
1.0 under `euler`, with a frame rate, a guide, a cropped guide and a painted
mask, for texts of 700 and 12 rows and for a zeroed negative. LTX 2.5 needs
ComfyUI `bd34f338` or newer, which every ComfyUI from 0.45.0 on, the oldest this
release takes, has, and checkpoint geometry metadata preserved through
loading.

**Addition, 2026-12-28: noise masks read again.** The mask renders of 2026-12-27
ran again on dev `7a168606` and ComfyUI 0.50.0. The first Spark is the one with
the driver. The charge is the one of that build:

| Render | Mask | First Spark, GiB | Rows a token | Second Spark, GiB | Rows a token | Charged, rows a token | Charged, GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 1920x1088, 121 frames | painted | 4.49 | 18.0 | 4.14 | 16.6 | 18.7 | 4.66 |
| 2560x1440, 121 frames | painted | 6.42 | 14.6 | 7.31 | 16.6 | 18.7 | 8.22 |
| 1952x1120, 113 frames, padded | painted | 5.24 | 21.4 | 6.59 | 27.0 | 26.4 | 6.45 |
| 1920x1088, 121 frames | solid | 1.00 | 4.0 | 0.87 | 3.5 | 5.5 | 1.37 |
| 2560x1440, 121 frames | solid | 0.82 | 1.9 | 1.64 | 3.7 | 5.5 | 2.42 |

The padded mask took 0.14 GiB more than charged on the second Spark, after 0.15
more on the first Spark the day before. Since then the loader charges a rank of a
padded clip 16 hidden rows for each of its own rows, not the 14 that it copies:
with the tenth 27.5 a token at degree 2, 6.72 GiB for this clip, over all four
readings of it. No render had run with that charge on that day. Both days'
readings of the other clips lie under theirs.

None of these renders took more in all than it was charged in all. The small
one that loaded the model in each of the three sessions (512x320, 9 frames) took
37.2 to 57.2 GiB of a Spark's free memory, 7.5 to 10.8 GiB less than its load was
charged; 5 GiB of that charge is a floor that stays free. The later ones found the
model loaded and are counted from before that load to their own lowest reading:
34.4 to 58.9 GiB, at least 1.3 GiB less than the sum of the model file, the
loader's price for the render and, in the session where the first Spark loaded
it, the text encoder. That sum leaves out the loader's 5 GiB reserve.

<a id="ltx-masks-2026-12-30"></a>

**Addition, 2026-12-30: the masks with that charge.** The same renders ran once more, on
dev `3aea2a9b` and NVIDIA driver 580.196.11 (580.196.07 on the two earlier days). Every
latent was bytes equal to that of 2026-12-28:

| Render | Mask | First Spark, GiB | Rows a token | Second Spark, GiB | Rows a token | Charged, rows a token | Charged, GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 1920x1088, 121 frames | painted | 4.27 | 17.1 | 4.18 | 16.8 | 18.7 | 4.66 |
| 2560x1440, 121 frames | painted | 8.22 | 18.7 | 7.70 | 17.5 | 18.7 | 8.22 |
| 1952x1120, 113 frames, padded | painted | 6.75 | 27.6 | 6.51 | 26.6 | 27.5 | 6.72 |
| 1920x1088, 121 frames | solid | 1.11 | 4.5 | 0.86 | 3.5 | 5.5 | 1.37 |
| 2560x1440, 121 frames | solid | 3.30 | 7.5 | 1.89 | 4.3 | 5.5 | 2.42 |

On the second Spark, which runs no ComfyUI, every mask stayed under its charge. On the
first Spark the padded painted mask took 0.03 GiB more and the large solid one 0.88 GiB
more. ComfyUI and other programs run there, and its readings of one render move from run
to run: that solid mask read 0.82 GiB on 2026-12-28. The charge was not raised again,
and the loader's 5 GiB reserve covers both. The small render that loaded the model in
each of the three sessions took 7.3 to 12.9 GiB less than its load was charged.

## H3 capacity

Activation pricing charges each rank a fixed floor of 11.0 GiB, 129,024 bytes
per packed row on that rank (12 x 5376 x 2) and 73,728 bytes per row of the
whole packed total, which no topology divides. Five hardware points and one
reading of Config A set the floor and the slope; the constants and their
derivation are in `src/dgx_monarch/h3_calibration.py`.

| point | shape and stack | outcome | the estimate must |
|---|---|---|---|
| A | 512x320x5, 336 video and audio rows, one rank, BF16, stock single process (2026-08-05) | completed with about 4 GiB of activations and runtime | charge more than 4 GiB |
| 1 | 1344x768x124, 38,111 rows, one rank on the head beside the driver, BF16 slab (2026-10-31) | completed in 1320 s, 5.5 GiB held beyond the slab | pass, resident and pending, and charge more than 5.5 GiB |
| 2 | 1344x768x124, 37,730 rows, world-2 uly2, BF16 (2026-08-05) | completed in 727.6 s | pass, resident and pending |
| 3 | the same on one rank, pruned INT8 (2026-08-03) | completed at 50.74 s per step | pass under an explicit preset |
| 4 | 1344x768x362, 109,463 rows, uly2, pruned INT8 ConvRot (2026-10-29) | completed, 17.6 GiB held per rank | pass at 51.5 and 56.3 GiB usable, and charge more than 17.6 GiB |
| 5 | the same 109,463 rows as one rank on the sibling alone (2026-10-30) | completed in 5011 s, 17.0 GiB held | pass at 85.29 GiB usable, and charge more than 17.0 GiB |

Point A is the stock single-process reference run that went from 114.7 GiB
idle to a 28.4 GiB floor; points 2 and 3 take their budgets from it. Its
prompt length is not on record, so its bound counts the 336 video and audio
rows only. Point 1's readings are the head's: 92.34 GiB MemAvailable with the
text encoder and VAEs in and the DiT not yet loaded, and 29.70 GiB with the
slab mapped, the second before the actor's pool grew. Point 5's is the
sibling's 90.29 GiB at the same moment. The budgets carry whole-GiB doubt, so
the fit maximises the smallest margin in GiB, and each pass takes the shipped
5 GiB reserve, the harder budget. The five points alone would put the floor at
-4.03 GiB, which charges a small render less than nothing and the pair's
124-frame shape less than the 7.3 GiB it held; point A holds the floor up. The
optimum, a 10.87 GiB floor and 120,545 bytes per row, ties point A, point 1
resident and point 4's lower bound at 6.93 GiB. The floor rounds to 11.0 GiB.
The nearest block factor, 11, is the anatomy floor that the per-row cost must
exceed, so the slope takes 12. The constants clear each point as follows, in
GiB per rank, with the 4 GiB reserve's figures in brackets:

| point and posture | estimate | usable or used | margin |
|---|---:|---:|---|
| A, used | 11.06 | 4.0 | above by 7.06 |
| 1, resident | 18.20 | 24.70 [25.70] | passes by 6.51 [7.51] |
| 1, pending, 61.73 GiB of weights | 79.92 | 87.34 [88.34] | passes by 7.42 [8.42] |
| 1, held | 18.20 | 5.5 | above by 12.70 |
| 2, resident | 15.86 | 27.4 [28.4] | passes by 11.54 [12.54] |
| 2, pending, 61.73 GiB of weights | 77.59 | 87.2 [88.2] | passes by 9.61 [10.61] |
| 3, explicit preset | 18.12 | 55.5 [56.5] | passes by 37.38 [38.38] |
| 4, second render | 25.09 | 51.5 | passes by 26.41 |
| 4, gate slab path | 25.09 | 56.3 | passes by 31.21 |
| 4, held | 25.09 | 17.6 | above by 7.49 |
| 5, resident | 31.67 | 85.29 [86.29] | passes by 53.63 [54.63] |
| 5, held | 31.67 | 17.0 | above by 14.67 |

The charge also clears the other measured reservations below, by 1.43 times
at the pair's 362 frames and up to 3.31 times. Those readings follow the
whole packed total, not a rank's own rows, so a larger term per total row
would follow them more closely. No requirement forces it, and the floor
carries the difference: past world 2, where the readings would not fall as
ranks share the rows, the charge still sits above the line they draw, though
no render above world 2 is on record. The two VAE files total 5,813,063,304
bytes (5.41 GiB), not the 5.8 GiB point 2's pending budget subtracts; with
exact bytes that pass gains 0.39 GiB.

The 2026-08-05 kill of point 1's shape is history. It ran with the legacy
load path's retained arena, since removed, and left 24.9 GiB unattributed.
The first fit, of that day, had no floor: its 1,032,192 sharded bytes per row
sat 1.63 times above that reading, inside the window points 1 to 3 left,
(734,495, 1,359,225] bytes at the 4 GiB reserve and (706,036, 1,302,308] at
5 GiB. At point 4 it charged 60.1 GiB per rank, refusing the session's second
render 8.7 GiB short and the gate's slab path 3.8 GiB short, and on one Spark
it charged 112.3 GiB for 109,062 rows. The 2026-10-29 fit kept the kill as a
must-refuse point, added a 7.5 GiB floor and charged 634,368 bytes per row;
it still refused the one-Spark cell, 11.2 GiB short. The 2026-10-31 head
render of the killed shape made point 1 a pass. The 2026-10-29 first renders
in
[BENCHMARKS](BENCHMARKS.md#minimax-h3-speed-and-memory-by-clip-length-2026-10-29-to-2026-10-30-head-capped)
ran under the 2026-08-05 model, and the suite after them under the 2026-10-29
one.

On one Spark the loader node reads the 362-frame cell as 109,062 rows of video
and audio. With the pruned DiT pending (19.53 GiB), 92.8 GiB MemAvailable and
the 5 GiB reserve, the model charges 31.6 GiB of activations (11.0 floor,
13.1 sharded, 7.5 replicated) and admits it with 36.7 GiB to spare. The
243-frame cell, 73,386 rows, fits at the same reading with 43.4 GiB to spare.
Nothing was tuned for the cell: held to the same footing as the requirements,
it leaves the optimum where it is.

The suite of 2026-10-29 and 30 ran both one-Spark layouts. On the head beside
the driver the 243-frame cell rendered, with the head at 52.6 GiB MemAvailable
at its lowest. The 362-frame cell refused there at the loader under the
2026-10-29 fit, 10.8 GiB short at 93.2 GiB MemAvailable. One rank on the
sibling alone, with the driver on the head, rendered the 362-frame cell. On
2026-10-31, at the refit's commit and with both driver preflights on, the
362-frame cell rendered in both layouts and the BF16 cell of point 1 rendered
through the capacity rescue
([measured points and hardware checks](#activation-across-clip-lengths-measured-2026-10-29-and-30)).


A 61.73-GiB BF16 reference-to-video load left 60.9 GiB available before
the driver stack consumed it and the host froze. The stack's
60.9-GiB cost is only a lower bound; it cannot be split into encoder, vision
and VAE costs from that record. The load path was not captured, so its
1.8-times-file transient is not a second calibration of stock loading.
Settled weights in that single run cost 53.6 GiB, or 0.87 times the file;
one observation does not justify discounting other pending loads.

Pruned INT8/FP8 Ref2VA files near 19.5 GiB completed the measured
512x320 reference setup with 2.5/4.7-GiB minima. A 31.70-GiB INT8 file
completed with a 0.7-GiB minimum. These narrow margins are observations,
not recommended reserves. BF16 slab Ref2VA has no passing output comparison.

Guide encoding was measured with the 4.85-GiB video VAE
already resident, so the following increments exclude its weights:

| Canvas | Frames | Additional memory | Outcome |
|---|---:|---:|---|
| 1344x768 | 1 | 13.6 GiB | Completed |
| 448x256 | 5 | 16.2 GiB | Completed |
| 672x384 | 5 | 66.9 GiB | Completed |
| 1344x768 | 5 | More than 94 GiB | Did not complete; host lost |
| 448x256 | 22 | 33.4 GiB | Completed |
| 448x256 | 39 | 47.5 GiB | Completed |

The preflight rounds area up to a measured point, with clip charges of
17/67/94 GiB, a 14-GiB still charge, and 17/34/48 GiB for 5/22/39-frame
clips at 448x256 or smaller. The top point and saturation beyond it are
lower bounds, not measured completed encodes. Larger canvases and clips
beyond 39 frames remain unmeasured. The loader treats a guide whose length it cannot
tell as a clip and refuses that high-resolution case; a guide from a Load Image node
that names a file of one frame counts as a still with nothing declared
([row P1](#proof-block-fd03947) shows one admitted). Declaring a still
through `DGXM_H3_GUIDE_FRAMES` was exercised through the driver API.
The estimator cannot promise capacity for unmeasured longer clips or canvases.

The probe called the VAE outside ComfyUI's executor, where nothing returns an
encode's memory. Through the driver none is held into the render. On
2026-10-29 the shipped H3 guide graph (one still into Add Guide at frame 10,
1344x768, 29 frames, 4 steps, the pruned INT8 DiT) ran once with a local actor
and once on uly2, DynamicVRAM on. The head's 5 Hz recorder read 93.1 to 93.8
GiB through the text and guide encodes and 92.1 to 93.0 GiB until the deferred
DiT load began: what the model loads alone left, so no encode memory was held
into the load or into sampling. The still's encode did not show at 5 Hz at
all, so that recorder cannot read the encode's peak, and these runs do not
re-read the guide charges. The loader's charge of a still guide's encode and
the render activations as alternatives rests on this run and on ComfyUI's
per-node pool reset (issue #187); a clip guide keeps the sum.

### The 15 second render, measured (2026-10-29)

The pair rendered 1344x768x362 on uly2 at 20 steps with the pruned INT8
ConvRot DiT and the Triton kernel, the head capped at 2100 MHz, while 1 Hz
samplers on both hosts logged MemAvailable, page cache, committed memory and
each GPU process's memory and RSS. The prompt completed in 54:05.

| host | idle MemAvailable | minimum during the render | actor GPU memory peak | actor RSS | driver |
|---|---:|---:|---:|---|---|
| the sibling, actor only | 114.6 GiB | 68.2 GiB, mid sampling | 37.1 GiB | 20.9 GiB during the load, 8.8 GiB after | none |
| the head, actor and driver | 110.6 GiB | 47.5 GiB, during the load | 37.1 GiB | 20.9 GiB during the load, 8.8 GiB after | 14.6 GiB text encoder on the GPU, 10.5 GiB RSS |

Each actor's 37.1 GiB is 19.53 GiB of weights and 17.6 GiB beyond them. The
sibling's actor held 20.4 GiB right after the load, 0.9 GiB beyond its
weights, and climbed to its peak once sampling began. The sibling's whole use
at its minimum, 46.4 GiB, counts the weights, about 6 GiB of page cache growth
and the actor's 8.8 GiB of RSS. Neither host swapped, logged memory pressure
or logged a kernel OOM or reclaim line. A 1 Hz sampler can miss a short spike,
so each peak is a lower bound. In the same session the second request read
56.5 GiB MemAvailable on the head after the driver unloaded its VAEs, and the
gate's slab path read 61.3 GiB after its proof render; the model before the
refit refused both.

### Activation across clip lengths, measured (2026-10-29 and 30)

The suite in
[BENCHMARKS](BENCHMARKS.md#minimax-h3-speed-and-memory-by-clip-length-2026-10-29-to-2026-10-30-head-capped)
rendered 1344x768 clips of 124, 243 and 362 frames at 20 steps with exact
attention and the pruned INT8 ConvRot DiT, on the pair (uly2) and as one rank
on the sibling alone, with 1 Hz samplers on both hosts. Each actor's GPU
memory peak less the 19.53 GiB of weights is the activation it held. Two last
rows, from 2026-10-31, put one rank on the head beside the driver: the BF16
file at 124 frames and the pruned INT8 file at 362. Beside each stands the
charge per rank at the 2026-10-31 fit: the 11.0 GiB floor, 129,024 bytes per
row on the rank and 73,728 bytes per row of the whole packed total. In GiB:

| layout | frames | rows per rank | actor GPU peak | beyond the weights | charge per rank | charge over measured |
|---|---:|---:|---:|---:|---:|---:|
| pair, uly2 | 124 | 18,865 | 26.8 | 7.3 | 15.86 | 2.17 |
| pair, uly2 | 243 | 36,895 | 32.0 | 12.5 | 20.50 | 1.64 |
| pair, uly2 | 362 | 54,732 | 37.1 | 17.6 | 25.09 | 1.43 |
| one rank, the sibling alone | 243 | 73,790 | 31.1 | 11.6 | 24.93 | 2.15 |
| one rank, the sibling alone | 362 | 109,463 | 36.5 | 17.0 | 31.67 | 1.86 |
| one rank, the head beside the driver, BF16 slab (2026-10-31) | 124 | 38,111 | 5.5 | 5.5 | 18.20 | 3.31 |
| one rank, the head beside the driver (2026-10-31) | 362 | 109,463 | 35.0 | 15.5 | 31.67 | 2.04 |

The 362-frame pair row measures point 4 again, with the same 17.6 GiB. The
unpruned 31.70 GiB INT8 file held
17.7 GiB beyond its weights at that shape, so the file does not move the
activation. A 1 Hz sampler can miss a short spike, so each measured figure is
a lower bound.

The BF16 row ran on 2026-10-31 on dev e4f23be, head capped at 2100 MHz, 20
steps in 1320 s, through the capacity-rescue path: a standing consent from
`DGXM_AUTO_RESCUE=1` kept the 61.73 GiB file slab-resident, and both driver
preflights were off for the measurement, since the fit of that day refused
the shape. The gate's stock reference could not load, so the gate recorded
INCONCLUSIVE with `cross_mode=CAPACITY` and kept slab. The slab is host
memory the actor maps, so the actor's GPU reading, 0.3 GiB before its first
step and 5.5 GiB through every step, is what it held beyond the weights. The
head read 29.7 GiB MemAvailable before that step and about 24 GiB through
sampling; its lowest reading, 16.4 GiB, came during the driver's VAE decode,
which the driver footprint prices, not the activation charge. This run is
point 1 of the fit in [H3 capacity](#h3-capacity).

One rank holding every row held no more than a pair rank holding half of
them: 11.6 against 12.5 GiB at 243 frames, and 17.0 against 17.6 at 362; the
same 362-frame rank on the head beside the driver held 15.5. The charge
follows a rank's own rows more than the readings do, so it runs 1.4 to 2.2
times the pair's measurements and 1.9 to 3.3 times the one-rank ones.

On one rank the 362-frame clip completed and the sibling never fell below
75.3 GiB MemAvailable, against a charge of 31.67 GiB for the 17.0 GiB it
held; the 2026-10-31 fit takes that run as point 5. The 2026-10-31 head run
of the BF16 shape replaced the one-rank BF16 kill of 2026-08-05 as point 1, a
pass, which answers the question
[issue #93](https://github.com/Deen-Media/dgx-monarch/issues/93) carried.

The hardware checks of the 2026-10-31 fit ran later that day at dev
`4b71822`, both Workers on that commit, the head capped at 2100 MHz, with both
driver preflights on, 20 steps and exact attention. All three passed:

| check | result |
|---|---|
| The BF16 cell above, one rank on the head beside the driver, with only `DGXM_AUTO_RESCUE=1` set | PASS. The activation preflight admitted it resident and pending, the standing consent projected slab, and the gate ran 3 proof renders in 225.2 s and kept slab, INCONCLUSIVE with `cross_mode=CAPACITY`. The render completed in 1350.2 s, 962.0 s of it sampling. The actor held 5.5 GiB beyond the slab, the head read 15.8 GiB MemAvailable at its lowest, during the driver's VAE decode, and the sibling stayed idle at 114.2 GiB. |
| The 362-frame cell, one rank on the sibling alone with the driver on the head | PASS. The loader admitted it, and the render completed in 5971.1 s, 4765.1 s of it sampling. The actor peaked at 36.5 GiB, the sibling read 74.5 GiB at its lowest and the head 82.5 GiB. |
| The 362-frame cell, one rank on the head beside the driver, which the 2026-10-29 fit refused at the loader 10.8 GiB short | PASS. The loader admitted it, and the render completed in 6351.0 s, 5078.3 s of it sampling. The actor peaked at 35.0 GiB, the head read 45.9 GiB at its lowest, and the sibling stayed idle at 114.1 GiB. |

On both 362-frame cells the gate found nothing to gate, recorded INCONCLUSIVE
after 2 proof renders (960.2 and 1024.0 s), and the render ran on stock
residency. The head beside the driver sampled about 7 percent slower than the
sibling alone, close to the 6 percent it lost at 243 frames.

### BF16 capacity rescue (2026-10-30), a recorded limitation

The 61.7 GiB BF16 file rendered on no layout, so this record is a limitation,
not a pass. Stock residency cannot load the file on this hardware: on the
pair the loader charges 129.6 GiB on the driver host against about 88 GiB
usable and refuses, class C and waivable.

On the pair at 1344x768x124, with consent from `DGXM_ALLOW_SLAB_RESCUE=1` or
from `DGXM_AUTO_RESCUE=1`, both ranks loaded the file into slab residency. The
head fell to 15.1 GiB MemAvailable and the sibling to 36.2 GiB, above the
8 GiB watchdog. The identity gate ran its proof renders, and then its
cross-residency check needed a stock reference of the same seed, priced at
134.6 GiB, which cannot load. The gate returned INCONCLUSIVE, unproven, and
switched slab off for the combination. The render then refused under stock at
the cross-rank capacity check before any rank loaded, and a second request
refused the same way. Afterwards the loader priced the combination at stock
only and raised no consent card, so the panel offered no way back.
[DESIGN.md](DESIGN.md#the-residency-ladder) says that active rescue consent
keeps slab after this verdict; neither headless form reached that rule.

On one Spark no rescue began. With the rank on the sibling alone the actor's
load failed, and its own rescue offer never reached the driver's consent
list. On the head beside the driver the loader refused outright, 61.7 GiB to
place against 55.8 GiB usable, a refusal no consent can waive. With the
driver preflights off, the head actor's load failed as the sibling's had, and
its offer did not reach the driver either.
[Issue #93](https://github.com/Deen-Media/dgx-monarch/issues/93) carries the follow-up.

On 2026-10-31, on dev e4f23be, which keeps slab under a rescue consent, the
file rendered as one rank on the head beside the driver, with both driver
preflights off for the measurement; the BF16 row in
[the measured points](#activation-across-clip-lengths-measured-2026-10-29-and-30)
records it. Later that day, at dev `4b71822` with both driver preflights on and
only `DGXM_AUTO_RESCUE=1` set, it rendered again, the first of the hardware
checks there.

On 2026-11-04, still on dev `4b71822` with both driver preflights on,
the other rescue forms ran at 1344x768x124, 20 steps, each twice with the
first run cited, the head capped with its SM clock read only at submit
(2093 MHz). Every render
loaded the file into slab residency on each rank that held it, and the gate
kept slab, INCONCLUSIVE with no stock reference, naming the consent's source:

| layout | consent | what happened | wall / sampling | lowest MemAvailable, head / sibling |
|---|---|---|---|---|
| the pair, uly2 | `DGXM_ALLOW_SLAB_RESCUE=1` | rendered, no card | 820.2 s / 537.6 s | 17.0 / 36.0 GiB |
| one rank on the sibling alone | `DGXM_ALLOW_SLAB_RESCUE=1` | rendered, no card | 1240.2 s / 898.1 s | 87.7 / 43.7 GiB |
| the pair, uly2 | the panel's card | the loader refused, 129.6 GiB to place against 89.2 GiB usable, and raised the slab card; the card was accepted through the panel's own route, and the same graph queued again rendered | 800.3 s / 537.5 s | 16.9 / 36.0 GiB |
| one rank on the head beside the driver | the same panel consent | rendered, no card | 1320.3 s / 961.6 s | 17.7 / 105.4 GiB |

The first try of the panel cells saw the card in the pending
list, and the test harness's accept came back HTTP 403 because its Origin
header did not match the host; the second try sent the panel's headers.

### Driver unload before a render-site refusal (2026-10-29)

Hardware check for the unload step (#105) on dev d34d9b0, both Workers on
that slot, doctor 44 of 44, head at its 2100 MHz cap. MiniMax H3 guide
template with the pruned INT8 ConvRot DiT, the 32B NVFP4 text encoder and both
VAEs left loaded in the driver after a first render, topology auto (uly2), 4
steps. A balloon of populated anonymous memory on the head set MemAvailable
where the check needed it.

| render | frames | MemAvailable at submit | outcome |
|---|---|---|---|
| A, baseline | 29 | 93.9 GiB | rendered in 105 s; the driver then held the text encoder and both VAEs (MemAvailable 56.0 GiB) |
| B, 45 GiB balloon | 29 | 11.3 GiB | the check refused on the first reading; the driver unloaded MiniMaxH3VideoVAE, MiniMaxH3AudioVAE and MiniMaxH3TEModel_, MemAvailable 11.3 to 30.3 GiB, a gain of 19.0 GiB, and the render went through in 54 s with no recycle; both VAEs reloaded at decode and the frames and audio saved |
| C, 67 GiB balloon | 124 | 3.3 GiB | refused after the unload: 21.4 GiB needed per rank against 3.7 GiB usable (8.7 GiB MemAvailable minus the 5.0 GiB reserve), closing with the sentence that names the two models unloaded and MemAvailable 8.3 GiB before and 8.7 GiB after |

**A pipelined submission behind a render in flight (2026-11-04).** The KSampler
Pipeline runs each push's render-site check before the push waits for a free
slot, so with renders in flight the driver must refuse without unloading the
models they use. The first run, on dev `4b71822`, was INCONCLUSIVE: with three
seeds at depth 2 the third push's check ran 1 s after the second dispatch, at
about 75 GiB MemAvailable, before the balloon had filled. The rerun on dev
`15b48c2` sent four seeds at `pipeline_depth` 2 (MiniMax H3 pruned INT8
ConvRot, 1344x768x124, uly2, the head capped with its SM clock not sampled
under load) with the head held near 12 GiB
from just after the first two dispatches. The first render finished on both
ranks at 492.1 s, the third dispatched, and at 518.1 s the fourth push's check
refused with two renders in flight: "15.9 GiB needed per rank, 8.6 GiB usable
... The driver did not unload the 1 model (MiniMaxH3TEModel_) ComfyUI holds on
this host before refusing, because a render is still running in this driver;
queue again once that work ends." No `driver unload:` line appeared in the
session, the head's lowest MemAvailable was 10.83 GiB, and the pipeline's
abort then retired the two renders in flight.

## Dependency and setup checks

xFuser `0.7.0+dgxm.npuimport1` was compared with 0.4.5 under
yunchang 0.6.4, torch 2.12.0+cu132 and torchmonarch 0.6.0. Chroma 1024
one-step local/Ulysses with 44/44 and 100/28 prompts, plus unequal cfg2,
matched within and across dependencies. Krea2 512 ring2 cuDNN read NRMS
0.009443 under both versions with identical same-path outputs. Chroma
26-step local/Ulysses matched under the compatibility build, without a
26-step cross-version baseline. The H3 result is in its model entry.
The compatibility change delays only an optional NPU import; these NVIDIA
checks do not cover NPU, other backends or future releases.

### Operator checks

| Check | Recorded result and limit |
|---|---|
| Existing-install discovery | Setup dry run preserved managed services and refused takeover. Readiness distinguished a stopped driver from observed render readiness. |
| Configuration repair | A held lock prevented changes. After the lock cleared, repair restored strict permissions without changing contents. |
| Setup on existing ComfyUI | All eight setup steps, 37 Doctor checks and a two-rank smoke passed. Flux Dev BF16 1024-square, 20-step output completed in 18.50 s (56.49 s first queue); a 1536 split graph took 44.67 s. Rank latents agreed, without an independent fidelity comparison. Protected service inspection still reported UNKNOWN ownership. |
| Stopped Worker | Stopping the local Worker made status exit 1 with overall and Worker readiness blocked. The Doctor Worker-row adapter also blocked; a full Doctor run was not performed. The original Worker was restored without restarting its peer. |
| Verified update | Source-changing and same-ref runs each passed all 15 steps, including Doctor, two-rank smoke, release readback and finalization. Both Workers were healthy afterward with no actors or GPU work remaining. |
| Update recovery | A failed final release readback triggered rollback to the prior release on both Sparks. An unauthenticated origin fetch refused before update steps ran. |

Update tests used local Git transport and unchanged dependency pins. They do
not test GitHub authentication or dependency upgrades. These operator checks
do not establish model accuracy or native latent RDMA support. See
[update requirements](INSTALL.md#updating).

### Package-layout compatibility

A disposable Python 3.12 environment installed the official TorchMonarch 0.6.0
ARM64 and color-matcher 0.6.0 wheels with pip. The older ownership verifier
rejected the resulting layout. The corrected verifier matched all 393 pinned
TorchMonarch files to the official wheel while preserving both packages'
records and all installed fixture files. Pip generated the external test-data
and CLI bytecode records without manual changes.

This checks installed-file compatibility. It does not test dependency
completeness, runtime imports, renders or a completed update on an affected
pair. See [the recovery procedure](TROUBLESHOOTING.md#110-verified-update-refuses-color-matcher-test-files).

### Fresh agent installation

An independent coding-agent session received the exact README setup prompt,
repository access and approved test boundaries. It followed the setup skill to
install new Python environments, ComfyUI and DGX Monarch on both Sparks.
The final instructions were tested from empty installation paths after the
first trial identified missing setup details.

The test reused the operating system, NVIDIA driver and physical network.
The three Chroma model files were copied independently and checked against
published hashes on both hosts. Temporary, approved administration provided
exact-peer fabric filtering and the documented read-only process inspector.
Global caches were preserved. Some Worker scratch and native logs used
default locations outside the test directory. This was not a cold-cache or
clean-machine test.

Tested versions were Python 3.12.3, ComfyUI 0.37.0, PyTorch 2.12.0+cu132,
TorchMonarch 0.6.0 and xFuser 0.7.0+dgxm.npuimport1.
The fresh environments used pip 24.0, and their saved dependency checks passed.
Pip 24.2 and later detect the [cuSPARSELt platform-tag issue](TROUBLESHOOTING.md#109-pip-check-reports-cusparselt-is-not-supported-on-this-platform).
For current installations, run `tools/check_dependencies.py` with the chosen
ComfyUI interpreter as described in INSTALL and retain any verified exception
line. This does not change the recorded pip 24.0 results or establish new
render evidence.

| Check | Recorded result |
|---|---|
| Guided installation | All eight setup steps passed; Doctor reported 38 checks and no failures. |
| First renders | The documented 1024-square Chroma cfg2 workflow saved valid PNGs with seeds 0 and 1 on stock residency. Sampling logs and matching source/rank records established participation by both Sparks. |
| Setup rerun | Read-only validation preserved source, package versions, configuration, units, Worker identities and all three model hashes on both hosts. |

The original installation was restored and verified with Doctor and a
two-Spark cluster smoke test. The temporary fabric guards were removed, and
a final check confirmed the original Workers were healthy and idle. Test
outputs and records were retained privately.

These checks establish installation and distributed rendering for this
recipe. They do not compare image fidelity with native ComfyUI or add
coverage for other models, memory optimizations or native latent RDMA.
See the [first-render recipe](QUICKSTART.md#first-distributed-render) and
[setup skill](../skills/dgx-monarch/SKILL.md).

### Compile checks

Flux2's `compile_dit` check ran eagerly because it has no compilable
block list. Stock/slab first-use checks passed locally and on Ulysses;
the one-step local/Ulysses pixel NRMS was 0.008895. Explicit slab-on cold
loading made one bounded retry. No speed or LoRA claim follows. Krea2
compiled 28 blocks, stayed stock and produced NRMS 0.011784; its no-material
first-use proofs stayed INCONCLUSIVE. The older Krea2 FP8 cfg2 compile
measurement was 28.4 versus 36.0 s, approximately 21 percent faster, with
latent drift around 1e-5 and about 9 s one-time tuning. It is opt-in and
not a general family-wide compile result.

## Lifecycle

Clients own their attached meshes and actors, not persistent Worker services.
A successful render never authorizes a client to stop a Worker coordinator.
Readiness checks use telemetry and passive process/listener inspection, not
raw TCP connections to the Worker protocol.

### Monarch 0.7.0 no-model lifecycle

**October 13, 2026 UTC, source `ad199a9`:** the healthy production lifecycle
control passed attach, status and owned shutdown, then `ensure_live` reattached
with fresh actors and completed a second shutdown. No model, NCCL setup or
sampling ran, and native latent return was disabled.

Separate authorized single-Worker stop/start and direct-restart cases both
failed same-driver recovery. Loss observation raised `SupervisionError` and
left the old process stop unconfirmed. After the existing all-host process-gone
check released the stop latch, each case made one replacement attach; both
reached the 60-second configuration-push timeout and poisoned the driver
transport. The direct-restart loss-observation call took about 73 seconds;
its replacement attempt took about 61 seconds. These are observed call
intervals, not guaranteed failure-detection or recovery deadlines.

Following the stop/start case, separately authorized coordinated Worker
restoration and a fresh driver's attach/status/shutdown passed with verified
owned exit. Recovery acceptance here is confined to that stop/start case;
it does not establish recovery after the direct-restart failure. The no-model
scope also establishes no mid-sampling, NCCL, physical-fabric or native-RDMA
failure recovery. These checks came before per-start Worker ids: upgrading the
dependency alone did not fix same-driver replacement. Per-start ids close
[issue #2](https://github.com/Deen-Media/dgx-monarch/issues/2)
([TROUBLESHOOTING #2](TROUBLESHOOTING.md#2-every-attach-times-out-after-one-failed-attach)),
which records their two-Spark recheck of 2026-10-15; the recheck of the
re-attach within the first sampler render after a restart is pending. (Added
2026-12-22: it ran on 2026-11-24 and 2026-12-08, [record](#pair-runs-late-1-5-0).)

Under torchmonarch 0.6.0, a 62-log two-host study supported retaining both
in-flight and grace-window teardown handling. Log counts were upper bounds
on actual events, and test traffic exceeded ordinary interactive use.

When worker death blocked a fleet with only abandoned leases, renewal tests
skipped 8/8 or 14/14 attempts; live sample leases continued renewing. A live
unreachable handle logged one full fault plus repeat counts. Render, recycle
during telemetry, a second no-op recycle and a fresh render completed without
ERROR lines. This does not suppress faults from an unconfirmed stop.

Recycling releases weights by exiting the actor process, avoiding an
unnecessary copy of the second resident Ideogram4 checkpoint to CPU. The
two-model FP8 test improved from 74.465 to 5.253 seconds; Krea2 slab/FSDP and Flux2 controls remained around 5.5-8.6
seconds. Memory returned within 1 GiB of pre-load availability on both hosts,
with no leftover checkpoint aliases. Full unload pins both model slots before
global ComfyUI unloading. Declared reap grace values (150 s parent loss,
300 s lease loss) are configured time limits; hardware tests have not established them.

Under torchmonarch 0.6.0, live-render status latency was
177 ms median and interruption stopped both GPUs at about 4.5 s, with the
job settling near 6 s. The next dispatch correctly refused until recycle.
Observed timing bounds were 3-s hyperactor cleanup, 10-s process stop,
30-s teardown grace, 60-s group teardown, about 75-s dead-peer detection,
120-s RDMA read plus 15-s wait margin, about 135-s peer self-clear,
240-s token authority and 900-s dispatch/collection. Some are declared
budgets and others are measured detection times, not interchangeable limits.

<a id="reply-channel-fault"></a>

A network-fault test dropped local Worker replies during a two-Spark Chroma
render. The 32-step, 256-square control completed in 3.535 s; collection with
the fault timed out at 10.001 s. Fourteen packets were dropped, twelve before
the deadline. The drop window was 30 s; test-rule removal was confirmed about
33 s after activation.

Same-process recovery **FAILED**: two reattach attempts reached the 60-s
configuration timeout after a 30-s acknowledgement-delivery timeout closed the
reply channel. Original actors were confirmed recycled despite a teardown RPC
warning. A fresh client then passed two attach/render/cleanup cycles, with
outputs identical to the controls and both Worker services unchanged.

After confirmed cleanup, restart ComfyUI or the headless driver for this
failure; see [reply-channel recovery](TROUBLESHOOTING.md#15-attaches-still-time-out-after-dgxm-restart-driver-side-wedge).
This establishes bounded collection failure and new-process recovery, not
same-process recovery, physical fabric outage handling, NCCL failure recovery,
native RDMA support or model fidelity.

<a id="nccl-2-32-3-comparison"></a>

The NCCL 2.32.3 comparison measured two-rail 1-GiB allreduce at
19.5 GiB/s versus 20.1 on 2.30.7; single-rail 10.6-10.9 versus 10.7-11.2;
and 16-MiB two-rail 11.4 versus 10.4. Fixed collective output and all 14
Flux-family matrix latents were identical. This is an NCCL comparison,
not a test of native latent-return RDMA.

## Default-off messaging return

**October 8, 2026, before the 0.7.0 migration:** six production zero-step
custom-sampling cases passed on the two-Spark pair with Krea2 Turbo FP8 scaled. Returns of 8,372,224,
8,388,608 and 8,404,992 bytes covered below, at and above the 8-MiB threshold;
all three sizes were repeated after a fresh attach. Native RDMA remained off.

The production path converted the four-dimensional input into a
five-dimensional output. Primary and denoised tensors matched exactly, with
matching digests across all ranks. No RDMA owners, acknowledgements or readers
were created. Jobs and leases were empty after completion, and owned meshes
were confirmed recycled. Messaging passed at all three threshold sizes and after reattachment. No denoiser forward ran, so it provides no denoising-fidelity,
model-accuracy or native-RDMA result.

**October 12, 2026, source `ad199a9`:** a separate Krea2 RAW BF16 message
return check covered 8,355,840, 8,388,608 and 8,421,376-byte zero-step outputs,
then repeated the at-threshold case in a fresh driver and actor cohort. All
eight saved primary/denoised tensors were finite FP32 zeros with exact bytes.
Queues, jobs and leases settled; typed recycle and owned close completed with
persistent Workers unchanged. This is not stock zero-step equality, denoising,
VAE fidelity or native ownership evidence.

## Native RDMA

**Historical trial before the 0.7.0 selected-rail qualification:** the native
return-path test **FAILED** at exactly 8 MiB: the two ends
selected disconnected rails and could not establish the queue pair.
Below-threshold actor messaging passed tensor integrity. Above-threshold
and reattach cases were NOT RUN. There was no native RDMA PASS, ACK,
ownership-settlement or throughput result. Earlier host-memory microbenchmarks
at 6.98-7.55 GiB/s do not cover the current production return path.

### Selected-rail qualification

**October 12, 2026, source `ad199a9`:** the canonical production-return
qualifier passed 12 messaging cases and 28 selected-NIC native cases with one
QP and one application chunk. Native coverage included both owners across two
fresh cycles, exact CPU tensor bytes, wrong-generation and duplicate ACK
assertions, a two-entry registry capacity check, overflow fallback and recovery,
and confirmed owned-process stops. Paired passive checks were clear afterward.
The audit bound source, runtime, selected policy and executed protocol assertions;
raw ACK reply arrays were not retained.

This qualifies the recorded CPU-staged production return path on that rail.
It did not initialize a GPU or establish GPU zero-copy, full sampling,
fidelity, cancellation, other rails/QPs/chunks or a performance gain.

Two subsequent Krea2 RAW BF16 zero-step native returns at exactly 8 MiB
matched the messaging reference and each other in saved FP32 primary and
denoised tensor bytes. Each used fresh driver and actor processes. The primary
return was observed as native; the denoised extra remained a separate result.
Two fresh status observations showed no live handoffs, receiver jobs or poisoned
owners. Typed recycle, owned driver exit and subsequent paired idle checks
completed with persistent Workers unchanged. Phase counters and released
tombstones are observations, not independently captured token-bound ACK receipts.
This is actual-sampler zero-step return evidence, not a denoiser-forward test.

**October 13, 2026 (UTC):** repeated CPU-staged return measurements ran
message→native and native→message in fresh driver processes. Each mode/order
used both owners and two fresh actor cycles, with first-use 8-MiB returns
separated from seven warmed repeats at 8, 32 and 64 MiB. The four reports
contain 352 timing calls, plus 80 canonical integrity/ownership cases; all
eight owned actor stops and the following paired idle checks completed.

Across the eight owner/cycle/order strata, native's warmed median savings
were 27.9-32.8 ms at 32 MiB (1.34-1.42× message/native ratio) and
65.5-78.4 ms at 64 MiB (1.44-1.53×). At 8 MiB, native was slower in seven
strata; the remaining 0.108-ms difference was about 0.4%, not a consistent
or material benefit. First native use cost 1.989-2.139 seconds.

Each timed total is pack RPC plus read/drop/ACK; seeded CPU generation is
included, while verification, evidence writes and status checks are excluded.
These are combined phase timings, not continuous wall time, network-only
bandwidth or a denoising speedup. The results support explicit selected-rail
opt-in for repeated large returns, not a global default-on change.

A private workspace tool outside this repository produced the October 13
timing figures above. For later campaigns, the qualifier's `--timing` mode in
`benchmark/rdma_return_bench.py` implements this protocol through the same
production return path, admission and ownership checks, and its
`--timing-summary` mode pairs the four reports into per-stratum warmed medians,
savings and ratios, and refuses a set that lacks either order. The mode has not
yet run on hardware, so it has not reproduced these figures; a campaign that
runs it gets its own dated record.

**First-use phase split: read in one render, NOT RUN in the qualifier.** The 1.989-2.139 s first native
use above is one combined total. Each native return now records its phases. On
the Worker actor, the result row carries `return_phases`: the child-process
preflight (`rdma_preflight`: a fresh interpreter that applies the policy,
imports Torch and Monarch, then registers and drops a 4 KiB buffer; it runs on
the first native pack in each actor process only), the registration
(`rdma_register`), any rollback drops (`rdma_drop`) and the rest of the pack
as `unattributed`. On the driver, for each completed native return in a normal
render, the `native return:` log line adds the read (`rdma_read`), the drops
(`rdma_drop`), the ACK (`ack`) and the rest. The QP handshake runs inside the
first read, so `rdma_read` includes it. When a record reads complete, its
phases add up to its total within half a millisecond for each rounded value,
the total included. The qualifier's `--timing` mode stores both splits with
each native call, and its summary carries the first-use split per stratum. The
phases come from each process's shared phase record, so the split is exact
only while one native return runs at a time, which is how the qualifier runs;
a return that overlaps it in the same process can add its phases. The
qualifier's own split is **NOT RUN**. In one render on 2026-12-27
([below](#native-return-2026-12-27)) the child-process preflight and not the
fabric made up most of the first-use cost. Native return stays opt-in.

**October 13, 2026 UTC:** a separate RAW BF16 production-return experiment
completed one positive denoising step at 2048×4096 without VAE decoding. It
used the same model, prompt, seed and sampler in stock, messaging, selected-rail
native and a fresh native repeat. All eight saved FP32 primary/denoised tensors
were finite, nonzero and exactly 8 MiB; all twelve pairwise comparisons were
byte-exact. Both native cells recorded one native primary descriptor, released
tombstone and successful read/drop/ACK phases, with settled leases, live
handoffs, receiver jobs and poisoned-owner counts. These counters and phases
are observations, not separately retained raw ACK receipts.

Each positive-step cell followed an excluded zero-step residency warmup. The
experimental admission retained normal capacity handling, checked full BF16
residency and the exact actors' UMA activation logs, and required fresh host
MemAvailable above 40 GiB on each participating host. This is an empirical
screen, not a measured peak-memory guarantee or a general resolution limit.
Both native cells used fresh driver/actor processes; typed recycle, owned driver
exit and paired passive idle checks preserved the persistent Workers. The
scope is one positive step at the production return threshold, not a complete
quality recipe, VAE fidelity, GPU zero-copy or a denoising speed benchmark.

<a id="native-return-2026-12-27"></a>

**December 27, 2026, dev `6f90cb91`, ComfyUI 0.50.0, torchmonarch 0.8.0:** one full
render with `rdma_latent_return` on, Wan 2.2 TI2V 5B at 1280x704 and 121 frames, 20
steps, CFG 5, on uly2. Its latent of 20.0 MiB was bytes equal to the one of the same
render with the usual return, and so was every pixel of the 121 frames. This first
native return took 2.23 s: 2.12 s of preflight, 0.06 s of registration and 0.05 s for
the read and its ACK. The driver read it from the Worker on its own Spark, so this
says nothing about a read from the second Spark, a later return or a gain in time.

Native return stays **disabled by default**. Repeated large CPU-staged returns
on an explicitly selected and qualified rail can benefit from native opt-in;
the measured first-use cost and lack of consistent benefit at 8 MiB do not
justify a global default-on setting. Native cancellation and fabric-failure
recovery were **NOT RUN** and remain separate limits, rather than an unresolved
default-policy decision. GB10 uses unified memory; raw CUDA free memory alone
is not a sufficient capacity decision. NCCL compute
traffic and actor-message returns are separate; nested AV always uses messaging.
A timed-out native read cannot free backing or ACK ownership until its
operation and exact-owner settlement are known. Hard unload does not override
that ownership. Qualification of this selected path does not authorize general
native use or transfer acceptance to untested workloads.
