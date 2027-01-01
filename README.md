<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/monarch-wordmark-dark.svg">
  <img src="docs/media/monarch-wordmark.svg" alt="DGX Monarch" width="640">
</picture>

# Use both Sparks in ComfyUI

[![ci](https://github.com/Deen-Media/dgx-monarch/actions/workflows/ci.yml/badge.svg)](https://github.com/Deen-Media/dgx-monarch/actions/workflows/ci.yml)
[![comfy-canary](https://github.com/Deen-Media/dgx-monarch/actions/workflows/comfy-canary.yml/badge.svg)](https://github.com/Deen-Media/dgx-monarch/actions/workflows/comfy-canary.yml)
[![license: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Generate images and video across two DGX Sparks from one ComfyUI window. Split a render between the GPUs, run separate prompts at once, or shard supported model weights to fit larger checkpoints.

DGX Monarch provides model loaders, samplers, memory controls, and 77 example workflows. Text encoding, VAE decode, saving, and the rest of your graph stay in ComfyUI; an opt-in setting lets the Workers share a long video decode.

DGX Monarch is one project with two front ends. The ComfyUI pack described here is the one you can use. The other is DGX Monarch Engine, an engine of our own that will run without ComfyUI. It is under construction and not in any release, and nothing changes for ComfyUI users today ([design](docs/DESIGN.md#12-dgx-monarch-engine)).

[Get started](docs/QUICKSTART.md) · [Installation](docs/INSTALL.md) · [Model support](docs/MODELS.md) · [Benchmarks](docs/BENCHMARKS.md)

<a id="what-this-is"></a>

## Why use it?

- **Wait less for a render.** Distribute one supported image or video job across the pair. The results below compare the same graph on one GPU and two.
- **Work on two prompts at once.** Fleet runs a separate render on each GPU, useful for trying prompts or processing independent jobs.
- **Fit larger models.** FSDP divides supported model weights between the GPUs. It is a capacity option and can be slower; text encoders, VAEs, and other driver work still need local memory.
- **Avoid unnecessary model copies.** Slab residency and low-RSS LoRA handling reduce duplicate weights in shared memory. Built-in checks compare these paths with stock residency before reuse.
- **Start with a model workflow.** Choose a template, select your files, and queue it. Automatic selection chooses a supported GPU layout for the model; the model guide explains the manual options.
- **See what the pair is doing.** The ComfyUI sidebar and `dgxm top` show memory use, render progress, connection state, and errors.
- **Decode video on both GPUs (opt-in).** With `worker_vae_decode = "auto"` ComfyUI's VAE Decode (Tiled) node splits a video decode over the Workers, byte-identical to its decode on one Spark. On MiniMax H3 plain VAE Decode splits too; on every other family it stays on one Spark. A decode too small to get faster stays on one Spark. The option stays off by default. On 2026-12-27 the split of this release gave the same frames as one Spark for Wan 2.2 TI2V 5B, MiniMax H3, LTX 2.5 and HunyuanVideo 1.5; other families passed on development builds before it. ([Model support](docs/MODELS.md#worker-assisted-vae-decode)).

## Studio

Studio is an optional browser workspace for the pair. Pick a bundled
workflow, write the prompt, queue renders on the driver and follow them on
one page, with Gallery, Queue, Library and the Grids, Fleet and Operations
utilities beside it.
Studio listens only on this computer. It signs your browser in with a link
that holds its access token; treat that link like a password. Install the
`studio` extra ([INSTALL](docs/INSTALL.md#optional-studio-companion)), tell
Studio once where ComfyUI listens, in `cluster.toml`
([CLUSTER](docs/CLUSTER.md#studio-optional)):

```toml
[studio]
driver = "http://127.0.0.1:8188"
```

Use the address your ComfyUI listens on; Studio keeps its records for the
first driver address it uses. Then start it on the computer that runs
ComfyUI:

```bash
dgxm studio
```

`dgxm studio` reads your `cluster.toml`, starts Studio and opens it in your
browser, or prints the link when there is no display. `dgxm studio up` keeps
it running as a user service, and `dgxm studio tunnel <host>` prints the SSH
line that reaches it from a laptop.

[![DGX Monarch Studio with test fixture data](docs/media/dgxm-studio.png)](docs/STUDIO.md)

Shown with the CPU test fixture, so no model ran. The
[Studio guide](docs/STUDIO.md) covers setup, remote access and what is not
finished yet.

## Featured workflows

<table>
<tr>
<td width="50%" valign="top">
<a href="example_workflows/dgx-monarch-krea2-t2i.json"><img src="example_workflows/dgx-monarch-krea2-t2i.jpg" alt="Krea2 workflow" width="360"></a><br>
<strong>Krea2 RAW and Turbo</strong><br>
Image generation, with LoRA support and several ways to split work across the pair.
</td>
<td width="50%" valign="top">
<a href="example_workflows/dgx-monarch-minimax-h3-t2va.json"><img src="example_workflows/dgx-monarch-minimax-h3-t2va.jpg" alt="MiniMax H3 workflow" width="360"></a><br>
<strong>MiniMax H3</strong><br>
Video with audio, from text or from guide images, and still images with editing. In a graph of your own it also takes reference images and videos.
</td>
</tr>
<tr>
<td width="50%" valign="top">
<a href="example_workflows/dgx-monarch-ideogram4-t2i.json"><img src="example_workflows/dgx-monarch-ideogram4-t2i.jpg" alt="Ideogram4 workflow" width="360"></a><br>
<strong>Ideogram4</strong><br>
Image generation with support for its two-model workflow.
</td>
<td width="50%" valign="top">
<a href="example_workflows/dgx-monarch-qwen-image21-edit-rgba.json"><img src="example_workflows/dgx-monarch-qwen-image21-edit-rgba.jpg" alt="Qwen Image 2.1 editing workflow" width="360"></a><br>
<strong>Qwen Image 2.1</strong><br>
Image generation and editing with up to ten references, including alpha-masked images.
</td>
</tr>
</table>

The pack also includes [Kroma BF16, INT8 and 2x upscale workflows](docs/MODELS.md#model-kroma),
Flux, FLUX.3 Klein, MOSS-Image and its Kromoss fine-tune, Chroma, LTX, Hunyuan, Wan, and other families. Kroma uses the Krea2 runtime;
its resident BF16, local INT8 and BF16 2x refinement graphs matched their
[listed stock references](docs/VALIDATION.md#evidence-kroma). Manual
`uly2+fsdp` also matched these three workflows at batch 1; batch-2 `dp2+fsdp`
remains **CHECK** for stock fidelity. [Model support](docs/MODELS.md) lists the
tested configurations and limits for each. Support for one workflow does not
mean every precision, LoRA, or parallel mode has been tested.

<a id="what-we-measured"></a>

## Measured results

Recorded renders on two DGX Sparks connected over ConnectX-7 200G:

| Workflow | One GPU | Two GPUs | Speedup |
|---|---:|---:|---:|
| Krea2 RAW BF16, 1536×1536, 8 steps, CFG++ sampler, Ulysses | 76.3 s | 47.4 s | 1.61× |
| Ideogram4 FP8, dual-model, 1024×1024, 20 steps, Ulysses | 35.6 s | 23.9 s | 1.49× |
| MiniMax H3 INT8 ConvRot, 1280×720, 241 frames, 20 steps, Ulysses, sampling only; one Monarch worker on one GPU | 34m 53s | 18m 55s | 1.84× |

All three ran on 2026-12-30 on a release candidate of 1.5.0, with ComfyUI 0.50.0, xFuser 0.8.0 and NVIDIA driver 580.196.11. The one-GPU side is DGX Monarch with one worker on one Spark, not stock ComfyUI. The times of Krea2 and Ideogram4 are the median of three renders by ComfyUI's own clock, with a warm model and the encoded text already in ComfyUI's cache, so they hold the sampling, the VAE decode and the saving. H3 is one first render a side, and its times are the sampling alone: loading the model, encoding the prompt and decoding the video come on top.

In all three rows the latents of these full renders were bit-identical on one GPU and two, for H3 both video and audio. Automatic selection takes cfg2 for the Krea2 graph, not the Ulysses of the table: on 2026-10-14 cfg2 was bit-identical to one GPU and ran the sampler 1.23× faster than Ulysses (36.3 s against 44.8 s; one GPU 72.9 s). Those are sampler times from [Campaign K](docs/BENCHMARKS.md#campaign-k-cfg2-against-uly2-2026-10-14-head-capped), without the VAE decode and the saving, so compare them with each other, not with the table. On both of these dates the first Spark was capped at 2100 MHz (its median was 2086 MHz in the runs of the table) and the second was not. H3 uses exact attention. Results depend on the settings and hardware; [benchmark details](docs/BENCHMARKS.md#selected-results) describe each comparison.

**Qwen Image 2.1:** 12 model formats matched native ComfyUI output in one-step tests. Separate full 25-step generation and editing tests also matched, including ten-reference editing. Those tests ran without the optional prefix cache or compared renders that both used it. The cache is approximate: at 25 steps two renders read NRMS 0.0200 and 0.0461 against the same renders without it. With it, 25 steps sampled in 15.7 s on two Sparks and 24.7 s on one. [Qwen test results](docs/VALIDATION.md#evidence-qwen-image-2-1).

[Full benchmarks](docs/BENCHMARKS.md) include slower configurations. [Validation](docs/VALIDATION.md) explains output comparisons and remaining gaps. [Campaign results](docs/CAMPAIGN_RESULTS.md) provide the detailed measurements.

## Watch the pair

Run `dgxm top` to see memory use, render progress, GPU activity, and connection status in your terminal. The ComfyUI sidebar shows the same cluster while you work on a graph.

[![DGX Monarch terminal dashboard with sample data](docs/media/dgxm-top.png)](docs/TUI.md)

Dashboard shown with sample data. See the [TUI guide](docs/TUI.md) for setup, keyboard controls, and recording.

## When not to use it

- **You have one small GPU.** A single GPU cannot split a render. The records
  here come from DGX Sparks; other GPUs have no recorded run.
- **The model already fits and is fast enough.** Splitting helps large images
  and video. On the pair PixelDiT took 10.0 s against 12.0 on one Spark, and the
  PiD 4K upscale 34.0 s against 34.2 ([Benchmarks](docs/BENCHMARKS.md)).
- **You make quick, small images.** The shorter a render, the more the pack's
  own work counts: on 2026-08-21, with version 1.0.0 and the FP8 file at CFG 1.0,
  an 8-step Krea2 render at 1536×1536 took 70.2 s through it on one Spark against
  64.1 s in plain ComfyUI, and 48.0 s on two. A shorter render
  may gain nothing from a second Spark; [Fleet](docs/CONCEPTS.md#rendering-across-gpus-topologies) renders two
  prompts at once instead.

## Set up with a coding agent

Use an agent with a shell on the driver Spark, approved SSH access to the other
Spark, and access to the selected ComfyUI and model directories. It needs
network access for source and dependency downloads. A browser-only agent cannot
complete the hardware steps without a connection to those machines. You may
need to approve maintenance or complete sudo, SSH trust, repository access, or
model-license steps yourself. Grant read or write access only where needed,
using the narrowest existing parent directories for files it will create.
Keep its sandbox enabled. Never paste private keys or tokens into chat.

Copy this prompt into your agent:

```text
Help me install DGX Monarch from https://github.com/Deen-Media/dgx-monarch on my two DGX Sparks. Use the checkout I provide, or clone the repository if needed. Explicitly read skills/dgx-monarch/SKILL.md and follow it and its linked docs; do not assume skills are discovered automatically.

Discover the existing setup and prerequisites first. Ask together for missing inputs and the specific read or write directory access you need. Then present one concise installation and recovery plan, explicitly listing package, service and any security changes for approval. Reuse that approval for the listed work; ask again only if the scope changes. Preserve existing environments, models, credentials and unrelated work. Never print credentials. Reuse my existing installation where suitable; ask where new permanent files should live. Ask whether I want the dgxm TUI and an easy launch script, and where to save the script. Do not install into temporary or chat-output folders. This is a normal installation, not a clean-machine acceptance test.

Use a supported model and workflow I already have or choose. Chroma is optional; recommend it only if I have no preference. Follow the selected model's documented files and distributed settings. Complete a real distributed render, save its output, and show that both Sparks participated. Check that rerunning setup preserves the installation. Finish with how to start it, which machine and browser URL to use, whether ComfyUI is running, and where the installation, workflow and outputs live. Then report the commit, versions, reused components, manual steps, results and limitations. Do not claim success from imports or Doctor alone.
```

The maintained setup procedure is [skills/dgx-monarch/SKILL.md](skills/dgx-monarch/SKILL.md).
Review the agent's plan before it changes your machines. See the
[fresh-agent installation results](docs/VALIDATION.md#fresh-agent-installation)
for the tested setup and its limits.

## Get started

You need an existing ComfyUI installation. For the tested two-Spark setup, both hosts need matching software and model files, plus an isolated, source-restricted fabric connection. Read the [fabric requirements](SECURITY.md#fabric-trust-boundary) before setup: the attach API has no peer authentication, and restricting the Worker port alone is insufficient.

1. Follow [INSTALL](docs/INSTALL.md) using the Python that starts ComfyUI. Keep its CUDA torch build, unless it is torch 2.16, on which [this release does not run](docs/INSTALL.md#torch-2-16), and install this checkout under `custom_nodes`.
2. Configure the pair with [guided setup](docs/INSTALL.md#guided-multi-node-setup), then check `dgxm doctor` and `dgxm status`.
3. Keep ComfyUI in a foreground terminal. Open **Workflow → Browse Templates → dgx-monarch** and choose a supported workflow for your model. [QUICKSTART](docs/QUICKSTART.md#first-distributed-render) explains the choice and includes an optional Chroma recipe.
4. Queue the graph. See [QUICKSTART](docs/QUICKSTART.md) for the node layout and first-run checks.

Worker services stay running when ComfyUI closes. Use `dgxm down` when you intend to stop them.

One Spark also works: Init `mode=auto` without `cluster.toml` stays local. The memory tools, templates, sidebar, and diagnostics remain available.

## Before the first render

With the default `auto_gate=first_use`, a new combination using slab and low-RSS or FSDP may run reference renders before producing your result. Allow **2-4 minutes** on the tested hardware. A successful check is reused for the same combination; an upgrade requires new checks before those results can be reused.

If the comparison fails, supported resident paths use stock residency with the memory optimizations disabled. FSDP has no stock fallback and refuses. Some large FSDP checkpoints cannot fit the gate's reload; [the model guide](docs/MODELS.md) and [troubleshooting](docs/TROUBLESHOOTING.md) explain the available choices.

Native latent RDMA is **off by default**. [Selected-rail return checks](docs/VALIDATION.md#native-rdma) have limited recorded coverage; positive-step qualification is limited to the recorded at-threshold case and one full render. Latents return through actor messages; this does not disable NCCL rendering across the pair. [`comfy_managed` residency](docs/TROUBLESHOOTING.md#62-comfy-managed-residency-what-the-comfy_managed-widget-does-and-everything-it-refuses) is opt-in and has additional memory and LoRA restrictions. Smaller jobs may gain little from using two GPUs.

## Updating

Read the [changelog](CHANGELOG.md) before you update. Before the first update
from 1.4.0, follow [Upgrading from 1.4.0](docs/INSTALL.md#upgrading-from-140);
an install on an older release follows the sections after it as well.

1. Stop ComfyUI. Both update modes refuse while a driver answers. Finish or
   stop every other render on these Workers too: an update restarts them.
2. Check where each host's Workers run. A path under `releases/` means a
   release slot:

   ```bash
   readlink -f ~/.local/share/dgx-monarch/src
   ```

   Guided multi-node setup puts remote Workers in release slots, and a verified
   update puts every Worker in one.
3. Update in the matching mode:
   - One Spark, or Workers that run from plain source directories:
     `dgxm update`.
   - Any Worker in a release slot: `dgxm update --verify --target <ref>`, with
     a release tag or commit as `<ref>`. Plain update cannot change a slot;
     [TROUBLESHOOTING #118](docs/TROUBLESHOOTING.md#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)
     repairs an install where it ran anyway.
4. Start ComfyUI again. Under the default `auto_gate=first_use`, each model,
   residency and LoRA combination runs its first-use Gate once more on its
   first render, as [Before the first render](#before-the-first-render)
   describes.

`dgxm update` moves only dgx-monarch and its torchmonarch pin; update ComfyUI
your own way. This release needs ComfyUI 0.45.0 or newer on the driver and on
every Worker. [INSTALL](docs/INSTALL.md#updating) covers every flag, recovery
and rollback.

## Documentation

[Studio](docs/STUDIO.md) describes the optional browser companion and its
current acceptance gaps. Studio, the CLI, the TUI and ComfyUI workflows are all
supported interfaces.

[Documentation index](docs/README.md) · [Model guide](docs/MODELS.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [FAQ](docs/FAQ.md) · [Contributing](CONTRIBUTING.md)

DGX Monarch uses [PyTorch Monarch](https://github.com/meta-pytorch/monarch) for actors and [xDiT / xfuser](https://github.com/xdit-project/xDiT) for parallel attention, inside [ComfyUI](https://github.com/comfyanonymous/ComfyUI). These dependencies are installed separately; this repository does not vendor their code.

License: [Apache-2.0](LICENSE).
