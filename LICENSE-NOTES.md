# License notes

dgx-monarch is licensed under the Apache License, Version 2.0. See `LICENSE`
for the terms. The copyright holder is Deen Media, LLC.
This file explains which components the repository distributes and which users
install separately. It is not legal advice.

## Direct and optional runtime dependencies

| Component | License | Relationship |
|---|---|---|
| dgx-monarch | Apache-2.0 | Source distributed by this repository; copyright Deen Media, LLC |
| torchmonarch | BSD-3-Clause | Runtime dependency installed separately |
| xfuser / xDiT | Apache-2.0 | External runtime dependency installed separately, stock 0.8.0 from the package index; the patched 0.7.0+dgxm.npuimport1 that 1.4.0 built locally changed only the version metadata and made the optional-NPU import lazy |
| yunchang | Apache-2.0 | Runtime dependency installed separately; also required by xfuser |
| ComfyUI | GPL-3.0 | Runtime host installed separately by the user |
| Textual | MIT | Optional TUI dependency installed separately |
| nvidia-ml-py | BSD | Runtime dependency installed with the pinned torchmonarch package and also declared in the optional `tui` extra |
| sol-attn | see its own notices | Optional sparse-attention kernel installed separately; its distribution declares no single license expression, and its `THIRD_PARTY_NOTICES.md` names BSD-3-Clause and Apache-2.0 components |
| apache-tvm-ffi | Apache-2.0 | Optional; the Sol-Attn path needs it beside sol-attn, installed separately |
| nvidia-cutlass-dsl | NVIDIA Software License Agreement | Optional CuTe compiler for the Sol-Attn path, installed separately |
| aiohttp | Apache-2.0 | Optional `studio` extra dependency installed separately; its distribution also declares MIT for bundled parser code |
| Pillow | MIT-CMU | Optional `studio` extra dependency installed separately |
| Triton | MIT | Optional runtime dependency installed with PyTorch; the vendored INT8 GEMM kernel compiles with it |

Dependency projects retain their own licenses, notices, and distribution
terms. The repository's `NOTICE` file contains the dgx-monarch copyright line
and names the vendored INT8 GEMM kernel.
The generated wordmarks contain DejaVu Sans Bold glyph outlines; their font
notice is preserved in `THIRD-PARTY-NOTICES.txt`. The compiled Studio bundle
under `src/dgx_monarch/studio/static/assets/` is the one shipped third-party
runtime: it carries code from the Svelte, Vite, clsx and esm-env packages
listed under [Studio frontend bundle](#studio-frontend-bundle), and their
notices are in [`THIRD-PARTY-NOTICES.txt`](THIRD-PARTY-NOTICES.txt). Apart from
that bundle, the repository includes one vendored source file, the
MIT-licensed INT8 GEMM kernel under
[Vendored INT8 GEMM kernel](#vendored-int8-gemm-kernel), and it includes no
font binaries. The reader of FITQ weights follows a published format text under
CC BY 4.0 and contains no code of that project; its credit is in
`THIRD-PARTY-NOTICES.txt`. Redistributions under
Apache-2.0 section 4(d)
keep `NOTICE` with the source. Packaging or redistributing dgx-monarch together
with other software may create additional obligations; redistributors are
responsible for assessing the combination they ship.

## Studio frontend bundle

The optional Studio page is compiled from `studio/` by `npm run build` and
committed with the Python package. Node and the packages below are needed only
to rebuild it; installing or running Studio needs neither.

| Component | License | Relationship |
|---|---|---|
| Svelte | MIT | Build dependency; its compiled runtime ships inside the Studio bundle |
| Vite | MIT | Build tool; its module-preload helper ships inside the Studio bundle |
| clsx | MIT | Svelte runtime dependency; its compiled code ships inside the Studio bundle |
| esm-env | MIT | Svelte runtime dependency; its compiled code ships inside the Studio bundle |

The other development tools in `studio/package.json`, such as svelte-check,
TypeScript and Prettier, put no code in the bundle. `studio/package-lock.json`
fixes the bundled versions. A change that moves any bundled package to another
version updates its notice in `THIRD-PARTY-NOTICES.txt` in the same change.

## Vendored INT8 GEMM kernel

`src/dgx_monarch/kernels/int8_gemm_triton.py` runs comfy-kitchen's INT8 GEMM
as a Triton kernel. It is vendored from kan11's gb10-comfyui-tuning, file
`patches/ck_int8_patch.py` at commit
`d68916bf06c7ab01e0c557c67c64a1a06eb0ceef`, with the changes its header lists.

| Component | License | Relationship |
|---|---|---|
| gb10-comfyui-tuning INT8 GEMM kernel | MIT | Vendored source file, copyright (c) 2026 kanthai; its changes are distributed under the same terms |

The file keeps the MIT notice in its header, `THIRD-PARTY-NOTICES.txt` repeats
it in full, and `NOTICE` names it. It is admitted under
[DESIGN.md section 3.1](docs/DESIGN.md#31-the-rules) because a dated record
proves its output identical to the kernel it replaces. A change to the file
keeps its header notice and updates the header's list of changes.

## Published model data in the engine

DGX Monarch Engine is under construction and in no release. Its folder
`src/dgx_monarch/engine/parts/` holds a few numbers, names and one text pattern
from published model files: Wan 2.2, Qwen3.5-27B with the transformers library,
and EAR-VAE, all Apache-2.0. `THIRD-PARTY-NOTICES.txt` lists each with its
source. No program text and no weights of these projects are included. Weights
are downloaded by the user under their publisher's terms.

## Source boundary

dgx-monarch integrates with separately installed projects through their public
or runtime interfaces. Model adapters implement distributed execution for
supported models without including dependency implementations.

Contributions must be the contributor's original work or material the
contributor has the right to submit under this repository's license. When a
change depends on an external specification, API, or behavior, identify that
source in the pull request. Do not copy third-party implementation code into
this repository; the INT8 GEMM kernel above is the one reviewed exception.
Install xfuser and other runtime dependencies separately; no third-party wheel
or source is committed. Earlier releases rebuilt a temporary xFuser wheel
locally from a SHA-verified official wheel. 1.5.0 takes stock xFuser 0.8.0 from
the package index. The Studio bundle is build output from locked packages, not
copied source; rebuild it rather than edit it.

## Contributions

External contributions require a Developer Certificate of Origin sign-off via
`git commit -s`. The project does not require a Contributor License Agreement.
