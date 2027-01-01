---
name: dgx-monarch-dev
description: >-
  Contribute to dgx-monarch: author a new model-family adapter with its
  acceptance gates, follow independent-source contribution rules, run the
  CPU test suite and benchmark harness, and execute the release checklist.
  Use when working on dgx-monarch internals, porting a new model family,
  bumping torchmonarch, or preparing a release.
---

# dgx-monarch development

Work in `$COMFY_DIR/custom_nodes/dgx-monarch`, either the installation
checkout or a symlink to it. `docs/DESIGN.md` is the specification; section
numbers below refer to it.

Maintainability rules (§7): annotate public and internal interfaces with
types, keep modules
within 500 lines unless `tests/line_limit_helpers.py` records a reviewed
ceiling, put model-specific conditionals in adapters, keep the auto table as
data, and cite dated evidence for empirical constants.

The project's own engine is under construction and in no release. Code for it
follows §12: its five rules, its import list and its words for results. Read
§3.1 rule 7 before you open any source code of the model's maker: whoever has
read it may write the specification, not the engine's model code. The adapter,
xFuser and ComfyUI steps below are for the ComfyUI path.

## Independent-source checklist (§3)

1. Implement from the repository spec, current ComfyUI source, and public
   dependency APIs. Do not copy external implementations. The one vendored
   source file, the MIT INT8 GEMM kernel in
   `src/dgx_monarch/kernels/int8_gemm_triton.py`, is a reviewed exception
   (DESIGN §3.1).
2. xfuser stays external. Do not vendor it. Stock 0.8.0 comes from the package
   index; the patched `0.7.0+dgxm.npuimport1` that 1.4.0 built still runs,
   and `src/dgx_monarch/xfuser_build.py` holds the exact list that doctor and
   Worker setup enforce. Moving xFuser to another version needs the hardware
   fidelity controls first, then a change to that list.
3. For new behavior, identify the source in the PR, such as a specification
   section or public API document.
4. Public node and package identities stay `dgx-monarch` and `DGXMonarch*`.
5. Sign off external contributions under the DCO.

## Adapter authoring (§5.3)

Read `docs/ADAPTERS.md` first. Summary:

1. Study the family's comfy model source (`comfy/ldm/<family>/`).
2. Write the sharded forward (shard_seq after embeddings, sp_gather before the
   head; shard every per-token tensor).
3. Route self-attention through USP: `usp_options()` for pure-self-attn block
   loops, module bind for mixed blocks. Cross-attention stays stock.
4. Declare padding and mask rules; raise typed errors for unsupported USP behavior.
5. Keep every fused-kernel call on stock's kernel branch. A sharded span's call
   to a fused kernel must land on the same branch as stock's call for the same
   rows: comfy-kitchen's fused AdaLN switches kernels at 1024 kernel rows
   (batch times rows) per call, and the two round a few outputs differently.
   Route clipped span calls through the parity helper `at_stock_rows` in
   `adapters/flux3_adaln_parity.py` (FLUX.3 wires it in with
   `bind_adaln_parity`), which fills the call with zero rows to stock's row
   count and keeps the piece's rows. MOSS-Image reuses `at_stock_rows`,
   `loads_global` and `route_global` through `adapters/moss_image_seams.py`
   (`bind_norm_parity`). The proof is the GPU seam test
   (`tests/test_flux3_adaln_parity.py`, and `tests/test_moss_image_parity.py`
   for MOSS-Image) plus a one-step hardware comparison
   at a small size (704 square or below) and a one-reference edit, both
   expected bit-identical to one GPU.
6. Register in `ADAPTERS` (most specific first); a subclass whose forward
   contract differs raises `UnsupportedModelError` from `matches()`.
7. Complete the acceptance gates in `docs/ADAPTERS.md`: cross-rank latent
   identity, single-GPU reference fidelity, execution or typed refusal for
   every auto-table topology, a logged `hot-swap` after a LoRA tweak, and a
   passing lazy-swap identity gate for a LoRA stack.
8. Hardware gate before shipping: the template's derived cells run through the
   sweep harness on the pair at every preset and quant the matrix derives,
   scored against the single-GPU reference. Attach cell IDs, verdicts and
   elapsed times to the PR. `docs/SWEEP.md` section 2 gives the commands.

Implement families in this order: wan shape, flux shape, packed single-stream,
then video with per-token timesteps (`docs/ADAPTERS.md` "Family implementation
order").

## Actor invariants

* **Concurrent endpoints, serial compute (§5.2):** every `GPUWorker` endpoint
  is `async def`; the blocking GPU/CUDA/NCCL body runs on one `max_workers=1`
  executor (`_gpu_exec`) via `_on_gpu`, serialized by a single `asyncio.Lock`
  (`_gpu_lock`). Every endpoint that takes `_gpu_lock` must be
  `@concurrent_endpoint`. So must the slow reads that never take it
  (`artifact_identity`, `dual_bake_prequote`, `capacity_quote`, `status`), and each awaits its body
  on the I/O thread (`actor/worker_io.py`): a plain endpoint holds the actor's
  event loop until it returns, and cancellation and the client lease heartbeat
  run on that loop. Only three short endpoints that never take it stay plain:
  `renew_client_lease`, `cancel_sample` and `ack_latent_handoff`. The dispatch
  comment at the top of `actor/worker.py` gives the rule.
  `_on_gpu` copies contextvars: RDMABuffer reads the actor context, which is
  unset off-thread and would misbind to the client. Worker setup
  (`actor/worker_env.setup_impl`) pins `torch.set_num_threads(16)`
  (`DGXM_NUM_THREADS` overrides it) because using all 20 Spark cores starves
  host IO.
* **Cross-render pipeline (F2, §5.6):** `mesh.submit_sample` and
  `collect_sample` split eager send from deferred collect; `RenderPipeline`
  (`nodes/pipeline.py`) keeps at most the Init `pipeline_depth` renders in
  flight. The sequential path, `nodes/common.run_render`, is the depth-1 form:
  `submit_render(...)`, then `.result()`. The actor lock keeps compute serial,
  so latents stay byte-identical with or without overlap. Overlap helps queued
  shared-model video, large latents and many fast renders; compute-bound image
  renders gain little.
* **RDMA latent return (F3, §5.6):** default `off`; docs/DESIGN.md §5.6
  defines selected-rail qualification and links the recorded scope. Do not
  extend one passing configuration to an untested rail or workload. When enabled it is
  size-gated at `DEFAULT_RDMA_MIN_BYTES` (8 MiB in constants.py; config
  `rdma_min_bytes`, env `DGXM_RDMA_MIN_BYTES`). Never force-free RDMA backing
  in `unload` or `clear_vram`: a pipelined one-sided read may still be
  running. A `HandoffRegistry` entry keeps its backing until its exact
  generation and token ACK or an actor recycle. Live entries are capped at
  the pipeline depth; when the registry is full, the worker returns the latent
  by messaging and evicts no entry.
* **FSDP plus sequence parallelism (§5.4):** `uly2+fsdp` puts two NCCL
  communicators on the same two ranks (FSDP all-gather over the world group,
  USP all-to-all over the Ulysses group), and they deadlock at world=2 without
  `NCCL_LAUNCH_ORDER_IMPLICIT=1` (NCCL >= 2.26). Every worker setup sets it
  and nothing clears it, because NCCL reads it once per process, at the first
  launch. At the default `fsdp_prefetch_depth` of 1,
  the empty FSDP2 forward-prefetch list in `adapters/fsdp.py` is a defensive
  pin, not part of the fix. At world=2 it is byte-identical to resident, with
  about 1/world of the weights per rank, and took 0.97 to 2.05 times `uly2`'s
  time in the September 2026 campaign, 1.53 in the middle.
  `ring2+fsdp` raises a typed refusal. `NCCL_PROTO` stays unset: the `PROTO=LL` rule
  (Appendix A) is a separate hazard and still holds.

## Test / validation ladder

```bash
ruff check __init__.py src tests benchmark tools studio/tests
mypy -p dgx_monarch
bash scripts/test_cpu.sh                           # CPU, timing + slow-test report
python tools/gen_templates.py --check
# hardware (Spark pair): follow the smoke contract in docs/THREAT_MODEL.md
dgxm doctor
# first run: cp benchmark/matrix.example.toml benchmark/matrix.toml (gitignored)
python benchmark/run_matrix.py --matrix benchmark/matrix.toml
```

Public-source CI covers lint, unit tests, artifacts, and canaries on hosted
runners. It never routes a job to protected hardware. Hardware validation
uses reviewed hand-run scripts and tools from this repository;
docs/THREAT_MODEL.md records the contract. No archive or separate hardware-control
repository is required. Keep host-specific wrappers, configuration and raw
evidence in a private workspace, and review wrappers before execution.
Verify the exact public source commit and source manifest on every host, obtain
operator authorization, and passively check idle state and ownership before
execution. No CI workflow, Actions
runner, or scheduled job may execute on protected hardware. For a check without
a clean recorded run, report the hardware gate as **NOT RUN**. Worker services
persist; stopping one requires explicit maintenance authorization and verified
restoration. Native latent RDMA remains off by default. Keep
[selected-rail return qualification](../../docs/VALIDATION.md#native-rdma)
within its recorded scope; positive-step qualification is limited to the recorded at-threshold case and one full render.

## torchmonarch bump procedure (§6.3)

1. Introspection first: run `tests/canary/monarch_surface_canary.py snapshot`
   against the candidate in a scratch environment and compare it with the
   checked baseline. A `dir()` diff shows additions, not behavior. Review
   semantic changes such as dispatch behavior and warning classes explicitly.
   Schema 2 also requires native RDMA import and empty-action construction;
   these do not touch hardware. Run the `cpu-smoke --output <path>` subcommand
   for local actor/Future/ProcMesh semantics with the intended Torch build.
2. Run `tests/dispatch_contract_probe.py` under the candidate. An API-name
   comparison cannot detect changes to dispatch behavior.
3. Update the pin in every declaration (`pyproject.toml`, `requirements.txt`,
   `scripts/setup_env.sh`, `TORCHMONARCH_PIN`, and the tests that assert the
   old version). A trusted Gate `PASS` row binds the source manifest digest,
   which the `TORCHMONARCH_PIN` edit changes, so no PASS measured under the
   old pin authorizes the new one. The release that carries the new pin must
   still declare another `__version__` than the release that carried the old
   one, so that no two released builds share a version: bump it in the same
   commit unless the pin moves inside a version not yet released. Take the
   checked baseline from the canary workflow's own environment:
   push the branch, dispatch `torchmonarch-canary` on it, and commit its
   `pin.json` artifact as `tests/fixtures/torchmonarch_pin_<version>.json`,
   with the version's dots written as underscores (`tests/test_monarch_surface.py`
   builds the name from `TORCHMONARCH_PIN`; for 0.8.0 it is
   `torchmonarch_pin_0_8_0.json`). A snapshot taken elsewhere carries other
   Torch strings, which the checked-pin step blocks on. Update `.github/workflows/ci.yml` and
   `.github/workflows/torchmonarch-canary.yml`, which name that file, and
   review `PIN_SEMANTICS` in `tests/test_monarch_surface.py`.
4. After active work has stopped, deploy the same version atomically on every
   host. The attach refuses, before it dials, a Worker loop whose recorded
   torchmonarch is not the one the driver loaded, and a driver keeps the
   version it loaded until it restarts, so a half-deployed pin stops renders
   until every side matches. Update the source checkout and exact dependency
   pin on all hosts, then restart the Workers and ComfyUI and run doctor.
5. Hardware gate: measure `status` latency during a live render (poll
   `dgxm status` or `dgxm top` while a render holds the GPU) and compare it
   against the dated concurrency result in docs/VALIDATION.md. The
   Cluster Status (DGX Monarch) node cannot measure concurrent latency:
   ComfyUI queues its prompt until the render ends. Also test mid-render
   cancel and recycle, a null A/B across two driver sessions with fresh pixel
   baselines per pin, and one combination's Gate run against its ledger rows
   before repeating Gate checks across the fleet.
6. Add the CHANGELOG entry.

`git grep -lE '(from|import) monarch\b|import_module\("monarch' src` lists the
modules that import torchmonarch. `git grep -l 'monarch\._src' src` lists the
modules that name one of its private modules. It adds those that only hold such
a name as a string: the ones that find actor processes by the private bootstrap
module (`actor_lifetime`, and in `cli/` process identity with `proc_identity`
and `process_inspector`, the reap ledger `actor_ledger`, `sol_install_guard`
and the two setup-service script modules), the list of lifecycle touchpoints
(`monarch_lifecycle_touchpoints`) and the retired meshes (`retired_meshes`).
Review both sets on a bump.

## Release checklist

1. `ruff`, mypy, pytest, template generation and `python -m build` pass.
   Smoke-test a fresh Git checkout directly under ComfyUI `custom_nodes`:
   install it with an explicit `COMFY_PYTHON` and the docs/INSTALL.md recipe,
   which runs `"$COMFY_PYTHON" -m pip install -e` on the checkout under the
   torch constraint and takes stock xFuser 0.8.0 from the index.
2. Run the authorized hand-run hardware checks against the exact public source
   SHA, including each feature-specific validation, under the
   [hardware-smoke contract](../../docs/THREAT_MODEL.md#github-actions-to-trusted-hardware).
   Follow the [comparison method](../../docs/VALIDATION.md#comparison-method)
   in VALIDATION, and use this repository's
   [sweep harness](../../docs/SWEEP.md) for template cells and the scripts
   under `benchmark/` and `tools/`. Do not arm a source-repository hardware
   route. Record unperformed checks as **NOT RUN**. Keep raw evidence private
   and attach only reviewed, sanitized conclusions to release notes. Add a
   dated VALIDATION section that names the tested source commit, as the v1.1.0
   [operator acceptance record](../../docs/VALIDATION.md#onboarding-and-operator-acceptance)
   does. Compare manually maintained tables with those results; operator checks
   do not validate model families.
3. Move the CHANGELOG `[Unreleased]` entries under a new
   `## [X.Y.Z] - YYYY-MM-DD` heading, leaving `[Unreleased]` empty above it.
   Bump `__version__` in `src/dgx_monarch/__init__.py` (pyproject reads the
   version from it) and the version assertion in `tests/test_cli.py`, unless a
   torchmonarch bump already did. Update the version sentence at the top of
   docs/DESIGN.md and the README's example-workflow count.
4. Node API diff review: mapping keys and ordered input names/types/defaults
   are semver-governed and snapshotted in `tests/node_input_contract.json`.
   New inputs remain optional or hidden and append-only.
5. Measured claims identify the actual run date and supporting evidence.
   Editing documentation does not establish hardware validation.
6. Tag the exact commit whose required checks passed and repeat the
   source-checkout smoke from that
   tag.
