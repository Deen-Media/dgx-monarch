# dgx-monarch: Design and Architecture

**Status:** current architecture contract for the two-Spark release. The
message-return boundary and reattach checks passed on October 8, before the
0.7.0 migration. Native return stays off by default; later selected-rail checks
have the limited scope recorded in [Validation](VALIDATION.md#native-rdma). Verified update now
supports a Worker
on the driver's host; [Validation](VALIDATION.md#operator-checks) records the
update results and limits. The benchmark
campaign covers a documented subset, not the full matrix. The package declares
version 1.5.1. Release 1.5.0 moved the Monarch dependency from 0.7.0, which 1.2.0 moved
to and which has local CPU, native-load and [exact-source paired hardware evidence](VALIDATION.md#gpu-checks-for-the-070-migration),
to 0.8.0, which has local CPU and native-load evidence and paired hardware runs
[on dev builds](VALIDATION.md#pair-runs-late-1-5-0) and on
[the release candidate](VALIDATION.md#candidate-runs-2026-12-27).
Clean cancellation remains unproven despite successful explicit recovery;
native cancellation and fabric-failure recovery remain untested.
[Release history](../CHANGELOG.md) records what changed since 1.2.0 and how to
update from it; section 9 tracks acceptance.
The runtime also includes low-RSS LoRA residency, zero-copy slab residency,
the identity gate and ledger, `dgxm top`, Fleet sampling, an RDMA latent-return
path that is off by default with scoped qualification (§5.6), and the per-family
adapter registry (§5.3). Hardware-validation scope is recorded per family and
path in [MODELS.md](MODELS.md) and [VALIDATION.md](VALIDATION.md).

This document defines the architecture and safety requirements. See
[CONCEPTS.md](CONCEPTS.md) for terminology, [TRUST.md](TRUST.md) for the
identity-gate trust model, and CHANGELOG.md for release history.

dgx-monarch runs image and video generation across GPU nodes using Monarch
actors and typed failures. It is one project with two front ends. The ComfyUI
pack, with benchmark-seeded topology selection, is the one that exists and
ships today. The second, DGX Monarch Engine, is under
construction and is not in any release; section 12 holds its contract. Unless
a sentence names the engine, this document describes the ComfyUI path.

[Validation](VALIDATION.md) records tested configurations and their limits.
The canaries under `tests/canary/` catch ComfyUI and torchmonarch API changes.

---

## 1. Vision and positioning

dgx-monarch runs diffusion inference across multiple GPUs/nodes. Today it is a
**ComfyUI custom-node pack and cluster runtime**. DGX Monarch Engine, which
will need no ComfyUI, is being built beside that as a second front end (§12).
The ComfyUI path uses:

- **PyTorch Monarch** (BSD-3-Clause) for orchestration: persistent per-GPU actors,
  supervision trees, typed remote errors, one persistent
  Worker service per host;
- **xDiT/xfuser** (Apache-2.0) for the sequence/CFG-parallel algorithms,
  stock 0.8.0 from the package index (§3.1); the engine will not use it;
- **NCCL / torch.distributed** for tensor communication.

The runtime provides:

| Dimension | dgx-monarch behavior |
|---|---|
| Standing infrastructure | one `worker_loop` process per host; ComfyUI is the client |
| Failure surfacing | typed `SupervisionError`, fail-fast handling for known-dead actors, and `MeshFailure` telemetry |
| Recovery granularity | a supervision failure retires the whole fleet, and the next Init or render brings up a fresh one once the old processes are confirmed gone (§5.1); an endpoint error keeps the live fleet |
| Big-tensor transport | actor messaging plus size-gated, default-off one-sided RDMA (§5.6) |
| Cluster bring-up | `dgxm` CLI, config file, and preflight doctor |
| Topology selection | benchmark-seeded auto mode (§5.4) |
| Repository license | Apache-2.0; dependency boundaries are documented in LICENSE-NOTES.md |

The control plane improves operation, failure handling, and user experience;
on the ComfyUI path, render speed depends on the unchanged data plane. The
engine will have a data plane of its own, and its results are recorded apart
from those of the ComfyUI path (§12).

---

## 2. Scope

### 2.1 Model architecture targets

These models set distinct architecture and capacity requirements.

| Model | Family / attention shape |
|---|---|
| **Krea2** (RAW + Turbo) | wan-family DiT |
| **Chroma** | flux-family DiT |
| **Ideogram4** | PixelDiT (head_dim 256), dual-model asymmetric CFG |
| **LTX** (2.3 and 2.5) | LTX video DiT, packed video+audio streams |
| **Wan 2.2** (t2v/i2v) | wan video DiT (14B MoE: high-noise and low-noise checkpoints) |
| **MiniMax H3** | packed text+audio+video single stream, NestedTensor AV latent |

[MODELS.md](MODELS.md) holds the complete support and evidence matrix and is
the reference for each family's recommended topology, quantization support, and
hardware-validation status.

On the ComfyUI path, quantization follows the **stock ComfyUI loader** surface:
bf16, scaled fp8, and the comfy_kitchen formats (int8-convrot, mxfp8, nvfp4).
GGUF remains deferred. On both paths, the project's exact-math policy excludes
caching and staleness accelerators such as TeaCache, EasyCache, and FBCache.
Section 12.5 defines the words the engine uses for its results and formats.

### 2.2 Hardware targets

- **Tier 1 (validated):** 2x NVIDIA DGX Spark (GB10, aarch64, UMA) over ConnectX 200G RoCE.
- **Tier 2 (designed-for, needs community validation):** any 2-8 node Linux
  cluster with NCCL-capable fabric; single-node multi-GPU boxes.
- The code must never hardcode Spark specifics; they live in a fabric profile
  (§6.1, [CLUSTER.md](CLUSTER.md#fabric-profiles)).

---

## 3. Licensing and dependency boundaries

The repository source is Apache-2.0 licensed, copyright Deen Media, LLC.
Dependencies and runtime hosts remain separately installed.
[LICENSE-NOTES.md](../LICENSE-NOTES.md) is the canonical dependency and
distribution-boundary inventory.

### 3.1 The rules

1. Repository implementation is authored for this project from its
   specifications, current public APIs, and documented runtime behavior.
   Contributions must identify any external source that informed an
   implementation and must not copy third-party implementation code. Two
   shipped exceptions exist. The first is the compiled Studio bundle under
   `src/dgx_monarch/studio/static/assets/`: `npm run build` produces it from
   the locked frontend packages, so it carries the MIT-licensed Svelte runtime
   and small Vite, clsx and esm-env helpers, whose notices live in
   `THIRD-PARTY-NOTICES.txt`. A lockfile change that moves one of those
   packages updates its notice in the same change. The second is the INT8 GEMM
   kernel in `src/dgx_monarch/kernels/int8_gemm_triton.py`, vendored under the
   MIT license from kan11's gb10-comfyui-tuning at commit `d68916b`. Section 4
   admits it as a kernel replacement, and its notice sits in the file header,
   `THIRD-PARTY-NOTICES.txt` and `NOTICE`.
2. Measurements and architecture requirements belong in dated project records.
   Implementation should depend on the recorded contract, not an undocumented
   external implementation detail.
3. Apache-2.0 dependencies remain external dependencies. xFuser comes from the
   package index as stock 0.8.0, which guards the optional NPU import that
   stock 0.7.0 made while building CUDA attention. The patched
   `0.7.0+dgxm.npuimport1` that 1.4.0 built from the SHA-verified official
   0.7.0 wheel still runs; the repository no longer builds it, and doctor and
   Worker setup accept only those two builds (`src/dgx_monarch/xfuser_build.py`).
   VALIDATION.md, dependency and setup checks, records the patched build's
   controls. On 2026-12-27 stock 0.8.0 gave bytes equal latents to it on the pair
   ([VALIDATION](VALIDATION.md#xfuser-0-8-0-2026-12-27)).
4. LICENSE-NOTES.md records dependency licenses and distribution boundaries.
   Contributors update it when those boundaries change.
5. The registry identity is `dgx-monarch`. Node class names and categories use
   `DGXMonarch*` and "DGX Monarch".
6. `LICENSE` is Apache-2.0. External contributions use DCO sign-off; there is
   no CLA.
7. Engine model code is written from a numbered specification by someone who
   has not read the model maker's source code. Whoever writes the specification
   does not write that code. For engine models, the repository holds none of the
   model maker's weights, configuration files, prompt texts or outputs.

### 3.2 Engineering implications

The USP attention bridge from Comfy model forwards to xfuser attention is a
maintained integration surface (§5.3). On the ComfyUI path, loaders and samplers
stay stock where possible. The engine will have loaders, samplers and decoders
of its own and imports neither ComfyUI nor the adapters (§12.3). The benchmark
harness is authored in this repository and preserves the documented matrix,
quality-gate, and N/A contracts.

---

## 4. Capability decisions

| Capability | Decision | Rationale |
|---|---|---|
| Monarch mesh and actor lifecycle | **retain** | typed supervision is validated, and a supervision failure retires the whole fleet for a fresh one (§5.1) |
| GPU worker surface (load, sample, options) | **retain** | typed endpoint contract in §5.2 |
| Request-key reuse and LoRA hot-swap | **retain** | avoids unnecessary checkpoint reloads (§5.5) |
| Keyed idempotent patches | **retain** | repeated graph execution must not stack wrappers |
| USP/ring attention injection | **maintain per family** | adapter registry owns family-specific forward contracts (§5.3) |
| CFG-parallel and mask-safe padding | **retain** | required by validated model families |
| Dual-model asymmetric CFG | **retain** | required by Ideogram4 |
| FSDP capacity mode | **retain** | enables checkpoints that do not fit resident (§5.4) |
| Leader-only result transfer | **retain** | optional RDMA return is specified in §5.6 |
| `torch.compile` and cuDNN-SDPA controls | **retain** | the Init `compile_dit` widget block-compiles a DiT that has a `blocks` list; see ADAPTERS.md and [TROUBLESHOOTING.md #14](TROUBLESHOOTING.md#14-first-render-pauses-9-s-with-compile_dit-on) |
| Sage attention selection | **retain** | auto-gated to the validated quantization and topology combinations |
| GGUF loader path | **defer** | outside the launch model scope |
| PipeFusion config + code | **drop** | unsupported on the validated fabric |
| easycache / caching accel nodes | **drop, policy** | exact-math only |
| LTX expansion nodes (STG, Adain, guiders) | **evaluate per node** | add only behavior missing from current ComfyUI |
| Mirrored Comfy node trees | **do not implement** | §5.7 wraps stock objects instead |
| Benchmark harness | **retain** | matrix and quality gates are project-owned scripts |
| NCCL, UMA, and fabric measurements | **retain as dated evidence** | canonical in VALIDATION.md and fabric profiles |
| Cluster lifecycle | **use the `dgxm` CLI** | centralized preflight and idempotent service control (§6) |

**Kernel replacements on the ComfyUI path.** DGX Monarch replaces a dependency's
kernel inside its own processes only when a dated record proves the replacement
gives identical output on the shapes, dtypes and releases it admits; every other
call stays on the stock kernel. A replacement ships on by default with an off switch. Where
its prerequisites are missing it steps aside for the stock kernel with one
warning and never refuses a render: §5.9's rule that rules gate accuracy, never
availability, holds for it too. The one replacement is the INT8 ConvRot GEMM
(`kernels/int8_gemm.py`, with the vendored kernel in
`kernels/int8_gemm_triton.py`). Its record is
[VALIDATION.md, INT8 GEMM kernel comparison](VALIDATION.md#int8-gemm-kernel-comparison-2026-10-28-and-29),
and it runs only on the comfy-kitchen releases that record covers. Kernels the
engine calls follow rule 4 of section 12.2 instead.

---

## 5. Architecture specification

### 5.1 Process topology

This section describes the ComfyUI path. Section 12 covers the engine.

```
ComfyUI (the driver; user's normal comfy process, any frontend)
  └─ dgx-monarch nodes hold a HostMesh handle (attach_to_workers)
       ├─ host A: Worker service (systemd) ──spawns── GPUWorker actor (per GPU)
       └─ host B: Worker service (systemd) ──spawns── GPUWorker actor (per GPU)
                    actors form NCCL/xfuser groups among themselves (data plane)
```

- Worker services bind explicit `tcp://<fabric-ip>:<port>` addresses from
  config, never hostname-derived ones. Preflight rejects loopback advertisement.
- Worker identity is per start. Each Worker loop start serves
  `<proc-id>@tcp://<fabric-ip>:<port>` with a new Monarch proc id
  (`worker_proc_id.py`) and records the id in its actor ledger loop record
  before it listens, with the torchmonarch version it imported. One account
  keeps one loop record per machine: the first live loop keeps it until it
  exits, and a second loop writes nothing over it and says it could not publish
  its id. The record is a file in the account's home folder, as the Worker unit
  is, so each host needs a home of its own. A record with another boot id reads
  `other_boot`, and the attach refusal names a shared home folder as the case
  that repeats. Every writer of the ledger (the loop's publish, its
  tracker, a sweep's prune) holds an exclusive `flock` on
  `actor-procs.json.lock` beside the ledger from its read to its write
  (`cli/actor_ledger_lock.py`), so two loops that start together cannot both
  find the record free. The lock file is never removed, the kernel frees the
  lock when its holder dies, the wait is bounded, and a writer that cannot
  take the lock writes nothing; readers take no lock. The driver
  dials only an id it read from that host's listener-generation probe for the
  current attempt, and keeps every bookkeeping key (the released check, the
  attach trace, errors) on the bare address. When the first reading of an
  attach lacks a loop's id, or names a torchmonarch other than the one the
  driver loaded, or none, the attach refuses before anything dials, with
  its own type, `WorkerProcIdError`, and the session stays usable; the
  reading after a failed first attempt refuses the same way on a version,
  with no second attempt and no restart. The driver reads its torchmonarch
  version once, at its first mesh build after torchmonarch is loaded, and
  its admission compares the pin with that reading, so an install under a
  running ComfyUI refuses until a restart. On Linux that reading also
  compares the native binding the process mapped (`/proc/self/maps`) with
  the file on disk and refuses when a reinstall replaced it, whichever came
  first. Where that list cannot be read, or the reading is taken while an
  install is under way (the old file still mapped under pip's stash path
  settles nothing), the reading is the version installed at that moment.
  The two torchmonarch releases checked against each other did not
  attach: the config push waited out its budget and nothing in Monarch
  named the cause (docs/TROUBLESHOOTING.md #8). The first dial to a loop whose id changed since
  this driver last dialed it is primed with one throwaway message. The driver
  still enables one process transport, once, and its channel to a loop's
  address keeps reconnecting for a day (`channel_reconnect_timeout`, fixed by
  the Monarch policy), so it re-attaches to a loop that restarted within that
  day; beyond it the recovery is a fresh driver. After every loop restarted, a sampler render that owns
  its session and keeps the last render's setup, an explicit loader's eager
  load, or a Basic Scheduler node outside another render's session, attaches
  again within that render: the capacity price wait
  ends on the first delivery failure the fault hook records for a fleet host
  and the mesh it prices on (`delivery_faults.py`), and the render compares
  each loop's id with the one it dialed, retires the stale mesh through the
  deliberate teardown with a short stop bound and the liveness release below,
  attaches by the new ids and dispatches once more (`restart_reattach.py`).
  Some loops moved and others not, no loop moved, an unread id, or old
  processes not proven gone each refuse at once, class C, with the remedy.
  Pipelined renders and Gate legs cannot leave their session's mesh: when
  every loop moved and no earlier result is in flight, they retire the stale
  mesh the same way and refuse, so the next render attaches. The Fleet node, a
  one-host fleet and a render whose setup changed meet the old actors as
  before and take the supervision path. Reset attached mesh reads the same
  ids first, holding no lock (`mesh_recycle`): its deliberate-teardown token
  absorbs every supervision event, so without that reading the old fleet's
  death went unrecorded, its stop asked no liveness proof, and the timeout
  Monarch can end that stop with latched until ComfyUI restarted. When every
  loop serves a new id it records the death before its stop, so the stop ends
  once every host shows the old processes gone, and a timeout is the
  after-death one the liveness proof releases (the Reset asks once more, and
  the next render's door after it). Any other reading, an unread id among
  them, changes nothing. A stop timeout with no death behind it (a Reset
  pressed while `dgxm restart` still ran, or after one host's restart, a
  detach, a stall-guard eviction) is read again by each door that asks the
  liveness proof, before any lock and at most once per probe interval
  (`restart_evidence.retag`): once every loop this driver dialed serves a new
  id, the actors that stop could not reach died with their loops, so the cause
  becomes the after-death one and the same fleet-wide proof may release it.
  `dgxm restart` on every host therefore clears that latch without a ComfyUI
  restart; a fleet whose loops did not all move stays latched. Mechanism and
  evidence:
  [TROUBLESHOOTING.md #2](TROUBLESHOOTING.md#2-every-attach-times-out-after-one-failed-attach).
- On the ComfyUI path, the ComfyUI process is the single Monarch client: when it
  dies its procs die, so no orphaned process holds a model. A supervision-class
  failure on a setup, load or render dispatch evicts the fleet, so the next Init
  or render respawns it (`MeshHandle._await_or_evict`). A fleet so evicted takes no new
  policy and no setup, and its cleanup stops it from a thread of its own
  (`mesh_teardown.reconcile_stop`): it waits out a transition that holds the
  lifecycle lock and, if that transition published nothing, stops the fleet
  then; refused before it sent a stop for any other reason, it records that no
  stop was issued, and a Reset stops the fleet. A fleet whose publication was
  interrupted admits a second fleet over it only once its stop is confirmed or
  its processes are proven gone (`mesh_creation.admission_occupant`), and no
  creation under another cache key starts while another fleet of this session
  has an unconfirmed stop: every fleet of one session counts as sharing
  machines, since a machine's addresses cannot be told apart. The fleets of one
  session share its 16 rendezvous ports: each setup starts at the port after
  the last one given out, whichever fleet asks, and passes over one that
  another live fleet may serve, that a setup before it did not come up on, or
  that is in use on the driver's box, which a bind of its own shows without a
  connection (`rendezvous_port.choose`). A port the fleet itself came up on
  before is asked about too, since its process may have given it up. When no
  port is surely free, the next in turn is taken among two kinds: one the same
  rank of the fleet came up on before that is in use here, and one not seen in
  use here that its fleet has moved on from. One that is in use here and not
  that rank's own, or that another fleet was last set up on, comes last. The
  setup generation stays the fleet's own and picks no port. A stop after a
  reported Worker death ends as soon as every host shows the fleet's processes
  gone (`mesh_stop.stop_procs`, which asks at 2, 5 and 10 s and then every 5 s
  while more than 5 s of its bound is left, each probe cut to the time left,
  one at a time), and a status poll that meets a dead fleet starts its cleanup
  without waiting for it. The fault hook starts the same cleanup when Monarch
  reports a held fleet's Worker mesh with crashed ranks (`fault_cleanup`), so
  an idle loss needs no one to ask. A render that meets a running cleanup waits
  for it, within that cleanup's own limit and holding no lock, and then decides
  as after any ended stop (`cleanup_wait`); a capacity quote never waits for
  it, and neither does the render it refused, decided by the error's type
  (`reconcile_running.unless_quote_refused`): that render starts the cleanup
  detached, or, when the quote itself already started it, leaves the failure to
  that running cleanup and never waits on the fleet it holds
  (`stop_owns_quote_refusal`). Its own cleanup, which abandons its prepared
  sample and closes its render session, takes that fleet's lock too, so while
  the cleanup runs the render leaves both to the cleanup's thread, which
  releases them once, whatever its outcome, after its shutdown has let the lock
  go (`reconcile_running.hand_to_stop`). So the refused render's deadline is
  the wait it states, in the KSampler Pipeline node too. There, with the Init
  node's `pipeline_depth` at 2 or more, earlier seeds can still be in flight,
  and their sample leases hold the fleet's stop back until they retire. After a
  refused quote on a fleet whose failure is published and deferred to those
  leases, the pipeline's abort runs on a thread of its own
  (`nodes.pipeline_abort`), handed over once the refused submission's own
  handoff is cleaned up: it abandons those seeds without waiting for their
  results, which lets the stop run, waits for that stop holding no lock, and
  closes the pipeline's session. The fleet's handle carries every such cleanup
  from before the refusal is raised (`reconcile_running.PipelineAbort`),
  whichever prompt reaches a door next: the next render waits at its door for
  the cleanup and then the stop, the Reset and status say the stop is running
  until it has an outcome, and neither cleanup thread waits at a door for the
  other. A cleanup that failed, ended without an outcome or outlived its bound
  is never read as done (`reconcile_running.unfinished_abort`): no fleet is
  attached over it until its leases, its thread and its render session have all
  let the fleet go, and the mesh health block reads the same function, so
  status, the doctor and Studio report the doors' refusal and remedy and never
  read that fleet as idle. A refused quote on a fleet not marked lost, a
  stalled I/O thread's included, cancels the seeds in flight and waits for them
  on the prompt thread, up to `DGXM_PIPELINE_ABORT_TIMEOUT` (30 s by default),
  since no stop waits on their leases; any other pipeline error, a refused
  first push and depth 1 abort on the prompt thread as before. A cluster
  bring-up that failed with a Worker's loss poisons the session only until
  every host shows the processes it spawned gone (`failed_bring_up`): the next
  render and the Reset ask. One that failed before every rank's process started
  may still have a spawn queued in a stalled Worker loop, so it also needs the
  loop it attached to gone on every host, and the refusal names a host where it
  still runs. With `auto_heal` on, the driver restarts every Worker service
  itself for that hold and asks every host again: once for that bring-up, and
  only when every host answered gone and every host it holds on still runs the
  dialed loop. Anything less, or a restart that does not go ahead or does not
  finish, keeps the refusal and its remedy. While that restart runs, no door
  asks the hosts or lifts the poison, and the refusal names the restart, so no
  fleet is built between its stop and its start. One whose rollback stop
  completed without error, or that started no process, poisons nothing
  (`mesh_factory.left_nothing_running`). A mutation RPC that times out or is
  interrupted after its send latches the mesh DIRTY until a recycle
  (`mesh_rpc.call_all_bound`). `dgxm up` restarts wedged Worker services
  idempotently, and the driver restarts dead services before attaching
  (`auto_heal`). After the last attach attempt fails, the driver restarts every
  Worker service without asking for proof that a loop is dead, on purpose:
  loops that look alive while every attach times out (TROUBLESHOOTING entry 2)
  end only through that restart. Like every restart, it refuses a host it
  cannot reach, and anything its start would refuse, before stopping any
  Worker, and it starts again every Worker whose stop began, except on a host
  where an old loop did not end. A restart ends every actor on every host, and
  another ComfyUI, or a fleet of another `cluster.toml` in the same one, may be
  rendering there. So each restart the driver makes by itself (before an
  attach, after the last failed one, and for a queued spawn) goes ahead only
  while every host answers and shows no live actor, whoever started it
  (`automatic_restart`, `actor_reaper --idle`). An actor, a process or actor
  record that cannot be read, an older package or no answer all mean no
  restart. Every host is asked first, and each again right before its own stop;
  when one refuses, the Workers already stopped start again. The error names
  the host and the reason and gives `dgxm restart`, which a person may always
  run and which asks nothing. So every message that advises it, `dgxm up`,
  `dgxm install-service` or a plain `dgxm update` where a Worker may be running
  says to finish or stop every other render on these Workers first
  (`restart_words`). The driver's session stays as the failure left it: usable
  when nothing dialed yet, otherwise refusing until ComfyUI restarts. One gap
  is left, and it is short. The look reads processes, so it cannot see a fleet
  that another driver is still building: one that has read the Worker ids but
  not dialed, or has attached but whose first process has not started. In two
  recorded starts on the pair an attach took at most 0.016 s and a spawn call
  at most 0.002 s ([VALIDATION](VALIDATION.md)), and the look took about 0.1 s
  on one host; a stalled Worker loop stretches the wait for its first process
  for as long as it stalls. A restart in that gap costs the other driver the
  fleet it was building, as the loss of a Worker does. It never costs a render
  that runs, since that one has an actor on every host it uses.
- torchmonarch's in-process reaping (keepalive orphan timeout, parent death
  signal) stays the fast path. Under it, the driver renews a client lease
  against every live fleet, so an actor whose client is gone exits itself
  after a bounded grace (300 s by default), an actor no client ever spoke to
  (a failed bring-up's spawn that a frozen loop ran on resuming) exits itself
  at a first-lease deadline the driver sets in its start environment (the
  readiness budget, two renewal passes and two minutes; that frees the actor,
  but a fleet may attach again only once the Worker loop that held the
  unsettled spawn is replaced, by the driver's own restart where
  `auto_heal` allows it, once for a bring-up, or else by `dgxm restart`),
  armed by the start
  command itself before Monarch's own bootstrap (`actor_lifetime.EARLY_ENTRY`),
  since Monarch runs the pack's setup only once a whole proc mesh resolves
  (the command comes from the driver and the setup from the host's package,
  so it stands down in any process that imported the pack, and an older
  package's own lease governs that process), and an out-of-process record of
  loop-spawned actor processes lets `dgxm up`, `down` and `restart` sweep
  survivors by exact identity while `dgxm doctor` names any that remain. The
  grace sits above the 240 s teardown token authority, so an in-flight
  deliberate teardown always resolves first and no absorption or idempotency
  rule changes. The RDMA return qualifier (section 5.6) starts its actors the
  same way, so it renews the same lease from their first use until just before
  it stops them, and through a HOLD that begins between the two. After a proc
  stop times out, the driver uses the same record to check liveness. Only
  confirmation from every configured host that its processes are gone releases
  the replacement latch. A cluster host leaves out only a process it can place
  as another program's (a live non-loop parent with no Worker loop above it,
  the same session, no ledger row: `cli/fleet_placement`); whatever it cannot
  place still counts. Each host also says which driver started what it counted,
  and the driver leaves out, for this release and for the proof that ends a
  stop, only the actors of another driver that it can see running
  (`cli/driver_marker`). A driver marker is a process id and a start time and,
  since 1.5.0, the boot and process namespace they count in. It is looked up
  only there; anywhere else it says nothing about its driver, neither alive nor
  gone. The marker of an older driver names no such place: the sweep looks it
  up in any process table, as before, and this check counts its actors. The
  count itself keeps the other driver's actors, because an automatic Worker
  restart would end them. Supervision text, an unanswered probe, and every
  other result leave the latch set. See [TROUBLESHOOTING.md
  #51](TROUBLESHOOTING.md#51-a-worker-actor-outlives-its-client-and-holds-tens-of-gib)
  and
  [#87](TROUBLESHOOTING.md#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn).
- The driver sets Monarch's proc-state query limit (`get_proc_state_max_idle`)
  to 15 s in its Runtime layer and reads it back at admission
  (`monarch_policy._DRIVER_STATE`). Its mesh controllers handle one message at
  a time, and a stop queues behind their poll of a lost host, which waited
  Monarch's 1 minute default, so the live box's actors outlived a lost Worker
  by a minute. 15 s sits above Monarch's own 10 s status-request timeout, which
  already reads a frozen actor as lost, and far above a healthy agent's reply.
  Only the driver reads it, so only the driver role sets it, no start
  environment carries it and a Worker on any package is unaffected. Its variable outranks the Runtime layer, so an
  operator raises it there, up to the 1 minute the stop budgets hold
  (`mesh_stop.STOP_IDLE_MAX_S`); every stop bound reads the effective value.
- `unhandled_fault_hook` is installed when the driver first loads Monarch,
  after policy admission and before any transport call: faults surface as
  ComfyUI toasts and log lines with the actor/host named, never as silent hangs.
  Monarch gives a loss that a pending call meets to that call. When the whole
  Worker service was killed, it also gives the hook a fault that names no mesh,
  which shows in Monarch's own words. For a frozen box, or a Worker process
  killed alone, the hook got nothing at the failure in the recorded two-box
  runs. So `worker_box.warn_lost_once` sends a toast of its own, once per fleet,
  from the wait on a render's sampling, and through `worker_box.warn_in_wait`
  from these other calls to a render's Workers: the setup of a running fleet, a
  model load, the file identity check, the scheduler's model load, the split
  VAE decode, a Fleet job and the round in which a two-model render waits for
  both bakes. Those warn before they evict the fleet, since the
  eviction can wait for its stop. A killed service shows both toasts. A capacity
  quote, a fleet's bring-up and, on a cluster, the Identity Gate's check of the
  Workers' builds before and after its proof renders do not send the pack's
  toast: the quote refuses within its own deadline and names each GPU that
  failed to answer, a failed bring-up raises its own error, and the check waits
  through `delivery_faults.await_rank`, which does not call `warn_in_wait`. That
  deadline against a frozen Worker, and the recovery from a Worker loop that
  froze before its actor started, are proven by CPU tests only.
### 5.2 GPUWorker actor (endpoint surface)

One typed actor runs per GPU; Monarch preserves endpoint exceptions. The core
endpoints:

- `setup(env)`: one env dict carrying generation, rank, world, master, port,
  topology and the fabric environment. NCCL init and xfuser model-parallel
  bring-up. Idempotent only for the exact generation and topology key;
  re-called after an authorized replacement.
- `load_model(unet_name, options, lora_stack)` / `load_uncond_model(...)` /
  `unload()`: §5.5 state machine. A LoRA stack is part of the load request, not
  a separate endpoint.
- `sample(request, progress_port)`: the denoise loop; streams progress (§5.8);
  leader returns latents, peers return None. A cancel (`cancel_sample`) stops
  every rank at the same point: on a fleet locked step for step by its own
  collectives (FSDP, or sequence or cfg parallelism) every rank crosses its
  cancel flag in one one-element exchange at each step boundary, over the ranks
  that share its model calls (beside data parallelism, its own data-parallel
  group, so a group whose adaptive sampler takes other steps never waits on
  another), and before the sampler a cancelled rank crosses a cancel vote in the
  exchange its peers reach first, which they read as their own cancel
  (`actor/cancel_agreement.py`). No rank is left inside a collective by a
  cancel. A cancel can also reach the Workers before the sample is sent, and
  the price round of a render that may bake in place then refuses. Once such a
  submit has cleaned up, `submit_render` raises ComfyUI's own interrupt in
  place of any ordinary error and does not retry, so ComfyUI reports a cancel
  and Studio records one. A fault of the fleet keeps its own error when the
  render runs in the session of a KSampler Pipeline or an identity check
  (`nodes.submit_guard.raise_if_cancelled`), because the session's owner acts
  on that error by its type: the pipeline leaves its cleanup to a thread only
  for the refused quote itself (section 5.1), a fleet whose Worker loops all
  restarted is retired, and the check withdraws its retest. In an identity
  check a class-tagged refusal keeps its own error too, because the check acts
  on its class ("What an aborted ceremony may take, and from whom"): a waivable
  class K refusal takes no residency setting, and a refusal that answered an
  FSDP proof withdraws the proof's denial. A cancel causes no such refusal
  there: the one answer it spoils is the receipt of a dual render's in-place
  bake, and a check never asks for that bake. The driver retires the sample
  lease as consumed once and leaves the mesh clean when every expected rank
  answered this render (`sample_drain.every_worker_ended`), each with a clean
  cancellation reply for the exact render ID, world, distinct rank and setup
  generation after healthy post-failure cleanup (`actor/cancellation.py`), or
  with a finished result that is inline or empty. Under data parallelism the
  ranks stop on their own, so one may finish while another cancels. With a
  Cancel pressed, such a mixed answer ends as ComfyUI's interrupt, and so does a
  Cancel that lands after the last step of every rank; with none pressed, a mixed
  answer is a `RuntimeError`. Any single wrapped error, failed cleanup, poisoned
  CUDA context, silence, crash, or missing, duplicate or stale reply still
  abandons the lease, and so does a finished result that still waits for its
  RDMA return. Cleanup counts as failed, too, while
  the model store refuses the next load because a slot's drop or a failed
  load's cleanup did not finish (`actor/failure.py`).
- `status()`: VRAM/UMA snapshot, resident model key, topology, NCCL initialized.
  It never waits on the GPU thread: it reads torch's device figures on the
  actor's event loop, only while the GPU lock is free, and while a load or a
  sample holds the lock it answers with the figures it last read, marked
  `stale` with their age (`age_s`). A stale mark means a busy Worker, not a
  dead one. Its slower reads (host statistics, which run `nvidia-smi`) wait on
  the Worker's I/O thread, as do `artifact_identity`, `capacity_quote` and
  `dual_bake_prequote`, so none of them holds the event loop where cancel, the lease heartbeat and the
  latent handoff acknowledgement run. Each waits a stated limit there, and a
  read stuck past it answers typed and unknown (`actor/worker_io.py`). The
  limit lies below the driver's own wait for that call, with two exceptions. The loader
  preflight's capacity question stops after 10 s and takes silence for
  no answer (`nodes/old_model_clear.py`). A render with two models waits for
  `artifact_identity` only what is left of the 30 s its preflight has in all, and then
  refuses (`dual_bake_wait.py`). The thread is a daemon, so the actor's exit
  never waits on a stuck read.
- `provenance_baseline(setup_generation, artifact_manifest=None)`: Gate's
  setup-token-bound rank/world/package-source queue barrier for the exact READY
  generation. With a manifest it also returns strict saved pre-READY setup and
  fresh post-operation runtime snapshots, Comfy-resolved artifact metadata
  identities, and an event watermark, serialized behind prior GPU mutations.
- `clear_vram(level)`: cleanup with typed failure reporting, at `soft`, `hard`
  or `pool`. The first two also drop a resident decode VAE (§5.6); `pool` gives
  back only the idle device pool and keeps it.
- `vae_decode(request)`: one unit of a Worker-assisted VAE decode (§5.6), on
  the GPU thread under the lock. It never raises: a unit the rank cannot
  decode exactly comes back declined, with its reason.

Same-handle topology replacement is a generation transaction. Driver and worker
retirement publish DIRTY before clearing the prior READY setup identity or
rank/topology metadata, then require an explicit `UNSETUP` acknowledgement from
every rank. Recycle and shutdown stop the worker processes next, so their group
teardown skips the model unload: the process exit frees the weights, where
ComfyUI's unload would first copy them to host RAM. A worker that kept its
models stays DIRTY and refuses a new setup. Setup publication starts under a
DIRTY latch, writes every READY-qualified field, and clears DIRTY only as its
final authorization edge, so any unknown, failed, or interrupted outcome stays
typed DIRTY. Every setup-bound node RPC is authorized by a token over the exact
generation, process-group key, and worker-policy key; authorization and enqueue
share the handle lock, so a stale request cannot cross into a replacement
generation. The generic RPC surface cannot call setup, teardown,
policy-application, or raw sample lifecycle endpoints. A submitted sample holds
a driver-side generation lease until every leader latent is materialized, every
local RDMA registration drop is confirmed, and every generation/token owner ACK
is settled; replacement, recycle, and shutdown refuse a live transaction.
A collection timeout ends the wait, not the work. An endpoint Future survives
a timed-out `.get(timeout)` and can be observed again, which the stall guard
and the grace after a failed rank's report (section 5.8) rely on when they wait
in slices (`mesh_lease.collect_with_liveness`); a
`returns_future` body, such as `ProcMesh.stop`, is cancelled by the same
timeout. After the hard timeout the driver still requests cancellation and
abandons the unread result rather than offering a retry, because the sample may
still be running and may still own a result or RDMA descriptor of its setup
generation; a later read cannot settle that ownership, and only a reset can
(the next submit runs it by itself where the abandoned lease is the only
obstruction, section 5.6).
Abandon retires the active lease once any already-started
raw-read scratch thread exits, makes later reads terminally invalid, and leaves
abandoned work that requires an Attached mesh reset before changing topology.
Actor teardown and failed setup retain unACKed backing in the generation/token
registry; a later pack never evicts it, and it leaves only after exact ACK or
process reset. A successful replacement can publish a new return only after
the old generation has no live or unresolved descriptor authority. Destructive
lifecycle calls use bounded lock acquisition, so a timed-out caller cannot stay
queued and stop a later READY generation.

A handle-scoped render session is the capability for setup, residency/policy,
ordinary liveness, sample, and setup-bound RPC mutation. Direct submission
claims that capability before quarantine, topology resolution, or setup;
Pipeline, Fleet, and nested calls activate the same owner. Long mutation RPCs
hold it through terminal completion rather than releasing it after enqueue,
and only explicit forced supervision reconciliation bypasses the ordinary
liveness check. The Identity Gate holds one session across every reference,
swap, restore, and verdict leg, making the whole ceremony one atomic residency
transaction.

Risky single-model normal-render residency is separately authorized for every
immutable dispatch snapshot. A Gate PASS is only the source of authority: the
request grant binds the primary model and detailed checkpoint/LoRA artifact
set, the complete effective worker policy, physical config identity, the
driver's torch, CUDA and xFuser build, resolved topology and attention, and the
selected READY setup generation/key. The
physical config identity hashes only the `cluster.toml` settings that can
change math, residency or transport, leaving out `auto_heal`, `ssh_key`,
`monarch.startup_timeout_s`, `[monarch.diagnostics]` and the driver-only
`[worker_args]` keys (`config_schema.DRIVER_ONLY_KEYS`)
(`monarch_policy_io.trust_config_fingerprint`). Every capability context also
names the driver's torch, CUDA and xFuser build
(`gate_runtime.runtime_build_identity`; xFuser from its package metadata),
because a PASS proven under one build says nothing about another. Each rank
reports its own build in its setup reply and in each Gate provenance row, and
Gate authority needs every rank on the driver's build: the driver refuses a
PASS lookup, a ceremony or a grant on a pair whose reports differ or lack the
build, naming each box's torch, CUDA and xFuser, and each Worker refuses a normal or
Fleet grant whose build is not its own (`worker_runtime.py`). The context still
names one build, so a pair that matches keeps its PASS rows. A dual-model
render is proven as one unit. Its ceremony renders the dual request itself,
runs a swap cycle on each slot that carries a LoRA stack, and writes its
verdict under a combination key and an artifact digest that name both slots (`gate_dual_identity.py`). Every rank
reports each slot's family and residency, and two slots that report another
family or another residency earn no dual proof. A single-model
PASS therefore never grants a dual render, and a dual PASS never grants a render
of either model alone; the dual grant binds both artifact sets, and the Worker
recomputes both before it accepts one. At dispatch a dual render reads three FAIL
keys, the pair's own and each slot's single key, and any FAIL turns its levers
off: a FAIL on either model alone is that model on the same residency path
(`nodes/render_quarantine.py`). Even when both levers are already off,
the fallback checks those same three keys before allowing an in-place
bake. Where that proof cannot run, a dual render
keeps complete stock residency (`nodes/gate_dual.py`). On a cfg-parallel
topology each rank holds one of the two models and cannot cycle the other. Under
FSDP the clean-reload proof reloads one slot, so automatic FSDP refuses a dual
request. Comfy-managed residency has no two-model proof. With `auto_gate=off` a
dual render also stays stock: it has no residency without its proof. Driver and
worker artifact preflight bind both model slots in every case. Driver
preflight, worker preflight, and post-adoption checks all re-derive the
applicable snapshot. Each normal request is explicitly
stamped `required`, `stock`, `operator_off`, or `gate_internal`, so an absent
or stale grant cannot inherit risky defaults.
Before an explicit or automatic ceremony can retest old authority, one fsynced
multi-context `RETESTING` ledger row revokes the normal, Fleet, and eligible
explicit-slab siblings. Final verdict rows supersede it only after the proof
finishes, so a crash or failed final write leaves authority denied instead of restoring
an old PASS. An ordinary residency ceremony first runs the render site's
capacity checks for the whole request; a request that cannot fit the path it
would prove writes no `RETESTING` row (see "Where the ceremony cannot help"
below). See [TRUST.md](TRUST.md) for the complete current protocol.

The ledger also holds `WAIVER` rows for granted,
used, or revoked consent and `CAPACITY_CERTIFIED` rows for a slab load whose
stock alternative provably could not fit. Both are audit-only rows in a
capability namespace no trust context can emit, with verdicts the
authorization lookup does not accept, so audit evidence cannot become gate
authority. A v8 PASS must re-prove once per combination because it predates
the pre-gate certificate requirement. The current version is
`GATE_PROTOCOL_VERSION` in `gate_ledger.py`, 14; every version change
requires a new proof for each combination on first use, and a burned number is never
reused.

`WAIVER` is written when the consent endpoint accepts a request and when the
driver applies either headless consent setting: the standing auto-rescue toggle or
the per-kind environment variable. `CAPACITY_CERTIFIED` is written for an
eager consented load under an explicit topology because `load_model` returns
the model-store snapshot that carries the certificate. Under `auto`, loading
occurs in `sample`, whose result has no snapshot; the worker still certifies
the load and refuses a mismatch, but no driver row is written. The identity
gate writes its ceremony capacity row separately.

**Sampler and loader failures trigger cleanup.** Every sampler and loader
body runs under `cleanup_on_failure` (`actor/failure.py`), which cleans up the
active patcher, empties the allocator cache, and runs gc on failure.
Every patch on a Comfy ModelPatcher is keyed, and a keyed wrapper is added only
when its key is absent, so repeated execution cannot stack patches.

**Concurrency.** Every endpoint is `async def` so that out-of-band calls
(status, sample cancellation and client-lease renewal) run beside a render. A
synchronous actor handles one message at a time, so it would queue them behind
the render, and a render longer than the actor reaper's lease grace would let
the reaper stop a healthy actor. Monarch also refuses to spawn an actor that
mixes sync and async endpoints, so no endpoint can opt out. The blocking render
runs on one GPU thread (`_on_gpu`, with contextvars copied so the RDMA return
binds to this actor's instance) under an `asyncio.Lock`, and the lock keeps
compute serial: no two renders, or a model mutation and a render, overlap on
one GPU, model, or topology. Under Monarch's queue dispatch, every
endpoint that takes the lock must be `@concurrent_endpoint` (the comment at
the top of `actor/worker.py` gives the rule). This lets status and supervision
respond while rendering holds the GPU lock; model mutations remain serialized.

### 5.3 Attention adapters

A small registry is keyed by Comfy model class. Engine models are not adapters
and will have a registry of their own (§12):

```
adapters/
  base.py              # protocol: matches(base_model) -> bool;
                       #   inject_usp(diffusion_model, ctx);
                       #   pad rules and the drop_rows exclusion primitive
  detect.py            # ordered header signatures -> family string
  __init__.py          # the ordered ADAPTERS registry; most specific first
  <family>.py          # one file per family, plus shared helpers
                       #   (flux_shared, usp_pad_exclusion, wan_ring_attention,
                       #    cfg_parallel, fsdp, sol_attention, stock_attention,
                       #    attention_inputs, index_cache)
  cudnn_ring_attention.py # native cuDNN output/LSE contract and instance binding
```

`adapters/__init__.py` is the registry of record. Its order matters: several
families subclass others and the first match wins, so the most specific
adapter comes first. [ADAPTERS.md](ADAPTERS.md) is the authoring guide;
[MODELS.md](MODELS.md) carries the per-family evidence.

The Init node's `family_adapter` override names a family where detection
reads a header wrong or not at all. It selects that family's policy and
adapter; it does not widen what the adapter takes. A forced family binds a
model exactly when its adapter's own `matches()` takes the model's nearest
ComfyUI class, the first class in the model's ancestry that
`comfy.model_base` defines. A derivative class that ComfyUI does not define
therefore binds through the vetted class it extends, and a subclass that
ComfyUI defines and the adapter refuses under `auto` refuses under the
override too, class P
([TROUBLESHOOTING #154](TROUBLESHOOTING.md#154-a-forced-family_adapter-refuses-a-model-its-adapter-does-not-take-under-auto)).

Resolved cuDNN Ring attention uses an owned per-instance processor through
xFuser's custom-processor interface and keeps xFuser's ordinary Ring
transport. The private ATen cuDNN operator supplies the FP32 log-sum-exp values
needed to merge key/value blocks; normalized output and placeholder zeros
cannot provide those weights. The dispatcher prepares this binding at the end
of the protected load phase, after final family/head resolution and before rank
readiness, so a failed native capability probe joins the existing not-ready
exchange. The binding adds no collective, and `Topology.validate` already
refuses Ring with FSDP. Warm kernel changes and setup-generation changes
invalidate the prepared implementation. CPU interface checks are not native
kernel or model/reference fidelity evidence.

Each adapter, working only from the comfy model source (the GPL runtime host,
normal node-pack practice) and xfuser public APIs:

1. locates the attention modules for its family,
2. wraps forward to route q/k/v through xfuser's Ulysses/ring primitives
   (`xfuser.core.long_ctx_attention` and its siblings, imported and never
   vendored),
3. declares sequence-padding rules, including divisibility by SP degree and
   attention-mask preservation,
4. is bound by the worker onto each freshly loaded base, once per load
   (`GPUWorker._inject_for_topology`); `Adapter.bind` replaces a method rather
   than wrapping it, so repeated graph executions never stack. A family bind
   may also target a `comfy.model_base` method on the base model, as FLUX.3's
   `extra_conds` bind does; the same rebound inventory and bijection hold it
   as they hold the `comfy.ldm` targets.

The default for non-divisible sharded axes is aligned zero-pad plus gather-time
trim. The Krea2 padding measurement found that an attended pad key at
RoPE (0,0,0) produces left-edge artifacts. `adapters/usp_pad_exclusion.py`
removes those rows: a family that declares its padded row indices has them
dropped inside the ulysses path exactly (same all-to-all, same inner kernel,
zero rows re-inserted), and a padded sequence on ring or hybrid is a typed
class-K refusal (waivable per render) rather than known-wrong math. Since
1.5.0 every family that pads a sharded stream declares its rows on every
topology, each proved exact on CPU against its own unsplit forward at an odd
length; a family whose attention gathers the keys itself and trims the pad in
the gather never meets a pad key. Adapters may require exact divisibility
only as an explicit, independently validated exception: Omnigen2 for its joined
ring stream, Wan-Animate 2 for the patches of one frame, and Z-Image, whose stream
the model itself pads to multiples of 32, so 2, 4 and 8 ranks always divide it.
The same rows stay out of the shared nvfp4 activation scale
(`adapters/scale_rows.py`). Above a row count some of ComfyUI's models run a
layer over pieces of the stream, and each piece quantizes against its own amax.
The pieces are cut from the whole stream, so a rank's shard cut the same way
gives other pieces and other scales. Under the shared scale a sharded forward
therefore places stock's pieces on its own rows and runs the layer once a piece
on every rank (`scale_rows.stock_pieces`): the Kandinsky 5 feed-forward (and
its query and key where stock cuts them), the MLP of a MiniMax H3 block, and,
with UltraTex token masks on ComfyUI 0.47.0 and later, the projections and the
image MLP of a FLUX block (`adapters/flux_pieces.py`). A model with no layer
under the shared scale keeps stock's own forward, except those FLUX blocks:
stock also makes one fused-norm call a piece there, so the sharded blocks cut
with every weight format.

A row-local op is not always row-count-invariant. Measured on 2026-10-16,
comfy-kitchen 0.2.37's fused AdaLN took one CUDA kernel for calls of 1024
kernel rows (batch times rows) or fewer and another above, and the two
rounded a few outputs one bf16 step apart. 0.2.41 still has that limit; by its
compiled code, 0.2.42 dropped it for widths of 512 or more on a GB10. FLUX.3 normalizes each modulation span in a call of its own, so a
rank's piece of a span, normalized in a call sized to the piece, could take
the other kernel than stock's call for the whole span: on 2026-10-16 every
uly2 one-reference edit and every uly2 text to image at 704 square or below
read one-step NRMS 0.01 to 0.055 against one GPU for that reason alone. The
parity rule: where a sharded forward runs a row-count-sensitive stock op on a
rank's piece, it launches the op at stock's call size for those rows, filling
the call with zero rows and keeping the piece's rows, rather than copying a
kernel threshold that a later comfy-kitchen may move. The kept rows go on
with a fresh tensor's strides, as stock's output does, because outside
inference mode ComfyUI picks a quantized linear's route by its input's
strides (`adapters/int8_linear_layout.py`). FLUX.3 applies it to
every fused-norm call of its 33 sharded blocks
(`adapters/flux3_adaln_parity.py`), at the cost of each rank doing stock's
full normalization work. MOSS-Image applies it, through the same
`at_stock_rows`, to both `rms_adaln` calls of each of its 42 sharded blocks
(`adapters/moss_image_seams.py`), with the rank's window at the front of the
filled call; its head norm runs after the gather, on stock's rows. Its fused
q and k norm and RoPE runs unfilled, because on 2026-10-20 comfy-kitchen
0.2.39 returned stock's bits for that op on every rank's window. Flux 1,
Flux 2, Chroma and LongCat, through the Flux-family forward, and Qwen Image
2.1 apply it to every `adaln` call of their sharded blocks
(`adapters/adaln_parity_blocks.py`): on 2026-11-07 uly2 at 512 square read
one-step NRMS 0.006 to 0.062 against one GPU on Flux 1, Flux 2, Chroma and
Qwen Image 2.1, while their shipped 1024 square read bit-identical. With the
fill, on 2026-11-11, all four read bit-identical to one GPU at both sizes, as
did LongCat, and Radiance through Chroma's forward
([VALIDATION](VALIDATION.md#fused-norm-fill-reread)). HunyuanImage 2.1 and
HunyuanVideo 1.5 build the same two blocks and take the same route, and
Kandinsky 5 fills the three `apply_scale_shift_norm` calls of its visual block,
which are fused calls from ComfyUI 0.50.0 on. From comfy-kitchen 0.2.42 on,
which came with ComfyUI 0.47.0, a GB10 takes one kernel for every row count at a
width of 512 or more. So on a GB10 the fill matters for the Hunyuan models on
ComfyUI 0.45.0 and 0.46.0 only, where no render has measured it, and for
Kandinsky 5 it guards against a later change. On comfy-kitchen 0.2.45 all three
read bit-identical to one GPU without the fill, on 2026-12-28, and with it, on
2026-12-30. A block whose stock forward stops reading
the norm global runs unfilled, and the Worker log names it. That path read bit-identical at the shipped sizes and
off one GPU at 512 square, as every render did before the route, so it does
not refuse as FLUX.3 does, whose unfilled path missed at shipped sizes. Wan's
`modulate` has a switch of its own: ComfyUI runs the fused AdaLN for a stream
of 16,777,216 values or more and torch's norm below that, so one GPU's stream
can lie above the limit and a rank's part of it below. In that range alone a
rank's call is filled to one GPU's rows (`adapters/wan_norm_parity.py`), for
every Wan family. Before the fill, on 2026-12-27, Wan 2.2 TI2V 5B at 1280x704
read one-step NRMS 0.0014 at 41 frames, inside the range, and equal bytes at 121
frames, above it
([VALIDATION](VALIDATION.md#wan-size-switch-2026-12-27)). With the fill, on
2026-12-30, the 41 frames gave equal bytes too, and so did Wan 2.1 14B at 832x480
and 9 frames, which lay NRMS 0.0012 and 0.00092 off one GPU without it. A
`modulate` with other arguments or another limit runs at the
rank's own rows, and the Worker log says so. LTX
applies it, through the same `at_stock_rows`, to every `rms_adaln` call of
its sharded blocks, the text cross attention's included, each filled to its
stream's stock rows, and to the per-head gate projection, a GEMM one column
a head wide (`adapters/ltx_parity.py`). On 2026-11-07 LTX 2.3 on uly2 read
one-step latent NRMS 0.012 to 0.014 against one GPU at every geometry tried,
the shipped one included, where every call holds far more than 1024 rows,
and an op probe found the cause: the gate projection rounded tens of
thousands of a rank's outputs differently from stock's call at every LTX
geometry, on cuBLAS 13.4.0.1 and 13.4.1.3 alike, and the fused AdaLN did so
at 1024 rows a rank only. The fill was exact with the rank's rows at the
front, as `at_stock_rows` places them, as it was with the rows at their
stock offset. `at_stock_rows` keeps the op's own output width, so the gate's
one column a head comes back as stock's does. Like FLUX.3's, LTX's unfilled
path missed at the shipped size, so a block that stops reading the routed
globals refuses a sharded render.

Under a per-frame noise mask, a sharded LTX 2.3 or 2.5 render keeps the video
timestep modulation one row a latent frame on every rank, as stock does, with
an index from the rank's rows to the frames (`adapters/ltx_timestep.py`), and
expands one parameter set at a time. One row a token of the whole clip would
add 114,688 bytes a video row to every rank. A noise mask that varies inside a
frame has no frame rows to keep: ComfyUI then holds one row a token itself, on
every rank, and so does the video-only LTXV under any noise mask. The loader's
activation price counts those rows where the graph shows such a mask
(`ltx25_noise_mask.py`): 122,880 bytes a video token of the clip on each rank,
139,264 under sequence parallelism, and more there where the clip is padded. A
mask with one value in every frame costs LTX 2.3 and 2.5 40,960 bytes a token
on each rank at any degree, for the rows that ComfyUI makes for every token
before it keeps one a frame. Image to video, guides, a frozen latent and Crop
Guides set such a mask, and Concat AV Latent gives the video one where only the
audio has a mask. On LTX 2.3 and 2.5 the price adds a tenth to either figure
for what torch's memory pool most likely keeps, as read with LTX 2.5 on two DGX
Sparks
([VALIDATION](VALIDATION.md#ltx-calibration)). The video-only LTXV does not pay
that tenth, because its rows are narrower than the ones charged. A mask on a
latent whose size the graph does not state, such as a clip from VAE Encode, is
not charged. A refusal at the
loader node names it beside the render activations; a load that is admitted
does not mention it. A node the walk does not know hides a mask set before it.

The same price counts two clips where a sampler runs the prompt and the
negative in one call (`ltx25_cfg_pair.py`). ComfyUI joins the pair where 1.5
times its estimate is free. On LTX 2.3 and 2.5 without audio that is about 5 KB
a video row, 36 KB on its older estimate, and one clip alone costs a rank
57 KB a row or more at any degree, so ComfyUI joins the pair wherever one clip
fits.
The second clip is charged only where the graph shows all of it: a CFG written
as a number other than 1.0, or a CFG++ sampler at 1.0; a checkpoint whose
header says LTX 2.3 or 2.5; no audio on the latent; no cfg layout; and two
texts that reach the model at one count of rows, which ComfyUI fills to 1,024.
A prompt of more than 1,000 bytes could pass that count, so it is not taken as
certain, and neither is any pair in a graph with two Init nodes, whose sampler
can run on the other one's layout. Anything else keeps one clip, because a
charge for a pair that ComfyUI does not make would refuse a render that fits,
and a refusal says how many samplers were priced that way. ComfyUI's estimate
for packed audio and for the video-only LTXV is larger than a clip and splits
the pair where memory is short, so those keep one clip too.

Wan and WanDancer keep a per-frame timestep modulation the same way
(`adapters/wan_timestep.py`): each block gets stock's own frame rows, and its
`repeat_e` reads the frames of the rank's rows. One row a token of the whole
clip would hold 0.94 GiB on every rank for Wan 2.2 TI2V 5B at 1280x704 and 121
frames.

Ranks must also agree on each model call's batch. ComfyUI's
`_calc_cond_batch` runs cond and uncond as one call only when its estimate of
that call, times 1.5, is under the free memory the model's patcher reports, and
on unified memory each rank reports its own box (`actor/comfy_bridge.py`). A
short head could split a pair the sibling batched, and every sharded collective
of the call then differs in size and count: on 2026-11-04 a Wan 2.2
text-to-video proof render stalled for 600 s with rank 1's collectives carrying
twice rank 0's elements. So wherever a model call is sharded (Ulysses times
ring above 1, cfg above 1, or FSDP), a `CALC_COND_BATCH` wrapper takes the
minimum of the figures of the ranks that share the call, once per call, and
lets ComfyUI's rule run against it (`actor/cond_batch_agreement.py`), installed
beside the partial-load guard on every base either slot loads. Each of them
takes the leanest one's batch, for one 8-byte all-reduce per model call. Where
that splits a cond and uncond pair under cfg-parallel, no batched call is left
to slice, so the cfg ranks put the same question to ComfyUI's rule with the
same figure and each runs one conditioning (`adapters/cfg_dispatch.py`): the
calls one GPU makes there. With FSDP on top they do so only where each makes
the same number of calls. A pure data-parallel call runs no collective, so its
ranks need not agree, and there the exchange would only leave a rank's peer
waiting until the stall budget when it stops early; it is not installed there.
The same holds between data-parallel groups when a layout also shards the call
without FSDP (every such layout with dp above 1: `uly2`, `ring2` or `cfg2` with
dp2 at four Sparks, `uly4+dp2`, `ring4+dp2` and `uly2+cfg2+dp2` at eight, and
the dp3 and dp4 forms at six and eight): each group samples its own slice, and
`dpm_adaptive` sizes its steps from that slice, so the groups can make
different numbers of calls. There the exchange runs over the ranks of one
data-parallel group only, on the sequence-parallel group when cfg is 1 and the
cfg group when Ulysses times ring is 1, whose all-gathers the call already
runs, and on xFuser's model replica group where both are above 1. With one
data-parallel group, and under FSDP, it stays on the default process group:
FSDP gathers every call's weights from all ranks, so there every rank shares
every call, and the driver refuses `dpm_adaptive` under data parallelism with
FSDP, which only the explicit `+fsdp` presets resolve (`auto` never adds FSDP):
at the preset's UNET loader, before the loader's own setup step and before its
model loads, where the graph names the sampler, and at the sampler node
otherwise (`nodes/adaptive_steps.py`, TROUBLESHOOTING #156). The pinned figure
lasts through the whole call, so code in the forward that reads the patcher's
free memory, such as Qwen Image 2.1's prefix-cache placement, reads the leanest
rank's figure from the start of the call.

The writable prefix cache, which ComfyUI admits for the cache device `auto`
under dynamic VRAM, is outside that pin: ComfyUI admits it before the sampler,
by the memory of its own box. On cfg2 it may differ between the ranks, and so
may the step at which a scheduled prompt makes one rank fill its slot again.
For most files that changes no exchange, because the ranks share only the
gather after the forward. NVFP4 Linears without a static input scale all-reduce
inside the forward, and a fill calls each block twice. With such a file the cfg
ranks therefore agree on that cache before each call, in one all-gather of two
flags a rank: all read, all fill, or none uses it. That is what ComfyUI does on
one GPU, which refills every slot of a call when one is unfilled
(`adapters/qwen_image21_cache_agreement.py`).

ComfyUI's forward places the older cache itself, in `select_prefix_cache`, for
the devices `cpu` and `gpu`, and for `auto` with a static patcher
(`comfy_managed` off). The free-memory pin does not settle it: a host cache
follows the pin budget of its own box, and the ranks can hold different slots.
Every Worker therefore binds that method. It calls stock's, and the ranks that
share the model call take the lowest of their answers: no cache, stopped, fill,
reuse. Those ranks are the whole world under FSDP, whose weights every rank
gathers in every block call, and otherwise the cfg group and the
sequence-parallel group. A data-parallel group without FSDP shares nothing with
another and chooses alone. While a cfg rank runs its part of a call that
ComfyUI batched, the slot's key also holds the prefix of the whole call, so a
rank fills and reuses at the steps one GPU does, and a slot never holds the
activation scale of another pair.

ComfyUI cannot find a slot of the older cache again once another stands before
it, and stops with a torch error. No rank can render past that as one GPU
would, so the ranks that share the render all refuse, class P. Without FSDP, a
cfg rank that runs its own conditionings shares nothing inside the call, and
the ranks may make different numbers of calls. It sends one flag before the
gather of the predictions instead. On this path the pair stops when the slots
of one rank fail. A GPU stops at the change itself where it looks up, after the
changed prompt and in the same step, another one it already holds, and one step
later otherwise. A rank with one prompt therefore stops one step after the
change, and completes a render whose text changes at the last step. One GPU
looks up both sides, so with some changes it stops one step before the pair,
and at a change in the last step that the pair completes. ComfyUI looks the
positive up first where the two differ in length, and the negative first where
it splits an equal pair for memory. Under data parallelism the words carry no
class, because another group may still be sampling.

The estimate behind ComfyUI's load decision must count the rows the forward
holds. ComfyUI prices the whole latent and every reference, and with UltraTex
token masks its Flux forward drops the background tokens before the blocks, so
the price ran to 2.2 to 3.1 times the rows of the largest call and a rank with room offloaded
its weights. On a Flux, Flux 2 or LongCat base a `PREPARE_SAMPLING` wrapper
counts the kept tokens with ComfyUI's own mask rule and hands ComfyUI's
estimate those counts for the length of its own `prepare_sampling` call
(`actor/held_rows_price.py`), at every world size. Each cond is priced as its
own call and the largest decides, so a negative with no masks counts the whole
latent and no reference, never one cond's latent with another's references.
A masked call counts its kept references once a sample, as the forward holds
them; where that passes stock's own count, which takes them once a call,
stock's figure stands. A ComfyUI that renames the mask rule gets a warning at
install and at each such render, and the canary names the rule.
It never prices above stock, keeps stock's figure on any doubt, leaves
`_calc_cond_batch` its own figure, and gives a rank no discount for its share
of the sequence: the measured H3 renders hold a pair rank at about what one
GPU holds for the whole stream, and LTX's fit puts it at 0.62, so the whole
stream is the safe count. The partial-load guard reads ComfyUI's decision as
before.

Adapter acceptance requires identical cross-rank latent statistics and
fidelity against a single-GPU reference within the measured noise floor.
Engine models are not accepted through these gates; section 9 lists theirs.

### 5.4 Topology + auto mode

`Topology` dataclass: `ulysses, ring, cfg, dp, fsdp, world` with validation
(divisibility, per-model constraints declared by adapters).

**Auto mode** uses a static decision table seeded from the dated two-Spark
measurements in [VALIDATION.md](VALIDATION.md) and keyed on
(model family, quant, megapixels, world size):

- families with explicit resolution-crossover rows use cfg-parallel in a
  measured band and USP elsewhere: below 1.2 MP for Chroma, LongCat and Boogu,
  and from 1.2 MP up to 1.64 MP for Chroma, 1.77 MP for Qwen-Image and 2.36 MP
  for Krea 2. Anima's row was withdrawn on 2026-11-10. Per-model thresholds are
  stored as data; other
  families have explicit full-range ring or Ulysses rows. Mage Flow, Qwen
  Image 2.1, FLUX.3 Klein and MOSS-Image have no row, and Flux, Flux 2, Krea 2, Lens, Qwen-Image and Z-Image
  have no row below 1.2 MP; those cases take the generic uly2 fallback
  (row 99). Data parallelism is never a table row: `with_derived_dp` derives it
  from the ranks a row leaves spare, and a batch that cannot split across them
  folds them into sequence parallelism, or on a cfg row refuses (class K);
- a row may take cfg-parallel only where its exact family, quantization, and
  megapixel band have a dated run that measured it faster than the one-GPU elapsed time
  and no worse than the step-nrms floor. Since Campaign K (2026-10-14) a new
  row also needs cfg2 faster than uly2 and bit-identical to one GPU, full
  schedule and one step, at every measured size in its band; rows granted
  before then keep their records.
  `topology_cfg_evidence.CFG2_EVIDENCE` is keyed by row number and records the
  admitted quantizations. Missing, out-of-band, or inconclusive evidence does
  not preserve a legacy cfg choice: auto selects its Ulysses fallback and logs
  why. Tests hold every predicate, including the fallback, so a new cfg row
  cannot inherit another family's result;
- a cfg row is skipped at CFG 1.0 unless the sampler keeps the uncond pass
  there (`topology.sampler_keeps_uncond_at_cfg1`: the cfg++ samplers). The
  KSampler, KSampler Advanced and KSampler Pipeline nodes and the Identity
  Gate tag the latent with that answer, so every site that resolves a
  render's topology, the Gate capability context included, reads the same
  one. Sampler Custom keeps the cfg row skip. For ordinary CFG at one the
  driver recognizes stock operations that force a negative call, including
  alternative Euler. The MiniMax H3 activation estimate includes potential
  negative calls even for opaque Sampler Custom operations.
  The video deadline's call count, the driver ring check and
  the four-rank H3 Image fold use entries that run whole at every step.
  Time-limited entries still go to the Worker's ring check;
- a cfg row's `world_min` is 2, so it also matches at world 4. A batch-1
  render there leaves a spare data-parallel rank, and auto refuses it
  (class K) rather than fold the rank into a cfg-plus-sequence composite.
  Every cfg row's evidence was measured at world 2;
- spare data-parallel ranks a batch cannot split fold into a larger Ulysses
  degree only where `topology.VALIDATED_ULYSSES_FOLDS` grants that family and
  degree, and into ring otherwise. The one grant, MiniMax H3 at world 4
  (uly4, issue #188), bends the measured-rows rule: it rests on what
  community four-Spark users reported, not on this project's two Sparks. One
  report showed a graph whose latent on uly4 was bit-identical to their
  pair's uly2; another showed three rows on uly4 within the 0.10 one-step
  limit of one GPU, a closeness check rather than an identical latent. That
  falls short of the rule in CONTRIBUTING.md for reports from larger clusters,
  which asks for two independent reports of a latent identical to a validated
  layout's, so the row stands as an exception the maintainer allowed for this
  case. p-h3-image takes the same fold: it reads as `minimax_h3` and runs
  H3's DiT attention, and the table-wide test names it. It replaced
  uly2+ring2, a fold no record shows rendering, where the adapter refuses
  about three prompts in four after setup and the load; uly4 runs the same
  Ulysses code and pad exclusion as uly2, and 56, the one head count H3
  shards, splits four ways. The adapter checks the live head count at
  injection and refuses in words a degree that does not divide it. Where the
  fold runs, the logged reason adds where it stands; on a pair the line
  speaks only of the pair.
  H3 and MiniMax-H3-Image can still use ring on an explicit preset, at odd
  worlds above one and at worlds 6 and 8. MiniMax-H3-Image can also keep
  uly2+ring2 at world 4, where the driver cannot count a call. Before the first-use check, sampler setup and the
  automatic load, the driver checks known whole calls on the primary model
  that run at every step (`nodes/h3_ring_pad.py`). An explicit preset can
  load earlier. Padding on MiniMax H3, including p-h3-image, raises a class K
  refusal unless a valid waiver covers it. Proof runs without waivers.
  MiniMax-H3-Image padding raises a class P refusal with no waiver.
  Workers check actual calls, including second-model calls, MiniMax H3
  Context Windows and entries the driver cannot read or ComfyUI may skip
  or run on part of the latent. The auto decision
  reads the conditioning only through the tag the sampler nodes write on the
  latent (next bullet), because several sites resolve a render's topology
  and must agree. The same check refuses at once Wan
  SCAIL's ring layouts above a sequence-parallel world of two, which its
  adapter refuses whatever the sequence: at four Sparks `auto` folds SCAIL's
  uly2 row into one of them, and SCAIL gets no uly4 grant, because no report
  shows its uly4 latent identical to a validated layout's. On every layout,
  one GPU included, it also refuses, class P, a picture size that WanDancer
  cannot render with audio, when a whole call that runs at every step carries
  audio (`refuse_wan_dancer_size`). Stock ComfyUI stops on that size too. It
  refuses, class P as well, an Omnigen2 prompt or a Wan-Animate 2 frame that
  the layout cannot share evenly (`refuse_undivided_render`), and names what
  renders it (TROUBLESHOOTING #77). The
  Workers check again, and a latent or conditioning that the driver cannot
  read meets the refusal there;
- at four Sparks a uly2 row whose spare ranks would fold into ring folds into
  uly4 instead when the driver can count a sharded stream of a known whole call and
  every head count in the model built from the header splits four ways
  (`topology_fold.exact_ulysses_fold`). Ulysses gives one GPU's latent exactly
  and leaves pad rows out; ring attention does neither. 1.5.0 folded only a
  render whose stream would pad. A community report of 2026-12-30 showed uly2+ring2,
  which `auto` then took for an unpadded Krea2 INT8 prompt, 33 dB from one GPU, and
  uly4 identical ([BENCHMARKS](BENCHMARKS.md#a-third-report-release-150-on-four-sparks)), so 1.5.1 folds the unpadded render too. The maintainer
  allowed it on that one report, because the layout is exact by construction.
  This fold covers only one model. The driver reads no streams for a
  dual-model request (`nodes/auto_streams.call_tags`) because it does not
  check the second file's heads and the proof covers one model's forward.
  That exclusion holds even when CFG at 1 skips the negative.
  The sampler nodes tag the
  latent with each conditioning entry's text rows, extra shapes and whether
  ComfyUI calls the model on it whole (`nodes/called_rows.py`); the driver
  counts each family's sharded streams from that tag and the grid the sampler
  runs, in the form the family's latent format gives it
  (`adapters/stream_rows.py`), and reads the heads from the stock class
  built on the meta device from the header and its metadata, as ComfyUI's
  loader hands them over (`nodes/auto_streams.py`); the readers take that
  class's unet_config too (`render_memory_price.loader_config`). A legacy
  scaled-fp8 file's input scales, which the loader reads by value, are left
  out of that read, so such a file folds as any other does. The keep
  mask most text encoders ship counts as no row where the family's base never
  reads it, its forward never does, or it keeps every row. A render the driver
  cannot count (no tag, an extra it does not model, a family with no reader)
  keeps the ring fold; so does a render with UltraTex views or a pair the
  sequence forward refuses, whatever auto answers for it today. The readers cover Flux, Flux 2, LongCat,
  Chroma (not Radiance, whose NeRF head they do not model), Qwen-Image, Lens,
  Mage Flow, Krea2, Ernie-Image, FLUX.3, MOSS-Image, MiniMax-H3-Image,
  CogVideoX, Wan text and image to video, Kandinsky 5 and Anima; each is held on CPU against the lengths its real forward shards at
  four ranks, with four-rank Ulysses against stock at every residue
  (tests/test_stream_rows.py). On four machines only Krea2 INT8 is on record, from
  that report. Qwen-Image 2.1 and PixelDiT gather their whole sequence for their
  own attention, so their ring runs a padded stream and they keep it. Where a
  stream pads and the heads do not split, no new refusal comes from auto:
  each ring_pad refusal that can read the model's heads (the attention's, and
  LTX's, Wan's, FLUX.3's, MOSS-Image's, MiniMax H3's and MiniMax-H3-Image's
  own, `adapters/ring_refusals.counts_remedy`; the two H3 refusals take its
  Ulysses half, `ulysses_routes`, and name their one-GPU reference in place
  of `single`) says no pure-Ulysses route runs at that world and names
  the smaller Ulysses presets whose degree the heads split, one GPU, and
  sizes that pad nothing. It names only presets in the topology table
  (`topology_fold.ulysses_presets`). The fold ignores waivers. A render that
  moves to uly4 needs no ring padding waiver. When ring remains, only a
  class K guard can use a matching waiver on an ordinary render. The class P
  guard on MiniMax-H3-Image always refuses ring padding.
- ideogram4: auto takes Ulysses2, never cfg2; explicit Ring2 stays for
  diagnosis, and explicit cfg2 runs the dual-model split (MODELS.md). There
  each rank holds one of the two models and its sampler steps by that model's
  sampling settings, while one GPU steps both by the conditional model's. So
  two models that sample with different settings (the kind, the shift, the
  multiplier, the timesteps or the noise scale) refuse on cfg2, class P. The
  driver refuses two different nodes before the load
  (`nodes/split_models_preflight.py`). What a model without a node samples with
  is known only once it is loaded, so the ranks compare that once, before the
  first step, and refuse alike (`actor/effective_sampling.py`); a node that
  repeats the model's own values is no difference;
- flux3 earns no cfg2 row. Measured by Campaign K's method on 2026-10-15 and
  2026-10-16 with the first Spark capped at 2100 MHz, cfg2 ran 1.88x to 1.98x
  faster than one GPU and 1.23x to 1.41x faster than uly2 from 1024 to 1536
  square on BF16 and NVFP4. It was bit-identical when the prompt encoded past
  one 80-row text block, where ComfyUI already makes two batch-1 calls. A
  prompt that fits one block has as many rows as the empty negative, so one
  GPU folds the pair into one batch-2 call, which cfg2's two batch-1 calls did
  not reproduce on FLUX.3 or on Chroma: the one-step latent read NRMS 0.009
  to 0.031 and no full render matched. That meets the floor but not
  Campaign K's bar; LongCat above 1.2 MP read the same way and got no row
  either. Auto keeps the uly2 fallback, and cfg2 stays an explicit, measured
  choice (VALIDATION.md);
- moss_image earns no cfg2 row. Its shipped CFG 3 graphs carry Skip Layer
  Guidance on layer 22, and cfg2 refuses class P while that skip is on
  (TROUBLESHOOTING #126), so Campaign K measured no cfg2 cell on them. With
  the skip off, measured on 2026-10-21 with the first Spark capped at
  2100 MHz, cfg2 split a prompt and a negative of different lengths one call
  per rank, bit-identical to one GPU, in 47.0 s against 93.5 s on one GPU
  and 62.4 s on uly2 at 1024 square. A pair of equal length folds into one
  batch-2 call on one GPU, and cfg2 read one-step NRMS 0.023 to 0.026 against
  it, with no full render matching, so it misses Campaign K's bar as FLUX.3
  did. Auto keeps the uly2 fallback (VALIDATION.md);
- a cfg record can name checkpoints it measured and does not grant.
  Kroma reads family krea2, but its shipped negative zeroes the positive, so one
  GPU folds the pair into one batch-2 call, and on 2026-10-16 cfg2 read one-step
  NRMS 0.009 to 0.011 against it at 1152 and 1536 square. Row 15's record
  excludes Kroma, which `topology_cfg_evidence.checkpoint_variant` recognizes
  by the merge record in its header, so a Kroma file keeps row 12; one saved
  without that record reads as Krea2 (VALIDATION.md);
- a row can be marked `undivided_only`. Omnigen2 row 81 is the one row that is:
  its cfg2 takes an FP16 pair of different text rows below 1.2 MP only where
  ring2 would refuse the render, because a joined stream of it is odd
  (`adapters/stream_rows.undivided_rows`, counted from the same tag). Every
  render that ring2 can share keeps row 80;
- a cfg record can be scoped to prompt pairs whose text rows differ. One GPU
  runs such a pair as two batch-1 calls, which cfg2's per-cond dispatch
  reproduces, and folds a pair of equal rows into one batch-2 call, which
  cfg2's two batch-1 calls do not. Boogu row 79 was measured on its
  template's pair, whose rows differ; on 2026-11-07, with the first Spark
  capped, two pairs of equal rows read off one GPU (one-step NRMS 0.014 to
  0.025, no full schedule matching), so the record grants only a pair the
  sampler node tagged. Anima row 47 had the same scope until 2026-11-10, when
  the Workers began to prepare Anima's text as stock does: stock pads it to
  512 rows before the batching decision, so one GPU folds every Anima pair,
  and the row was withdrawn (TROUBLESHOOTING #151). Chroma rows 20 and 19
  take the same scope: their pair was the shipped one, whose rows differ, and
  a BF16 pair of
  equal rows read NRMS 0.034 on cfg2. Krea2 row 15 and Qwen-Image row 68 took
  it on 2026-11-24, when equal pairs on the pair read one-step NRMS 0.0104 to
  0.040 (Krea2) and 0.0004 to 0.0019 (Qwen-Image 2.1, forced cfg2), and one
  GPU running each entry alone matched cfg2 to about 1e-7: at equal rows cfg2
  equals stock's own separate calls, not its batched one. The scope applies
  only where the row an equal pair falls to reads bytes equal to one GPU
  (`CfgEvidence.pair_quants`): Krea2 BF16 falls to row 12, Qwen-Image FP8 to
  row 71, Chroma BF16 and INT8 from 1.2 MP to row 22 and Boogu FP8 to row 78,
  all uly2 on the Init kernel, while Krea2 FP8 would fall to row 11's SAGE
  route and Chroma FP8 from 1.2 to 1.64 MP to row 21's. Neither SAGE route reads
  bytes equal to one GPU, so those FP8 rows keep every pair on cfg2. On Chroma
  that is the rule, not a ranking: the 0.034 equal-pair reading is BF16, and no
  FP8 equal pair has been measured on both routes. A reading against row 0 of
  a same-build dp2 render counts as a reading against one GPU: each dp2 rank
  renders its latent alone, with one GPU's cond and uncond batching. The scope
  reads a finer kind than the row (`topology_cfg_evidence.pair_kind`): an MXFP8
  or NVFP4 file reads fp8 like an FP8 one, but no record on these families reads
  one bytes equal on the route its equal pair would take. Krea2 RAW NVFP4 on
  uly2 read one-step NRMS 0.025 to 0.034 at 1008, 1024 and 1040 square, and
  bytes equal at 1536 square on Torch Flash, not on row 11's SAGE route. So its
  equal pair keeps cfg2 on every pair-scoped row, as does that of a
  full-precision file the loader casts to fp8, which no record measured:
  each scope names the kinds it covers. A reading on one family says nothing of
  another: FLUX.3 Klein's NVFP4 file, which ships a static input scale, matched
  one GPU on uly2 at 1008, 1024 and 1040 square. The Ulysses row must also be
  one this
  very render can run: where the family's sharded forward refuses what the
  pair carries and cfg2's stock forward runs it (Qwen-Image's text masks and
  index_timestep_zero references, Edit 2511's by default; a regional mask
  that hides a key on Chroma, which ComfyUI hands the flux family only beside
  `attention_mask_img_shape`, so a text keep-mask never reaches it; Boogu's
  caption masks that mask a row), the sampler tags the latent
  (`nodes/reference_preflight.py`) and the pair keeps cfg2. The tag reads each
  mask as ComfyUI's `extra_conds` hands it on, and a test drives each branch
  through the real sharded forward (`tests/test_sequence_tag_forwards.py`). The
  flux family's rule lives in `adapters/flux_shared.py`, where the scan that
  refuses such a mask before sampling reads it too. A file's
  kind keeps the pair only on a cfg2 row this render can run: at world 4
  with an odd batch the row leaves two data-parallel ranks the batch cannot
  split, where auto refuses it (`topology.cfg_row_strands`), so there the pair
  takes the row its scope sends it to, and the kind never turns a route into
  a refusal. A pair the sequence forward refuses has no route there, since
  every preset that tiles world 4 splits the sequence, so it meets that
  refusal at once, and the refusal names what runs it: a batch the spare
  ranks divide, world 2, or one GPU. A header the tag cannot read never gets
  that far, since auto refuses it first. `tests/test_pair_scope_grid.py`
  names every cell whose outcome changed against the scopes before. A cfg2
  render of a plain equal pair says so (`nodes/cfg_pair_notice.py`), from every
  KSampler node and from Sampler Custom behind a CFG guider: a log line per
  render, and for a hand-chosen cfg2 a browser notice per queued prompt, never
  a mark on the node. The Gate node's proof render gives none: its verdict
  reports how far the render reads from one GPU itself. The tag (`cfg_pair.text_rows_differ`)
  needs one plain conditioning entry a side whose text tensors differ in rows.
  It rides on the latent beside the cfg++ tag, so every site that resolves
  the render's topology, the Gate capability context included, reads the
  same one, and the wire drops it. An equal pair, a combined, masked or
  timed conditioning (a timestep range or a CLIP hook schedule; 0 to 1 is
  no range), a Sampler Custom graph whose guider has no negative,
  and the dual-model guider with a second model wired stay untagged and take
  each family's Ulysses row (Chroma below 1.2 MP, which has none, the uly2
  fallback). The rule holds because the text of the five families it covers,
  Chroma, Krea 2, Qwen-Image, OmniGen2 and Boogu, is a `CONDRegular` (Chroma's through
  Flux's `extra_conds`, Boogu's through OmniGen2's), which never folds rows that
  differ, and canary seam 50
  (`pair-scoped text conds`) holds that
  premise against the installed ComfyUI; a family whose text is a
  `CONDCrossAttn` folds some unequal lengths too
  (`cfg_dispatch.cross_attn_pair_folds`), so its records would need that rule
  before they could take the scope (VALIDATION.md);
- a Flux, Flux 2 or LongCat render whose conditioning carries UltraTex view
  inputs (`view_grid`, `token_masks`, `reference_views`, ComfyUI 0.45.0)
  skips every cfg row: stock's forward reads the batch as each sample's
  views, and a cfg split cuts them apart or runs batch-1 calls no test has
  compared with one GPU's. The sampler, Gate and Sampler Custom nodes tag the
  latent beside the pair tag, so every resolving site reads the same answer,
  and the reason names the skipped row. Where data parallelism or ring would
  remain, on a mesh wider than two GPUs, auto refuses (class P): only one GPU,
  uly2 and uly2+fsdp have been checked equal to stock for these inputs (on CPU
  so far), and an
  explicit preset outside them refuses alike (`adapters/flux_views.py`,
  TROUBLESHOOTING #148);
- a pair of different text rows on a pixel-space latent (Chroma Radiance,
  which reads as Chroma) skips every cfg row that would run cfg: cfg2 makes
  the pair one batch by padding the shorter side under a joint attention
  mask, which has no latent grid to map onto, so the Worker would refuse it.
  A pair in which an entry ships its own keep-mask the Worker leaves
  unpadded, so where the single-entry pair tag cannot read the pair, auto
  reads every entry's rows and masks from the sampler's tag and skips the
  cfg rows only for a pair the Worker would pad
  (`auto_streams.cfg_pair_refused`; one test runs it and the Worker's
  equalizer over one grid of pairs). Where the pair tag reads one plain
  entry a side, its answer stands, a masked pair of different rows included.
  A timed pair is not plain, so its entries answer, and with a keep-mask it
  keeps a cfg row that takes every pair.
  One predicate (`cfg_parallel.pixel_space_pad_refused`) decides both, the
  Worker before it pads and auto before it picks a row, each on the grid
  after stock's empty-latent fix on the model's latent format (so a stock
  Empty Latent Image of 4 channels reads as Radiance's 3), and the reason
  names the skipped row. Where the driver cannot name the format it reads the
  latent as built, and the Worker's refusal still stands. A pair the sequence
  forward refuses too has no route to fall to, so it keeps the cfg row and
  its refusal;
- a list of prompts that cfg2 cannot be shown to run at every step skips every
  cfg row too, because the Worker would refuse it, unless Ulysses refuses what
  the list carries (the bullets above): it then has no route to fall to and
  keeps cfg2, which can refuse. Such lists are two prompts and a negative that
  ComfyUI runs in one call, a hook group or a ControlNet on one side only, on
  Chroma a list that would give one rank's own call two text lengths, and, for
  an NVFP4 file whose layers take their activation scale from each call, a list
  in which a rank would not run whole calls of ComfyUI's. The rule is one
  function, `cfg_step.step`, which the Worker refuses by. The sampler's tag
  keeps what decides of each entry (`cfg_list_plan.read_list`), with the
  opposite areas and the copied ControlNet that ComfyUI's own functions add,
  and auto asks the function for each state it cannot tell apart: every part of
  the schedule between the ends of the timestep ranges, the step that falls
  exactly on such an end, where the entries of both sides of it run, and free
  memory for each number of conditionings a call. One refusal among them skips
  the row. Auto reads the file's header only where its kind decides
  (`topology_cfg_evidence.nvfp4_scales_each_call`), and it does not read the
  `shared_act_scale` switch: with the shared scale off it still skips the row,
  which costs speed and can give another picture. A list it cannot read skips
  the row as well: gligen boxes, a default mark, and among several prompts a
  keep-mask that hides a row or more than two sets of other inputs. One prompt
  with one negative keeps its row, with a ControlNet, a mask or a hook group on
  both sides too. An area on the prompt alone, or a mask there set to its
  bounds, can skip it, because ComfyUI gives the negative a second entry for
  it: over the whole latent all three can make one call, which no two ranks can
  share, and over a part of it an NVFP4 file has a call that no rank holds
  whole. A ControlNet on more than two machines skips it, where the Worker
  copies it for each side. The default mark and gligen boxes skip it on such a
  pair as well, though cfg2 runs the mark while memory is not short, and Boogu
  the boxes on a pair of two lengths: that costs speed, and on an MXFP8, NVFP4
  or cast file can give another picture, but the other route always runs. A
  hook LoRA at strength 0 is an empty group, which ComfyUI drops before the
  first step where no other hook is registered, so auto drops it there too. A
  cfg topology set by hand stands as the user chose it. The Worker then refuses
  at the step that cfg2 cannot run, which can be in the middle of a render.
  `tests/test_cfg2_list_routes_comfy.py` runs the driver and two cfg ranks over
  one grid of lists, for every family with a cfg2 row;
- sage auto-on only for fp8 + USP at high res, and never where the conditionings
  made auto skip a cfg row, a list of prompts or a Radiance pair of different
  text rows: that row runs the Init kernel and gives one GPU's picture, the SAGE
  routes of rows 11 and 21 do not, and they need a package the render did not;
- FSDP never: `auto` adds it neither for speed nor for capacity. Where a model
  does not fit resident, the refusal names the `+fsdp` presets to choose from;
- every auto decision logs its row and reason, for example
  `auto: uly2; krea2 fp8 at 1.05 MP, world 2, table row 99 (...)`. Krea 2 lost
  its cfg2 row below 1.2 MP (crossover table row 10) and gained one for FP8
  and BF16 from 1.2 to 2.36 MP (row 15, Campaign K, 2026-10-14), scoped on
  BF16 since 2026-11-24 to a pair whose text rows differ.

Users can always override; auto is the default widget value.

**FSDP capacity mode (tested at world=2).** `uly2+fsdp` renders
byte-identical to the resident (unsharded) result with each rank holding about
1/world of the weights, and it is slower: over the 69 still-image pairs of 20 s
or more in the September 2026 campaign, `uly2+fsdp` took 0.97 to 2.05 times
`uly2`'s time, 1.53 in the middle. The all-gather cost keeps FSDP a
capacity tool, not a speed one. It runs on the 2-Spark pair with no 4-GPU or
2D-mesh requirement. `ring2+fsdp` raises a class K refusal with no waiver, on a
preset that the operator typed. On 2026-08-27 a resident ring2 render after a
model reload differed from the one before it (NRMS 0.004436, while the same uly2
sequence was exact), and the clean-reload gate, which asks for equal
bytes, failed on both models it ran on. The pair was not measured again. First-use
checks on ring2 without FSDP read such differences on TORCH_FLASH and SAGE_AUTO in
the September campaign, and on TORCH_FLASH up to 2026-11-07. The change follows
the ring renders of a process, not the load: yunchang merges the ring's blocks in
a TorchScript function, which torch runs plainly on its first call and as one
fused GPU kernel afterwards, with other rounding. Since 1.5.0 every Worker puts
the same formula as a plain function in its place, in its own process
(`adapters/ring_merge.py`), so the first ring render and every later one run the
same operations; a yunchang that merges by another formula keeps its own, and the
Worker log says so. On 2026-12-30 two renders of a seed of OmniGen2 on resident
ring2 gave equal bytes with it, on TORCH_FLASH and on TORCH_CUDNN, where they had
differed on both two days before
([VALIDATION](VALIDATION.md#ring2-omnigen2-2026-12-30)). `ring2+fsdp` has not been
measured with it, so the pair stays refused. At
world=2,
FSDP's all-gather (world group) and USP's Ulysses/ring all-to-all
(sequence-parallel group) are two NCCL communicators over the same two ranks,
and they co-schedule into a deadlock. This differs from the NCCL_PROTO=LL rule
(Appendix A), which still holds. The fix is `NCCL_LAUNCH_ORDER_IMPLICIT=1`
(NCCL >= 2.26, relying on the single max_workers=1 GPU thread's deterministic
submission order), which every worker setup sets whatever the topology,
because NCCL reads it once per process at the first launch. Beyond a pair the
sequence group is smaller than the world, and the guard, which orders only the
starts, did not hold in a community run on four Sparks. There every exchange
inside the sequence group waits for the GPU on both sides under FSDP
(`adapters/traffic_order.py`); a pair and every layout without FSDP never wait. At the
default `fsdp_prefetch_depth` of 1 the FSDP adapter also pins FSDP2's explicit
forward-prefetch list empty (`set_modules_to_forward_prefetch([])`). That is a
defensive pin on a torch default, not a second half of the fix: the list
already starts empty, and the default forward path overlaps each group's
all-gather one ahead on its own stream either way. A `worker_args` depth of 2 to 8 names that many blocks ahead through the
explicit list instead, trading reserved memory for speed, in the order each
forward runs its block lists (`adapters/fsdp_blocks.py`; a list that runs only
for some inputs, the reference refiner, is left out); a changed depth is a
new capability context and requires a new Gate proof. `cfg2+fsdp` and `dp2+fsdp` presets join
`uly2+fsdp`: the launch-order guard already counts cfg as model parallelism,
and a dual-model family (Ideogram4) typed-refuses cfg-parallel under fsdp
because slotting one checkpoint per rank would have the world-group
all-gather exchange halves of two models.

Constraints, enforced as typed errors: a bf16, fp16, fp8 or int8 checkpoint
with a matching denoising core. Quantized files shard as stored bytes
(`adapters/fsdp_quant.py`): a `QuantizedTensor` subclass adds the structural
ops FSDP2 runs on a parameter, slices the quantized bytes only, and rebuilds
the full wrapper after each all-gather, which keeps comfy's registered kernels
on the compute path. Every layout parameter, a per-row scale included, stays
whole on every rank: a per-row fp32 scale is 4 bytes a row, and a shard's row
count says nothing about its parameters, so inferring from it which of them run
along the rows made ranks disagree on what to gather. Block-scaled
layouts (mxfp8, nvfp4) and transposed storage refuse; a live cast to a
quantized kind refuses because it has no file-backed bytes. A LoRA stack on a
sharded model needs `lora_low_rss` on (`actor/fsdp_lora.py`): every rank reads
the pristine full weight from the checkpoint file, runs the resident bake on it
(stock's cast-time weight where stock has one for the key, else comfy's own
merge with its key-seeded rounding), and copies its dim-0 chunk
into the local shard, with no collective and no comfy backup, so the bake is
the resident bake exactly; a key leaving the stack is restored with one
contiguous pread of the rank's rows. A key on a module the wrap replicates
(the outside-forward census below) bakes as a world-1 shard: every rank writes
the whole merged tensor, which is the resident bake, and any other unsharded
parameter still raises. A key ComfyUI renames as it loads the file is read
under the file's name: a FLUX file stores a q/k norm weight as
`<...>_norm.scale`, and the model and a LoRA call it `<...>_norm.weight`. A
file whose tensors lie under `net.` (Anima, PiD) or `model.model.`
(HunyuanImage 2.1) is read the same way, since the bake's own candidates spell
only `diffusion_model.`, `model.diffusion_model.` and the bare name. The file's
name comes from the model config's own rename, run over the header's names
(`actor/load_renames.py`), and the rank's rows are compared with it like
any other key's: a sample of the bytes, at most three windows of 4096 a tensor.
A config that also builds weights as it renames
(PixelDiT strips `net.` and splits a modulation weight in two) keeps the map
for the keys it only moves; a weight built from part of a tensor has no file
name. The file alone chooses the tensor a key binds, so every rank chooses
the same one; a rank's rows differ by rank and never choose. Where the
config's own rename puts a file tensor under the key, that tensor is the one
ComfyUI loaded, whatever the file also holds under the key's own name. With
no rename, one namespace spelling of the live dtype and shape binds; several
that are equal in every byte serve alike; several that differ refuse class P
on every rank in `capture_record`, before any shard is written, because the
file does not say which one ComfyUI loaded. Each rank then compares a sample of
its rows' bytes with the bound tensor. A rank-dependent choice let one rank
refuse
and drop its model while its peer baked and waited for it at the first
collective. A patched key the file holds under no name refuses
class P in `capture_record`, before any shard is written. With `lora_low_rss` off a sharded model
refuses the stack, typed. The checkpoint itself must also be admitted for the
bake, before any load, on every `lora_low_rss` or `auto_gate` setting
(`adapters/fsdp_lora_admission.py`). Admitted: bf16, fp16, and a
plain fp8-dtype file with no comfy-kitchen wrapper (a literal `float8_e4m3fn`
weight, as in Qwen-Image). Refused regardless of the lever setting: a
comfy-kitchen quantized checkpoint, whose live parameter is a QuantizedTensor
wrapper that `actor/fsdp_lora.py` refuses outright; the header markers that
name one are listed in `adapters/detect.py`. The lever's own card fires only
when the effective `lora_low_rss` is off. The launch-time bake admission check
does not cover fp32 islands: no header or coarse live signal distinguishes an
island that Comfy's load keeps live at fp32 from one it casts
to the core's compute dtype (a live/file mismatch), so `actor/fsdp_lora.py`'s
in-bake `_file_tensor` check, per LoRA-patched key, is the backstop for that
shape. That check and the quantized-key check in `capture_record`/`bake_key`
(a backstop for a checkpoint the header markers miss) raise the same class P
tag as the launch-time refusal, not a bare `UnbakeError`: both are
deterministic per checkpoint, so every rank raises the identical refusal,
which is what makes tagging them rank symmetric and safe. A key on an island
kept at fp32 passes the `_file_tensor` check and bakes whole on every rank:
the bake reads the set the wrap leaves whole (the census modules, the fp32
islands and every zero-dimensional parameter,
`fsdp_islands.replicated_parameters`), so the two cannot drift. Header and
loaded-model detection both classify any full-precision mix containing F16 as
`fp16`, while fp8/int8 storage markers take precedence; an fp16 core is
admitted uniform only. One family names F16 tensors as islands instead:
MiniMax-H3-Image keeps its 51 adaLN linears on the curve basis in F16 beside a
bf16 core, so its header reads `bf16` and the header proof counts those bytes
as island bytes (`adapters/minimax_h3_image_header.py`); the loaded-model side
of that rule belongs to the family's adapter. The header proof does not count
a uint8 attention pin (`<block>.comfy_attention.config`), which is no weight,
so a bf16 or fp16 file that pins reaches the shard build, and the rule is:
class K guards a pinned kernel that runs; where the bf16 or fp16 FSDP shard
build drops the pins, nothing approximate runs, no card asks, and the record
says dropped (FSDP shard build), on every `+fsdp` preset and for every family.
fp32 parameters inside a bf16 core are islands
(`adapters/fsdp_islands.py`): when they hold at most 5% of the checkpoint bytes
and at most 4 GiB the header proof still reads `bf16`, the live scan
reports `live_dtype_profile=bf16_core_fp32_islands_v1` with the island count
and bytes, and the wrap passes every island to FSDP2 as `ignored_params`, so
they stay replicated plain tensors and the forward math is untouched. The same
`ignored_params` set carries every module a family runs outside the denoise
path, which is what keeps them out of every collective. The rule: ComfyUI runs
`BaseModel.extra_conds` once per sampling, ahead of the denoise loop, so a
diffusion-model module reached from there runs before any FSDP2 pre-forward
hook has gathered a weight. If sharded, its DTensor weight meets a plain text
tensor and every rank fails on the first `addmm` (the
first H3 FSDP render to reach a forward). Four supported families reach one:
Anima's `llm_adapter`, H3's `condition_proj` and `token_refiner`, LTXAV's
two caption projections and two embedding connectors, and FLUX.3's early
streams (`txt_in`, `time_in`, `emb_in`, `early_stream_modulations`,
`txt_mode_blocks` and `content_mode_blocks.image_cond`), which only the base
model reaches from there. Flux and other families build `txt_in` and `time_in`
and run them inside their forwards, so FLUX.3's dotted paths sit in a table
keyed by its comfy class rather than in the flat name list.
`adapters/fsdp_islands.py` declares them per family, under the comfy class
whose `extra_conds` makes the call, and derives the one flat tuple the wrap
reads by name off the live model. A name is not unique to the family that
declares it, so the wrap reads the family off the comfy model it already holds
(`type(patcher.model)`) and subtracts a name another family owns on its own
forward path: LTXV builds `caption_projection` in the LTX base it shares with
LTXAV and calls it inside its forward, where a sharded weight is gathered and
a replicated one would only cost a rank the whole module. A rank then holds
the replicated bytes whole where a shard would have been 1/world of them:
1.487 GiB on the 61.7 GiB H3 file, 3.755 GiB on the LTX 2.5 bf16 transformer.
The shard-build price reads a file size and a world, not a module census, so
`capacity_fit.py` records why that replication fits inside the flat transient
fraction. FLUX.3's early streams do not fit: they are about 2.8 GB of its
11.1 GB BF16 file, so a world-2 rank holds more than its half plus the flat
transient fraction before any block is in flight. FSDP is a function test for
that family, not a capacity need, and its price stays flat until a hardware
run records the per-rank peak.

Stock Comfy Wan's tiny FP32 `patch_embedding` convolution keeps its own
profile, `wan_fp32_patch_embedding_v1`, reported only on an exact match of
parameter pair, upstream class, convolution structure, byte ceiling and
precision share; a near-miss lands on the generic islands profile, and an fp32
share over the ceiling remains `fp32` and is refused. Cheap quant
and LoRA launch refusals run before adapter/compile preparation; the worker
then performs one authoritative live scan after that preparation and
immediately before the first FSDP parameter mutation, so a same-patcher model
replacement or dtype drift refuses before sharding, and direct sharding calls
take the identical live-validation path. Exact-inode Comfy loading is supported
only on Linux workers with `/proc/self/fd` available, because the proven open
descriptor is exposed through a suffix-preserving procfs alias.

**Proving a clean reload is a capacity question, not a liveness one.** The
proof unloads every rank before each load it makes: the ceremony drops the
user's shards before the baseline load, and the cycle drops the baseline
before the reload, so two shard sets never coexist. The in-place shard drop
returns that storage to the host; on 2026-10-13 both unloads of a 24.5 GiB
bf16 proof gave back the whole share. Before any proof side effect, and again
after the baseline render, the driver estimates the next load with the
worker's admission helper. It compares that estimate with each rank's
MemAvailable plus the shard pool the next unload drops (torch reserved, capped
at one share), and the leanest rank after that credit decides. An estimated
non-fit at the first price records INCONCLUSIVE without unloading or
rendering. The Worker prices the load again after the real unload, and its
guard stays decisive.

Recycling the fleet would free other residents too, and would violate that
no-side-effect refusal guarantee. Instead, `actor/fsdp_streaming.py` assigns
mmap-backed checkpoint tensors and shards each block before allocating the
next. A rank needs its shards plus one block rather than a full second copy.
`fsdp_required_bytes` adds the shared 5 GiB host floor for bf16/fp16 streaming.
FP8, INT8, and an unreadable checkpoint kind use the conservative 1.20
full-file bound plus that floor.

In the Flux2 capacity measurement, the head had 42 GiB free when
the 60 GiB BF16 reload was estimated (`capacity_fit.py`). With the driver's
33 GiB text encoder resident, a 60 GiB Flux2 render under
`auto_gate=first_use` returned INCONCLUSIVE at the first price on 2026-10-13:
39.1 GiB available against 39.8 GiB, with the user's 30.0 GiB share resident.
The credit reads that state as about 69 GiB; the Flux2 proof has not been
rerun on hardware with it (VALIDATION.md, FSDP calibration). The BF16 streaming and
FP8-mixed direct-wrap FSDP runs kept every sampled host above the floor, but
did not recalibrate the 1.20 bound. Additional runs exercised INT8
stored-byte FSDP for Krea2, Chroma, and Ideogram4 without calibrating that
bound or its floor (VALIDATION.md, memory calibration). If a load still cannot
fit after that credit, `auto_gate=off` permits execution without that proof,
subject to the ordinary admission guards.

**A rank holds its shard once.** Never hand shard rows to the device straight
from the mmap'd checkpoint with `.to(device)`: for a pageable source the
driver pins the pages with write intent, and on a private file mapping that
breaks copy-on-write, so every row the copy touches becomes an anonymous page
of the worker. Those pages live as long as the mapping, and one replicated
fp32 island, scalar or matching buffer still file-backed keeps the mapping
alive for the model's life. Measured with that direct copy: a 61.7 GiB bf16 family with twelve islands held its 30.9 GiB
shard on the device and the same 31 GiB again as anonymous host pages, while
a family with none paid the shard alone, and ComfyUI then sized the load by
what was left. The build copies every row through one pinned bounce buffer
(`adapters/fsdp_shard_build.py`, `DeviceCopier`), so the mapping holds clean
page cache and nothing else; the direct wrap that quantized files take stages
each block onto the device the same way right before `fully_shard`, which
would otherwise move the block itself. After the build the leftover
file-backed tensors are cloned into anonymous memory and the mapping's pages
are given back before ComfyUI's own load (`actor/fsdp_streaming.py`,
`actor/mapped_pages.py`), and ComfyUI's per-module byte sum is made shard
aware (`actor/comfy_shard_size.py`): it reads a DTensor at its global size,
which charged a 30.9 GiB shard 61.7 GiB across the block loop. Nothing here
admits a load: the stock preflight still prices the launch, and the
partial-load divergence guard still refuses a rank that could not hold its
shard.

### 5.5 Model store: reuse + LoRA hot-swap

Each actor owns the state machine below. The `lora_low_rss` merge-and-free mode
and `slab_weights` zero-copy residency are documented in VALIDATION.md; neither
changes this key and transition contract.

Every fresh load begins with a process-rooted `FreshLoadOwnership` transaction
before the first FSDP pin or slab acquisition. Slab/arena ownership is rooted
while it is built and then handed into that transaction. A provisional FSDP pin
first publishes into its dedicated process root; exact identity then transfers
it into the transaction before downstream load or slot publication. Temporary
checkpoint-source descriptors instead use finalizable local ownership and a
separate fail-closed retention registry if close is ambiguous. Before model-slot
publication the transaction also records the exact `ModelStore`, slot attribute,
and `StoredModel` candidate. It disarms only after identity confirms that exact
object in that exact slot. If an interruption lands after publication, recovery
adopts the already-published slot instead of closing resources beneath the
resident model; otherwise the same transaction owns cleanup. A load through the
checked file reader (`actor/stock_open.py`) that is stopped there is adopted
first and then dropped through the store's ordinary drop
(`resident_ledger.discard_stopped`), because its last checks never confirmed
the reader, so the next request loads fresh. Any other load keeps its model in
the slot.

Failed-load teardown then publishes the complete slab/non-slab batch at module
scope before process-wide model unload, cache cleanup, collection, or any
resource close. Publication is removed only after that exact resource's
`close()` returns normally. Temporary Comfy slab hooks have their own
prepublished restore guard: both process-global hooks must be restored to their
exact original identities before the guard releases the slab's close barrier.
If either restore is interrupted or cannot be confirmed, the guard and slab
stay rooted; a later cleanup retries restoration before arena close. If any
ownership publication itself is interrupted, process poison remains latched
and no unproved destructive close begins, so recovery requires recycle rather
than reuse of unproven process state.

The retry boundary sits before numeric descriptor release: a
failed process-wide unload, cache collection, FSDP alias-unlink, or arena
`mmap.close()` leaves the mapping under known ownership and may be retried,
while anything after entry to `os.close(fd)` is ambiguous because the kernel may
already have reused that number. Such a close is never retried in the worker; it
is cleanup poison and requires process recycle. The exact ordering and the
uncertain-arena rules live in `actor/slab_arena.py`,
`actor/store_load_ownership.py` and `actor/stored_model.py`.

- `request_key = (unet_name, options, lora_signature, quant_kind)`: the store
  reuses an exact match on the same artifact identity, with no fresh load and
  no swap; a slot that a global unload evicted reloads its GPU weights on that
  reuse. On unified memory a stock slot's drop is not a global unload: it
  leaves the other slot loaded (`resident_ledger.unload_dropped`).
- `base_key = (unet_name, options)`: a match with a different LoRA stack is a
  **hot-swap**. The store clones the pristine base patcher (its weights stay on
  the GPU) and applies the new stack with stock's cast-time math (below), so the
  result matches stock ComfyUI.
  Under `lora_low_rss` the swap instead restores the LoRA-covered weights from
  the checkpoint in place and bakes the new stack (lazy un-bake); a swap that
  fails recoverably drops the slot for a fresh load. A patched key is bound to
  its checkpoint tensor by name and checked by a sample of its bytes (at most
  three windows of 4096 a tensor); a key ComfyUI renames as
  it loads the file (a FLUX q/k norm weight, `<...>_norm.scale` in the file and
  `<...>_norm.weight` in the model) is found under the file's name, taken from
  the model config's own rename (`actor/load_renames.py`). The un-bake record
  binds the checkpoint's device, inode, size, modification time and change
  time: a tool can put an old size and modification time back after rewriting
  the file in place, but not the change time, so a record never vouches for
  bytes that changed. It lives only in the Worker's memory, so the binding
  costs nothing across machines; a metadata-only change costs one reload. A
  stack that patches no weight leaves an empty record, so its next change stays
  lazy. On a slab resident each key goes back to its own slab region as the
  swap finishes with it: ComfyUI bakes a quantized weight into a new tensor,
  and the swap keeps one copy of every weight, with at most the key in hand
  doubled (`store_slab_settle.SwapSettle`). A key the new stack newly patches
  whose baked payload would not fit its region (the layout's storage shape,
  padded on NVFP4 and MXFP8, against the region the file gave it) stops the
  swap before any write, and the store loads fresh, so the load's own walls
  price that copy (`store_slab_settle.slab_misfits`). A key that has strayed since the fresh
  load's bake, which priced it, keeps one copy in cudaMalloc beside its idle
  region while it stays in the stack, replaced at each swap and back in its
  region when it leaves; so does a scale with no region of its size. Each
  such key holds one copy at once, and `slab_quant_stray_gib` and the swap's
  log line count them. No shipped checkpoint on record has such a key. Under
  FSDP every check that can refuse a
  stack runs before the first write, and a refused stack keeps the resident
  and the stack it held; the bake reads through one descriptor bound to the
  header it read and to the file the load pinned (`actor/fsdp_lora.py`).
- Outside `lora_low_rss`, a hot-swap on a stock base that ComfyUI has placed on
  the GPU is a fresh load instead when ComfyUI holds no host copy of a weight
  the new stack patches (`store_bake.copies_off_the_gpu`). ComfyUI re-applies a
  stack by unpatching the model to the host: the weights its backup holds go
  back as they are, and every other weight is copied off the GPU first. From a
  bare base that is the whole model; on 2026-11-05 the BF16 Wan-Animate 2 swap
  spent 230 s there, against 13.1 s for a fresh load of base and LoRA and 4.0 s
  for its patch. The drop takes no host copy, the fresh load costs what the
  swap's price already charges (section 5.9), and the result is the stock
  path's own.
  A strength change, a reorder or a removal of a held LoRA keeps the in-place
  swap, because the backup holds every weight it patches, and so does a store
  whose other slot holds a model. That gate dates from the drop's global
  unload, which pushed that model off the GPU the same slow way; on unified
  memory a stock drop no longer touches the other slot, and the gate stays until the
  route beside a held slot is measured on hardware. The test counts the weights the new
  stack patches, while ComfyUI's cost is every placed weight its backup lacks,
  so it matches that cost only for a LoRA that patches nearly every weight, as
  the Wan distill LoRA does. A strength change on a narrow LoRA stays in place
  and still copies the rest of the model off the GPU, as before; a new LoRA
  that patches a few weights beyond a full-coverage one reloads, and the drop
  first moves the held backup back onto the GPU. Both are speed, not memory, and
  a test by bytes waits for a measured change from one LoRA to another.
- Quantized models (every detected kind except bf16, fp16 and fp32): a
  hot-swap outside `lora_low_rss` (the clone path) takes ComfyUI's patches off
  the model before the next load, so the patched GPU weights rebuild from
  ComfyUI's host backup. This is the measured fp8/int8 conversion-spike
  workaround (`store_detect._is_quantized_kind`). On unified memory, for a
  stock resident ComfyUI holds whole whose model the other slot does not
  share, the unpatch runs in place: the model's clones point their offload
  device at their load device for ComfyUI's own unload, as a copy-free drop
  does, so only the backed-up keys move (`store_hot_swap.unpatch_in_place`).
  The swap itself leaves the other slot alone; with smart memory off, as on a
  Worker, ComfyUI's next load that does not use that slot still unloads it to
  the host. Everywhere else every model is unloaded, the other slot reloads on
  its next use, and the whole model is copied to the host and back: 83 to
  100 s per Worker on the pair for 40 patched keys of a 12 GiB model, where
  the fresh load took 4.4 s. A change between two stacks that patch no weight
  keeps the placed weights, which are already right.
- A miss is a full load. Every transition logs its class (`reuse`, `hot-swap`
  or `load`), so the log line names the source of a slowdown.

**A LoRA bakes to stock's cast-time weight.** Stock ComfyUI's default loader,
DynamicVRAM, never merges a LoRA at load: it applies the LoRA when a layer
casts its weight for a forward, in the forward's compute dtype, requantizes a
quantized weight with stochastic rounding seeded by the module's name, and
keeps that one weight from the first forward on. Every bake on a Worker, the
sample-time load, the merge of `lora_low_rss`, both hot swaps and the FSDP
shard bake, computes that same weight once (`actor/lora_cast_time.py`).
ComfyUI's classic bake, the one stock runs only with DynamicVRAM off, works in
the LoRA compute dtype (fp16 on GB10) with fp32 intermediates and seeds from
the key: on a BF16 file that is another rounding, and on an INT8 ConvRot file
another draw of requantization noise larger than many LoRAs' own change
([TROUBLESHOOTING #145](TROUBLESHOOTING.md#145-a-lora-render-on-a-worker-differs-from-stock-comfyui)).
A key stock bakes at load itself (a module of 16 KiB or less, or a LoRA that
resizes the weight) keeps the classic
bake. So does a parameter that no ComfyUI layer casts, such as a plain
parameter of a model's own module: stock's DynamicVRAM load leaves a LoRA's
change to it out, its classic load applies it, and so does a Worker, because
the file asks for it. There a Worker's render and a stock render under
DynamicVRAM differ. The classic bake is also kept by a key whose cast does not settle on one weight: a weight
stored in another dtype than the forward, or a quantized layer on a
full-precision matmul, where stock's first forward uses another weight than
the later ones. A module ComfyUI leaves off the device, in a partial load or a
partial unload under memory pressure, computes with the full load's weights
too. ComfyUI's classic patcher gives every such patched module a cast-time
patch that runs on the weight in the forward's dtype, dequantized, and that is
the full load's weight only for a plain weight above 16 KiB stored in the
forward's dtype. After each `load` and `partially_unload`, the patch on every
other key is swapped for one that runs the full load's own
`patch_weight_to_device` on the module's stored weight when the layer casts:
ComfyUI's classic bake for a module of 16 KiB or less (on GB10 the two recipes
round a BF16 norm weight with a diff apart on about 7 percent of its values)
and for a weight stored in another dtype than the forward, and stock's
requantized weight for a quantized Linear (ComfyUI's classic cast never
requantizes; an INT8 ConvRot layer's output lands about 0.01 NRMS from the
full load's). A quantized weight outside a Linear keeps ComfyUI's own patch.
On a format that also quantizes the layer's input (FP8, NVFP4, MXFP8) the
weight at cast is the full load's and the output is not, because ComfyUI's
classic forward quantizes the input only when the layer carries no cast-time
patch, and the bake on every cast costs time. So on one GPU the Worker does not
leave such a load partial where it can help it: after ComfyUI's
`prepare_sampling` load and before the first forward, `actor/lora_partial_load.py`
takes for that load the route `lora_low_rss` takes (a bake under a full load,
then ComfyUI's backup and the patches freed) and marks the slot baked, so a
later stack change reloads from disk. It takes the route where the load device
shares the host's memory, as a Spark's does, and the host has room above the 5
GiB floor for the backups of the patched weights still off the device, which
ComfyUI keeps while it bakes, and for the bake itself (the term of the stack's
price, worked on those layers: section 5.9, "The partial-load route's room
rule"); the model then holds less memory than the
partial load did (under the mmap loader the host copies are file pages, so
the room must also cover every layer the load moves). The rest of the model
is loaded through the model's own patcher and not through ComfyUI's model
manager, which would free every other model the sampling loaded, a dual-model
guider's other checkpoint among them, and unpatch its LoRA; and the check runs
on every model `prepare_sampling` loaded. Nothing is cleared before the full
load has succeeded. A full load that fails is another matter: ComfyUI undoes a
load that raises and leaves the model unpatched and unloaded, so any failure
of the route refuses the render, class C, whatever the format, and after a
route that reports success the check reads the model itself (patched, whole,
counted as loaded, still held by ComfyUI) and refuses if it is not what a
full load leaves. Where
the route cannot be taken (no room, or a GPU with memory of its own, which was
loaded partly because the model does not fit it) the cast-time weights stand,
exact for every weight-only format, and a render with a patched
input-quantizing layer off the device is refused, class C, before its first
forward (`partial_load_divergence`, raised at one rank by
`lora_partial_load.check`), saying what was tried. `lora_low_rss` on, the Spark
default, bakes at load time and never reaches this. Comfy-managed residency
runs ComfyUI's own patcher and is not touched, on one GPU and on a pair
alike (`lora_partial_load.carries_stack`): its dynamic load fills ComfyUI's
backup with the small weights it force-loads, with no stack, so neither
check reads that backup as a stack's.

A whole load is weighed by the same check. ComfyUI's classic bake keeps the
host copy of every patched weight as its backup for the whole render (the
Worker held 17.7 GiB of anonymous memory beside a 15.5 GiB model on record,
most of it that backup), and its whole-load condition leaves only its reserve
for what the sampler takes beyond ComfyUI's own estimate, which grows with the
latent. So where a patched model is loaded whole on a device that shares the
host's memory, and the room above the 5 GiB floor, with the device pool the
Worker holds reserved and unused (its sampler takes that first, and
MemAvailable does not show it), is under 1.5 times ComfyUI's
full estimate for sampling this latent (`estimate_memory`'s first figure, the
doubled batch; 1.5 is the share of free memory from which ComfyUI itself runs
cond and uncond in one call),
`lora_partial_load.free_backup_for_sampling` takes the route's last step
alone before the first forward: the backup and the patches go, on every clone
between the store's patcher and the sampler's, no weight moves, the slot is
marked baked, and one line says so. With more room than that the backup stays
and a stack change swaps in place as before, and nothing is logged. Every
format holds that backup under the classic bake, the cast-time math included
(`actor/lora_cast_time.py` records each patched key's original weight as
stock's method does), so on a model of the store that holds one, a silent step
means room at or above the ask. It is silent too where there is no backup to
free, or where ComfyUI's estimate cannot be read. On 2026-11-13 an LTX 2.3
scaled FP8 render with a 7.08 GiB
stack had about 5.5 GiB of room, against an ask that ComfyUI's factor for that
model (0.077) puts well under 1 GiB, and sampled with the box at 10.51 GiB.
It moves no price, and the
weights the sampler reads are the ones the classic bake left. What can differ
is ComfyUI's own choice, made from free memory at every step, to batch cond
with uncond: on a graph with two conds on one model (a cfg other than 1, one
checkpoint) and a large estimate, the memory given back can turn two calls a
step into one, as it would with the same memory free under `lora_low_rss` on,
and the float order of that render then differs from the same render with the
step off. No shipped template that reaches the step is such a graph (the three
below run at cfg 1.0), and no hardware cell reads one.
Before the step existed the free had run on hardware only as the route's
last step: it gave back 15.3 GiB within 2 s after one load line into a fresh Worker, and 5.4 to 5.8 GiB
where the INT8 ConvRot Wan-Animate 2 file was loaded a second time in the same
process (2026-11-12). What stayed, 9.5 to 9.8 GiB, equals that file's tensors
under 32 MiB (9.78 GiB; its tensors of 32 MiB and more are 5.70). glibc raises
its threshold for giving a block its own mapping to the size of any mapped
block the process frees, up to 32 MiB; a block under it comes from an arena,
and the Worker's loading thread has one made of 64 MiB heaps, whose freed
pages stay with the process. A probe read it on 2026-11-13: after the free the
Worker held 9.95 GiB in 243 mappings of 50 to 55 MiB at 64 MiB-aligned
addresses; a soft and a hard clear returned none of it; and the next load of
the file went into it (a peak of 17.20 GiB, not 25). So the free is followed
by one `malloc_trim(0)` (`actor/host_trim.py`), which walks every arena: in
the one-GPU step, in the pair's act and in the route's tail, where the line
that reports the free gives MemAvailable before the free, after it and after
the trim; and after the store drops a slot, which the Worker's hard clear
does for every slot (`resident_ledger.flush_dropped`): a placement alone left
10.8 GiB in the arenas in the same probe, so without it a stack change's
fresh load after a freed render could be refused as that bare load was. One
shipped template, the memory-saver, drops a slot once a render by its design;
the drop's line times the trim, which would have moved to the store-wide
drop alone had it read over 0.3 s a render there; it read 0.00 s. A load's placement and
a soft clear are not followed by a trim in this release. On dev `45e07cc`
(2026-11-13, one GPU of the first Spark under its clock cap, max 2100 MHz,
highest reading 2093 MHz) every one-GPU free of the INT8 ConvRot file came
after two load lines of it in one process, the form that had kept 9.5 to
9.8 GiB: the free alone gave back 5.7 to 7.8 GiB and the trim 8.4 to 10.5
more, 16.1 to 16.3 in all, the trim taking 0.36 to 0.53 s; the Worker then
held 1.5 to 2.1 GiB of anonymous memory, and the bare load the probe had
seen refused after a hard clear was admitted. On the pair, where a Worker
loaded the model in one line, the free alone gave back 15.0 to 15.5 GiB and
the trim under 1 GiB more; where a rank loaded it a second time (a
strength change, or the bare base first) the free gave 5.7 to 6.9 and the
trim 9.5 to 10.5
([VALIDATION](VALIDATION.md#proof-block-45e07cc)).

On a pair the ranks free together or not at all
(`actor/backup_agreement.py`). After the cross-rank guard has found every rank
whole, each rank adds five integers to the guard's own exchange: whether it is
short (it holds a qualifying backup and its room, counting the idle device
pool, is below either the batching ask or the sampler's minimum, whichever
figures are known), whether it can
free, whether its switch is set, its margin with its rank in the low bits, and
whether it holds a slot this agreement freed before. The margin is its room
less the minimum. Only a negative margin can cause a room refusal. A small
call can meet the batching ask yet fall below the minimum, which includes
1.15 times ComfyUI's single-batch estimate plus 1 GiB (a rank added
6.4 GiB where the estimate was 6.2; one GPU added 20.0 at 241 frames where it
was 17.4), plus the shared memory the rank has yet to map. A Worker of a pair
maps about 5.5 GiB of shared memory, about 2.7 by its load's end and about 2.7
more in the first seconds of its first forward, after the vote, and keeps it
for the actor's life; ComfyUI's estimate does not count it. The need and the
ask that makes a rank short therefore add 5.6 GiB less what the Worker's own
RssShmem reads at the vote, never under zero: about 2.7 GiB on a fresh Worker
and about 0.1 GiB on a warm one. By its mappings (256 equal anonymous shared buffers
of about 21 MiB beside the RDMA devices) it is the transport's registered
buffers; no library names it, so that owner is read from the shape. One GPU
maps 0.05 GiB of it, so the term is the pair's alone (a rank on a CUDA device;
none off one). The refusal's figures name it. On a held box the kernel's
memory compaction after a free can slow the first forward, and its peer waits:
on 2026-11-13 one step took up to 96 s more than with the backup kept, 135.25 s
against 39.27 ([VALIDATION](VALIDATION.md#proof-block-fd03947), P6). The render
is the same, and this release changes
no rule for it (TROUBLESHOOTING #12). Every decision is made from the
MIN that comes back, so no rank
decides alone. Any rank short and none unable: every rank frees, the roomy
one too, so the slots stay alike and the next stack change reloads on all of
them. A rank that cannot free (a patched model outside its store): every rank
keeps its backup and says what it left standing. A rank whose load device has
memory of its own (a GPU that does not share the host's) takes no part: its
sampler does not draw on the host, so it is never short, never the rank that
cannot free and never the tightest margin, it keeps its backup, and it sends
the same five integers and makes the same exchanges; a fleet of such ranks
never frees and never refuses here, and a mixed fleet goes by its ranks on
unified memory. A switch set on any rank
turns the rule off for the fleet. After a free the ranks make one more
exchange, of each rank's model as read and its margin as read: a model that
is not what a full load leaves, or a tightest margin under zero, refuses on
every rank before the first forward, class C under the guard
`pair_backup_room`, naming the rank and the figures. MIN carries agreement
and not identity, and the driver receives one rank's error for the fleet,
whichever arrives first, so where the fleet refuses the ranks make one gather
more of each rank's own facts (its model's fault in its own words, its room,
its need). Every rank's error then leads with the short or wrong rank's cause
and figures, the others' after, and carries that rank's mark, so the driver
names its box; that rank also logs its refusal at WARNING. Once the error
names that box, a healthy rank's text closes with that rank's own remedy, not
the words for a peer it cannot name. Each rank's facts cross in 1,024 bytes;
a cause too long for them once escaped keeps as many whole characters as fit
and ends with a mark that it was cut, so the line always parses and never
garbles, and that rank's journal has it whole. A render that
samples makes no such gather. The margin is also
checked where a short fleet kept its backups, and at every later render on
slots the agreement freed: a fleet that freed and was refused has no backup
left to be short of, and is refused again until the Sparks are cleared or
the room is back. The margin weighs the sampler's need alone, on every rank:
it carries NO term for the driver's decode, because the driver cannot price a
decode before sampling (the VAE is a later node). The decode beside the driver
is the decode relief's to cover, by the Workers' release of their idle device
pools (`vae_decode_relief`, in the section on the driver's decode). A render
that does not free makes the one collective it made before, with more
integers in it; both Workers must therefore run one build, and a fleet whose
Workers state two builds at setup, or of which one states none because it
predates the check, is refused before its first load or render
(`mesh_builds.py`; a Fleet's world-1 actors share no collective and are not
compared). The driver's own build, read as ComfyUI loads the pack, is compared
with every Worker's at setup and only warned about, once an attach: driver and
Workers share no collective. The shared memory a rank maps for its process
groups (about 5.5 GiB on a Worker of a pair) is counted in the need from #189,
as what the rank has yet to map at the vote (above). For a proof on real ranks,
`DGXM_FAULT_BACKUP_RANK` with `DGXM_ACCEPTANCE=1` makes the named rank vote
short and read its model as wrong after the free. `DGXM_DISABLE_BACKUP_FREE=1` in the
Worker's environment keeps the backup however little room is left, for
diagnosis and to read one build with and without the step; the Worker then
logs what the step would have weighed, and the worker loop's environment
filter lets the name through to the actors (`cli/worker_process_env.py`).
A Worker-side switch is set in the one file each actor reads as it starts,
`~/.config/dgx-monarch/worker.env` (`actor/worker_switches.py`): the unit a
verified update writes clears its environment, so a unit drop-in does not
reach the Worker there. The file admits six diagnostic names and
`DGXM_SKIP_NODE_PACKS`, the custom node packs that this box's Workers leave
out, and no other. It must belong to the Worker's user alone and yields to a
name already in the environment. It is never silent: the actor logs every
switch that is on at WARNING as it starts, the driver repeats it at each setup,
and status lists it; the packs left out are a choice and no diagnosis, so the
actor names them at INFO
([CLUSTER.md](CLUSTER.md#setting-a-worker-side-variable)).

Three shipped templates reach this as shipped: `dgx-monarch-wan-animate2` (the
INT8 ConvRot file), `dgx-monarch-wan-animate2-bfloat16-warm` and
`dgx-monarch-wan-animate2-memory-saver` (the BF16 file), each with its LoRA at
81 frames and with `lora_low_rss` and `slab_weights` off. The generator sets
them so on purpose, and the templates' own notes give the reason: the recipe's
reference comparison and its warm tests were run with ordinary weight and LoRA
residency, slab and low-RSS have no passing reference comparison for this
family, and with both off there is nothing for the first-use gate to prove, so
the first render skips it (`tools/gen_templates.py`; so since the first public
commit). That reason still stands with this step in. The step runs after
ComfyUI's own classic bake and moves no weight, so the weights are the ones
the reference comparison covered; what it gives up is the backup, which only a
later stack change in place would have read. The low-RSS bake at load time
stays unproven for this family, and the templates stay as they are.

On the BF16 file the same step matters at the shipped 81 frames. The stack
patches most of the model's weights, so the backup is most of a 30.5 GiB model
(the Worker held about 34 GiB of anonymous memory after that load). The BF16
price is the stock price, the line and the files (69.1 + 11.2 + 0.7 = 81.1 GiB
before the file is read). ComfyUI's whole-load condition suggests a
threshold of about 75 GiB. Placement near the price on a pair remains
unverified. The second Spark of a pair took 77.4 GiB, 1.35 more than the
price leaves above the floor (section 5.9). The cause remains open.

On one GPU on dev `45e07cc` (2026-11-13, the first Spark under its clock cap,
max 2100 MHz, highest reading 2093 MHz) the warm template, which took 71.3
GiB roomy, loaded whole at a reading of 81.4 against its 81.1 price, freed
the backup (MemAvailable 18.5 to 50.5 GiB with the trim) and read a low of
18.54 GiB ([VALIDATION](VALIDATION.md#proof-block-45e07cc)). A full run on the pair
at 81 frames and six steps near 82 GiB available still needs measurements
of placement and peak memory use.

The bake-equivalence canary compares the bake with comfy.ops' own
cast on INT8 ConvRot and BF16 layers, and the keys it bakes at cast time with
the keys stock's own `ModelPatcherDynamic.load` chooses on both sides of the
16 KiB cut-off, against ComfyUI master every day.

With automatic slab residency, a first stock load that identifies a family validated for slab permits exactly one in-memory retry, even if the best-effort family memo is unavailable. Slab-capable `.safetensors` and `.sft`
suffixes are case-insensitive. Unsupported paths and dtype fallback remain
stock, and an already-consumed retry cannot be re-armed into a reload loop. A
memo key includes device, inode, size, mtime, and ctime, so rewriting the same
inode and restoring its old size/mtime still invalidates the family decision.
A metadata sweep that touches only ctime also invalidates every row on the box
at once, so a side index on the safetensors header digest
sits beside the memo. A lookup consults it only after the memo key misses
outright, confirms a hit by reading this box's own file a second time, and
writes nothing. Index rows come from the same loads that write memo rows, and
no row is ever adopted from a peer. A load's own memo write
also asks the index on a key miss: when the digest names the family this load
detected, the write drops the rows the sweep left behind for the same bytes;
when it names another family, every older row stays and the load warns. The
index confirms a family already established by loading those bytes on this
host. It cannot infer a family from an unloaded header.

**A resident build declares itself to ComfyUI.** ComfyUI decides how much of a
model it can hold at sample time, and it reads the answer off two fields of
the model object: `model_loaded_weight_memory` and `model.device`. A slab
build and an FSDP shard build fill neither, because the weights reach the
compute device without ComfyUI's own load ever running, so ComfyUI asks for a
whole model of free memory for bytes the box already holds.
`actor/resident_ledger.py` closes that gap by running ComfyUI's own full load
once at the end of the fresh load, through `partially_load(load_device,
1e32)`, the call ComfyUI's manager makes under `force_full_load`. A stock
resident (neither slab nor FSDP, and not `comfy_managed`) takes the same
build-time load for the opposite reason: left to sample time, ComfyUI sizes
the move while the loaded file still sits on the host, can place only part of
the model, and the rank meets the partial-load guard. Placing it at load time,
where the stock price was taken, frees the host copy before any sampler sizes
the model (docs/VALIDATION.md, stock placement peak). Running
ComfyUI's load rather than writing its fields by hand preserves the
`.to(device)` walk, per-module `comfy_patched_weights` marks, weight-function
setup, and hooks. A patcher that still holds weight patches or wrapper patches
is left undeclared, because baking weight patches costs a model-sized backup
that belongs at sample time, not in the build's peak. Slab and FSDP reach the
declaration with an empty patch dict: slab requires `lora_low_rss`, FSDP LoRA
requires it too, and both bakes clear the patches. A stock resident whose
stack is still pending (baked hot-swap residency) keeps ComfyUI's sample-time
load. The declaration is per fresh load. A later lazy swap on a slab or FSDP
resident builds a patcher with a new patch uuid and takes ComfyUI's ordinary
reload path; a lazy swap on a stock resident names its new
uuid on the model instead, so ComfyUI does not unpatch and reload it
(`store_bake._adopt_patch_uuid`). The comfy canary's resident ledger seam
checks the early return and the fields the load writes.

Render-time model patches are outside both keys. `ModelSpec.model_sampling`
carries either `None` or a validated canonical wire spec such as
`{kind: "sd3", shift: 5.0}`, `{kind: "minimax_h3", shift_video: 1.0,
shift_audio: 1.0}` or `{kind: "discrete", sampling: "v_prediction",
zsnr: true}` (`aura_flow` carries `shift` and `sampling`), each kind with an exact key set. The worker applies that spec to a clone of the
resident ComfyUI patcher immediately before sampling (and before sigma
calculation where applicable), so changing a sampling shift neither mutates the
stored patcher nor causes a checkpoint reload. The coarser gate combination key
also excludes this render field, while Identity Gate and Fleet authorization
bind the complete primary and optional unconditional requests, so mid-flight
sampling-spec drift fails closed.

A latent noise mask travels with the latent. The Gate can use the first
request's mask in its short comparison. Neither the combination key nor
the grant records a mask. A PASS therefore covers later renders of that
combination with or without a mask. It does not show that the Gate exercised
a mask or establish masked-row fidelity. See the
[MiniMax H3 CPU checks and pending hardware comparisons](VALIDATION.md#minimax-h3-masked-rows).

### 5.6 Transfers

- Conds and latents from the driver to the actors ride Monarch actor messaging.
  A 1536² latent in fp32 is 2.36 MB at 16 channels and 1/8 scale, and 4.72 MB
  for Flux 2.
- Leader latents from the actors to the driver: **RDMABuffer one-sided read,
  size-gated, default OFF** (see docs/VALIDATION.md). When it is
  on, latents below `rdma_min_bytes` (8 MiB) return by messaging, so image
  workloads keep the message path used in their benchmarks,
  and latents of 8 MiB or more (video) take RDMA (7.55 GiB/s in an earlier measurement). It falls back to messaging when ibverbs is unavailable. The
  release gate for the default-off posture requires the below, exactly-at and
  above-threshold cases plus a fresh reattach all to use messaging with intact
  tensors, no RDMA descriptor ownership or ACK, and zero relevant leases or
  jobs. That gate covers the dual-Spark NCCL-plus-message render path, not
  native RDMA. The October 8 pre-migration check passed with six production zero-step custom
  sampling cases: three sizes around 8 MiB, repeated after fresh attach,
  exact primary/denoised tensors and confirmed owned recycle. No denoiser
  forward ran; this is messaging acceptance, not model fidelity
  ([recorded scope](VALIDATION.md#default-off-messaging-return)). The repository's
  `benchmark/rdma_return_bench.py` now exercises CPU staged returns through the
  production descriptor, ACK and lease machinery, in messaging or native mode.
  Its evidence is narrower than the custom-sampling gate above and establishes
  no render fidelity. The 0.7.0 `rdma_ibverbs_target` selector enabled the
  [recorded selected-rail qualification](VALIDATION.md#native-rdma), including
  fresh integrity, ownership, recycle and reattach checks. One-step at-threshold sampling passed, and so did
  [one full render](VALIDATION.md#native-return-2026-12-27) on 2026-12-27; cancellation and fabric-failure
  recovery remain untested; native return stays off by default. [Validation](VALIDATION.md#native-rdma) retains the historical failed
  production-path check alongside the later qualification and scope limits.

  The earlier disconnected-rail failure remains historical evidence, not a
  qualification of the upgraded runtime. With native return on, current policy
  requires every participant, the driver and each configured host, to resolve
  to an explicit `nic:<device>` target whatever `max_nics_per_buffer` allows; the
  driver checks every host before any process starts, and each process validates
  native readback before transfers. NIC affinity pairs device names; it does not
  discover network reachability. Application chunks and native QPs are separate
  settings, both defaulting to one; the validated chunk count cannot be changed
  through an ambient environment override after admission. A rail selector is
  necessary but does not by itself turn the default back on:
  each newly selected path requires a passing selected-rail matrix before use. Dated measurements are in
  docs/VALIDATION.md. RDMABuffer requires a CPU tensor (host-staged); GB10 has
  GDR off, so no GPU-memory path is lost. ComfyUI packed `NestedTensor`
  results never take RDMA. Every direct modality is detached, made contiguous,
  moved to CPU, and validated; the wrapper then rides actor messaging and
  never owns an RDMA keepalive. SamplerCustom validates the exact packed x0
  width before rebuilding the original ordered modality shapes. The driver
  rejects a denoised output that is missing, non-finite or aliased, that has
  another dtype, row count or number of modalities than the samples, or another
  size than that of the other data-parallel ranks. Its height, width and frame
  count may differ from those of the samples, as in ComfyUI: LCM Upscale enlarges
  the latent after the last step's x0. Pipeline and Fleet concatenate packed
  batches one modality at a time. A finite one-value sigma vector is the only
  zero-step custom schedule that reaches a Worker. The driver answers a schedule
  without one sigma, which a denoise of 0 or a split past the end makes
  (`nodes/empty_schedule.py`): both outputs of Sampler Custom hold the latent, as
  in ComfyUI, and nothing is loaded or checked for it.
  At 0.0 it returns the latent as it came. At any other value it goes through
  ComfyUI's own guider, which lays the noise of that sigma on the latent and
  takes no step, so the first stage of a split schedule hands on what it does
  on one GPU; where ComfyUI divides by zero there (a single 1.0 on a flow
  model), every rank refuses class P. Malformed schedules fail before sampling.
  Packed latents remain non-DP.
  Production descriptor ownership is a fail-closed token transaction. Before
  publication, the actor's process registry owns every registration and its CPU
  backing under `(setup_generation, random 128-bit token)`. Live entries are
  capped at pipeline depth; a full registry uses actor messaging, never eviction
  of an unACKed owner. Construction intent and every later handoff are
  prepublished. A constructor outcome that cannot be proved poisons production
  RDMA in that actor and requires an Attached mesh reset rather than a silent
  message retry.

  Before any read the driver checks the descriptor: every part names an
  integer `offset` and `nbytes`, the parts tile the tensor in order with no gap
  or overlap, and each part's buffer reports exactly its `nbytes`
  (`transfer_utils.validate_rdma_descriptor`). A descriptor that fails reads
  nothing and settles its buffers as any refusal before a read does.

  The driver publishes a generation read lease before handing an on-loop job to
  its bounded scratch thread. If process-root publication is interrupted before
  any token, preparation, or runner start, the driver proves those absences and
  removes that exact root. An incomplete or failed native read performs zero
  native drops and retains the destination and every part because the operation
  may still be live, and any failed native read latches later setups to messaging
  until the driver restarts ([TROUBLESHOOTING #115](TROUBLESHOOTING.md#115-a-render-fails-with-nativereturnlatchederror-and-later-renders-return-by-messaging)). After a completed read, cleanup attempts each local drop
  exactly once. The same cleanup is safe when an off-loop scratch contender has
  proved that the native operation never started. A failed or ambiguous drop is
  never retried and sends zero ACK; only its local handle and any memory it may
  still touch stay process-owned. A confirmed local drop releases the driver's
  registration, not the worker's registry backing.

  Shutdown can hold the mesh lock while it waits for a helper thread.
  A lost live token, including one published again, still retires its own
  key. Once the key is gone, its finalizer skips the lock if another reader
  remains, a caller owns delivery or cleanup is complete. It can still
  recover an interrupted retirement or undelivered callbacks.

  One caller owns delivery and runs supervision and callbacks outside
  the mesh lock. A collector claiming unfinished work reserves it before
  taking the lock and checks again that work remains. A callback registered
  during delivery joins that caller's work. The caller checks for additions
  under the lock before clearing the pending delivery. If delivery exhausts
  its retries, the full callback list remains pending for recovery. A
  competing release or abandonment that still sees a pending delivery
  raises so its caller can retry the close.

  A read token can disappear on a helper while the caller waiting for
  that helper holds the mesh lock. Setup, worker policy changes, shutdown,
  recycle and the launch of supervision cleanup accept this work before
  starting helpers. A timed lifecycle wait only accepts work after it
  acquires the lock. Nested transitions leave recovery to the last caller
  out, after it releases the lock. The lease also accepts work during
  read and sample retirement so collection cannot take over a handoff
  between publication and delivery. A registration during an interrupted
  retirement joins the plan's callback list.

  A pending retirement rejects new reads. While holding the mesh lock
  each attempt checks whether its lease and abandonment counts changed,
  even if the store raised. Recovery applies only outstanding changes to
  the current counts. The last lease takes the deferred error, leaving a
  newer error in place. Recovery retries an interrupted handoff once.
  Further failures can leave cleanup pending for a later close. This
  covers the helper waits above and assumes the lock can be released
  and the effects of each interrupted store can be checked.

  A cancellation addresses one render ID. Before sending, the driver
  identifies the exact request and records the start time of this
  attempt. Only a successful return from dispatch or the requested
  reply wait counts. A delayed return cannot mark a different request
  or a later attempt. A progress monitor can cancel a queued request
  before submission. Its identity becomes live only when that request
  registers its lease. Retirement removes that identity independently
  of other samples on the same setup.

  Reset checks that every live sample lease belongs to a distinct
  identified request with a recent cancellation. This includes sends
  from cleanup. The oldest qualifying send limits the wait to 15 seconds
  and the refusal message to 120 seconds. Repeated cancellation cannot
  extend one Reset's wait beyond 15 seconds. A busy lock, duplicate ID
  or missing evidence skips the advice. Reset still checks active work
  under the mesh lock. The driver observes sends and lease ownership.
  Neither proves that a Worker has stopped.

  If both prebuilt scratch threads fail to start before either claim is applied
  while the caller is on an active event loop, there is no safe off-loop
  contender. The caller performs zero native reads, drops, or ACKs; the bounded
  `PENDING` job, generation lease token, descriptor parts, and worker backing
  remain process-rooted. Lifecycle and recycle refuse that handle, and the
  driver process must restart.

  Only after all local drops and read-authority exit are confirmed does the
  driver broadcast the generation/token ACK. It requires exactly the configured
  world-size responses, exactly one `released` or `already_released` owner, and
  `unknown` from every other worker; rank values are not identity. Response loss
  retries only this idempotent ACK, never a native drop. A validated ACK is the
  only in-process event that retires the worker registry backing. Zero owners,
  multiple owners, malformed/partial responses, or an unconfirmed ACK outcome
  fail collection and abandon/block the setup generation. Multi-DP collection
  still drains every unique leader token before raising the strongest failure:
  an operational cancellation outranks ordinary failures, with the first error
  retained within the same class. Production recycles by itself in two cases. A
  submit whose only obstruction is an abandoned lease resets the attached mesh
  once, with no active sample and no pending RDMA read
  (`nodes/abandoned_heal.py`, docs/TROUBLESHOOTING.md #87); so do a Fleet queue
  and the nodes that set the fleet up before any render. And a load does so
  when a model loaded earlier is in its way and the user has ticked Always
  clear and retry or set `DGXM_ALLOW_CLEAR_RETRY` (section 5.9, "A model in the
  way offers a clear"). Otherwise, after work retirement the client/operator
  must explicitly recycle the ProcMesh.
- **Cross-render pipelining**: the `KSampler Pipeline` node
  and Init `pipeline_depth` overlap render N+1's control plane (conds transfer,
  dispatch and latent return) with render N's compute, through an eager-submit
  and deferred-collect split (`submit_sample`/`collect_sample`). It is opt-in;
  depth 1 is off, and the RDMA owner registry cap above follows the depth. The
  gain is queue-only and shared-model-only and scales with the control-plane
  fraction: negligible for compute-bound image renders, material for video,
  large latents or many fast renders. The actor lock keeps compute serial, so
  every latent stays byte-identical. Each push waits until fewer than
  `pipeline_depth` renders are in flight before it prices its render: a render
  in flight bars the price from unloading the driver's models and trimming the
  Workers' caches, so depth 1 prices each seed as a single render, and depth 2
  or more can refuse one that renders alone. From the second push on the price
  joins the pipeline's own render session, which holds the mesh, since the trim
  has to claim it. The first push prices outside it, so a changed cluster config
  can still replace the fleet.
- The VAE and text encoder stay on the driver as stock ComfyUI nodes, so
  CONDITIONING and LATENT objects flow through the graph as usual and the node
  ecosystem keeps working. A dense tensor of either reaches the Workers in the
  memory order it has on the driver (`transfer_utils.pack_conditioning` and
  `pack_latent`): torch picks a convolution's kernel by that order, two kernels
  can round differently, and one GPU reads an upscaled or permuted reference
  latent in its own order. Results come back in plain order. No render on
  hardware has compared such a reference yet. Worker-side text encoding is a later
  headless-pipeline option, not the node path. Worker-assisted VAE decode,
  below, keeps the stock decode nodes on the driver too: only the units of
  their own decode loop travel.

**Worker-assisted VAE decode.** With `[worker_args] worker_vae_decode =
"auto"` (absent means off, the default), ComfyUI's VAE Decode (Tiled) node, and
on MiniMax H3 plain VAE Decode too, splits a video decode over the Workers
wherever the family allows ([MODELS.md](MODELS.md#worker-assisted-vae-decode)).
The Init node arms
it for the mesh it attaches (`vae_decode_route.py`). Ten rules hold it:

- **The reference is ComfyUI's one-host tiled decode.** The split tests
  compare the output bytes with that reference. Tiled and untiled decodes differ, so
  the untiled VAE Decode of a family that tiles through `tiled_scale_multidim`
  never splits; MiniMax H3's VAE tiles itself, so both nodes split there.
- **ComfyUI's loop runs once, on the driver, with only its per-unit decode
  swapped.** The split reimplements no ComfyUI code. The plan of
  `tiled_scale_multidim` comes from running the stock function on meta
  tensors, and MiniMax H3's temporal chunks from the model's own chunk helper
  (`vae_decode_plan.py`). A Worker's unit is used only for the exact input the
  stock loop asks for, checked by view geometry or `torch.equal`, and only when
  it matches the first unit the driver decoded in dtype and channel count.
  Every other unit, and every unit after a mismatch, is decoded on the driver
  by the stock function.
- **A split should not make a decode slower.** The checks before a split and the
  first call to a Worker take about the same time for a short clip as for a long
  one, so one Spark finishes a small decode as fast. Each decoder has a least
  size, in megapixels of all frames together
  (`vae_decode_families.LEAST_MEGAPIXELS`), and a smaller decode is not split.
  The sizes are worked out from decodes timed on the pair
  ([VALIDATION](VALIDATION.md#least-size-of-a-split-decode-2026-12-27)). They
  count in the checks of the first split decode of a session, which are the
  longest. The driver knows the size of a decode from the shape of the latent,
  so a smaller one costs no check. LTX 2.3's VAE and LTX 2.5's convolutional VAE
  were slower split at each size that was measured, so they are not split.
- **The driver decodes its own share.** It takes units from the front of the
  loop as the loop reaches them; ranks on other GPUs claim units from the back
  (`vae_decode_schedule.py`). A rank that shares the driver's GPU takes none.
  A rank's reply waits on the driver until the loop reaches it, so a rank
  claims only within a window ahead of the loop and within a reply budget
  (`vae_decode_remote.REPLY_BUDGET_BYTES`, 2 GiB): each claim reserves the
  bytes of the reply the stock function would return, and the reservation ends
  when the loop takes the reply or the unit fails. While the next unit would
  not fit, the rank waits, and it resumes as the loop drains replies. A
  unit's input is built when a rank claims the unit, by that rank's pump, and
  is not kept: the driver builds none for a unit it decodes itself, except the first
  one's, once, for the size of the test piece (`vae_decode_piece.py`), at most
  two exist for a rank, and an input that cannot be built retires that rank
  like any failed send. A pump does no device work, so a latent that lives on
  a device (MiniMax H3's, which the model holds on the decode device) is
  copied to host memory once by the decode thread before the pumps start, and
  its units are cut from that copy (`vae_decode_plan.py`).
- **A Worker's decode must be the driver's decode.** The Worker loads the same
  file (same name, same artifact signature) with the driver's VAE dtype, casts
  to the driver's output dtype, and decodes under the driver's attention
  functions and torch backend flags, putting its own back after. The flags
  include torch's deterministic mode, which ComfyUI's `--deterministic` turns
  on and which torch hands to each convolution, whether cuDNN is used at all,
  which of torch's attention kernels may run and in which order, which library
  multiplies matrices, which kernel a depthwise convolution takes, and torch's
  default dtype (`vae_decode_flags.py`). ComfyUI sets that order itself for
  large inputs only, and the kernels round differently. The variable
  `TORCH_BLAS_PREFER_CUBLASLT` picks the matrix library on one machine; the
  driver's choice travels all the same. A setting that torch only reports, such
  as whether a FlashAttention 3 kernel is registered in this process, cannot be
  put there by a Worker, and a difference is a decline. The start option itself is compared below, so a driver started with
  `--deterministic` decodes alone, since no Worker has that option, and the
  reason names it. A different
  ComfyUI commit, torch or CUDA build, comfy-kitchen or einops release, VAE class,
  GPU, NVIDIA driver version, cuDNN or cuBLAS library is a decline. The GPU
  counts with its memory up to 24 GiB, by which LTX's decoder sizes its steps.
  cuBLAS is a package of its own. Another release can be installed over it, or
  an installed CUDA can supply it, so one torch release can run with two of
  them. The compare takes the version and the size of
  the files that the process loaded for torch's own CUDA release, with the
  release of nvrtc, which compiles some of its kernels. So is another set
  of GPU kernels that torch replaced at its import by ones built with a Python
  package. It does that with triton, and for some releases with NVIDIA's CUTLASS
  package, which builds torch's RMS norm that MiniMax H3's decoder and LTX's
  diffusion decoder call. So is one of the variables that change how torch,
  NVIDIA's libraries or oneDNN compute, such as `NVIDIA_TF32_OVERRIDE`, when it
  is set on the driver alone; the log line names it. Variables that only state
  a release or name a folder do not count. Another workspace size of cuBLASLt
  is a decline too, since cuBLASLt takes no algorithm that needs more. torch can
  set it; the Worker compares the size and never sets it. Code in a process can change the
  replaced kernels, these variables and that size after the VAE is loaded, so a
  Worker reads them at every unit. A Worker starts without these variables, `CUBLAS_WORKSPACE_CONFIG` aside
  (`cli/worker_process_env.py`), and it cannot take them over,
  since a library reads them when it likes. So are other enabled comfy-kitchen backends or another order of
  them, since the first one that takes a call computes it, and an attention
  kernel the Worker cannot run (`vae_decode_env.py`). comfy-kitchen's order can
  change after the VAE is loaded, also for one thread alone
  (`comfy_kitchen.use_backend`), so a Worker reads it again at every unit, in
  the thread that decodes. A Worker records the revision after importing
  `comfy.model_management`. The driver records it when ComfyUI loads this
  package. Both identify the checkout from loaded package and module paths,
  including a namespace package without an initializer. Only one consistent
  source tree with a readable Git revision qualifies. Each process keeps
  its first reading even if that reading failed. The driver and Worker
  compare the first twelve hexadecimal digits of a validated full object ID.
  This label cannot prove that the working files match the commit or that
  later imports came from the same revision. The code checks below still
  apply. A driver VAE whose compute dtype ComfyUI's VAE
  Compute Dtype node set stays on the driver: that node keeps the weights the
  loader built, and a Worker builds its VAE in one dtype
  (`vae_decode_remote.vae_source`). So does a VAE with quantized layers, which
  Load VAE builds to compute in a dtype of its own and a Worker would build in
  the VAE dtype (`vae_decode_families.classify`), and every decode on a driver
  whose ComfyUI decodes the VAE on the CPU, since a Worker decodes on its GPU
  (`vae_decode_route._open`). So does a MiniMax H3 VAE object on which another
  extension replaced `decode_temporal`, `_adaptive_decode` or
  `_finalize_pixels`: the split stands in for those methods on the object and
  calls the class's own, so it would decode past the replacement, and no
  Worker holds it. A child module set under one of those names counts too:
  Python still calls the class's method, but torch would refuse the split's own
  stand-in there. What the split puts on a VAE object it takes off again, and
  it puts back what the object held. The Worker resolves the file by the name Load VAE
  lists, not by where a symlink under the vae folder points.
- **A Worker's decode must run the driver's code.** A Worker decodes with the
  code its own process holds, so a change another extension made to the VAE's
  code on the driver alone would put two decoders into one image. Both sides
  take a census of that code with the same function
  (`vae_decode_census.census`): for the VAE object and every module under its
  `first_stage_model`, the class's qualified name and, for each class in its
  MRO outside torch and the builtins, each function the class defines with a
  digest of its code (no file name, no line number), and each function those
  objects hold as an attribute of their own. A unit's code reaches further
  than those classes, so every name the decoder model's code reads as a
  global, and every attribute read straight off a module it names, is
  followed to what it is bound to, within the top package of the decoder's
  classes (`comfy` for ComfyUI's VAEs): code there gets an entry with its
  digest. For each helper reached within that package, the census reads
  values from the helper's own namespace. If two functions see conflicting
  bindings under one name, the unit stays local. When a global or a table
  refers to a class in that package, the census compares the order of its
  bases, its methods and its settings. The census records the full method
  resolution order of the VAE and each registered module. Reversing two
  parents can change which multiplier or method a decoder uses even when
  both parents are unchanged. An ambiguous order keeps the decode local.
  Registered modules also contribute settings from their own classes and
  inherited classes outside torch and the builtins. A method can read a
  multiplier from a dictionary on its class without naming that class
  in a global. The census checks
  that dictionary even when the method reads it through `self`,
  `type(self)` or `__class__`. An unreadable setting or two different
  definitions with the same qualified name keep the decode local. An ordinary
  bound method must also agree on the other methods of its receiver. A class
  captured by a function keeps the decode local unless it is the enclosing
  class, an explicitly supported builtin or Tensor reference, or a stock
  constructor default whose class the census checks separately. A function on
  the VAE object may also hold that same VAE, as ComfyUI's memory estimate
  for MiniMax H3 does. The census
  trusts specific standard library and installed dependency classes only at
  their actual loaded bindings. The census also catches
  a change on one host to `torch_cat_if_needed`, a helper the Wan VAE
  imports and calls by name. The VAE object's own class (`comfy.sd.VAE`)
  contributes code and base order. A unit never runs its methods, so
  the census skips their global reads, including a patcher class that
  DynamicVRAM rebinds on the driver. The driver takes its baseline census and
  environment in `vae_decode_route._open` before the plan is read (so a decode
  that then stays here for one tile or one chunk has paid that baseline), and
  revalidates the stock review, live census (including any bounded buffer reads)
  and live environment before planning and again after weighing and replay
  preparation, immediately before starting Worker pumps; MiniMax H3 also runs
  that review before installing its temporal shadow. The driver takes the same
  review once more before it returns an image that holds a Worker's unit. After
  a change it decodes every unit again itself. The weight digest is not taken
  again, so a weight whose values change during a decode, or in a Worker after
  its load, is not seen. The loaded ComfyUI checkout revision is captured separately once per process at startup
  (`vae_decode_env.py`). The driver sends the verified census with every unit
  and counts a reply only when it echoes the same census; the weight digest
  below comes later. A Worker takes its own at every unit and declines when an
  entry differs, naming the entries. Three changes
  cannot be the same on a Worker, which builds its VAE from the file, and
  keep the decode on the driver before any rank is asked: an attribute an
  object holds in front of a function or a method its class defines, a
  forward hook or pre-hook on any of the modules or one set for every module,
  and an object patch on the VAE's patcher. So does code the census cannot
  read. The census also compares plain decoder settings, including nested
  dictionaries, lists and tuples, and follows named tables of functions
  and values within depth and size limits. A directly referenced torch
  function can change the census even when its name stays the same.

  The census reads the instructions that Python compiled the code to, and
  each minor version of Python compiles to other ones. So a decode splits on
  Python 3.11, 3.12, 3.13 and 3.14 only: `vae_decode_pythons.PROVEN` lists the versions on
  which every case of this check is proven. The driver asks that list before it
  looks for a mesh, and a Worker before it loads the VAE. On any other
  version, one newer than this release included, the decode stays on the
  driver. A Worker whose minor version is not the driver's declines too.

  A decode may read the decoder's buffers and weights and may neither change
  nor keep them, or the next unit would find others than on the driver. The
  census follows them through the instructions (`vae_decode_buffers.py`), and
  the list of what it can follow is closed (`vae_decode_instructions.py`): an
  instruction, an argument of one that does many things, or a kind of constant
  that the list does not name keeps the decode on the driver, and the reason
  names it. On Python 3.11 a comprehension is a function of its own; the
  census follows it where it stands (`vae_decode_comprehension.py`), so it
  finds there what it finds on 3.12. What can carry a buffer out of sight
  counts as that buffer: a key or a slice made of it, and any exception that a
  handler of the decoder catches, since an exception holds the values it was
  raised with. A method of the decoder's own classes that Python runs without
  its name in the code is given what the instruction is given
  (`vae_decode_operators.py`), also where the code calls it by its name: for an
  operator, a subscript, a loop, an unpacking, a star, a list, set or dict
  display, a property, `__getattr__`, and for a function or class of Python's
  own library that is given the value, such as `list`, `abs` or `divmod`. Many ways lead to a method that
  writes an object as a text, so any call that is given a buffer counts as one
  that runs such a method. A decoder that makes a class while it runs, with a
  `class` statement or a direct call of `type` that lists its arguments, keeps
  the decode on the driver: the census cannot read its methods before. A
  library's write is known by what the call is named or given: torch's
  trailing underscore, also in the code of a Python function of torch, an
  `inplace` or `out` by name or by position, any call of NumPy, whose arrays
  share the memory of the tensor they come from, and an ordinary method of the
  decoder or a function of its module that writes and is handed over beside a
  buffer. A decoder that moves or
  converts itself, as `self.to(...)` does, is refused too, and so is one that
  calls `eval`, `train`, `to_empty` or `share_memory`, which only a module
  has. `half`, `to` and the like give a new tensor when a tensor is asked. So
  the census minds them on the module itself, through `super()`, on a child
  that the code also calls, and wherever the result is dropped, which would do
  nothing to a tensor; `apply` counts there too.
  `tests/test_vae_decode_small_decoders.py` holds a few lines of Python for
  each of these cases, runs each, and compares what the run changed with what
  the census said.

  By design the census does not see six kinds of write. A function of a
  library that has none of these marks is taken to read only, unless it is
  one of the few of torch that are known to write. A static method, a class
  method or a child module of the decoder is not followed when it is handed
  to a library beside a buffer. Nor is a function that writes and that the
  decoder keeps in another object and calls there. A child module that is
  converted and kept, as in `block = block.half()`, is taken for a tensor. A
  class that is made by a call of the type of another class, by `type` with
  unpacked arguments or through another function, or by
  `dataclasses.make_dataclass`, is read by the names of its methods, and a
  lambda has none. And a write from outside the decoder's code, by another
  thread or process, leaves no trace in it. No decoder that splits does any
  of these in ComfyUI 0.45.0 to 0.50.0. Driver and Worker compare the decoder
  before and after they decode, below, and so find such a write, but for the
  kinds named there.

  A function from outside ComfyUI, torch and the few libraries the census
  trusts is never compared: it keeps the decode on the driver
  (`vae_decode_outside.refuse`). A custom node can put one over a layer's
  `forward`, a helper or a child module on both hosts alike, and its code
  then matches while a setting of its own module differs. Comparing such
  settings cannot be complete, because the function can also read the
  environment, a file or a clock. The rule covers every function the census
  can reach from the decoder, whether or not this decode would run it.

  The census trusts the installed torch, einops and comfy-kitchen and
  records no entry for what their own code calls, so it checks that this
  code is still theirs (`vae_decode_outside.check_library`). That covers
  the methods of `torch.Tensor` and of the torch classes the decoder's
  layers inherit from, and every library name that the decoder, those
  methods or a function of `torch.nn` or einops reads. A Python function
  passes only when its code is in its module's own file and every function
  it holds passes too, because one of torch's decorators around a custom
  function looks like torch's own. A compiled function must belong to one
  of the libraries or to Python. Any other callable object or descriptor
  ends the split. einops and comfy-kitchen reach their implementation through
  a table and not by name, so einops' torch backend and each enabled backend's
  version of a comfy-kitchen function that the decoder calls are checked as
  well, also where the decoder reaches it through ComfyUI's own module, as
  MiniMax H3 does (`comfy.quant_ops.ck`). A backend that is switched off
  answers no call and is not checked. ComfyUI switches the triton one off on a
  CUDA host unless `--enable-triton-backend` is given. A
  kernel that an extension registers for one of torch's own operators, through
  `torch.library` or from compiled code, is not detected. Two things are excused: a helper a library adds to a
  torch class under a name that neither the class nor a base of it defines
  and no decoder or torch code uses, and `reset_parameters`, which torch runs only while it
  builds a layer.
  Three more things can change what torch's calls compute without replacing
  any code, so they also end the split
  (`vae_decode_outside.check_overrides`): an active torch function or
  dispatch mode, which includes `torch.set_default_device`, an active
  `torch.autocast`, which belongs to one thread of one process, and a weight
  whose class is neither `torch.nn.Parameter` nor `torch.Tensor`.
  `torch.backends.cudnn.benchmark`, which `--fast autotune` turns on, ends it
  too: with it each process picks its convolution kernels by its own timing.
  `torch.cuda.tunable` does the same for matrix products and ends it as well.

  ComfyUI's code is compared, not trusted, so a function counts as ComfyUI's
  only when it is in the file of its module in the loaded ComfyUI folder
  (`vae_decode_outside.check_comfys_own`). A custom node can name its module
  `comfy.something` or run code in the namespace of one of ComfyUI's modules.
  For a function behind `functools.lru_cache` the census follows the function
  that the cache calls, since its `__wrapped__` is a label anybody can set.

  DGX Monarch's own replacements are looked through to the function they
  stand in front of.
  A custom node that leaves the decoder, its helpers and those library
  functions alone changes nothing here. The same rule holds for the
  attention function a decoder calls
  (`vae_decode_attention.check_attention`): ComfyUI's and this package's are
  compared as described below, and any other keeps the decode on the driver.
  That includes a ComfyUI function that calls an installed attention package,
  as its SageAttention, FlashAttention and xformers paths do. Comparing the
  package's files would not be enough. ComfyUI's SageAttention and
  FlashAttention functions catch every error of the package, running out of
  memory included, and then compute that call with torch's attention, with
  one log line. Two hosts with equal files can so use different attention in
  one image. Equal files are rare as well, since the package is often compiled
  on each host: three installs of SageAttention 2.2.0 that were compared had
  equal Python files and different libraries. Code that reads
  `__slots__`, `__firstlineno__` or `__static_attributes__` also keeps the
  decode local, since those follow the layout of a source file and are not
  compared.

  The census and the attention check walk the same registered module
  graph. Each module has one position in the walk. Every registered
  child name contributes its target in registration order, including
  repeated targets and explicit empty entries. Cycles, unknown traversal
  overrides and graphs exceeding the bounds stay local. Shared lists
  and dictionaries in decoder settings retain their reference relationships.
  The comparison includes scalar bit patterns and mapping insertion order.

  The file weight check cannot see nonpersistent buffers. The census
  checks them separately on each request, including names, owners, order,
  aliases, dtype, shape, strides and logical bytes. Each of at most 256
  registrations can hold up to 64 KiB, with 2 MiB total. An expanded view
  counts at its logical size and with the strides of its copy, since placing
  the VAE on a GPU makes that copy, on the driver only after its census. Only
  ordinary strided CPU and CUDA tensors
  with no active dispatch override are eligible. Unsupported or unreadable
  buffers keep a decode local. The comparison can require a device copy.

  Splitting calls among ranks can change the answer from a callback or
  decoder helper that counts earlier calls, even when each process starts
  with identical state. The checks reject changes to closed-over
  variables, unverified global rebinds, shared attribute mutations on
  classes or global objects, bare non-library module aliases and local
  imports, mutating or non-library bound builtin methods and method
  wrappers, unverified class descriptors, and uncertain or in-place uses
  of mutable inputs, global tables, or class containers across attention
  callbacks, decoder helpers, constructors (including rebound `self`),
  captured bound-method siblings, and cross-package helper reads.
  Unverified external objects (including callable enum members or
  objects whose `__call__` touches `self`) and non-canonical external
  classes also stay local. The checks allow direct reads of values
  selected by literal indices, reads of one item of a list that holds only
  plain values, pure builtin `sum` reductions over integer
  sets, non-escaping read-only checks on empty class lists, reviewed
  stock uses of invocation-local inputs, and verified stock
  infrastructure helpers and module constructors
  (`vae_decode_declarations.py`). MiniMax H3 checks also verify live
  stock definitions for all seven functions of its class that get a unit's
  latent or pixels, at both the driver and Worker boundaries:
  `decode_temporal`, `_adaptive_decode`, `_decode_pixels`, `tiled_decode`,
  `_decode_tile_row`, `blend` and `_finalize_pixels`.

  A decoder can also count units through an option on a child module.
  The census checks stores and deletes against instance settings and
  checks how each mutable setting is used, including in helpers. LTX
  keeps intermediate values in per-thread dictionaries until its
  encoder or decoder clears them in a finally block. These maps must
  start empty and private to a block. Only the reviewed implementations
  with the corresponding cleanup can use them. The checks also
  distinguish stock initializer definitions from references to them
  during a unit. Unrecognized uses can keep the decode on the driver.

  A cast wrapper can change a weight or bias without changing the bytes
  that the weight digest reads. A pending wrapper on the patcher or a
  transform on a layer therefore keeps the decode on the driver, even if
  both processes appear to have installed the same wrapper. Stock empty
  transform lists and unset low-memory callbacks are eligible.

  ComfyUI has two loaders, and the driver may use either
  (`vae_decode_loader.py`). The classic one puts each weight on the device
  before the decode, and a Worker always places its VAE that way. The dynamic
  one, the default on CUDA, keeps the file's weights in host memory and hands
  each layer its weight as the layer runs. ComfyUI's layers then call the
  same torch operation in both cases, so the decodes agree when the layer
  gets the same bytes in the same dtype. The driver therefore takes its
  weight digest from the tensors ComfyUI's own cast hands to each layer,
  after the loader prepared the model. A copy on the device that no longer
  matches the file changes that digest, and the Worker then refuses the
  unit. The checks accept the dynamic loader's records only for ComfyUI's
  own `ModelPatcherDynamic`, with nothing to patch, no writable model, no
  transfer in flight, every record pointing at that model's own address
  range, and every weight in the VAE's dtype. Anything else keeps the decode
  on the driver, and a Worker never accepts them for itself. The CPU tests
  run each family's decoder under both loaders and compare every torch
  operation with the bytes, shapes and strides it receives. They cannot show
  that a GPU picks the same kernel for a weight inside the loader's address
  range, nor that its pages keep their bytes under memory pressure.

  The two processes also hold settings that the other one lacks
  (`vae_decode_process.py`). ComfyUI's start turns DynamicVRAM and the
  asynchronous allocator on in the driver only. While a prompt runs, its
  executor sets how much host memory to keep free and a callback that drops
  cached node outputs for it. Earlier nodes leave streams, cast buffers and
  pinned memory behind, and on unified memory a Worker runs without streams.
  The start options `--high-ram` and `--force-non-blocking` say how much memory
  to pin and how to copy.
  These values steer how layers are built, where their weights wait and which
  stream copies them, never what a layer computes. The census leaves each one
  out for the reviewed ComfyUI functions that read it and for no other
  reader, and only while it has a type ComfyUI gives it. The callback must be
  `ram_release` of ComfyUI's own output cache, and it and every function it
  calls must be what ComfyUI's files define. A cast in flight is still
  compared. With DynamicVRAM on, ComfyUI also builds a `Linear` without
  weights and fills it from the file, which leaves a plain `bias = None` and
  the file's order where torch registers both parameters. The census reads
  such a layer as torch's constructor leaves it (`vae_decode_instance.py`).
  For every family a test runs whole split decodes inside a prompt of
  ComfyUI's own executor, from ComfyUI's Load VAE node, at each VAE dtype flag
  and with DynamicVRAM on and off. Its small file has the dtype of the
  published one and lacks the entries that one lacks. The Worker decodes in a
  second process that the pack's own start sets up.

  The comparison leaves out the loader's placement counters and patch
  identifiers. Specific memory accounting functions can read local cgroup
  paths and the resident model list. Cancellation checks can use a local
  lock. Only the installed functions named in `vae_decode_census.py`
  can use these exceptions. The census checks each reference to the memory
  helpers separately, including references to a function already seen.
  A registered operation that uses a directory count or capacity directly
  as a numerical input stays local. Stock users can still size a chunk,
  attention work or a staging buffer from available memory.
  The census checks the function and its globals
  against the loaded module. It checks the source declaration against a
  reviewed digest, compiles those bounded bytes without executing them and
  compares the resulting code to the live function. Other globals still
  count. New or unreadable source loses the exception, so the value must
  compare normally or the decoder stays local.
  Memory pressure may still change which kernel
  runs on a GPU. The CPU checks cannot establish that those outputs match.
  One such change is known and closed: where ComfyUI's attention runs out of
  memory it goes on with a formula in smaller steps, which rounds differently.
  On a Worker that error ends the unit instead, and the driver decodes it
  (`actor/vae_decode.py`). The driver's own units go on with the sliced form
  (`slice_attention`), as ComfyUI does on one machine. The Worker sees the
  error through ComfyUI's `comfy.model_management.raise_non_oom`. A Worker
  without that function declines every unit, and the log names the function.
  Each reviewed `VAE.decode` calls it too, so under a ComfyUI without it every
  decode runs on the driver.

  A second such change is closed on a Worker only. Where memory runs out inside
  a cuDNN convolution, torch raises no error. It takes the next plan for that
  shape, which may round differently, and keeps it for the life of the process.
  A Worker reads torch's own count of out-of-memory errors (`num_ooms`) before
  and after each unit. If it rose by more than the one error that ended the
  unit, the rank declines that unit and every later one until the Workers
  restart. Its `status()` gives the count after its last unit.

  A third is closed for MiniMax H3. ComfyUI decodes the tiles of a row in
  groups of up to four, and in smaller ones when it reads less than 512 MiB
  free on that machine at that moment. In fp16 the result can depend on the
  size of the group. On one GPU, one tile at a time against groups of four and
  three changed 56,470,835 of a chunk's 86,704,128 values, by about 0.019 at
  most. The same groups twice gave equal bytes. In bf16 the same comparison
  found no difference. Other sizes were not compared.

  A split takes memory on the driver that a decode alone does not take at the
  same moment. The whole picture is written once before the first chunk, up to
  2 GiB of decoded chunks wait for their turn, and the test piece loads the
  weights early. That could make the driver's own groups smaller than they are
  without a split. So the driver first reads its free memory as ComfyUI does,
  on the decode's own thread, before the split takes anything
  (`vae_decode_h3_tiles.py`). It splits only if that covers all of this at
  once: the weights that are not loaded yet, one call of the decoder at
  ComfyUI's own price, the picture, the chunks that may wait, and 1 GiB more
  for each latent of the batch. With less free the driver decodes alone, and
  the log gives both amounts. With enough free it keeps ComfyUI's largest
  groups from the first chunk to the last, as it would alone.

  While ComfyUI's loop runs in a split, the split also stands in for
  `_finalize_pixels` on the object (`vae_decode_h3_tiles.joined_in_host_memory`).
  It calls ComfyUI's own and gives the loop the finished part in host memory,
  through one buffer that serves all parts. The loop's own copy from the GPU
  goes into frames that are not one piece of memory, so torch takes it through
  a host buffer of its own, which is slow on a Spark (`vae_decode_host_memory.py`).
  For 124 frames at 1344x768 the copies took 13.7 s, before the driver's launch
  set `MIMALLOC_PURGE_DECOMMITS=0` (section 5.9), and they take 0.06 s this
  way, with the same bytes. A picture that is not fp32, as with
  `--fp16-intermediates`, or not in host memory keeps the loop's own copy. The
  stand-in is gone before the driver checks its code after the decode. The
  buffer takes 201 MiB at 1344x768. The price of a call covers it together with
  the canvas.

  On a Spark, where the GPU shares the host's memory, this is about 9.5 GiB for
  124 frames and 13.1 GiB for 362 frames at 1344x768 in fp16, and 5.0 and 8.6
  GiB once a decode has loaded the weights. The encoder's 0.3 GiB count each
  time, although no decode loads them, because ComfyUI does not say which
  weights are loaded. A Spark's driver keeps another 7.6 GiB back. The picture
  and the waiting chunks lie in host memory, which the memory that torch keeps
  idle on the GPU cannot serve. So they must fit into what is free without it.

  On a GPU with memory of its own the waiting chunks do not count, and the
  picture counts only where ComfyUI's loop still has to make it on the GPU: in
  VAE Decode (Tiled) with `--gpu-only`. This has not been tested on hardware.

  The driver takes the sizes of its groups at that same moment, from ComfyUI's
  own loop, run over tiles without content. So ComfyUI's limits are not
  repeated here. ComfyUI reads the free memory again for each row of tiles.
  From the second row on it holds the chunk's canvas and the strip that two
  rows share, about 186 MiB at 1344x768 in fp16. For these rows the driver
  takes their bytes off its reading, and it allocates nothing for them.

  The request for each chunk carries the sizes, and the request for the test
  piece, which is smaller, carries its own. The Worker counts the tiles in each
  call of its real decode. At the first size that differs it declines the
  chunk, also when its memory ran short after the first row. That Worker gets
  no more chunks of this decode, and the driver and the other Workers go on.
  The chunks that it delivered before stay in the picture: they were decoded in
  the driver's sizes.

  Another program can take the driver's memory in the middle of a decode. So
  the driver works its groups out again before each chunk. If they differ from
  the ones it sent, the split ends there, and the driver decodes this chunk and
  all later ones by itself, in the groups that ComfyUI then takes. That is also
  so when the memory is enough for the first row of a chunk and not for the
  next. Only chunks from before that point come from a Worker.

  For this count the driver takes another 256 MiB off every reading. torch can
  hand out larger blocks than it was asked for, and with the allocator
  `backend:cudaMallocAsync` a block that was just freed can still count as
  used. So a split ends with less than about 1 GiB free (954 MiB at 1344x768 in
  fp16), although ComfyUI may still take its largest groups there. That costs
  time and never changes the picture. The sizes that go out with the chunks are
  counted without this margin. They are the same with it, because a split
  starts only with 1 GiB and the price of a call free for each latent beside
  the rest. The first is more than the largest groups and the margin need, and
  the second more than the canvas.

  ComfyUI alone changes its groups in the middle of a decode in the same way. A
  split holds the whole picture from the start, so with the same loss of memory
  it can reach that point some chunks earlier than ComfyUI alone.

  If ComfyUI was started with `--use-split-cross-attention` or
  `--use-quad-cross-attention`, its attention picks its steps from free memory
  before any error, and two machines can have different amounts free. DGX
  Monarch then splits no decode, also not of the LTX decoders, which do not
  use that attention: one option has one effect. The route reads the option
  before it looks for the mesh or the VAE's file, and the log names it
  (`vae_decode_flags.py`). It goes by the option and not by the function in
  use, because ComfyUI on a CPU takes two of the three such functions
  without an option.
  One GPU alone still rounds differently with less free memory under these
  options, and nothing here sees that.

  Three gaps stay open, and the decode goes on being split in each. The
  allocator `backend:cudaMallocAsync` counts no such errors, so a Worker that
  runs with it sees nothing, and its `status()` says `not counted`. By default
  ComfyUI puts that allocator into the `PYTORCH_CUDA_ALLOC_CONF` of its own
  process, and a Worker on the same machine inherits it, so on one machine with
  several GPUs nothing is counted unless ComfyUI runs with
  `--disable-cuda-malloc`. A Worker on another machine starts without it. The
  driver's own convolutions can change in the same way, as they can in a decode
  without a split, and no check sees that. The likely case is a pass that ran
  out of memory: a MiniMax H3 decode starts over in tiles of the same shapes,
  and if memory was first short inside a convolution, the driver then computes
  them by another plan than the Worker. And torch also goes on to the next
  plan, and keeps it, after an error of cuDNN itself, which no counter shows.
  All of this was read in torch's source and tested on the CPU with stand-ins,
  not on a GPU.

  On a CUDA host ComfyUI defines another attention function than on a CPU. It
  hands torch a list of the attention kernels to try, in order, and on newer
  releases it looks for another order for some GPUs under Windows. The census
  compares the content of both and does not ask how they are used, since torch
  only goes through them. CPU tests run every family with that function on
  both sides (`tests/test_vae_decode_gpu_host.py`), and once more with two node
  packs, this pack's own start and the launcher's options
  (`tests/test_vae_decode_as_installed.py`); the kernels themselves only a GPU
  can run.

  Each attention binding has its own location and digest. The Worker resolves
  the driver's choice, checks the locations and code, then installs the
  functions for the unit. A shared name alone cannot establish agreement.
  The driver reads each function before it asks any Worker. If one comes
  from a custom node or cannot be read, the whole decode stays there and
  the log line gives the reason. A Worker makes the same check, so a digest
  from an older driver does not get past it.
  A decoder can retain a method, helper or module after another import
  replaces the published module. The census leaves an attention choice to
  the Worker only if the code reads the exact namespace the Worker updates.
  A stale namespace keeps the decode local even when names and code match.
  When reading through this package's wrappers the census verifies the
  wrapper's code against its factory. Copying its attributes onto a new
  wrapper leaves that wrapper visible.

  A registered Python function can capture different inputs under the same
  key. The digest reads closure cells, positional and keyword defaults,
  partial arguments and ordinary bound methods' instance dictionaries.
  It distinguishes scalar types, floating point bit patterns, slices,
  torch dtypes, list and tuple boundaries and dictionary insertion order.
  Reading a receiver requires an ordinary instance dictionary and no extra
  class settings. A class receiver, a tensor, a namespace object, a set,
  a shared list or dictionary, or a cycle in captured data keeps the unit
  local. The input walk allows 65,536 values per reader, depth eight,
  integers up to 4,096 bits and a total of 1,048,576 characters or bytes
  of text and binary arguments. The code check recognizes the original
  unbound Tensor operation held by a Python wrapper. It cannot establish
  the behavior of a native operation with its own receiver state.

  A unit goes out in the memory order that ComfyUI's own copy to the decode
  device gives it (`vae_decode_plan.in_its_order`), since torch picks a
  convolution's kernel by that order and two kernels can round differently.
  ComfyUI's Upscale Latent with `bislerp`, or a node that permutes a latent,
  leaves an order other than the plain one. The request names the order, and a
  Worker that received the latent in another one declines
  (`vae_decode_protocol.require_order`). A latent whose values share memory, as
  an expanded one's do, has no order that could be sent, so its decode stays on
  the driver.

  The unit protocol requires schema 4 in both directions. Schema 3 came with
  the tile sizes of MiniMax H3 and schema 4 with the memory order: a Worker of
  an older build would not read them, so it has to decline the request. The
  driver checks the reply's
  success flag, rank, world size, unit, decode context and code digest before
  accepting a tensor. Each Fleet host runs a separate world of one. The
  driver derives a distinct context for each selected slot. Older peers leave
  the unit on the driver. A Worker that reports different
  code keeps that VAE local until the driver's census changes or it reloads
  the VAE.

  The CPU canary traces a generated unit per supported decoder and compares
  the executed Python code with the functions the census and attention
  checks read. The test lists exceptions for memory accounting and for
  specific helpers covered by dependency versions. It exercises one input
  per decoder. Other shapes, dynamic lookups, compiled kernels and changes
  inside a dependency without a version change can escape these checks.
- **A Worker shows its result before it gets a unit.** Reading code, settings
  and weights cannot find every difference: a compiled library can read a
  variable of its own machine or hold a switch that Python does not show.
  So the driver and each Worker also decode the same test piece
  (`vae_decode_piece.py`), at every split decode. It is fixed noise of about
  128 by 128 pixels (256 by 256 for LTX) and three latent frames, or one chunk's length for
  MiniMax H3, never larger than a unit and in the memory order of the units. Each side decodes it the way it
  decodes a unit, up to the cast to the output dtype. The driver decodes its
  own before any rank starts. A rank decodes it before its first unit, and the
  driver compares every bit. A rank whose output differs gets no unit, the
  others go on, and one line names the rank. There is no tolerance and no
  setting. The piece never enters the picture, and both sides put torch's
  random state back after it. A piece that cannot be decoded, for want of
  memory or because the Worker is lost, leaves the units on the driver, and a
  cancel ends the decode as it does at any unit.

  The driver's own decode of the piece also shows whether the decoder changes
  itself (`vae_decode_piece.DecoderState`). The driver compares the decoder
  before and after it: which modules it has, the values of every buffer, and
  of every buffer and weight the dtype, the device, the shape and the place
  in memory. When one differs, the log names it and no Worker is asked. The
  decoder first gets back what it held, a converted weight too, whose old
  values still lie where they lay. Then the driver decodes every unit with
  ComfyUI's own code, so the picture is the one that ComfyUI alone gives. A
  decoder with a tensor that cannot be compared, such as a sparse one, is not
  split.

  ComfyUI itself can move a weight to make room. A weight or buffer that lies
  elsewhere with equal bytes counts as moved: the driver decodes alone then
  too, but the log says that it was moved, and it stays where ComfyUI put it.

  ComfyUI can decode one image in several passes. So the driver also compares
  before each pass, with the decoder as it was when its weights were
  digested: a Worker has those values, and after a change in an earlier pass
  it is not asked. The next decode starts afresh.

  A pass can also end with an error, as when memory runs out. ComfyUI then
  loads the weights again and starts over in tiles, as a MiniMax H3 decode
  does. The driver compares after such a pass too, and then lets go of the
  old weights, whose memory ComfyUI may want back. If the decoder is as
  before, the tiles split like a first pass, with a new digest of the
  weights. If it changed itself or a weight was moved, no Worker is asked in
  the rest of that decode. ComfyUI alone would start the tiles from the
  decoder as its own failed pass left it, and this driver has decoded only a
  part of that pass. So after a change it gives the decoder back what it held
  and repeats the pass alone. The error of that second run, if there is one,
  goes to ComfyUI. A cancel ends the decode at once and nothing is repeated.
  If a Worker decoded a part of that pass, the driver's decoder goes back to
  what it was before the pass, which is not always the state that ComfyUI
  alone would leave.

  A unit after the piece can be the first to change the decoder. So a Worker
  compares its decoder in the same way around each unit, and declines a unit
  that changed it. The driver decodes that unit, and compares its own decoder
  after the last one. When a unit changed it, the driver gives it back what
  it held and decodes every unit again.

  The comparison copies the buffers only. For the largest VAE that splits,
  MiniMax H3's with 4.8 GiB of weights and 8 KiB of buffers, one takes less
  than 10 ms on a DGX Spark's CPU, and a Worker pays it for every unit. A copy
  of every weight would take half a second or more and 4.8 GiB of memory.

  Two kinds of write remain that neither the census nor this comparison sees.
  One of the six kinds above can write new values into a weight where it
  lies. The decode under way is not protected against that. The next split is
  declined, because the driver's weights no longer match the file that a
  Worker loads. After such a write on a Worker only, its next test piece can
  show it. And a unit on the driver can make a change that a later unit on
  the driver takes back.

  Two machines with equal hardware, driver and software are expected to give
  equal bits here, as they must for the units. The CPU tests do not show it
  for a GPU, so the piece's result on a pair is a measurement
  ([VALIDATION.md](VALIDATION.md)). The piece cannot show a difference that
  depends on a unit's size or values, on free memory or on the time. MiniMax
  H3 is the plain case: how many tiles it decodes at a time follows the free
  memory of its own machine, and the piece is a single tile. That is why its
  requests carry the driver's sizes. Nor can the piece show a fault that
  begins after it, in a later unit. The checks above and below therefore hold
  without it.
- **A Worker's decode must use the driver's weights.** A Worker refuses a
  file whose stat changed between its signature check and its load, and a load
  whose weights do not hash to the digest the driver sent
  (`vae_decode_env.weight_fingerprint`). Each side reads its own file's
  safetensors header, never key names written in Monarch, and maps it onto
  the model ComfyUI built: a file entry the model holds under its name and
  shape is hashed by value at the VAE's compute dtype, a file entry the model
  does not hold is hashed by its bytes in the file (LTX 2.5's VAE file has
  one, `decoder.type_emb`, which ComfyUI neither builds nor reads), and a
  model entry the file does not supply is framed by name, sizes and dtype
  (HunyuanVideo 1.5's VAE has eight `temb_proj` tensors that the published
  file lacks. ComfyUI builds them with any content, and its DynamicVRAM loader
  with the two sizes turned). So every byte the file
  supplies counts, and a driver whose ComfyUI runs DynamicVRAM, which keeps an
  F16 file's weights in F16 and casts them at each call, matches a Worker that
  built the same file in bf16. There the digest reads each weight after that
  cast. A `Linear` that this loader builds without weights records no dtype;
  ComfyUI casts it to the dtype of its input, which is the VAE's. A weight that
  lies in memory in another order than the file has it keeps the decode on the
  driver, because a convolution over it can differ in the last bit. A custom
  node that sets `channels_last` leaves such weights behind. The strides
  decide, since a 1x1 convolution's values lie in the same places in both
  orders and torch still picks its kernel by the strides. ComfyUI's own
  loaders keep the file's order, so a stock load never meets this check. The
  weights of MiniMax H3's encoder are left out: ComfyUI itself rearranges
  them on the GPU at an encode, and no decode runs them. A MiniMax H3 decode
  after VAE Encode therefore still splits. Every function of that VAE that gets
  a unit's latent or pixels is held to a reviewed version, so a later ComfyUI
  whose decode uses the encoder stays on the driver. What is not proven: the value of a framed entry, which neither side
  compares; a model whose code reads one stays on the driver only if a
  framed name, size or dtype differs. A side declines, naming the cause and
  at most one key of each kind, on a file that is not
  safetensors, a header it cannot read, an entry held with another shape or
  as no tensor, a file entry the model does not hold beside a model entry
  the file does not supply, which is what a loader that renamed or converted
  a weight looks like (FLUX.2's diffusers-layout VAE, Mage's and the LTX audio
  VAEs, none of them a split family), a model that holds none of the file's
  entries or no weights, a state that is not a mapping, and a file that ends
  inside an entry or changes while it is read. A digest that cannot be taken
  for any other reason (an error reading or hashing the model's weights, an
  I/O error reading the file) is a decline as well, naming the error's kind
  and the file by its folder and name, never its full path; only such a
  decline logs a WARNING, once per file and error kind until a digest of
  that file is taken. On the driver the decode
  then runs here alone, where an unguarded error failed the user's decode;
  on a Worker the rank refuses the split with that cause, where an unguarded
  error came back as a refusal that named only the failure. A cancel or an
  exit still passes through. The Worker takes the digest a second time after
  ComfyUI has placed the weights on its GPU, because a custom node can wrap
  that step (`ModelPatcher.patch_model`), and declines the load when the two
  differ. The first digest stays where it is, before any CUDA work. The
  second makes each load slower by about the time below; a reuse takes
  neither. A held decode VAE whose digest differs
  is loaded again, a request without a digest is declined, a driver that
  cannot prove its weights keeps the decode, and so does a VAE whose patcher
  carries weight patches, which a Worker loading the file would not apply.
  The digest reads every byte of the VAE, uncached, on ComfyUI's prompt
  thread, once per routed decode and only where the split builds its first
  unit request (`vae_decode_route._Route._weighed`), so a decode that stays
  here (a busy mesh, a plan that cannot be read, one tile or one chunk) never
  pays it. Measured on a GB10's CPU under load until hardware times it: about
  0.1 s for Wan 2.1's VAE, up to about 1.1 s for Wan 2.2's, up to about 2.8 s
  for HunyuanVideo 1.5's and up to about 4.5 s for MiniMax H3 video's. No
  cache: a key that ComfyUI's in-place weight copy leaves unchanged would
  serve a stale digest.
- **What an actor may hold.** One decode VAE beside its DiT, placed on the GPU
  directly rather than through ComfyUI's model manager, so loading it never
  evicts the DiT. Its load is priced against MemAvailable before any byte is
  read (the stock placement factor times the file, plus the absolute host
  floor or the operator's larger reserve), and each unit's working set before
  it runs. MemAvailable does not count what an earlier unit or a sampler left
  idle in the actor's own allocator, so a short reading releases that memory
  and is taken again; a price that still does not fit is a decline.
  `status()` reports it with
  its bytes, and `clear_vram` at `soft` or `hard`, `unload` and a teardown that
  releases models drop it, so the driver's free-before-refusing step (§5.9)
  reclaims it like any other reloadable cache. A DiT price reads MemAvailable, which counts a resident
  decode VAE as spent until it is dropped.
- **Fail-open, and the knob stays on the driver.** A rank that raises,
  declines, times out, answers for another unit than the one it was asked
  for, or answers with the wrong dtype or shape (every dimension is checked
  against what the stock function returns for the unit that was asked) is
  retired for that decode, and its units are decoded on the driver with one WARNING naming
  the cause: a failure costs time, never a wrong image. Whatever ends a
  rank's pump retires the rank first, so the loop never waits for a rank that
  no longer has one. A rank whose mesh was stopped before its first unit gets
  no pump, and the driver decodes everything it would have taken. An error while the
  driver plans the split ends the split, never the decode: the whole decode
  runs on the driver with one WARNING. `worker_vae_decode`
  never reaches an actor, so it stays out of the published worker policy,
  every Gate capability context and the trust fingerprint, because a decode
  changes no DiT math.

Per unit, the wire carries the unit's latent as a CPU tensor in the VAE dtype,
the VAE's file identity, dtype and header metadata, the output dtype and the
driver's decode environment, and for a MiniMax H3 chunk how many tiles the
driver decodes in each call. The reply is the decoded unit in the dtype the
stock function returns, copied into CPU pages the Worker touched first
(`vae_decode_remote.py`). Every decode logs one INFO line on the driver saying
whether it split and over how many ranks, or that a cancel or an error stopped
it, and `dgxm doctor` reads the last one, without a split decode that was
stopped.
The hardware byte compare per family is in
[VALIDATION.md](VALIDATION.md#worker-assisted-vae-decode).

### 5.7 ComfyUI node surface

Category **"DGX Monarch"**. The node surface is small by design:

- `DGXMonarchInit`: attaches the cluster (its fabric profile comes from
  cluster.toml, §6.1) and picks the topology (`auto` by default). Outputs
  MESH. It also carries the `pipeline_depth` widget for the KSampler Pipeline
  node (§5.6) and `mmap_fallback` (BOOLEAN, default off: on unified memory the
  worker reads safetensors through the lean pread backend, which avoids the
  mmap page-cache spike at load, while FSDP loads keep mmap; turning it on
  falls back to the stock mmap loader for an A/B).
- `DGXMonarchUNETLoader`: checkpoint name plus a weight-dtype option; returns
  a mesh-model handle. `default` keeps stock ComfyUI selection, and `bf16`
  maps to `torch.bfloat16` for capacity-sensitive loads. Unknown or malformed
  values fail independently at the driver and worker boundaries, and the
  choice is part of model-store and Identity Gate request identity.
- `DGXMonarchLoraLoader`: stackable; feeds the LoRA signature (hot-swap aware).
- `DGXMonarchModelSamplingSD3`: wraps a DGXM model with a validated per-render
  SD3 shift, applied to a clone on the worker and kept outside model residency
  identity (§5.5). ComfyUI's own default for the Kandinsky5 video checkpoints
  is shift 10; docs/MODELS.md gives the shift each Kandinsky5 model needs.
  The driver refuses it, class P, on a checkpoint whose ComfyUI configuration
  samples at multiplier 1.0, where the node's multiplier 1000 renders noise
  ([TROUBLESHOOTING #128](TROUBLESHOOTING.md#128-model-sampling-sd3-dgx-monarch-refuses-on-a-family-whose-comfyui-sampling-multiplier-is-10)).
- `DGXMonarchModelSamplingMiniMaxH3`: stock `MiniMaxH3SigmaShift`'s two
  widgets (ModelSamplingMiniMaxH3) in stock's order with stock's defaults, on
  the same wire as the SD3 shift and, like it, outside model residency
  identity. Each Worker applies ComfyUI's own node to its render clone, which
  sets the paired video and audio sampling and the two shift keys the H3
  forward reads. p-h3-image needs it at 1.0 and 1.0. The driver refuses it,
  class P, on a checkpoint that is not MiniMax H3, and refuses a one-frame H3
  audio-video latent, the p-h3-image image latent, that no H3 shift reaches,
  for Fleet KSampler too; each Worker repeats both checks inside its load
  guard, from the loaded model, where it also refuses a ComfyUI without the
  stock node
  ([TROUBLESHOOTING #144](TROUBLESHOOTING.md#144-a-p-h3-image-render-or-modelsamplingminimaxh3-dgx-monarch-refuses)).
- `DGXMonarchModelSamplingDiscrete`: stock `ModelSamplingDiscrete`'s two
  widgets in stock's order with stock's defaults, on the same wire and outside
  model residency identity like the shifts. Each Worker applies ComfyUI's own
  node to its render clone. CogVideoX needs it at `v_prediction` with `zsnr`
  on: ComfyUI's own class for that family hands the model an ordinary sampler's
  latent unscaled. The driver refuses CogVideoX without the node, or with the
  node at another `sampling`, class P, under KSampler, Fleet KSampler or any sampler object that samples as
  ComfyUI's `KSAMPLER` does. The refusal for want of the node lasts as long as
  ComfyUI's class does that. With `zsnr` off the log carries a warning
  ([TROUBLESHOOTING #160](TROUBLESHOOTING.md#160-a-cogvideox-render-is-noise-or-refuses-for-want-of-model-sampling-discrete-dgx-monarch)).
- `DGXMonarchModelSamplingAuraFlow`: stock `ModelSamplingAuraFlow`'s `shift`
  and optional `sampling` in stock's order with stock's defaults, on the same
  wire and outside model residency identity like the SD3 shift, but at
  multiplier 1.0. Each Worker applies ComfyUI's own node, and no family is
  refused. The Chroma template sets shift 1.0 with it.
- `DGXMonarchSkipLayerGuidance`: stock `SkipLayerGuidanceDiTSimple`'s four
  widgets in stock's order with stock's defaults, kept on the model spec and,
  like the shift, outside model residency identity and outside the Gate
  combination, so a PASS covers a combination with and without the skip. Each
  Worker applies
  ComfyUI's own node to its render clone after the shift; empty layer lists
  change nothing. The driver refuses an active skip, class P, before dispatch
  on a cfg topology, with a two-checkpoint guider, and under sequence
  parallelism on a family whose adapter does not declare
  `sp_honours_block_replace` (MOSS-Image alone so far), and each Worker
  repeats the check from facts every rank holds
  ([TROUBLESHOOTING #126](TROUBLESHOOTING.md#126-skip-layer-guidance-dgx-monarch-refuses-on-cfg2-on-a-sequence-parallel-family-that-does-not-apply-block-replacement-or-with-a-two-checkpoint-guider)).
- `DGXMonarchMiniMaxH3ContextWindows`: stock `MiniMaxH3ContextWindows`'s five
  widgets in stock's order with stock's defaults, kept on the model spec and,
  like the skip, outside model residency identity and outside the Gate
  combination; the model request carries it only when the node is present.
  Each Worker applies ComfyUI's own node to its render clone after the skip.
  Windows are cut above the forward, so each is one model call on a shorter
  clip, whose packed sequence the sharded forward splits and whose layout it
  rebuilds. The driver refuses the node, class P, before dispatch on a family
  other than MiniMax H3 and on a two-checkpoint guider's negative model, and
  each Worker repeats both checks inside its load guard, where it also refuses
  a ComfyUI without the stock node. The sample deadline counts every window's
  rows. For joint sampling the render check prices the largest window
  on the dispatched model. The loader compares windows only when it can
  trace every sampler to a known canvas and joint settings. Otherwise
  it uses the largest readable whole canvas. Both checks use whole clips
  for sequential sampling. If the loader cannot resolve any canvas or
  row extraction fails, it adds no activation charge. The render check
  makes its own estimate and skips it if the latent grid is unreadable
  ([TROUBLESHOOTING #142](TROUBLESHOOTING.md#142-a-render-with-minimax-h3-context-windows-dgx-monarch-refuses)).
  It also takes, as optional inputs, the two that ComfyUI master added on
  2026-12-06, `sequential_steps` and `carry_frames`. The request carries them
  only above 0 steps, since at 0 stock never reads the carry, so one spelling
  per request and a default graph's bytes stay as they were. Above 0, stock
  holds each later window's carried frames with a latent noise mask. The
  sharded H3 forward runs masked rows at the times stock's forward gives them,
  the carried frames and a user's latent noise mask alike
  (`adapters/minimax_h3_packing.py`, `masked_row_times`), so sequential steps
  run on otherwise supported layouts. Inside the sample load guard, each
  Worker checks that its stock node's `execute` takes the input and refuses
  class P where it does not. With an explicit topology the loader can load
  the models earlier.
  During sequential steps stock resizes the primary guider's conditions.
  Its dual-model guider keeps the negative model's shapes for the whole
  clip. For a split clip the driver and Worker refuse class P when a
  negative call in a short window is certain. For a sampler or a condition
  that may skip the call, the Worker checks the actual packed shape at
  `APPLY_MODEL`. Sequence ranks have already agreed on free memory for
  condition batching and may have finished the positive forward. Each
  sees the same packed shape before the negative forward splits any rows.
- `DGXMonarchQwenImage21Cache`: sets Qwen Image 2.1's replicated prefix KV
  cache on every worker, off by default. `default` storage holds what ComfyUI's
  own cache holds; `int8` and `int4` use ComfyUI's compressed K/V cache and are
  approximate. The prefix cache itself is not exact against a render without it
  ([VALIDATION](VALIDATION.md#evidence-qwen-image-2-1)). The policy
  rides in the loader options, so it is part of `base_key` (§5.5), and a model
  the loader placed without it would be dropped at the first render. So under an
  explicit preset the loader leaves its placement to that render where this node
  stands behind it (`nodes/loader_gate_defer.py`). On ComfyUI
  503d785f0 or later, `auto` under dynamic VRAM refuses on Ulysses, because
  stock then uses its writable K/V cache instead
  ([TROUBLESHOOTING #134](TROUBLESHOOTING.md#134-a-qwen-image-21-ulysses-render-with-the-cache-device-auto-refuses-on-comfyui-503d785f0-or-later)).
  On ComfyUI after 0.47, stock's sampler loads that writable cache for one run
  and registers it as ephemeral, and ComfyUI's executor releases it when the
  node ends. A Worker samples outside that executor, so it calls the same
  release (`cleanup_ephemeral_models`) after each sample, refused or not. The
  release drops each registered state's hold on its own cache model and loads,
  unloads or moves no other model, which the comfy canary's ephemeral model
  release seam pins; on 0.47 and earlier nothing is registered and the call
  does nothing. Under comfy-managed residency the Worker first takes the
  executor's other steps after a node, in its order: `cleanup_prefetch_queues`,
  which also closes the allocation graph, `reset_cast_buffers`, every loaded
  model's pins marked inactive, and `vbars_reset_watermark_limits`. The graph
  is kept by thread and a Worker samples on one thread, so without this a graph
  lived as long as the process. The canary's managed node clean-up seam
  compares the two sequences. The states are released even when one of these
  steps fails. A failed release fails the render, even after a good sample, as
  it fails the node in stock: the state it could not release may still hold
  memory on that Worker, so the error says the sample's result was dropped and
  that `dgxm restart`, once the other renders are finished or stopped, clears
  the state, with the release's own error as its cause. A sample's own error, a
  refusal or a cancel stays what it was.
- `DGXMonarchKSampler` + `DGXMonarchKSamplerAdvanced`: stock sampler semantics,
  with the same widget names in the same order as the stock nodes.
- `DGXMonarchKSamplerPipeline`: a seed sweep that takes a seeds string (one
  image per seed) and returns one batched LATENT, each seed byte-identical to
  `DGXMonarchKSampler`. Init `pipeline_depth` above 1 overlaps the renders
  (§5.6); depth 1, the default, runs them in sequence. For an ordinary image
  seed sweep, an Empty Latent `batch_size` is simpler.
- `DGXMonarchFleetKSampler`: independent world-1 jobs dispatched in waves.
  Before the first lease of each wave, `nodes/fleet_price.py` prices the
  jobs assigned to this host on the live setup. The physical actor index
  selects a Worker. Each independent group reports rank zero and world one.
  The capacity endpoint prices the authorized conditional model and LoRA
  stack under the current policy. A reuse also needs a matching device
  resident in status. Each new copy is whole even if Init requested FSDP.
  One job can still be loading while another samples, so the driver sums
  each job's larger private demand and counts the largest applicable host
  floor once. It checks the available sample estimates for the actual grid
  and conditioning of each job, with no sequence split. Missing estimates
  leave independently sized terms in force. The quote grants no residency
  permission and replaces no Worker check.
  A wave settles the conditional base in the driver's record when every
  local job succeeds and untouched local actors already held the base.
  Remote completions alone leave the record unchanged. A local failure
  leaves the slot in doubt even if an earlier wave loaded the same file.
  Setup publishes a private copy of the reports before marking the group
  ready. A policy change keeps the reports but expires outstanding prices.
  If setup rolls back, the previous reports remain available for hardware
  and build checks. Without a ready setup they prove no residency.
  The driver compares each local actor's hostname with its setup report
  before trusting a quote, reuse status or sample result. The configured
  address can be an alias. A contradictory sample still returns its output
  and telemetry but leaves residency unconfirmed. Status relies on the
  physical rank order of `call_all`. Its reader preserves the order of
  `ValueMesh.items()`. Two GPUs on the same host can report identical
  hostname, rank and world, so these fields cannot detect a swap between
  those positions.
  Private topology-only latent metadata such as `_dgxm_latent_downscale` is
  removed before every Fleet worker request and from the returned LATENT, as
  on the ordinary sampler path. A dedicated driver thread collects each
  submitted future, and the coordinator reads a stdlib completion queue, so a
  slow older job cannot hide a younger failure. The first failure broadcasts
  fire-and-forget cancellation to unfinished peers before their mandatory
  lease, audit and progress settlement. A wave waits for the longest sample
  deadline among its jobs, each counted by the rule every render uses
  (`nodes/render_rows.sample_deadline_s`, one rank). Once a cancelled wave is
  settled, the node raises ComfyUI's own interrupt for any ordinary error the
  wave ended with, so ComfyUI reports a cancel and Studio records one.
  Driver-side latent materialization and result validation happen at that
  completion boundary; output publication and ownership settlement stay in
  prompt order. Each dispatched job opens a row in the `fleet` sub-block of the
  telemetry render block, and its answer closes it
  (`src/dgx_monarch/telemetry_fleet.py`). The row carries the job index, the
  prompt digest, the answering host, the rank the driver submitted to, that
  rank's box in the words a refusal uses ("the head", "the sibling", "this
  box", worked out once per wave by `box_names.py`), the worker's measured
  duration, and `started_s` and `ended_s`, both counted from the moment the
  wave opened. The block carries that moment and is retained the way
  `render.last` is. The sidebar timeline draws one row per job in dispatch
  order, tagged with its box and answering host, beside the per-box memory
  cards, so a row and a refusal name one box the same way. A job that never
  came back keeps the row its dispatch opened and reads as no result, so a
  stopped wave still names the box the lost job went to. A row carries
  `host_reported`, and the sidebar says it answered from another box, when the
  answering host is one this driver's config gives to a different box. The
  telemetry uses the physical position to label the box. Every Fleet Worker is
  rank zero of its own world-one group. Residency checks that rank against zero
  and the reported hostname against the setup report for that position.
- `DGXMonarchDualModelGuider` + `DGXMonarchUncondUNETLoader`: the Ideogram4
  asymmetric-CFG feature implemented for distributed execution.
  An unwired negative requests a pass without text. MiniMax H3 and
  MiniMax-H3-Image need a context tensor for every pass. A known active
  negative without text refuses class P. At CFG 1 the two-model guider
  skips the second model even with CFG++ enabled. Ordinary CFG can still
  run a negative pass at CFG 1, so the Worker also checks the context at
  the model call. If a sampler instance overrides its `sample` method,
  the stored function cannot establish that a step will call the model.
  The Worker checks the context and window shapes when those calls run.
  The two-model shortcut also skips stock's post-CFG callback. Sampler
  Custom refuses a schedule that requires a missing tensor before sampler
  dispatch. Workers repeat the check inside the sample load guard. With
  an explicit topology the loader node can load the models earlier.
  Zero steps, alternative Euler and DPM++ 2S keep stock behavior.
  For stock gradient estimation and RES multistep, the driver and Worker
  read `cfg_pp` from the sampler options, which override partial keywords.
  They interpret only built-in booleans, integers and floats. Stock still
  evaluates other values at runtime, so a sampler that uses a tensor or
  custom flag may first fail there.
- `DGXMonarchSamplerCustom`: wraps the stock SAMPLER/SIGMAS/GUIDER objects the
  graph supplies (see the anti-pattern ban below) for cluster dispatch; it
  validates the packed x0 width before rebuilding the ordered modality shapes
  (§5.6).
- `DGXMonarchBasicScheduler`: sigma computation on the worker's resident model,
  so a schedule never forces a driver-side load. It needs an explicit Init
  topology: `auto` resolves at the first render, after the sigmas are needed.
  Its load is authorized as a render's is (`nodes/sigma_load.py`), and every
  rank prices the load first. Under `auto_gate=first_use` a gate PASS or a
  capacity-rescue consent keeps slab residency. The request then carries a
  grant bound to its checkpoint, stack, topology and setup, and every Worker
  checks that grant again; the consent covers no LoRA stack in this mode. With
  `auto_gate=off` the consent covers a LoRA stack too, and the request carries
  no grant. The driver alone matches the consent to the checkpoint file and the
  stack. The consent is for a load. With `auto_gate=off` a slab the Workers
  already hold stays, so a LoRA change made in place on it, or a revoked
  consent, raises no card while that slab is held. The Init node's policy keeps
  the setting that consent gave it too: without `first_use`, a later load of the
  same checkpoint, stack and options is slab again, until another model or stack
  runs on that node, one of the files changes or the node runs again. A UNET
  Loader that itself loads again, which takes an explicit topology, refuses once
  instead and hands the setting back. The Workers still check
  their files and their setup against the driver's, but no consent. The node
  runs no ceremony, so under `auto_gate=first_use` a `*+fsdp` preset needs a
  standing PASS before it can load.
- `DGXMonarchBasicGuider` / `DGXMonarchCFGGuider`: the stock guider shapes, as
  specs the workers build against their resident models.
- `DGXMonarchIdentityGate`: runs one ceremony on demand and writes its verdict
  row; `auto_gate=first_use` runs the same ceremony before a new combination's
  first render through any sampler node, and `dgxm gate` drives it from the CLI
  (§6.1). A Sampler Custom proof replays the request's own guider, SAMPLER and
  NOISE objects on the first two steps of its sigma schedule
  (`nodes/gate_proof_request.py`); a one-sigma schedule renders nothing to
  compare and runs no proof.
- `DGXMonarchStatus` / `DGXMonarchClearVRAM`: ops nodes. ClearVRAM returns its
  STRING status at slot 0 and, when a LATENT is connected, passes it through
  slot 1 only after cleanup. With `level=recycle`, the latent is withheld
  unless the client-owned ProcMesh stop is confirmed. Where every fleet the
  session holds has a confirmed stop, none is started only to be stopped; a
  stop not confirmed, a fleet coming up, a cleanup that may still hold one or a
  failed bring-up goes through `ensure_live`, which refuses where it must
  (`recycle_drain.nothing_to_stop`). A downstream VAE decode therefore waits
  until worker model and allocator memory has returned to the OS, without
  stopping the persistent Worker services.

**Anti-pattern ban:** do not mirror ComfyUI's node tree into this repository.
Custom sampler and guider ecosystems are supported by *wrapping* the stock
objects the graph supplies (SAMPLER/SIGMAS/GUIDER inputs), not by forking their
node code. When a stock node's behavior must change on the cluster path, wrap
it at dispatch time with a keyed wrapper.

Node contract stability is workflow stability: **NODE_CLASS_MAPPINGS keys,
input names, and defaults are semver-governed API.** New inputs are optional or
hidden and go at the end, because ComfyUI stores widget values by position.
`tests/test_node_contract.py` snapshots the keys, ordered input names, types
and defaults (`tests/node_input_contract.json`). Ten of the 23 nodes declare a
hidden `UNIQUE_ID`. Only the two UNET loaders read its value
(`nodes/loaders.py`): their checks of the graph start from that node, such as
the batch and adaptive-step preflights, the dual-model Ulysses checks and the
Gate's reload deferral. On the other eight it is part of that contract and
nothing reads it.

### 5.8 Progress, logging, observability

- The leader actor streams per-step progress to the driver over a Monarch
  channel port, so a cluster render's ComfyUI progress bar tracks the whole
  world rather than one rank. ComfyUI keeps one interrupt flag, and its
  progress bar hook clears the flag as it raises. The thread that moves the bar
  sets the flag again and leaves the bar alone from there, so the cancel
  monitor and the render's own check still see the Cancel. Silence does not end
  the stream: a pipelined render sends nothing until its turn, and the thread
  waits on the same receive, because a receive that timed out is still running
  and a second one could lose its message.
- A rank of a fleet that fails inside a render reports it on that same port
  (`rank_failure.py`), which waits for no other rank. Monarch answers a
  collective call only once every rank has replied, and a rank whose peer raised
  inside a step they share waits in that step's collective for good: on the pair
  one rank's failed `torch.compile` cost a wait of 666 s that never named it. A
  failure in the render's body is reported from `actor/sample_fleet.py`, after
  the vote that a failure before sampling casts (a vote can wait for a peer that
  still loads) and before that rank's own cleanup, whose cache release can wait
  on the same collective; a failure ahead of the body, from the endpoint. The
  report goes out once, never for a cancel, a render that succeeds or a fleet of
  one rank, and a port that cannot send changes nothing about the error. It names
  the ranks that need the failed one: every other rank until the partial-load
  guard has passed on the render's last preparation (a rank that holds both
  checkpoints of a dual-model render prepares twice), from there on only the
  ranks that share its model calls, which data parallelism alone has none of, and
  no rank once the sampler has returned. The rank's journal gets the error with
  its traceback; a class-tagged refusal or a failed load gets one line. The pump
  keeps the report for the driver's wait: no bar, `on_step` hook, leader count,
  telemetry row or stall stamp sees it.
- While a rank that needs a failed one has not reported a failure of its own, the
  driver's wait gives it 30 s to answer (`rank_failure.GRACE_S`, whose comment
  says why), counted from the latest report among those ranks. It usually
  answers, by a vote or with the same error, and the Worker's own error comes out
  as ever, with its type, its box and its fleet kept. Past the grace the wait
  raises `RankFailedError`, which names the box, its error and each box that has
  not answered, and the fleet is retired the way a stall retires it. This holds
  with the stall guard off and in a pipeline's drain too. A failure that no rank
  waits for sets no grace: under data parallelism the other groups finish their
  own work, and then the error answers the call. Once every rank has reported, the
  grace runs on any topology, from the last report: no rank is left that could
  still render, and a cleanup can wait for good in `torch.cuda.synchronize` on an exchange
  its rank had queued. The error then says that every Worker failed, with the
  first reported cause. In any other silence the stall error names that cause.
  The report is words, never
  authority: its text carries no class tag and no consent block, no caller
  retries on it, the readers that know a remote error by its class name skip it
  (`mesh_safety.is_stock_load_capacity_error`, `is_artifact_binding_error`), and
  an identity check reads `RankFailedError` as it reads any error a Worker
  answers with, not as a fault of the fleet (`gate_retest.NOT_FLEET_FAULTS`),
  because the path under test may have caused it.
- One-time first-render costs announce themselves in the UI, not only in the
  console: NCCL bring-up, cold load and the identity ceremony each publish one
  notice through `first_render.notice()`, which writes the driver log, the
  telemetry event ring (`kind="notice"`, so the sidebar tail and `dgxm top`
  carry it with no new route), and a `dgx-monarch.notice` websocket broadcast
  the browser turns into a toast. It uses the same channel as the fault hook
  and, like it, stays silent when there is no ComfyUI process. The two deferral
  announcements deduplicate per driver process, because NCCL bring-up and a
  cold load are each paid once there; the gate phases announce once per
  ceremony, because the gate runs per model+stack combination.
- On a cluster, worker logs stay on their host in the Worker service log
  ([docs/TROUBLESHOOTING.md #4](TROUBLESHOOTING.md#4-supervisionerror--process-exited-with-non-zero-code)), and each dgx-monarch log line names its host.
  They do not reach the ComfyUI log: the attached HostMesh has `stream_logs`
  off, and nothing calls `ProcMesh.logging_option` to forward them.
- `DGXMonarchStatus` reads actor `status()` payloads; `dgxm top` and the browser
  sidebar show the live telemetry view. `dgxm status` is the cheaper lifecycle
  check: the host runner verifies that the exact Worker service process of
  this account owns its exact passive `/proc/net/tcp{,6}` LISTEN entry, read
  through the loop's own socket descriptors. It never connects to
  the Monarch protocol socket as a readiness probe. Its one driver-side row is
  mesh health, read over the telemetry route: lease and teardown state decides
  whether a render can attach and no host probe can see it, but the CLI must
  not become a second Monarch client to ask ([docs/TROUBLESHOOTING.md #65](TROUBLESHOOTING.md#65-dgxm-status-and-dgxm-doctor-are-green-and-every-attach-still-fails)).
- Strict acceptance provenance uses a setup-token-bound worker baseline rather
  than diagnostic status alone. The setup snapshot is captured before READY;
  it is retained with that generation and cleared on teardown or failed setup.
  The post-operation snapshot and Comfy resolver artifact metadata identities
  are captured behind prior GPU mutations. Both snapshots bind exact
  rank/world/topology, source-only import policy, path-redacted machine and
  process-lifetime identities, package versions, Gate protocol, clean Git or
  exact managed-copy source manifests, the exact ComfyUI checkout, structured
  loaded-module origins, and the fixed custom-node bootstrap policy. Worker
  artifact identities hash a stable file-stat tuple, not the file bytes;
  docs/THREAT_MODEL.md states that the external acceptance preflight
  full-hashes the selected artifact bytes on both hosts.
  A managed source copy may have no local `dgx-monarch` distribution metadata
  (or stale metadata from an older install), so that package version is always
  read from the loaded source `__version__`; Torch, Monarch, xfuser, and
  yunchang remain bound to installed distribution metadata on every host.
  Loaded-origin maps may only grow within one process lifetime. The Worker
  returns both snapshots side by side; an acceptance program outside this
  repository compares them and rejects the phase on a removed or rebound
  origin, immutable provenance drift or a cohort mismatch. The Gate's own
  bracket compares the source digest, rank, world, generation and runtime
  build.
- Acceptance establishes READY before an operation's PRE snapshot, then keeps
  eager worker loads and sampling inside its PRE/POST pair. Two-stage pipelines
  add contained, non-overlapping stage pairs in exact order. A strict,
  explicitly attested Identity Gate first durably marks every capability
  RETESTING and process-local INCONCLUSIVE, then runs PRE, the GPU proof, and
  POST before any PASS can authorize work. It publishes process-local PASS
  before the durable PASS record. Automatic first-use ceremonies expose no
  external evidence observer, but still run the mandatory internal all-rank
  source-cohort PRE/POST bracket; they retain the process-local denial while
  recording the result, revalidate the current artifact/context token, and only
  then publish process-local PASS. A typed refusal still closes its outer
  operation's POST edge. A typed refusal met inside an FSDP clean-reload proof
  settles that combination rather than aborting it: the ceremony closes its
  RETESTING transaction with one terminal INCONCLUSIVE row, keeps the guard's
  own class and remedy on the wire, and retracts the process-local
  prejudgement, so the next queue meets the same guard instead of a sticky
  verdict. An ordinary residency ceremony meets its request's capacity before
  that transaction opens: a refusal there writes one terminal INCONCLUSIVE row
  in the same capacity vocabulary and no RETESTING row, publishes no
  process-local verdict, and lets the render dispatch stock, so the next queue
  meets the same check. An untyped abort keeps its denial and says what
  stopped the proof.
  Diagnostic status publishes its event watermark and tail from one locked
  snapshot, so the two values always describe one coherent event history.
- For state the node surface does not show, use `dgxm top`, the sidebar panel,
  `/dgxm/metrics`, a `dgxm diagnostics` capture or, with
  `[monarch.diagnostics] metrics = true` and an `otlp_endpoint`, the ownership
  occupancy gauges in your own collector (docs/CLUSTER.md). Monarch's own
  observability services (`enable_telemetry`, `Job.profile`, `monarch query`,
  the dashboard and the mesh admin agent that `monarch tui` reads) stay off,
  and there is no inspector mode for them: no form of them is both stoppable
  and confined to what the integration owns. The facts below were read in the
  installed torchmonarch 0.8.0 wheel on 2026-12-28; the paths are inside it.
  - `enable_telemetry` (`monarch/_src/job/job.py:499`), `Job.profile` (524),
    `monarch query` and the dashboard each need a Job; `monarch query` loads
    the active Job (`monarch/tools/cli.py:642-649`), or reads files that a
    Job's telemetry saved (630-637). A Job over the persistent Workers
    (`StoreJob`, `monarch/_src/job/spmd.py:384`) attaches to them as a second
    client, and attach pushes that client's config to the Workers' host agents
    (`monarch/_src/actor/bootstrap.py:249-254`;
    `monarch/_rust_bindings/monarch_hyperactor/config.pyi:187-188`). The
    driver is the single Monarch client (section 5.1).
  - The mesh admin agent needs no Job. The private `_spawn_admin`
    (`monarch/_src/actor/host_mesh.py:541-576`) starts it on any HostMesh the
    caller holds, such as the driver's own, through the caller's actor
    instance (569-575). It can bind loopback: `_spawn_admin` and
    `MeshAdminConfig` (`monarch/_src/job/job_components.py:56-70`) take an
    `admin_addr`, and the `mesh_admin_addr` config (environment variable
    `HYPERACTOR_MESH_ADMIN_ADDR`) sets the fallback. The stub gives
    `[::]:1729`, which is every interface, as an example (`config.pyi:185-186`),
    and the native binary holds the same address. Its handle,
    `PyMeshAdminRef`, has no methods
    (`monarch/_rust_bindings/monarch_hyperactor/host_mesh.pyi:229-234`). A Job
    starts its admin agent in the job sidecar and answers a later change of
    its address or telemetry with "kill the job"
    (`monarch/_src/job/job_sidecar.py:340-360`). So, as far as the Python
    surface shows, it ends only with the process that spawned it: started in
    the driver, it would last as long as ComfyUI, and a separate inspector
    process that attaches to the Workers to get a HostMesh makes the
    second-client attach above.
  - Telemetry, `monarch query` and `Job.profile` run in the job sidecar, a
    daemon built to outlive its caller (`monarch/_src/job/once_daemon.py:82-84`)
    that a shutdown call can stop (`job_sidecar.py:108-126`). Its query API
    binds 127.0.0.1 (`monarch/monarch_dashboard/server/app.py:92-101`).
    `start_telemetry_servers` takes a `host` that defaults to `::`
    (`app.py:110-113`), but `TelemetryConfig` has no bind host
    (`monarch/_src/job/telemetry_config.py:80-131`) and the sidecar call
    passes none (352-357), so the dashboard, when enabled, binds `::`, every
    interface. The sidecar also spawns a telemetry proc mesh on every Worker
    host (`monarch/_src/job/telemetry_actor.py:235`) whose stop is best effort
    with a 5 s bound (273-286).
  - Periodic snapshots have no stop handle. Upstream says that running
    snapshots cannot be changed or stopped, and that a new interval needs the
    job killed (`job_sidecar.py:386-404`), so they run until the sidecar ends.
    Only `snapshot_interval_secs = 0` keeps them off (406-407).
  - `monarch tui` needs `--addr` of a mesh admin server
    (`monarch/tools/cli.py:85-161`, registered at 800). The wheel also ships a
    separate `monarch-tui` binary; nobody has checked its arguments.

  An inspector mode becomes possible once upstream gives the admin handle a
  stop and periodic snapshots an abort handle, lets telemetry run without
  spawning procs on the hosts, and lets a client attach without pushing its
  config. A bind host in `TelemetryConfig` would also let it include the
  dashboard. docs/TROUBLESHOOTING.md ("Power-user escape hatch") says what to
  use until then.

### 5.9 Refusal taxonomy: what a typed refusal is allowed to do

**Rules gate accuracy, never availability.** Missing correctness evidence
may require explicit consent, but it must not be treated as measured failure.
Unreadable evidence is different: it fails closed until the evidence can be
read, and consent cannot bypass it. Capacity refusals permit rescue only when
a priced residency fits every required rank and the identity-gate ledger
reads clear for those artifact bytes. If no residency fits, the capacity
refusal stands. Each typed refusal declares its class, which determines
whether a bypass is allowed.

| class | what it means | bypass policy |
|---|---|---|
| **P** physics | the model, ComfyUI, or the machine cannot do it: batch caps a family's DiT at 1, no kernel carries the mask, the checkpoint bytes on disk do not match themselves. | **None.** No consent, no waiver, no env var. The message must name the working alternative, because that is all the user can act on. |
| **C** capacity-protective | a preflight: this will not fit here. | **Never a bare refusal.** Offer the fitting strategy first (slab residency through one click), refuse outright only once the ladder is spent, and then say what would fit. Consent-clearable where a rescue exists and the identity-gate ledger reads clear for those bytes. |
| **U** unproven correctness | family validation, first-load-stock, Gate results, and untested fold degrees. Correctness is unproven; no error has been measured. | **Always consent-bypassable.** Log the bypass, write a permanent waiver row, then proceed. Neither U guard has a card this release (`waivable_now` is False for both) and no site raises class U: a rescue grant covers first-load-stock for its load, and an explicit slab request loads a family without slab validation. |
| **K** known-wrong math | measured or by-construction wrongness: attended pad rows on ring, an approximate attention kernel the operator selected, an approximate kernel a checkpoint or LoRA pins on an attention module where nothing drops the pin (except a checkpoint's own header pins in a world of one GPU, which run as stock ComfyUI runs them and ask nothing; a `single` preset on a two-rank mesh resolves to dp2 on the Worker and keeps the guard), and a sharded nvfp4 render of a family measured past the fidelity floor. | **Refuse by default.** The ring divisibility-pad guard carries an expert waiver: one card in the accuracy style carrying the measured wrongness in its own text, `DGXM_WAIVE_KNOWN_WRONG=ring_pad` headless, never auto-eligible, and every render under it stamped. The Sol-Attn kernel carries the same shape under `DGXM_WAIVE_KNOWN_WRONG=sol_attn`, and a sharded nvfp4 render of a measured family carries it under `DGXM_WAIVE_KNOWN_WRONG=shard_quant_scale`. The card and the headless value use the unscoped name. Sol-Attn raises family-scoped at the kernel and under `sol_attn:checkpoint_pin` where a pinned approximate kernel would run outside a world of one GPU, or in one where a LoRA sets the pin or a live attention module differs from the checkpoint's (docs/ADAPTERS.md). A Sol-Attn waiver is keyed by the checkpoint with its LoRA stack, the topology, the world and the exact kernels with their parameters, so a changed tau or kernel asks again, and so does the other model of a render with two: each model that runs needs a waiver of its own, by its own checkpoint, options and LoRA stack, whether the kernel comes from the Init node or from a pin, and the card names the unconditional model where it is that one (`render_models.py`). A second model at CFG 1.0 does not run and is not asked for. A pinned `comfy_kitchen_spark` refuses at the same place with no guard and no card: its card, risk text, rank agreement, stamp and audit evidence are not built yet. Shard-quant raises family-scoped at every site; ring pad raises scoped for MiniMax H3 and unscoped at the adapter-base backstop. Historical PixelDiT waiver rows remain readable, but that guard was retired after the exact-gather fix passed hardware parity. |

Two related boundaries:

* A **byte-verify certificate mismatch** is class P. The slab does not hold the
  checkpoint's bytes, so the load aborts and nothing is adopted. It is a
  storage or artifact fault, not a model-correctness finding: it writes no gate
  verdict, quarantines no lever, and revokes no consent. Classifying it K would
  imply a waiver could exist, and none ever can.
* **`auto` never substitutes known-wrong math.** A waiver is an expert choice
  about a topology the operator typed, so the auto-resolution refusals carry
  class K with no guard and say in one sentence why no card will appear. One
  typed preset does the same: `ring2+fsdp`, whose clean-reload check failed when
  it was measured (§5.4).

**A client that sends the same graph again gets the same refusal.** A typed
refusal names what must change before the render can run, and every attempt
pays the bring-up again and, where the refusal comes after it, the model load.
So a script or API client reads the tag that opens the error
(`[dgxm:<class> ...]`) before it decides. Class P is never worth a retry
without the change the message names, to the graph, the topology or the
software. Class K is worth one only after the waiver its card names is granted
or the change it names is made. Class C is worth one after its card is
accepted, after memory on the box is freed, or with the residency it names; a
driver spend refusal (`DriverSpendCapacityError` at the node that would spend,
class C, no card) is worth one only after memory on the box is freed or the
spend is made smaller, since the same graph gets the same refusal until then. No
site raises class U this release. An error with no class tag (a transport
fault, a Worker restart, a timeout) is not a refusal, and a retry can succeed.

#### The tag rides in the message

A worker's refusal reaches the driver as Monarch-wrapped text; the exception
object does not survive. So the class is carried in the message by one helper,
`refusal.py`:

```
[dgxm:C guard=stock_load_preflight waivable=1] stock residency cannot load ...
```

One helper appends the panel action and headless fallback to every tagged
message. Waivable refusals must offer the action; non-waivable refusals must
not. `refusal()` raises on an inconsistent declaration.

**The sentence leads the error.** Monarch prints its wrapper as "Actor call
... failed." and the remote traceback, with the tagged sentence at the end, and
ComfyUI shows that as the prompt error. The node methods that meet a Worker's
refusal (the samplers, Fleet KSampler, the UNET loaders, Identity Gate) raise the inner
refusal itself, chained from the wrapper, so the error starts with the tag, the
sentence and the card it names, and ComfyUI's log keeps the remote traceback
(`nodes/refusal_lead.py`). On 2026-11-05 a class K ring-pad refusal and a
Worker's stock wall at the sampler both reached the prompt error that way,
with no wrapper and no traceback; a refusal that offers a card ends with the
consent block the panel reads. Only a text that leads with a tag is lifted out, so
a crash keeps its wrapper, and every decision that reads the wrapper (the
sample lease, eviction, the card) runs below the node method. So the lifted
error drops the machine blocks after the sentence, the measured numbers and the
consent descriptor: the receive point has already registered the card and the
gate has recorded the numbers, the user reads the sentence and the card's plain
words, and ComfyUI's log keeps the blocks on the original error, which the
shortened one is raised from and never changes, wrapped by Monarch or raised by
the driver directly. A wrapper the
prompt error keeps names the box on its own first line ("On the sibling, actor
call dgxm_worker.load_model failed."), by the rule under "A Worker's own
refusal says here". When the driver
sends a render on stock although `slab_weights=on`, for want of an Identity
Gate PASS, after a recorded FAIL or a failed authorization, for a second model,
or from Fleet, the Worker sees only the setting arrive off; the same seam
replaces its "slab_weights is off" clause and its "set slab_weights=on" option
with that cause, and with the Identity Gate run where its stock reference fits
as the remedy where a PASS would help. On Fleet it does so on
`slab_weights=auto` too, because a Fleet call runs no check and would send
`slab_weights=on` off again. In a normal render on auto the Worker's words
stand, because `slab_weights=on` is there a context of its own that the
render's first use checks. Under a SOL_ATTN kernel nothing checks it, so auto
is covered there too, and the remedy is an exact attention kernel and not the
gate. Nothing checks it for a pair of models on a cfg-parallel topology either,
so auto is covered there as well, with no remedy.

Where the graph or cluster.toml turned `lora_low_rss` off, the Worker turns
slab off itself, whatever `slab_weights` says (`residency_mode.slab_request`),
so neither `slab_weights=on` nor a PASS nor a restart brings slab back. The
stock text then names that setting as the cause and `lora_low_rss=on` as the
first step, or both settings where `slab_weights` is turned off too, with the
gate, the exact kernel or the pair's first use as the next, also where the
driver turned nothing off. A pair of models with no way back to slab keeps its
own cause. The fleet's own refusal, raised before any rank loads, prints the
options without the Worker's sentence on slab, so there the cause goes ahead of
them.

A Worker's text that asks for `lora_low_rss` on keeps that option and gets one
sentence more where the driver had turned the setting off for one of the same
reasons: the cause, and what gives the setting back where something does. The
text of ranks that disagree about weight residency gets it only where the
dispatch is known to carry a LoRA stack, because a render without one meets the
same text. A FAIL of a pair of models is named with no remedy, because the
first use does not check that pair again and the gate node proves one model.

After an identity check that could not finish, both settings are off on the
Init node for the session and Identity Gate runs with them off, so both kinds
of text name that check and the restart that clears it
(`gate_quarantine_scope.session_blocker`). Apart from a stock text under
`lora_low_rss` off, a setting that the graph or cluster.toml turned off keeps
the Worker's words, and after such a check that is read from the graph as it
stood before. Three cases keep them although the driver turned the setting off:
a ledger that cannot be read, a pair of models under `auto_gate=off`, and
`lora_low_rss` after an unfinished check on a graph that had set `slab_weights`
off itself.

`refusal.GUARDS` is the frozen guard vocabulary shared by the refusal sites,
the consent subsystem and the WAIVER row's `target_guard` field. A guard
carries `waivable_now`, the current truth: a guard whose waiver is designed but
not wired stays False and no site may declare it waivable, so no message can
name a card that does not exist.

`tests/test_refusal_classes.py` walks every module, holds the classified sites
in a frozen ledger in both directions, and pins the per-module count of sites
that are not classified yet, so that backlog can only shrink and a new typed
refusal that nobody classified fails the build. Section 7 carries the dated
ceiling.

#### Consent, waivers, and what they can never buy

Consent is explicit this release: a render that reaches a consent point fails
immediately with its typed refusal, the driver registers a pending consent, and
the DGX Monarch sidebar shows one card with one button. The standing
auto-rescue toggle exists and defaults off. Env vars are the headless fallback,
never the primary route. A pending card names the prompt that raised it last,
where the driver can tell which one that was. If a repeat has no identifiable
prompt, the card loses its previous owner and stays available for a person.
A client that acts unattended
(the sweep runner) grants or dismisses only a card its own prompt raised: it
names that prompt in its accept or dismiss, and the driver refuses the click
(409, the card stays) when another prompt has taken the card over since. The
panel and Studio act on a person's click and name no prompt. A completed
action removes only the invitation it answered. Clear and retry checks the
prompt and attached fleet again after acquiring the reset gate and before
saving Always. If the card changes during that save, the setting remains
saved and the driver leaves the new request alone. The memo file
itself fails safe: one the driver cannot read refuses every grant, revoke and
toggle with the file named and changes nothing, and one whose bytes are not a
memo is set aside as
`consent_memo.json.corrupt-<n>` on the next write, which drops every grant in
it ([TROUBLESHOOTING #157](TROUBLESHOOTING.md#157-a-consent-click-says-the-consent-memo-could-not-be-read-or-every-consent-is-gone)).

Four invariants that no consent can change:

1. **Every bypass is audited.** A grant writes a permanent ledger waiver row
   naming what was waived, under which capability context, from which channel,
   before the memo that authorizes it is written. A memo without a row is an
   unaudited bypass and must not exist; a row without a memo is harmless.
2. **A quarantine outranks every consent.** A measured identity-gate FAIL
   quarantines its levers for those artifact bytes in that capability context.
   The quarantine is applied before residency is resolved, the consent memo is
   never consulted for a quarantined combination, and the worker treats an
   explicit `slab_weights=off` as terminal regardless of any consent, so a
   stale or buggy driver push cannot rescue into a quarantined lever. A gate
   FAIL also revokes the class C memos it disproved, so the panel never shows a
   live residency consent for a path the gate has proven unsafe. The revoke
   reads the memo under the same locks as its write: a memo that cannot be read
   at that moment is an ERROR naming the checkpoint and the memo, never a read
   of no grant, since the disproved grant would be live again once a later PASS
   or a protocol change lifts the quarantine. A class K
   accuracy waiver clears a math guard rather than a lever, so a FAIL neither
   disproves it nor revokes it; it stays live and stays stamped. A gate that
   had nothing to compare quarantines nothing: its INCONCLUSIVE denies no
   capacity-rescue consent ("A gate that compared nothing denies no consent",
   below).
3. **A certificate is never a PASS.** The byte-verify certificate attests that
   the bytes compared in the slab are the checkpoint's own: by default at most
   three windows of 4096 bytes in each tensor, and every byte under
   `DGXM_SLAB_CERTIFY=full` (`actor/slab_certificate.py`). It says
   nothing about pixels. When the stock reference cannot load on this hardware,
   the ceremony stays INCONCLUSIVE and the certificate is recorded beside that
   verdict, never in place of it. Certificates and consents never convert an
   INCONCLUSIVE into a PASS.
4. **A consented rescue permits one load; it does not validate the family.**
   It bypasses the
   consequence of the first-load-stock rule for one load. It does not write the
   family memo early, does not add the family to the validated slab set, and does not
   earn the sibling-context stamp, so a later `auto` render of the same file
   uses a different capability context and requires a separate proof.

**Revokes go first.** A grant writes its row before its memo (invariant 1); a
revoke runs the other way round. Revoking one consent, or turning the standing
auto-rescue toggle off (`nodes/consent_standing.py`), changes the memo first
and then writes the revoke row as best it can, since revoking is the safe
direction: after a failure the ledger can show a grant that nothing honours,
never a bypass in force that it calls revoked. Two cases remain, both for the
toggle: a memo whose directory does not sync, and two ComfyUI processes that
share one cache directory. In the first, when the toggle's memo is replaced
but its directory does not sync, the store raises, yet the memo already reads
the new value, so the toggle reads it back, in either direction, and the memo
as read decides: off is off and writes its revoke row, on is on and clears the
eligible cards, each with a 200 that says the setting may not survive a power
cut, and a power cut can then bring the toggle back on while the ledger holds
a revoke row. A memo that still reads the old value answers 503, and an OFF
writes no revoke row. A memo whose bytes are not a memo reads as off, as it
does for every reader, and the next write sets it aside. One the OS will not
let the driver read back at that moment was still replaced, so the change
stands: the toggle answers 200 with the notice, and an OFF writes its revoke
row. For the second: within one ComfyUI process,
changes to the toggle take turns under one lock, so an ON and an OFF that
overlap cannot leave the bypass on behind a revoke row; a post that cannot
take the lock within its bound answers 503 and changes nothing. Two processes
that share one cache directory are not serialized, so an ON in one and an OFF
in the other can still overlap that way. A change past the lock can still wait
on the ledger's lock or the memo's lock after its route has answered that it
timed out. An ON checks the route's deadline again after its grant row, with a
1 s margin, and does not save past it, leaving a grant row that nothing
honours; an OFF that lands late stands, the safe direction, and the driver log
says so once. The memo write after that check keeps to the same deadline: the
wait for the memo's locks ends there, and the file is not replaced past it, so
an ON that is late changes nothing and answers 503. An OFF posted meanwhile
waits its turn for the toggle's lock. If the ON still holds it when that wait
ends, the OFF is refused as another change under way, and the user sends it
again if the ON landed; otherwise the OFF takes its turn and turns rescue off.
A 200 from `POST
/dgxm/consent` whose user must know something (a revoke row not durable or not
written, a setting that may not survive a power cut) carries that text in
`notice`, a new field present only in those two cases. `detail` carries what
it carried before: the words of a refusal and, on a 200 from a clear-and-retry
accept, what the clear did (`nodes/old_model_clear.py`). The panel shows a
notice where it shows a failure, under the toggle or in place of the revoked
row, without "Could not", until the next action on that control or until a
card or grant comes back under that key.

**What an aborted ceremony may take, and from whom.** If a Gate run ends
without a verdict, first-use handling normally disables both residency
optimizations before dispatching the requested render.
`nodes/gate_quarantine_scope.py` limits that change in two ways, and
`nodes/gate_identity.py` limits the push in a third:

- A waivable class K refusal concerns accuracy, not residency. It disables no
  residency setting and sends no worker-policy update. The refusal tag is
  checked against `refusal.GUARDS`; this applies to Sol-Attn and every other
  waivable class K guard. The cached denial retains the class for later
  requests. `authorize_normal_render` still requires a PASS and stamps the
  dispatch stock when none exists.
- An ordinary abort affects only the combination tested. The next combination
  through the graph starts with the graph's requested settings, given back
  before its capacity price reads them. Two entries see less than a sampler
  (`nodes/gate_quarantine_scope.py`). The UNET Loader sees no LoRA, so it goes
  by files: it gives them back only where the graph loads no file the aborted
  check ran on, whatever its `weight_dtype` or LoRA stack. Basic Scheduler sees
  one model, so a pair's quarantine holds there at either of its two. Wired above
  a LoRA node it sees another combination than the sampler and gives them back:
  the sampler then prices with them on, and its cached denial turns them off
  again before the render. The aborted combination stays denied for the session:
  its cached verdict answers each later automatic check, and an Identity Gate run
  on the same graph tests it with the settings off, so a PASS there does not give
  them back. After a restart its next render checks it again. The session keeps one record per graph and at most 16;
  past that, the oldest record gives its graph the settings it asked for before
  it drops, and its own combination reads its denial again at its next render.
- A fault of the Worker fleet is no verdict about the model (since 1.5, a
  reversal on purpose: on the pair one killed actor cost a model its PASS and
  the session its levers). A lost or restarted Worker, a call the actors never
  received, a mesh torn down or replaced under the ceremony, or a Worker whose
  I/O thread is stalled on a stuck read, read by type
  from a closed list in `nodes/gate_fleet_types.py`, ends the ceremony with one
  appended row that withdraws its `RETESTING` row, every process verdict back
  as it was, and no lever taken: the render follows the gate ledger as it
  stood, a PASS standing there included. The Identity Gate node answers with
  the error, after `dgxm restart` with "The Worker loops restarted; queue
  again". This holds only while no comparison has counted against the model
  (inconclusive swap evidence, proof renders that differ, a failed
  cross-residency leg); after one, the abort is an ordinary one. Every proof
  render and swap cycle counts from the moment it returns, so a fault in a
  later call (the stock reference's worker-policy restore, a slab retry's
  cycle, the second slot's cycle) is decided on all of them. Because a
  fault inside a proof leg can come from the fast path itself, the automatic
  path stops checking a combination for the session after two such faults in a
  row once its proof renders began, and renders it on stock residency by
  authorization alone (under FSDP or comfy-managed residency, which have no
  stock, the driver's own class P refusal, naming the Identity Gate node and,
  for comfy-managed, the widget), with one line that says what the render gets;
  a completed ceremony clears the count, and a fault before any proof render (a
  render refused at attach) counts for nothing. Under FSDP the render after one
  such fault gets the fault in its own type, its text carrying one Gate
  sentence (the model, the preset, no verdict recorded, no setting changed, a
  check again next render), except that a typed class C refusal (a refused
  price, a failed delivery) keeps its own words. A render that waited for such a ceremony follows
  the ledger the same way. `dgxm gate --repair` and the consent quarantine read
  the withdrawn pair as absent, through the same `entries_with_integrity`.
  The driver's fault hook marks a lost fleet defunct at once, so the
  ceremony's next call usually meets the driver's own guard, not the fault:
  dispatch, a policy apply and a setup-token read on a defunct handle refuse
  typed (`mesh_setup_state.DefunctFleetError`, raised from the loss the handle
  recorded, `fault_cleanup.FleetLostError`), and both types are on the closed
  list. The whole list: `WorkerDeliveryError`, `WorkerLostError`,
  `MeshAttachError`, `TopologyTransitionError`, `LifecycleBusyError`,
  `StaleSetupGenerationError`, `RetiredRenderHandleError`,
  `PriorTeardownUnknownError`, `DefunctFleetError`, `FleetLostError`,
  Monarch's `SupervisionError`,
  `capacity_quote_errors.FleetQuoteStalledError`,
  `actor.failure.CudaContextPoisonedError`, and the Worker's own
  `actor.worker_io.IoThreadStalled`. That last one is a Worker's answer about a
  read stuck on its I/O thread, and `CudaContextPoisonedError` is a Worker's
  pre-endpoint refusal raised before any GPU work runs because an earlier render
  already poisoned that Worker's CUDA context. Both reach the driver inside
  Monarch's endpoint error (`ActorError`), and they are the only two types the
  ceremony reads through that wrapper: `IoThreadStalled` comes from the file
  identity every proof render checks on each rank (a thread that reads bounded
  sample windows and headers, never loading weights or running the path under
  test), and `CudaContextPoisonedError` refuses before the endpoint body runs at
  all. A fresh sticky kernel fault during the ceremony itself still reaches the
  driver as a plain `RuntimeError`, never `CudaContextPoisonedError`, so it
  keeps today's rule and denies the model. Every other endpoint error is the
  Worker's answer about the call and stays an ordinary abort. Every dispatch on two or more ranks asks the load's price
  before that file identity, so a fault of the fleet can also stop a proof
  render at its price: a held I/O thread answers "stalled" there at once, and
  a lost Worker's wait raises there as anywhere. The price keeps each rank's
  error and refuses class C with the words it always used. That refusal is the
  typed `FleetQuoteStalledError`, a fault of the fleet, when every rank
  answered once, the ranks that priced agree on the bytes, and every rank that
  gave no price either reported the stall itself or failed with an error this
  list places (read by the same `gate_retest.fleet_fault` as every other call
  of the ceremony). A rank that did not answer in time, or failed with any
  other error, does not count, and one such rank keeps the whole price the
  plain refusal and today's rule: a Worker made deaf or broken by the path
  under test must still be read against that path (the reason a plain
  `TimeoutError` and `SampleStallError` are not on the list). The withdrawal
  row and the log name what each Worker met (`IoThreadStalled`,
  `WorkerLostError`), never the wrapper or the refusal, and one render counts
  once toward the two-in-a-row rest, whichever call it stopped. One stuck read
  counts once however many renders it stopped: the Worker names it by its I/O
  thread's random name and the read's place in the queue
  (`IoThreadStalled.read`, the `read` field of a stalled price), and a fault made
  only of reads already counted adds nothing. Another read, another fault beside
  it, or a stall that names no read counts as before. Outside a
  ceremony the price's refusal is the class C refusal it always was.
  Every other type the guards on the ceremony's calls raise is named in
  `gate_retest.NOT_FLEET_FAULTS` with its reason, and a test scans those guards
  so a new type, or a plain error that names a lost fleet, fails it.
- A ceremony on a topology that shards the weights (FSDP), LoRA or not, revokes
  and writes only its own context. A PASS vouches for exactly the storage path
  its check exercised, and the shards are neither Fleet's world-1 path (whole
  model, slab residency, lazy swaps) nor an explicit-on slab sibling. A rank
  that reports slab residency under FSDP is a policy mismatch. A dual-model
  ceremony writes its dual key only in the contexts a dual render reads: its
  own normal-render context and its normal explicit-on slab sibling
  (`gate_dual.authorize_dual` looks the dual key up in the render's own
  context). Fleet renders one model per rank and never reads a dual key, so a
  dual ceremony neither revokes nor writes Fleet's context or Fleet's
  explicit-on sibling. The RETESTING row says in `siblings_from` where its
  explicit-on siblings start, which the consent reader needs now that the
  Fleet context is not always second (`consent_quarantine._copied_here`; a row
  without the field had Fleet second).
- The ComfyUI commit in a Gate row, in a grant and in the check between hosts
  (`mesh_safety.assert_artifact_parity`) is the one the process loaded, not the
  one its checkout is on now. The driver reads it when ComfyUI loads this
  package and a Worker in its bootstrap, before it loads node packs or models
  (`gate_ledger.pin_comfy_commit`), and each keeps it until it ends. A commit
  that could not be read is kept as `unknown`, since a later reading cannot
  name code already loaded. A pull under a running pair therefore changes
  nothing by itself: renders go on with the code and the PASS rows they had.
  The new commit comes with ComfyUI's restart: a fleet is known only to the
  process that attached it, so the next load or render starts new Workers,
  which load the code that is on disk then. A reset of the attached mesh alone
  renews only the Workers, and the check then refuses the next load or render.
  A process that loaded no ComfyUI reads the checkout at each call. Like the
  VAE decode's label, the commit does not prove that the files match it or that
  a module imported later came from it. A Worker with custom nodes disabled
  imports ComfyUI's model code only at its first load.
- The gate ledger's readers take its shared lock for at most 1.5 s
  (`gate_ledger_io.READ_LOCK_DEADLINE_S`), then read without it, so a stopped
  or stalled writer never holds a render; a torn row then reads as damage once.
  A line that stays damaged counts at every read, and each process logs it once
  (`gate_ledger._tell_damage`), because telemetry reads the ledger at every
  poll. An append waits at most 30 s for its exclusive lock
  (`file_lock.WRITE_DEADLINE_S`), and after 2 s one log line names the file and
  the command that shows the holder. When the time is up the row counts as not
  written, as after any other failed append: a first-use check refuses before its
  first proof render, a grant from the panel or Studio is refused, and a waived
  render or a standing bypass goes on, with a line in the log. A write of the
  consent memo waits at most as long for the memo's own lock and then fails. The family
  memo waits 5 s, and the load goes on without the row
  (`actor/store_family.py`). The Gate's report file, which grants nothing, takes no lock and no
  sync, but its writer also ends an unfinished last row before it adds one
  (`nodes/gate_verdict.append_report_row`). Every append syncs the ledger's
  directory inside the lock, after its row, and fails when the sync fails. When
  an append creates missing ancestor directories, each created directory entry
  is synced in its parent before opening the ledger file under a bounded parent
  lock (`gate_ledger_io.DIR_LOCK_DEADLINE_S`). ComfyUI saves through any link
  in its output directory, so the ledger follows those links too, once, when a
  `GateLedger` is made (`gate_ledger_path.real_directory`). The walk that then
  opens the directory follows none, so a folder that a link replaces afterwards
  is refused, and so is a link at the ledger's own name, on both reads and
  appends. A link that cannot be followed is refused as well, by its own name
  and with the reason, never by the name of a good link above it: its target
  may be on a disk that is not mounted, and an append that followed it would
  make the missing folders on the disk below. So is a path that steps up (`..`)
  from a folder that is not there, which the system does not follow either. A
  refused read leaves the quarantine state unknown, so no consent is granted,
  and the guarded residency settings go off for every checkpoint on that Init
  node. They stay off after the ledger can be read again, until that node runs
  again ("What a FAIL takes, and from whom", below). A parent directory this
  account may enter but not list (another owner's, mode 0711) is passed through
  with no lock and no sync, and nothing is created in it; only the ledger's own
  directory has to be readable, because every append syncs it. The process
  remembers nothing about a ledger between appends and holds no descriptor of
  one, so no case needs telling apart: a ledger deleted and made again, or
  moved or hard-linked away and back, by this process or another, has its name
  synced like any other, and a failed sync leaves nothing for the retry to
  trust. The cost is one directory sync a row, measured under 1 ms on the
  development machine's ext4 and one more journal commit on a slower disk; rows
  are written per ceremony, per consent and per waived render, never per plain
  render. A sync that fails after the row is written leaves the row in the file
  (`gate_ledger_io.NameNotDurable`), and later readers read it. A PASS or FAIL
  so read is a real verdict, a RETESTING row denies, an audit row grants
  nothing, and a WITHDRAWN row is honoured, so `record()` and the withdrawal
  answer `NAME_NOT_DURABLE`, neither True nor False, and every message about
  such a row (the ledger's log lines, the capacity stop's sentence, `dgxm gate
  --repair`, the panel's or Studio's answer to a refused consent, the
  auto-rescue toggle's answer either way, a standing or environment bypass's
  audit, a waived render's use row, a rescue load's certificate) says it is in
  the ledger and may not survive a power cut, never that it was not written or
  that the denial stands. A consent whose grant row answered so is refused all
  the same, since no consent may outlive its audit row; a standing or
  environment bypass still applies, as it does when its row is not written, and
  the next bypass writes its row again. A revoke whose row answered so, or was
  not written at all, revokes all the same ("Revokes go first", above), with a
  200 whose `notice` says which. The two capacity certificates answer False as
  before, and the repair stops there with exit 2. A failed fsync of the row
  itself is a plain write failure (False, and the words of a row not written),
  though a new reader may still read the row. A writer that holds the lock
  reads the path again: if it names another file than the one locked (the
  ledger deleted, moved aside or replaced while the writer waited) the writer
  opens the path again, and after 3 such tries (`gate_ledger_io._OPEN_TRIES`)
  fails with no row written. A tool that takes no lock can still replace the
  ledger between that check and the write, and a link in the output path has
  its own name left unsynced, because the append syncs only the folder it leads
  to.
- An ordinary abort on an undeliverable Worker actor (`WorkerDeliveryError`,
  issue #47) sends no worker-policy update: the actors that would take it are
  gone, and the stale mesh refuses every price until it is replaced.

A capacity stop before the proof render is no abort and takes nothing
("Where the ceremony cannot help" below). An ordinary abort leaves the earlier
`RETESTING` row in place. These limits do not clear a measured FAIL:
invariant 2 preserves that quarantine across sessions until the Gate protocol
or package version changes. A legacy unscoped FAIL remains.

**What a FAIL takes, and from whom.** A FAIL disables `lora_low_rss` and
`slab_weights` for that checkpoint combination in that capability context. It
never writes those two levers into the graph's policy dict, which every
checkpoint wired to the same Init node shares. Each dispatch of the failed
combination reads the FAIL back from the ledger, or from the process verdict
cache in the session that measured it, and renders a clone with both levers off
(`nodes/render_quarantine.py`). Another checkpoint on that Init node keeps the
settings the graph asked for and runs its own Gate. Two writes still reach the
shared dict. A FAIL turns `comfy_managed` off for the whole Init node, because
a live worker cannot change that bootstrap policy for one dispatch. A ledger
that cannot be read turns every guarded lever off, because nothing then says
which combination is safe. Because the levers are scoped per combination, two
checkpoints on one Init node can need different worker settings, and a live
sample lease refuses a settings change. A pipelined dispatch whose setup
differs from the live one first collects the renders still in flight
(`nodes/render_submit.py`), as the pipeline does before a ceremony.

For a LoRA stack under an explicitly declared FSDP topology, an abort leaves
`lora_low_rss` unchanged and disables `slab_weights`. FSDP LoRA baking requires
`lora_low_rss` (`actor/fsdp_lora.py`); disabling it would force an unsupported
fallback and make the next render refuse.

**Class K in practice.** The known-wrong guards reuse that whole subsystem and
add one rule of their own: an output produced under a class-K waiver is
stamped. The waiver row carries a mandatory `stamp` field, the per-render
`use` row ties it to the run, and the render result carries the same stamp
back to the driver, so the driver can tell every waived render from a clean
one. The stamp stops at the driver: dgx-monarch returns a latent and ComfyUI's
own save node writes the file, so the PNG is not stamped. Three additional
requirements apply. The card must describe the measured
error so the operator can assess it. The headless variable must name its
guard; a generic truthy flag cannot waive an accuracy check. No class-K kind
is auto-eligible, and there is no accuracy equivalent of the standing
auto-rescue toggle.

#### The residency ladder

Under `auto`, residency is resolved in this order: explicit request, slab for
a validated family, stock if it fits, then an offer to use slab with consent
and a mandatory byte-verify certificate. Stock is the default otherwise.

Comfy-managed residency is a separate, opt-in process setting on the Init node.
It starts ComfyUI's DynamicVRAM and delegates weight placement to ComfyUI.
It has no `auto` value and takes precedence over the request-level choices.
It forces both residency optimizations off and refuses LoRA stacks, FSDP,
dual-model renders, Fleet calls without an exact PASS, and RDMA latent return.
It writes no capacity certificate or capacity audit row because it performs no
byte verification. The Init widget and `cluster.toml` can each turn it on and
an omitted widget leaves the file's value, so every text that says how to leave
it takes its words from `residency_mode.TURN_OFF` or spells them out, and a
test holds each to both places. ComfyUI's dynamic patcher sets no partial-load
flag and its ledger counts only the weights it loads ahead, so Worker status
reports those figures as null rather than as a full load.

Its Gate run tests repeatability within comfy-managed residency. It cannot
compare against classic residency in the same process: DynamicVRAM installs
process-wide instruction patches that cannot be undone. Cross-residency
comparison requires the separate hardware acceptance test in docs/VALIDATION.md.

**Where the yields live, and why it is not in the ladder.** Comfy-managed
residency forces `lora_low_rss` off, selecting the baked hot-swap path. That
path returns before `actor/store_residency.resolve` because the base key
excludes the LoRA stack. A yield inside the ladder would therefore admit
ComfyUI's memory manager into the swap path, where pool pressure has caused
it to overwrite a real weight with a sentinel (docs/VALIDATION.md, rejected
sentinel-backup design). Both yields instead sit in `actor/store_fsdp.ensure`,
which every load path shares, and refuse before `ModelStore.ensure`.

**The bootstrap-policy consequence.** Changing the widget on a live worker
requires an Attached mesh reset: aimdo's inline patches and the patcher rebind
cannot be undone in-process. Failed bring-up also latches refusal. ComfyUI
marks bootstrap complete before bring-up finishes, so a later call would
otherwise return early and run classic residency under a comfy-managed policy.
That fallback could bind a durable PASS to a policy the worker never honored.
A persisted quarantine or a Fleet call without an exact PASS therefore also
refuses; neither can downgrade the running process.

**The loader's log level, and who may read the allocator.** Before 1.5 a
comfy-managed render could stop for good inside its first step when a status
read met it; the stall guard ended it after its budget and the next render
recovered by itself. The loader (comfy-aimdo) hands every log line to a
Python callback and its native level starts at "everything", so once its hooks
are in it calls Python at each device allocation and free, from inside the
call torch makes while it holds its allocator lock. A call into Python needs
the interpreter lock. The Worker's status read asked torch for its allocated
and reserved figures, which takes that allocator lock without giving up the
interpreter lock. The GPU thread then held the first and waited for the
second, and the status read the reverse. Two rules follow, and both ship:

- The bring-up sets the loader's native log level to INFO, as ComfyUI's own
  process does, after the library loads and before its hooks go in
  (`actor/comfy_dynamic.set_native_log_level`). The per-allocation lines are
  dropped inside the library; its warnings and errors still reach the log.
  The bring-up reads the level back from the library after the hooks are in
  and says it in its line (`... native log level INFO (read back as 4)`).
  Nothing in the library but its level setters writes that value, so the one
  read holds for the life of the process.
- No code of the pack reads or changes torch's device allocator on a Worker
  off the GPU thread while a job runs. Every load, sample, decode, unload,
  clear (the decode relief's pool level included), setup, teardown and gate
  cycle runs on the GPU thread under the GPU lock, the readiness exchange and
  the backup agreement inside the sample. The calls that stay off the lock
  (`capacity_quote`, `artifact_identity`, `dual_bake_prequote`,
  `dual_bake_release`, `renew_client_lease`, `cancel_sample`,
  `ack_latent_handoff`) read files, the kernel's figures and the Worker's own
  notes, and never the device. `status()` was the one exception, and now reads
  the
  device only while the lock is free (`actor/worker_status.device_figures`).

The root is the loader's: a Python callback run under torch's allocator lock.
With the level at INFO it can still do that in two places: an error line from
inside a hook, on a failure path, and its page-out callback when it evicts
pages, which ComfyUI hands it only for a model it marks writable (among the
shipped families, Qwen Image 2.1). Neither can meet a status read any more.

**What the second rule cannot promise.** It binds the pack's own code, not
Python's. A garbage collection or a finalizer can free a device tensor on the
actor's event-loop thread while that thread holds the interpreter lock (a dead
cycle that still held one, ComfyUI's own model finalizer), and the free takes
torch's allocator lock. If the GPU thread is at that moment inside one of the
two calls above, the same two-way wait results. It is possible by mechanism
and no record shows it: before the level was set every device allocation
opened that window, and now only an error line or Qwen Image 2.1's page-out
under a memory deficit does. The stall guard still ends such a render in
words and the next render recovers. Closing it for good is the loader's
change: no call into Python from under the allocator lock.

**A class-K guard that blocks the ceremony answers first.** Gate proof renders
ignore accuracy waivers. A class-K refusal therefore blocks every proof
attempt for that combination. A checkpoint's own attention pins in a world of
one GPU meet no guard, so a ceremony there runs every leg with the pins, on
every residency, as the render does. A bf16 or fp16 file under `+fsdp` meets
no guard either, by the shard-build rule in the precision paragraph above.
Stock-capable residency paths can continue to the ordinary render, where an
explicit waiver may apply. Comfy-managed
residency cannot fall back in-process, so it reports the class-K refusal and
card directly instead of asking the user to repeat the same failing proof.

The driver remembers the blocking guard and includes it, its waiver, and the
working settings in subsequent residency refusals. Accepting the waiver clears
only the ordinary render's accuracy guard; it does not authorize residency.
Running that combination requires `auto_gate` off or comfy-managed residency
off. Sol-Attn follows the same separation when it skips its Gate run
([docs/TROUBLESHOOTING.md #84](TROUBLESHOOTING.md#84-a-sol-attn-render-refuses-with-a-waiver-card-or-stalls-on-its-first-call)).

**How a grant reaches the load.** Only the driver reads the consent store.
`nodes/consent_projection.project` copies a valid consent into `worker_args`,
which is published atomically to all ranks and included in the Gate capability
context. Consented and unconsented requests therefore have distinct contexts.
Projection runs before the loader's eager load and in
`nodes/render_preflight.bind_packed_render_model` before topology resolution.
Persisted-quarantine enforcement runs after both and overrides consent.
An unrelated checkpoint gets the graph's original slab setting back, including
an omitted setting that inherits the cluster policy. Handle changes share that
record only while they share the same policy dictionary. A session quarantine
remembers the original request even when it interrupts a temporary projection.

Consent is accepted only when the ledger contains no applicable FAIL for the
exact artifacts and no other durable denial. `nodes/consent_quarantine` uses
the Gate's validity rules: a context-scoped FAIL expires when its recorded
protocol or package version changes; a legacy unscoped FAIL remains.

**A gate that compared nothing denies no consent.** An INCONCLUSIVE row of
this build denies a consent, with two exceptions that hold nothing against
slab residency. One is a ceremony whose stock reference a typed capacity
refusal kept from loading ("Where the ceremony cannot help", below). The other
is a no-material verdict: the gate ran no LoRA stack and no slab residency, so
it says less about a capacity rescue than no row at all, which reads clear.
Its exercised row carries `inconclusive_kind` `no_material`, and the Fleet
and explicit-on slab rows a rendering ceremony writes beside it carry
`no_material_revocation`; the consent read takes either as clear
(`consent_quarantine.compared_nothing`, since 1.5, 2026-12-31). The marker
grants no gate skip: `row_grants_skip` reads only the kind, so those contexts
still run their own gate on first use. A FAIL keeps precedence over both
exceptions. The newest row of each context decides, as for every verdict: a
later no-material verdict in the same context lifts an earlier unproven one,
as a later stock-reference row or PASS does, and only a bound PASS lifts a
FAIL. The explicit-on rows are the exception, because the check never ran
there, and three rules read them. (1) The row such a check writes in an
explicit-on context, of any build, never decides there and never hides what
is under it: where it is the newest row of the context, the read looks
beneath it, past every such row. (2) Beneath it a liftable copy goes: a row
another check copied there (a row stamped by slab-mode equivalence, the
RETESTING row of a ceremony that names the context among its siblings, or the
repair of that row; the row says from which place they start, the second for a
dual-model ceremony, which names no Fleet context, and the third for the others
and for every older row) that, read on its own under this build, is a
denial. Such a guard goes too when a later terminal row of its own version
closed it in that context, whatever source wrote that row. The row that closed
it goes only when it is itself a liftable copy: a repair another source wrote
reads unknown on its own and stays. A FAIL that no longer reads (a stamped one
whose cross leg passed, or one of another version) closes nothing, so another
version's guard it ended stays and reads unknown. (3) Nothing else goes: a row a check that ran there left, so
a ceremony with `slab_weights` on that ended unproven, or was cut off, still
denies the rescue; a stamped PASS, the auto graph's proof that the explicit-on
residency is equivalent; a copy that reads clear on its own, such as a
stock-reference row; and every other row of another build, which reads
unknown as below. A stamped FAIL stands, as every FAIL does, until a later
bound PASS (`consent_quarantine._liftable`, every ledger of up to three events
in `tests/test_no_material_consent_enumeration.py`). One consequence is a
decision: another build's such row no longer hides an own row of this build
beneath it, so an explicit-on check of this build that was cut off, under
another build's check that compared nothing, read unknown through 1.4, so the
load's own scope cleared it, and now denies. Another follows from rule 2: a
check of this build can read stricter than just before it, where its own row
is the later terminal row that closes another source's guard of this version;
that guard read unknown over an own unproven or cut-off row, which then
denies. Rows from another release or source build were never read as denials
here: they read unknown, and the load's own scope then decides.

**What the loader asks the ledger, and in what order.** The loader checks the
ledger before resolving consent and again when applying it. Both checks first
query without a capability context. A FAIL or other durable denial is final
at that stage, because the loader runs before `ensure_live` and cannot build
the Gate's full context.

Only `unknown` triggers a second query using the load's own context. This lets
a clear result for the load override an unknown result from another context.
`live_grant` uses the same fallback only for consents with no context of their
own; otherwise a granted card could be rejected on every subsequent queue.

Gate rows use contexts that this loader cannot construct, and load certificate
rows use a separate audit namespace. The contextual query therefore clears
unknown results except ledger damage. A torn row still blocks consent because
it could have contained a verdict for any context.

**An over-budget load with no stable artifact identity refuses.** Consent
requires a stable fingerprint of the artifact bytes. A checkpoint still being
copied may have none. If the loader estimates that the load will not fit, it
raises a non-waivable class C refusal naming the artifact before resolving
consent. This explicit refusal must bypass the estimator's general error
handler, which otherwise allows execution when estimation fails.

**Where the ceremony cannot help.** If stock residency cannot load the
checkpoint, the Gate has no stock reference and returns INCONCLUSIVE. This is
unproven correctness, class U, rather than measured error, class K.

Before the leg counts as unable to load, it frees what the driver host can get
back, with the two steps the render-site checks take ("The driver frees what
ComfyUI can reload before it refuses", below): it unloads the models ComfyUI
holds there, then asks the actors to release their allocator caches, and runs
the leg once more after each (`nodes/gate_cross_mode.py`). That holds whether
the fleet agreement refused the leg or a Worker's own ladder did, as on one
Spark, where the refusal reaches the driver as remote text and the leg counts it
by `mesh_safety.is_stock_load_capacity_error`. The ceremony's
conditioning is already encoded, and ComfyUI reloads its models when the graph
next needs them. The driver's text encoder counts against the head's stock
price: on 2026-11-04 Flux 2 fp8mixed priced 74.3 GiB against 63.0 GiB there,
with its 33 GiB encoder loaded, on a fresh pair whose head read 97.5 GiB
before the graph ran. Only the last answer counts. Without a LoRA stack this
leg is the whole proof, so its refusal, not the swap cycle, is the reason the
verdict gives.

With active capacity-rescue consent and no LoRA stack, this outcome keeps
`slab_weights` and its required `lora_low_rss` enabled. The consent is the
panel click, the standing auto-rescue toggle or `DGXM_AUTO_RESCUE`, or
`DGXM_ALLOW_SLAB_RESCUE`; each produces the same consent record. Returning to
stock would retry the load already found not to fit. A LoRA stack introduces a
separate unproven path, so both settings are disabled, except that FSDP keeps
`lora_low_rss` as described above. `CAPACITY_CERTIFIED` records that the load's
bytes were compared with the file, by default a sample of each tensor and with
`DGXM_SLAB_CERTIFY=full` every byte, and what memory was available; it is never an
accuracy verdict.

Nor can the ceremony help a request that cannot fit the path it would prove.
Before its `RETESTING` row, an ordinary residency ceremony runs the render
site's capacity checks for the whole request under its own worker policy
(`gate_capacity_stop.ceremony_activation_preflight`). It credits the DiT only
where the residency record (`nodes/residency_record.py`) says this box's
Workers hold it with matching loader options in the slot the model loads
into. A load or dispatch entered the record for it
(the loader node's eager load, a BasicScheduler's sigmas, the no-render path's
load, or a render's dispatch, in flight or returned) and no door through which
every rank's models go came since. A loader node that left its load to the
ceremony wrote nothing, so that DiT is charged, as is a pending load that the
render site's own check cleared a moment earlier, because the ceremony's load
has not happened. That is the render site's one residency rule, the same under
`auto` and an explicit preset.

For ordinary load and render checks, a Worker on the driver host counts
regardless of host order. The FSDP shard discount still requires a single
local rank on the first host. A doubtful placement needs a complete status
reply in physical actor order with a valid store on every actor. Only the
local stores must agree on the model. Independent workers each report rank
zero in a group of one. A local swap also needs a price from every local
actor on the same live setup. Both status and swap claims need the raw
hostname from the local actor's setup report. A configured alias can differ.
Status may carry that name in the host statistics or directly if the
statistics read failed. The driver relies on physical reply order for GPUs
on the same host. Before accepting a local price the driver
checks that the Worker group, setup generation, layout and unload count
still match the quote. A replacement fleet supplies its own reserve and
residency policy. An occupied remote slot needs a readable request key,
but it may hold a different model.

These doors empty the record: the gate's own
unloads, a recycle, a fleet the driver marks defunct and a new fleet in place
of a retired one, a configuration change, a topology change or a failed
setup's rollback, a worker-policy change on which a Worker drops a model (its
`apply_worker_args` reply names each slot it dropped, so an adopted resident
marks nothing; a reply from a Worker of an older build names none, and the
driver's inference, `drops_residents`, answers for it), a hard Clear
VRAM and the capacity rescue's slot drop (the mesh layer announces its doors
through `residency_doors`). So after a hard Clear VRAM or a recycle a
re-queue's checks charge the DiT the Workers dropped, under `auto` and under
an explicit preset alike: a cached loader node does not load the model again,
and the render does. A render that failed or was abandoned after its dispatch
leaves its slot in doubt, since the Workers may hold the old file, the new one
or nothing. So does an all-rank unload that raises, at every site that sends
one (`pending_load_relief.all_ranks_unload`): a Worker drops both slots before
its own cleanup can raise, one rank can drop while another refuses, and a call
refused before it was sent dropped nothing. The next check asks this box's
Workers once for their status. Every local rank must confirm the file and
normalized loader options in the requested slot, with the weights still
on the device. Where no Worker answers the driver charges the file
and says so in the refusal, which names the reset (a Clear VRAM node at
`recycle`), the one remedy that needs no answer from a Worker. A door can
also open after a render was priced and before its dispatch, inside the same
submit: the setup's own route or policy change, the reset that heals a wedged
fleet, or the recycle route on another thread. A price that credited a
resident DiT or counted the bytes a swap would free therefore carries
the record's drop count (`residency_record.drops`) to the
submit, and where the count has moved once the setup is done the submit runs
the checks again before any sample goes out
(`render_preflight.price_again_after_drop`), as the retry after a Worker
restart prices its second attempt. The
checks free what they can first, as at the render site. If one
still refuses, no proof render could finish, so none runs
(`nodes/gate_capacity_stop.py`). The ceremony writes one terminal INCONCLUSIVE
row with the FSDP stop's fields (`cross_mode` `CAPACITY`, a bounded class of
what refused, no measurement) and no `RETESTING` row, publishes no
process-local verdict, and takes no lever. On the automatic path the render
then dispatches on stock residency, because no PASS authorizes more, and the
next request of the combination meets the same check. A resolved FSDP topology
has no stock to fall back to, so there the refusal answers the render, and an
explicit Gate node raises it. The no-LoRA FSDP proof keeps its own clean-reload
price.

**Nothing to compare runs no proof render.** A ceremony on a graph with no
LoRA stack and no slab residency can only end INCONCLUSIVE with nothing to
compare (`gate_inconclusive.classify`), and that verdict grants nothing: the
render that follows dispatches on stock residency. Through 1.4 the ceremony
still unloaded every rank, loaded the file and ran two proof renders at the
user's own shape to get there; an H3 still guide at 896x1152 and 362 frames on
a pair spent 585.8 s on them (2026-11-13). Since 1.5 (2026-12-31) the automatic path runs
the ceremony without its renders where the driver reads nothing to compare
(`nodes/gate_nothing_to_gate.py`): one model, no LoRA stack, comfy-managed off,
no FSDP layout, no live capacity-rescue consent, and `slab_weights` off or
`auto` on a family outside `SLAB_VOUCHED_FAMILIES`, read from the forced family
or the checkpoint header. The driver's read only chooses the path; the Workers
decide the verdict. The capacity stop prices the request first, as above, and
a stop ends there as it does in the ceremony. Then, inside the proof-cohort
attestation before and after, every rank unloads, the fleet agrees the load and
loads the file, and the Workers run the swap cycle on the empty stack. Their
stamps go through the ceremony's own `slab_proof.establish` and
`gate_inconclusive.classify`. A no-material class writes INCONCLUSIVE on the
exercised context alone, with `"no_material_basis": "worker swap cycle, no
proof render"` in the row and the report; the Fleet context and the explicit-on
slab siblings keep what they held, because nothing here proved anything about
them. Any other answer (a vouched family, slab active, a rank missing or late,
any fault) writes nothing and runs the full ceremony, which meets the same
fault in its own words. Later queues read the row as they read a ceremony's,
and TRUST's rule that a no-material skip rests on bound, current all-rank cycle
stamps holds unchanged. The Identity Gate node always renders, because its
output is the proof's latent. The renders' other effects stay on the user's
render: the activation preflight before the gate, and the capacity and backup
agreements on every sample dispatch.

**A placement the ceremony would drop is not made.** The ceremony's first leg
must come from a clean load from the file, so it unloads every rank first. With
an explicit topology the UNET loader would otherwise place the model at node
execution and the ceremony would drop it a moment later and load the file again
(issue #157, a 40.4 GiB file placed twice on 2026-11-06). The loader therefore
leaves the load to the ceremony's first proof render, or to its no-render swap
cycle on a graph with nothing to compare, when a ceremony will run before the
graph's first render (`nodes/loader_gate_defer.py`). It reads the
prompt from the loader to the nodes that render its model, collects the LoRA
stack on the way, and asks what the first-use gate would do for each one; an
Identity Gate node always defers it. Any doubt keeps the eager load: a Fleet
consumer, a node the walk does not know, a linked LoRA widget, a projected
capacity-rescue consent, or an error. A Basic Scheduler (DGX Monarch) also
keeps
it: the scheduler loads the model on the Workers to compute its sigmas before
any ceremony, and the model sampling object it reads comes from a loaded model,
so a graph with one still loads the file at least twice. A file of a family
that `slab_weights=auto` vouches for (Krea 2, FLUX.2) loads a third time when
the loader placed it on slab residency: with neither a PASS nor a
capacity-rescue consent the scheduler is authorized for stock residency only,
and a slab resident does not survive that policy. No trust claim changes: the
ceremony still unloads every rank and loads its first leg from the file, now
once, and a loader-time placement never stands in for that leg. The loader's
own price is unchanged; the deferred load comes where the ceremony's reload
came before, after the driver stack, and the Worker's load-time capacity check
prices it. A deferred load writes nothing to the residency record
(`nodes/residency_record.py`), which records loads and dispatches only when
they run, so the render site counts that load as still to come ("A model load
still to come", below).

**Two windows, not one sum.** The loader checks two peaks separately. The
transient window covers loading against MemAvailable minus the reserve: a
stock load uses about 2.1x the artifact size while host and device copies
coexist. The settled window covers weights at 1.0x plus the driver models and
other memory the graph still needs to allocate. Slab removes the host copy
and its transient peak; it does not reduce the settled graph requirement.

**A still guide's encode and the render activations are alternatives where
the order is proved.** Add Guide encodes in the driver before the sampler it
feeds, and ComfyUI with DynamicVRAM empties its device pool after every node
(the executor's `finally` calls `reset_cast_buffers`, which ends in
`soft_empty_cache`), so the encode's memory is back before rank 0 samples. The
settled window then charges the larger of the two, not both, but only for
guides whose files prove them stills (fewer frames than a clip, as the still
charge itself is proved). The graph must also prove the order: ComfyUI in the
driver returns the pool after every node; no node that uses a model is
upstream of a guide; every node that may sample has every guide among the
nodes ComfyUI is certain to run before it; and no pipeline or fleet sampler is
in the graph. Anything else keeps the sum, and the budget clause and the
guide's line say which was charged and why (`nodes/guide_order.py`). The
admitting path prints no card, so an admitted load logs one line at INFO that
names the rule that ran: the two as alternatives, with what the sum would have
said at the same reading, or both charged together and why. A seam
contract holds ComfyUI to the per-node reset. Where the DiT is already resident
while a guide encodes and the guide charge is the larger term, no activation
charge pads the guide's, so the alternative rests on the guide charge alone.
A still's charge (14 GiB) is read against the real driver's encode by the
release's proof. A clip's (17 to 94 GiB) is read there at two charges, both at
448x256: 5 frames at 17.0 GiB, where the driver rose 1.16 GiB on a warm fleet
and 1.91 in a second run (P2b and H4), and 39 frames at 48 GiB with a 1 GiB
margin, where it rose 1.16 after a recycle (H4L,
[VALIDATION](VALIDATION.md#proof-block-0f133d8)). No clip was read with the DiT
resident where its charge alone would hold the floor, so every clip, and every
guide whose length is declared or unread, keeps the sum. Filed for a later
release
with the cell that would read it: a binding clip guide (448x256, 39 frames,
charged 48 GiB) encoded with the DiT resident, its peak read on the box against
the charge (issue #187).

**A deferred load meets the driver's models.** An explicit preset loads at the
loader node, before ComfyUI builds the text encoders, the VAEs and the encodes,
so its load window charges the DiT alone. Under `auto` the loader defers the
load to the first render, and by then the driver has loaded every model the
graph loads, so that load window charges those models too: the text encoders
at their resident ratio, the VAEs, and any checkpoint or stock UNET the driver
loads itself. Encodes and activations come after the load and stay in the
settled window. Until 2026-11-05 the deferred window charged the DiT alone,
and p-h3-image with the BF16 files, a 37.7 GiB DiT beside an 18.0 GiB prompt
upsampler, passed the loader and refused at the sampler 2.0 GiB short after
the upsampler had run; this price refuses it before anything loads, about
7 GiB on the refusing side. A model only a lazy switch's other branch reaches
never loads, and neither does one that none of the output nodes named by
ComfyUI's queue item reaches (`nodes/graph_live.py`; where the queue does not
say, every output node counts). Two loader nodes of one class with equal inputs are
one load, since ComfyUI answers the second from its cache, except with
`--cache-none` (`graph_live.distinct_runs`).
A graph that the loader admits can still meet the Workers' own price at the
first render, which charges the host copy as well: the render site then frees
the driver's models first ("A model load still to come", below).
Held models credit what ComfyUI holds and no more: it cannot say which files
they came from, so a held encoder stands in for this graph's, never for its
upsampler too. A held text encoder, whose patcher ComfyUI marks `is_clip`,
counts at the 1.144 resident ratio measured on 2026-08-05, which the charge
rounds up to 1.15, and any other held model at its own size, against the
graph's encoders first. Where the size of what ComfyUI holds cannot be read,
held models earn no credit (`loader_graph.credited_terms`). The stack counts against MemAvailable even when no
DiT is left to place. The refusal leads with one plain sentence, the figures inside its
first 200 characters, and then names what would fit, each tried in both
windows: same-stem files on disk here in place of the DiT or a driver model, a
switch whose other setting skips a model, and a pair with the Init node's
topology set to `uly2+fsdp`, whose first render runs the gate's clean-reload
proof. **A remedy is never
one the graph would refuse.** A DiT file is named only when a graph here names
it (the artifact manifest lists it), its kind is one every topology here runs,
and none of the refusals the driver can read before a load applies: the LoRA
route, the FSDP launch, the upstream gate, a pinned kernel off sequence
parallelism. The pair is not offered beside a LoRA. What the driver cannot
prove, it does not name. On the pair `auto` resolves to Ulysses or ring, which
hold the whole DiT on the head, so the pair alone changes nothing there; only
a shard build halves it, and `auto` never picks one (`nodes/graph_load_price.py`).

**A re-queue the loader does not see is priced where it renders.** ComfyUI
keeps a node's output while nothing upstream of it changes, so a re-queue in
the same driver can reach the sampler without running the UNET loader, and the
price above never sees it: on 2026-11-05 a re-queue that switched the
p-h3-image upsampler on rendered unpriced, only because the box had room. The
first DGX Monarch node that renders such a queue, a sampler or Identity Gate
(DGX Monarch), which ComfyUI runs on every queue, runs the same price before
any session or Worker call and at every world, for a checkpoint the loader did
not price in this queue (each price records the ComfyUI prompt id it ran for
and the task id ComfyUI's queue gave that run, since a client may send its own
id and priority twice; where the task id cannot be read, or another prompt has
run beside this one since, the record matches nothing, so the sampler prices
again), under `auto` only, and only for what is not yet held. The DiT is
charged while its deferred load is pending, as the loader memo reads it: Reset
attached mesh, Clear and retry and a Clear VRAM node set to `recycle` drain
that memo for the fleet they stop, a Worker restart drains it only when a
Worker call fails, after this price, and a Clear VRAM node at `soft` or `hard`
does not, so after those two the DiT reads as held here. After a hard clear the
render-site checks that charge a DiT price it under `auto`: the driver
footprint for LTX and MOSS-Image, the MiniMax H3 check, the Wan SCAIL and
Animate 2 check, and for every other family the render memory check, where
sequence or cfg ranks share the render, a Worker runs on the driver's box and
slab was not requested (`render_memory_price.shared_render`). A render of
another family that no ranks
share has no render-site check that charges it. The
driver models are charged beyond what ComfyUI holds, held encoders at their
resident size as above. None of them is in the load window: the encodes have
run, and the DiT loads inside this node's own render, before any other node
runs. So a model still charged is one ComfyUI no longer holds although its
encode ran (the driver unloaded it since, or an earlier queue's output stands
in for it), or one that loads after the DiT places, as the VAE does for the
decode. The settled window keeps them all, since the next queue's encode can
load them again beside the DiT; where that window binds, a small DiT beside
large encoders, the price still refuses for encoders this queue will not load.
The reference and guide encodes have run by then too, and the render
activations belong to the render-site checks that run next, which credit what
the Workers retain and free what ComfyUI can reload, so this price leaves all
three out; charged here, they would refuse a re-queue of a reference-to-video
graph the box had just rendered. Its refusal is the loader's, cards included,
and says which node priced the graph and that the Workers loaded nothing
(`nodes/requeue_price.py`). The cross-rank agreement is not that place: it does
nothing at world 1, where that re-queue ran, and it prices Worker rows, not a
graph. This price comes after the re-queue's own upstream nodes have run, so
what they spend is priced where they spend it, below.

**What a node spends on the driver before the sampler is priced where it
spends, where the loader did not price it.** A re-queue's upstream nodes run
before the sampler: a text encoder or upsampler a changed file or a switch newly
selects loads there, and a guide or reference video ComfyUI no longer keeps
encodes there. A still swapped for a clip at 1344x768 encodes for 94 GiB or
more, which takes the host down (TROUBLESHOOTING #83), and ComfyUI does not
promise to run the loader before such a node on a first queue either. So the
driver prices the spend at the node that makes it (`driver_spend_price.py`):
- **What it prices.** The encode of Add Guide for MiniMax H3, on the canvas and frame
  count it holds, at the loader's guide charge, a clip with 1 GiB more where the
  graph's activation term resolves (6 GiB without DynamicVRAM, below);
  MiniMax H3 Reference to Video with a reference video, at the loader's
  40 GiB; and the stock loader nodes whose
  inputs the loader charges (Load CLIP, the dual, triple and quadruple CLIP
  loaders, LTX's audio-video text encoder loader, Load CLIP Vision, the
  checkpoint loaders and Load Diffusion Model), at what the loader charges for
  those inputs: a text encoder's or a CLIP Vision file at 1.15, a model's
  whole, several files summed. It wraps those
  classes' node methods on the class objects in ComfyUI's node mapping, so
  ComfyUI's own internal reloads, other packs' loaders and every Worker path
  are out by construction; a Worker, by its environment marker, installs
  nothing.
- **The mark, per term.** Where the loader admits a prompt at the loader site on
  a graph it read, it records what it charged for each spend: the guide at the
  room it held for the encode's window (the larger of the guide and the
  activations, or both), the reference encode, and each driver load node's
  files where no held-model credit took them. A wrap steps aside where its own
  spend was charged at a figure at least its own, and logs that once per node.
  A spend the loader charged at 0, such as a guide on a checkpoint whose family
  it could not read, another family's loader in a mixed graph, or a load the
  held-model credit took, is priced live. A mark is keyed by the task id
  ComfyUI's queue gave the run (`PromptQueue.get`'s counter, the key of
  `currently_running`) as well as the prompt id: ComfyUI takes a client's own
  prompt id and priority, checking only their form, so a run sent again finds
  no earlier marks. A client can also have one id in flight twice. ComfyUI tells
  a node the prompt id alone, so the node gets the newest run whose graph holds
  it, and the end of one run leaves the other's marks. Where the task id cannot
  be read no mark matches, and every spend is priced live; the comfy seam canary
  pins the task id.
- **Another prompt voids the mark.** From 0.48.0 ComfyUI's
  `--max-concurrent-workflows` above 1 lets a second prompt run while the first
  waits on an async node, and it takes memory the loader never saw. So a mark,
  and the record that this prompt was priced, count only while the prompt is
  the only one `currently_running` holds and no other has started since they
  were taken: their key carries `task_counter`, which every start moves. A
  prompt that is only queued has moved nothing and voids nothing. Every spend
  is then priced live and, under `auto`, the sampler prices the graph again. A
  price taken once the other prompt has ended counts, so a second pass is not
  priced again. That price credits the DiT from the record of what the Workers
  of its own fleet hold, not from the memo the loader wrote when it admitted a load still to
  come. Where that record cannot say, the refusal does. Nor does the memo of
  what the loader charged for the driver models credit a VAE that has yet to
  load. A prompt that started second, whose loader ComfyUI did not run and
  which asked for no mark before the first one ended, is read as a re-queue:
  the loader's memos credit its DiT and its VAE in this price, as on any
  re-queue, and the render-site check that follows reads the record. The price
  can charge again a text encoder, at 1.15 of its file, or a checkpoint that a
  stock loader loads on the driver, which has run and which ComfyUI has unloaded
  since, as any re-queue's does, and so refuse a render that fits. A queue that
  does not say what ran is taken the same way, and the refusal says which. The
  UNET Loader's own price still reads its memo, so a loader on an explicit
  topology credits a DiT that an earlier or overlapping prompt admitted and
  never loaded; the Workers' own price then decides before the load.
- **When it prices nothing.** Without the running prompt's graph in hand: the
  executing context gives the prompt and node id, and the prompt queue's
  running item with that id carries the graph. And in a graph none of whose
  DGX Monarch UNET Loaders that ComfyUI will run is of a family the loader
  prices a driver stack for.
- **The loader's settings, from the graph.** The loader reads two settings from
  its mesh input, the Init node's output: the family forced there
  (`family_adapter`), which stands over the checkpoint's header and in place of
  one it cannot read, and its floor, `reserve_bytes` of the Init node's
  `uma_reserve_gb` over the configured policy. A wrap holds no mesh, so it reads
  both from the running graph's Init node that the loader's mesh comes from,
  directly or through the lazy switches ComfyUI may run (one reading per Init
  node a switch can pass), by the loader's own rules, over the policy of the
  file the Init node names, read as `get_mesh` reads it
  (`driver_spend_settings.py`). It never reads an attached mesh in the file's
  place: a mesh keeps the contents it was built from until the Init node runs
  again, and ComfyUI can run a spend first. Where the Init node's
  `config_path` is a link, the graph cannot name the file, so the one
  attached, live mesh answers, and with none or several the Init node's own
  reserve stands; a linked `mode` still reads the file, since every mode takes
  the same `[worker_args]` table. Only loaders ComfyUI will run count
  (`graph_live.live_nodes`); where two readings remain, the larger reserve
  stands. A graph with no Init node reads the header alone at the 5 GiB floor;
  a configuration it cannot read leaves the Init node's own reserve.
- **The promise.** A spend whose mark counts is never refused. Any other is
  refused only where it would take the box under its floor
  (`driver_footprint.reserve_bytes`, the loader's) after every rescue that can
  run: the room is MemAvailable plus what this process's torch pool holds
  unallocated, and before it refuses it unloads what ComfyUI holds, as the
  render-site checks do, unless a render is running in this driver or
  `DGXM_DISABLE_DRIVER_UNLOAD=1` is set, and where a live mesh has completed
  setup it also has the Workers release their idle caches. That is a new
  refusal for a queue that today renders only by dipping under the floor. The
  loader's held-model
  credit and its credits for a model a later load drops are not this room's,
  so a spend
  ComfyUI runs before the loader can be refused where the loader-first order
  would have admitted it, for example under an explicit preset with another
  model still in the Worker's slot; the refusal is still true of the box.
  That order is the common one: on 2026-11-13, on a first queue of the shipped
  guide graph in a fresh driver, ComfyUI loaded and ran the text encoder, ran
  Add Guide, brought the mesh up, and ran the UNET Loader last. So on a first
  queue the spends are priced live, unmarked, and the loader then prices the
  whole graph after them, charging the guide it can no longer prevent, as it
  did before. With nothing held, the loader's charge holds every one of those
  spends beside the DiT, the activations and the floor, so a live refusal there
  is one the loader would make at the same reading.
- **The figures, and DynamicVRAM.** On 2026-11-13 a fresh driver's first
  encode, which loads the VAE, raised the driver's figure 0.60 GiB, and a
  5-frame clip at 448x256 with the DiT resident raised it 1.16 GiB against a
  17.0 GiB charge; the same clip on a cached loader raised it 0.44 GiB at most
  and took the box down 0.58 GiB across Add Guide's 0.47 s. Each is a net
  change in a device total read a few times inside the node, so it sets a
  floor on what the encode held at once, not a measure of what it allocated.
  All three were taken with DynamicVRAM on, where a VAE pages in inside the
  encode. There a clip carries 1 GiB more, and the
  encode's charge leaves out a VAE ComfyUI did not hold at the first check: it
  adds the VAE only where ComfyUI held it then and a rescue unloaded it, so a
  trim that frees room for the first figure admits. Without DynamicVRAM the
  encode's `load_models_gpu` copies the VAE to the device, 4.9 to 6 GiB here,
  so a VAE ComfyUI does not hold is charged at every check, and a clip carries
  6 GiB more, as the 2026-08-14 probe read clips 2.8 to 5.45 GiB over their
  charges with the native allocator.
- **The refusal.** Class C under `driver_footprint_preflight`, the driver-host
  guard of the frozen vocabulary, with no card, as its own type, so no consent
  card matching the stock-load family offers a slab load for an encode. It
  names the spend, its charge rounded up and the room above the floor rounded
  down, so a room short of the charge never prints as the charge, says why it
  is priced here (the graph was priced for this prompt, at the loader or the
  sampler, but this spend not charged at its size; the loader has not priced
  this prompt; or another prompt ran beside this one), and that nothing was
  spent. What the driver unloaded or released before it, or why it kept
  ComfyUI's models, it says only where that ran, as every render-site refusal
  does (`driver_unload.py`). Its remedies are a shorter clip, a smaller canvas
  or file, and memory freed on the box; clearing the Sparks frees what the
  Workers hold there. It leaves ComfyUI's node cache alone, so a kept loader
  does not run again for it. A spend it admits logs one line with its charge
  and room. `DGXM_DISABLE_DRIVER_SPEND_PRICE=1` on the driver turns it off, for
  diagnosis. A class another pack registers over one of these names is not
  wrapped, and the first loader price in the process logs a WARNING naming it.
- **Not priced.** VAE loader nodes, 6 GiB at most here, under the floor's
  margin (Add Guide's charge above counts its VAE where it must); image
  references and frame anchors, which the loader charges 0 on every queue by an
  earlier ruling, so a re-queue is no worse than a first queue there (filed for
  a loader charge with its own measurement); LTX's guide and image-to-video
  encodes, ControlNet and IP-adapter loads, and the prompt expander's
  generation, none of them charged at the loader either; and a text
  encoder ComfyUI faults back into a CLIP it already built, which returns the
  box to the state the last render held. The render activations stay with the
  render-site checks.

The loader's reference encode survives its held-model credit, as the guide's
does: it is a transient, and a held model does not show that it has run. A
first queue of a video-reference graph with ComfyUI's models held is charged
its 40 GiB. So is a re-queue that runs the loader again (its DiT or an Init
node widget changed) while ComfyUI serves Reference to Video's output from its
cache, though nothing encodes then: ComfyUI lists the outputs it serves from
cache before any node runs, but only in its executor's own messages
(`execution_cached`), sent to the client and written to the history when the
queue ends. No code in the driver reads them, so the loader cannot tell that
encode from one still to run. On a box short of those
40 GiB the loader refuses such a re-queue; a re-queue that leaves the loader's
inputs as they were keeps its output, and the sampler then prices it without
the encode. LTX's audio-video text encoder loader (`LTXAVTextEncoderLoader`) is
charged for what it loads: its `text_encoder` file as a text encoder, and of
the LTX checkpoint it names only the text projection ComfyUI keeps, read from
the file's header (`nodes/driver_model_charge.py`, cached by path), since with
DynamicVRAM ComfyUI maps the checkpoint and reads nothing else of it (the
embeddings connectors are kept only in ComfyUI's compat mode, which the header
also shows). It was charged the whole checkpoint and no text encoder. Without
DynamicVRAM the safetensors library decides what each tensor holds, which
ComfyUI's code does not show, so there, and where the header cannot be read,
the whole checkpoint is still the charge. On dev `0f133d8` (2026-11-13, one
roomy load of each Gemma 3 12B file beside the distilled fp8 checkpoint, the
first Spark under its clock cap, max 2100 MHz, highest reading 2093 MHz)
the box fell 26.1 GiB against 28.3 charged with the bf16 file (ComfyUI staged
25,440 MB), 2.2 below its charge, and 12.5 against 12.3 with the fp4 file
(11,200 MB), 0.2 above it. A long prompt's encode then took about
3 GiB more on the box, 29.15 and 15.37 at the lowest, which no text
encoder's charge covers and the 5 GiB floor absorbs
([VALIDATION](VALIDATION.md#proof-block-0f133d8)).

**A prompt expander that cannot see the request refuses before the render.** The
MiniMax-H3-Image templates wire ComfyUI's expander chain, Replace Text into
Generate Text behind a lazy switch, read the caption by pattern, and ship it
off. The two shipped templates carry this project's own task prompt and
system prompt in the chain's text boxes, because the text ComfyUI's templates
carry there is MiniMax's and this project does not ship it; the testing graph
keeps both boxes empty. With the switch on and the task prompt box empty,
Replace Text, whose `find` holds the marker, hands on an empty text whatever
the request says, and the expander answers nothing the user asked. A task prompt without the marker
Replace Text fills loses the request the same way, and ComfyUI raises no
error for either.
Neither is a render the user asked for, on any world or budget: the first
spends the expander on nothing and renders from what it wrote or, through
the fallback below, from the request it was meant to improve, and the second
renders something else. So the UNET loader refuses
them class P beside the upstream gate, before the batch preflight, the policy
card, the price and `ensure_live`, and a sampler or Identity Gate refuses them
ahead of its re-queue price, since a re-queue that only flips the switch never
runs the loader. ComfyUI has run the expander by then, as it runs every node
upstream of the sampler, and the refusal still comes before the render. A
Fleet sampler receives no prompt graph, so the loader's call answers for it.
Only what the graph states is read: a Generate Text node ComfyUI is sure to
run for a DGX Monarch sampler, Fleet sampler or Identity Gate
(`nodes/graph_live.py`, its `sure` walk from those nodes, so an expander that
runs only for a Preview as Text beside the path refuses nothing), fed by a
Replace Text node whose text is typed or comes from a Text box and whose
`find`, typed or from a Text box, does not occur in that text. An empty `find`
occurs in any text, even an empty one, so Replace Text then hands on the
request and nothing refuses. Over a task prompt that holds words, nothing refuses
either where the graph states an empty request, or one that the task prompt
already contains. The live walk
keeps both branches of a switch it cannot decide, the safe side for a price;
here that side would refuse a render whose expander is off. So the sure walk
follows a switch's branch only when the switch states its choice, typed,
through a Boolean box or through Compare Text over texts the graph states, and
follows no input that a node's own class declares lazy, the Branch node's among
them. It still follows what feeds a switch's own `switch` input, which ComfyUI
must run to choose.
That is what keeps the refusal standing in the shipped graphs. An answer with
no caption falls back to the request through an If/Else whose `switch` reads
Compare Text over the expander's answer, so with the outer switch on and a
request to expand, the expander runs whichever way it goes. An empty request
skips the expander through one more If/Else whose
`switch` is Compare Text over the trimmed request box. The graph states that
text, so the walk reads the choice as it reads a typed one: an empty request
runs no expander and refuses nothing. A graph wired another way and
one the read fails on refuse nothing (`nodes/expander_prompt.py`).

**A declared shard build is priced as a shard.** Both windows charge the whole
file, which is what a stock load places, and under a `*+fsdp` preset no rank
ever places it: each holds `file/world`, and the streaming build assigns
file-backed rows into shards rather than copying the file, so it retains no
legacy arena either. The loader node charges that placement one rank's share
times `driver_footprint.FSDP_SHARD_BUILD_FACTOR`, plus the pinned bounce
buffer the build allocates, and drops the arena term; the text encoder, the
VAEs, the reference encodes and the activations are unchanged. No world past 2
has been measured, so a larger one is charged the pair's half of the file
(`driver_footprint.fsdp_shard_fraction`), and the note on the card gives that
half beside the `1/world` a rank holds. Five facts
decide it, all on the driver before any RPC: the preset declares fsdp, the
world resolves to 2 or more, the driver host holds one of the shards and not
several (`gpus_per_host` is 1; a host running two ranks holds two shards, and
a `this_host()` mesh runs the whole world in children of the driver process,
so both keep the whole-file price), the header reads a full-precision kind, and
comfy-managed residency is not requested. An fp8 or int8 file that meets the
other four takes FSDP2's direct wrap, which moves each block at full size: it
is charged the Worker's own figure, 1.2 times the file at its load window
(`capacity_fit.fsdp_required_bytes`), and the file afterwards. Anything else
keeps the whole-file price, because a share applied
to a placement that is not a shard build admits what the box cannot hold. An
`auto` preset keeps it too, even where the auto table would resolve to fsdp:
the price reads the declared preset and never the resolved topology, so the
unresolved reading is the one that charges more. Slab policy does not enter
it: `worker_env.slab_mode_effective` is False under FSDP, so a sharded rank
takes no slab whatever it asked for. This moves the price and not the decision
rule: the refusal is the same class C, at the same window, and names the share
and the world it priced. It offers no slab card, since a sharded load uses no
slab (`fsdp_load_price.slab_blocker`). The render site's driver footprint and
MiniMax H3 checks charge a load still to come at the same figure: both call the
loader's rule (`nodes/fsdp_load_price.py`, `fsdp_shard_world`) with the
loader's own worker args, so one
load has one price at both sites, and wherever the rule proves no shard build
both charge the whole file. The factor assumes the shard build's bounce
copy is deployed on every box that loads; without it a rank pays about twice
its shard and this charge is too low. Under `auto`, residency is resolved against the validated slab set before either window is estimated. A family outside that set loads through stock and is charged for the host copy. So is any load with `lora_low_rss` off, whatever `slab_weights` says: the Worker turns slab off without it (`actor/comfy_bridge.py`), and every driver price reads that rule from one place (`residency_mode.slab_request`). Both windows also charge the absolute 5 GiB host floor, as the
operator's reserve when they set no larger `uma_reserve_gb`.

**Slab residency is priced.** `capacity_fit.slab_load_fit` charges the file
plus a host-memory floor, capped by the arena a stock load would retain.
Without a LoRA stack the slab estimate therefore never exceeds the stock
estimate. With one it can: the bake is charged on top, and a stack whose
targets the header cannot map is charged as a second copy of the whole file
(`capacity_lora_bake.lora_bake_bytes`). Every slab selection checks this
estimate before returning; `preload_capacity_check` checks it
again immediately before entering ComfyUI.

**A loader dtype cast is priced.** File size does not bound the copy a
`weight_dtype` cast builds (an fp8 file cast to bf16 doubles), and until
2026-11-05 the stock probe therefore made no claim on a cast, so every price
that read it admitted the load with no figure: a cast DiT was admitted on a
head with 12.2 GiB available against the 60.9 GiB this rule now charges it.
The header does bound it. `capacity_fit.cast_resident_bytes` charges every
16- and 8-bit float tensor at the cast's width, fp32 and fp64 at no less than
their stored size (ComfyUI keeps some fp32 islands live through a cast), and
every tensor of a quantized layer, one with a `weight_scale`, `scale_weight`
or `comfy_quant` beside it, at its stored size, since ComfyUI's quantized
operations keep that payload. The stock price charges that copy in place of
the file, beside the host copy at the file's own width and the floor, so a
cast that keeps the width charges what an uncast load charges. That host copy
is unmeasured for a widening cast: ComfyUI builds the model at the cast's dtype
before it copies the weights in, so a cast that widens may place more than
this charges. A header the
parser cannot read is charged the file times the target width, the most a cast
can build, since no castable element is narrower than a byte; the file's own
size would understate a bf16 cast of an fp8 file by half. A cast load that
does not fit offers no slab rescue: a slab load under a cast keeps the cast
copy in an annex beside the file, so it saves nothing, and for the same reason
the explicit slab path refuses a cast. Compilation can block that path even
when `slab_weights=on`. For a compiling family such as H3, stock placement
applies with a cold or matching warm family memo. For an eager family such
as LTX the Worker can keep slab with a warm memo, so the driver leaves
that cast unpriced. A forced family bypasses the memo, which makes a compile
request select stock even for LTX. Header and adapter checks still apply.
An explicit stock refusal offers no slab rescue for a cast. The driver's
own loader windows take the same figure where the load runs stock: the cast
copy in place of the file in both windows and the host copy at the file's width
in the load window, with no slab rescue, and no file twin or shard build named,
since each would price another copy. Before this rule a cast stood the
loader's check down whole, its driver stack included. A vouched slab,
comfy-managed or FSDP load under a cast still makes no claim, at
the Worker or at the loader, because the staging those paths do under a cast
is unmeasured.

At render time a pending stock cast uses the same placement estimate.
For H3 the later sample needs the settled copy plus packed activations and
the existing reserve. SCAIL and Animate2 compare the settled copy and
reference and pose activations with available memory. Neither sample
includes host staging. A matching resident already reduces available memory.
The activation checks still run where no cast price is available. These are
estimates, and the widening-cast staging limitation above still applies.

**One absolute host floor.** The stock price, the slab price, the
comfy-managed capacity check and the driver's own two windows all charge
`capacity_floor.ABSOLUTE_HOST_FLOOR_BYTES`, 5 GiB, the largest round figure that
refuses no recorded leg that rendered (the reasons are in `capacity_floor`). It
does not scale with the artifact, because the room ComfyUI asks for beside the
weights does not. It does not promise a whole model: a Worker at its default
reserve of 8 GiB needs 8.8 GiB or more left for that. With two floors, one residency admits on a box what another
refuses, and the driver admits a placement its rank would refuse. The
floor is a lower bound on the room kept, never a cap: a larger
`uma_reserve_gb` wins in the driver's two windows and in the slab price, where
the arena a stock load would have retained caps it. No leg that ran clean is
refused at this floor: `tests/test_driver_footprint_preflight.py` re-prices the
driver's recorded legs against the shipped constant rather than a literal.
FSDP uses the same floor in its shared worker, agreement, and clean-reload
arithmetic, and its final worker capacity check re-takes that kind-aware price. The
stock path re-takes `stock_load_fit`, including the host copy and the floor,
rather than a bare-file check. The driver's own loader window remains a
separate, conservative shard-plus-bounce estimate against the same reserve.
The pair rendered through the bf16 streaming and fp8mixed
direct-wrap FSDP capacity checks, and a stock load on one box refused class C before any
load (docs/VALIDATION.md, capacity-admission acceptance). Direct production guard checks under real memory pressure
passed for the final stock capacity check after an initially successful resolution,
the unpinned managed capacity check, and both driver windows at about 4.54 GiB of
projected remaining headroom. No weights were loaded. These checks establish
guard integration, not a full natural loader race, render under pressure or
capacity-coefficient measurement ([scope](VALIDATION.md#memory-calibration)).
Campaign runs also exercised INT8 stored-byte FSDP for Krea2,
Chroma and Ideogram4. Those runs confirm execution, not the 1.20 full-file
bound or its floor.

**Memory estimates by residency.** Each internal residency choice must have a memory estimate and a row in this table.

| rung | what it charges | file and function |
|---|---|---|
| `comfy_managed` | one resident copy, or 2.3 times the file where ComfyUI stages through a pinned host buffer (measured on the tested Spark pair), plus the floor | `actor/capacity_quote._managed`, then `capacity_fit.managed_required_bytes` at `actor/store_residency.preload_capacity_check` |
| `explicit`, `vouched_auto` | the file plus a capped floor, plus the LoRA bake's stray transient where `lora_low_rss` and a stack are both set; a target the header estimate cannot map, or a key in a form it does not know, prices the whole file; `explicit` refuses a loader dtype cast, which this price cannot measure. A LoRA change on the slab the slot already holds is charged the new stack's files, the working room of one key and the same floor at the fleet agreement, whichever slab rung loaded it, because the store swaps it in place and loads no file; a quantized kind that pads its weights is charged at least the stray transient | `actor/capacity_quote._slab_rung` over `capacity_fit.slab_load_fit`, itself over `capacity_lora_bake.lora_bake_bytes`, taken again by `actor/store_slab_admit.admit`, then by the exact backstop `actor/store_slab_admit.admit_bake` once the real patch set is built |
| `consented_rescue` | the same, after both probes ran | the consent branch of `actor/capacity_quote.price`, over the same `capacity_fit.slab_load_fit`, taken again by `actor/store_slab_admit.admit` |
| `explicit_stock`, `stock_fits` | the file plus the host copy it is placed from (2.1 times the file in all), plus the floor; the store places every weight at load time, so this is the whole peak. Under a loader dtype cast the copy the cast builds replaces the file, and the host copy stays the file's. A swap over the slot's own stock resident is charged that price less the resident's GPU copy at the fleet agreement, because the store drops it before the load; a LoRA change on a stock copy of the same file is the same credit, 1.1 times the file plus the floor, whether the store re-applies the stack in place or, when that would first copy the model off the GPU, drops the copy and loads fresh, and a change to a stack of the held stack's own files is also credited ComfyUI's backup of its weights, up to that host copy and net of the new stack's own LoRA files, while that backup is held (a backup given up for the sampler credits nothing, and the change loads base and stack fresh); the Worker's own ladder prices after its drop, with no store snapshot, and never applies a credit | `capacity_fit.stock_load_fit` over `stock_required_bytes` and, for a cast, `capacity_fit.cast_resident_bytes`, re-taken by `actor/store_residency.preload_capacity_check`; the credits are `capacity_lora_bake.credit_stock_swap` over `actor/worker_capacity._resident_bytes` and `capacity_lora_bake.credit_hot_swap` over `actor/store_bake.swaps_in_place`, whose in-place or fresh choice is `actor/store_bake.copies_off_the_gpu`, and `capacity_lora_bake.held_backup_credit` over `actor/worker_capacity._backup_bytes`, net of `capacity_lora_bake.stack_file_bytes` |
| an FSDP launch | bf16/fp16: this rank's shards plus one block; fp8/int8 or an unreadable kind: the conservative full-file bound; every case includes the floor. A LoRA change on the shard this rank already holds is charged the new stack's files, the working room of one key (at least the one block's share) and the floor at the fleet agreement, because the store swaps it in place and builds no shard | `actor/capacity_quote_fsdp.fsdp_rung`, `adapters/fsdp.fsdp_load_capacity_check`, and `actor/store_residency.preload_capacity_check`, all over `capacity_fit.fsdp_required_bytes` |
| the gate ceremony's clean reload | the same kind-aware FSDP figure, against each rank's MemAvailable plus its resident shard pool (torch reserved, capped at one share) | `fsdp_reload_price.price_fsdp_clean_reload`, crediting `fsdp_reload_price._rank_credit_bytes` |
| the driver host's own stack | the transient and settled windows above, one rank's share where a shard build is declared; under `auto` the transient window carries the driver models the graph loads | `nodes/loader_preflight.preflight_loader_footprint` and `nodes/render_preflight`, both over `driver_footprint.estimate_driver_footprint`, which prices a declared shard build through `driver_footprint.fsdp_shard_build_bytes` |
| every rank at once | the leanest rank's row, before any rank allocates | `capacity_agreement.collect` and `capacity_agreement.decide` |
| a model in the way | nothing: it prices no load, it decides whether a refusal offers a clear, from what a clear would give back on each short box | `old_model.rank_gain`, `old_model.fleet_offer` and `actor/actor_footprint.arena_bytes` |

The prices with no slab rescue (the FSDP shard build, a classic LoRA stack's
read and the comfy-managed load) take the refusal's "What would fit" from their
own measured block (`actor/wall_remedy.py`), in each of the Worker's checks and
on the fleet card alike. A quote row carries no words for it. The sharding
check reads memory for itself, so when it refuses, the block takes the lower of
its own reading and a new one, and the figures show memory that fell in
between. The block does not carry `uma_reserve_gb`, so the comfy-managed
refusal prices slab over the 5 GiB floor. A file size is named at the price
that refused, because half the bytes are no remedy where the smaller file is
priced higher.

CPU tests require `actor/capacity_quote.UNPRICED_RUNGS` to stay empty. They also compare this table's internal residency names and function names with the source, rejecting missing rows and stale function references. ComfyUI's sample-time memory accounting is separate from these residency choices. A slab or an FSDP shard runs ComfyUI's full load once its weights are
resident (`actor/resident_ledger.declare`), and a
stock load does the same (the stock row above), so the sample-time load does
not ask again for memory the box already holds. A stack still pending under
the baked hot-swap residency keeps ComfyUI's sample-time load, and the
`partial_load_divergence` guard still refuses a render whose ranks load
partially.

**Slab capacity refusals offer no slab consent card.** Slab is the final
residency option; consent cannot resolve its memory shortfall. A model
loaded earlier and still in the way is another matter: when a clear would make
room, the slab refusal offers the Old model in the way card below, because the
fix is a reset, not a consent.

**The driver frees what ComfyUI can reload before it refuses.** The render-site
checks (`nodes/render_preflight`) read MemAvailable on the driver host, where
ComfyUI's own text encoder, VAEs and other loaded models count as spent
although ComfyUI reloads them on demand. Before one of those checks refuses,
`driver_unload` unloads every model ComfyUI holds in the driver process through
ComfyUI's own model management, reads MemAvailable again and runs the checks
again from the one that refused. An actor keeps the last render's activations
in its allocator cache for the next render, and on the driver host those count
as spent too. So if a check still refuses and the render's mesh is live and set
up, the driver asks every actor to release its allocator cache (the Worker
`clear_vram` endpoint at `soft`, which unloads no DiT and drops a resident
decode VAE, §5.6) and runs the checks
once more from the one that refused. Only the last answer refuses, and it says
what was unloaded and released and the readings around each step, which keeps
the class C rule of offering the fitting strategy first. Each step runs at most
once per render, once more in the identity gate's stock reference leg
("Where the ceremony cannot help") and once more for a model load still to come
(below), only after a check refused or, for that load, the Workers' own price
read short, never while a render, a result lease or a Worker call is live in
the driver, and never reaches a Worker
resident or ComfyUI's node output cache. "Live" is read on the fleet attached
now (`driver_unload.busy_reason`): ComfyUI caches the Init node's output, so
after a reset a graph still carries the mesh the reset stopped, whose handle
keeps the reset's own teardown mark. A mesh with a confirmed stop has no
process left and holds no work, so it is not read; the fleet attached in its
place is, and the actor trim goes to that fleet. A mesh whose stop was not
confirmed is still read, since its Workers may be alive. With two live meshes
on one config the check reads the one `recycle_drain.attached_fleet` finds
first, as the swap credit's question does. The loader windows take the first
step only, after the swap credit (below): before a loader refuses it unloads
ComfyUI's models, which ComfyUI reloads on demand for the text encoder and
VAEs the graph still needs, or, where ComfyUI holds no model, releases the
allocator cache it kept, and prices the load again. They do not ask the
actors to trim. The agreement below credits a Worker resident that a load would
replace only where the drop was measured: the GPU copy of the slot's own stock
resident, never the arena a stock load retains, which an in-process unload
returns only at the allocator's purge (below), and never a slab resident that
another load replaces. A slab resident does hold MemAvailable: on 2026-11-05
the drop of a 33.02 GiB Flux 2 slab freed its shared memory within 2 s, and
MemAvailable rose from 49 to 88 GiB. Two stock loads over that slab were
admitted with no refusal that day, so no credit for replacing one has been
needed yet ([VALIDATION](VALIDATION.md#capacity-checks-2026-11-05)). A LoRA
change on a slab or a shard of the same file replaces nothing: the store swaps
the stack in place, one key at a time, so the agreement prices the change
itself (`capacity_lora_change.py`). It does so only where the store's snapshot
says it swaps in place. Another file, another dtype, a base baked with no
un-bake record, a stack whose files cannot be sized and `slab_weights=off` keep
the whole price. The row carries both figures, `in_place_bytes` and
`fresh_required_bytes`; the driver reads no file for this: it recomputes the
second from the same row, on a slab from the file size, the floor and the stray
figure, on a shard from the file size and the number of ranks, and refuses a
row whose figures do not agree. If the change then has to fall back to a fresh
load, the store drops the slab first and its own ladder prices that load whole.

**A pending stock load can need more than the driver estimates.** On
2026-11-13 on dev `40af2d7`, the first-use check deferred placement under
`uly2`. The driver staged p-h3-image's text encoder and prompt upsampler
(about 25 GiB) first. The head's Worker priced
stock placement of the 37.7 GiB BF16 file at 84.1 GiB against 74.0 available.
The agreement offered slab rescue, the check could not complete and the
render was refused ([VALIDATION](VALIDATION.md#proof-block-40af2d7)).

The render-site checks now charge the file on a deferred load even under
an explicit preset. With automatic slab policy, the footprint can omit
the transient host copy that stock placement needs. In a synthetic BF16
case at the same budget both driver estimates fit before pending load
relief. Stock placement still costs more than the available memory.
Automatic policy offers slab rescue subject to consent. Explicit stock
refuses. These CPU checks stop before dispatch.

With topology set to `auto`, the loader already charges the text models
beside the load. Under an explicit preset, the first-use check can defer
placement until after those models load. A reset can leave placement
pending too when ComfyUI reuses the cached loader node. Since 1.5 a last
step at the render site, after the checks and before the gate or dispatch,
prices a load still to come (`nodes/pending_load_relief`) with the Workers'
own price function and inputs against this box's MemAvailable:
`capacity_fit.stock_load_fit`, with a loader cast mapped as the Worker maps it,
or `slab_load_fit` where `slab_weights` is on outright, with the LoRA stack's
bake under `lora_low_rss`. Under `auto` a vouched family is priced stock, the
larger price, since the Worker prices a file stock until its family memo,
which the driver cannot read, vouches it. A stock load's LoRA stack with
`lora_low_rss` off, whose classic bake the Worker prices from its own store
(under `lora_low_rss` its stock price takes no LoRA term), and an option the driver
cannot map are never read as a fit: they go to the Workers.
Where that reads short it asks the Workers on this box the agreement's own
read-only quote, with the model's own spec and LoRA stack
(`pending_load_relief.model_spec`), and where one of them says its price refuses the load or
offers the slab card, it runs the rescue above: unload, then trim. Under
`auto` the fleet sets up at the first render, and before setup no quote can be
asked; a status read can, and where it shows every rank on this box holding no
model, the local price stands for the Worker's own and the driver unloads (no
trim: the actors are not set up). A fleet stopped by a reset with none attached
in its place left no process behind, so the next one holds nothing too. With no
quote, though, only the smallest price any fresh Worker could choose may stand
for the Worker's (`pending_load_relief.no_quote_floor`, a table of what is
known): the slab price wherever a fresh Worker may place the load on slab
(slab asked for, with `compile_dit` or not, or a vouched family under `auto`,
since its family memo is persisted), the stock price only where slab is
impossible (`lora_low_rss` off, `slab_weights` off, or `auto` on a family forced
with `family_adapter`, a vouched one included, or on a known family
outside the vouched set), and none for a setting or family it cannot place.
Where that price fits, or an input could not be read, the step frees nothing
and reads nothing. It
refuses nothing. Whatever the rescue freed, the render goes on to the ranks'
agreement, which offers the card or refuses as before. A load is still to come
unless the residency record holds the checkpoint in its slot (from an eager
load or a render's dispatch on this box's Workers), under `auto` and an
explicit preset alike, so an explicit preset's deferred load is one; inside
the gate's capacity check that check says itself whether the load ran. When
every rank's models go (an
identity ceremony's clean reload, the no-render path, the slab proof, the
cross-mode reference, the FSDP cleanup, a rescue's dropped slot, a hard Clear
VRAM, a topology change or a failed setup's rollback, a worker-policy change
on which a Worker reports a dropped model, a configuration change, a fleet the driver marks
defunct, a new fleet in place of a retired one) or a reset or restart stops the
Workers' processes, the load is
still to come again whatever this process placed before (ComfyUI's cached
loader node does not place it again), whatever the capacity check says, and it
stays so until a load completes: a render that returns, the loader's eager
load, a BasicScheduler's sigmas or the no-render path's load. The drop also
empties the residency record (`nodes/residency_record.py`, the one record every
check reads), so the checks that refuse charge it too, under `auto` and an
explicit preset alike, after a recycle or a Worker restart as after a hard
Clear VRAM. The record is kept per fleet, by the configuration a fleet was
built from (`mesh_runtime.fleet_key`), because two cluster files keep two
fleets attached in one session: a model that one fleet loaded is never credited
to the other, and a drop empties the record of its own fleet only. Every load,
price and unload names its fleet, and so does every door of the mesh layer
(`residency_doors.announce`); the drain after a stopped fleet means the one its
door named just before. When a render comes back to a fleet, what that fleet
was last known to hold reads as "may hold", so its own Workers are asked once
before it is credited, and it is charged in full when they do not answer. The
loader's own memo of the files it priced ends each entry with its fleet for the
same reason, and the same drain empties it for that fleet only. A check that
reads it does not clear it, since the load it lets through may still fail. The
no-render path, which loads with no render, runs the same step between its
unload and its load agreement. So a render whose model a load or an earlier
dispatch put in its slot asks nothing. Where the record does not know what the
Workers hold (a retry after a failed or interrupted render, a swap), a render
that reads short pays one quote with a 10 s deadline, or before setup one
status read, and frees nothing unless the Workers would stop the load. The step
comes after the checks that refuse, so a render they refuse is refused in the
same words and never reaches it. It covers a local mesh and a one-box fleet as
it covers a pair, since it frees only the driver's box and asks only the
Workers there. A busy driver asks nothing. It leaves a dual-model request,
comfy-managed residency, an FSDP preset and a driver on a box with no Worker to
the checks that price them today. A rank on the other box cannot be helped from
here: its load waits on what its own Worker frees.

**ComfyUI in the driver reads the box as it is.** The checks above are the
pack's own and read MemAvailable. ComfyUI has readers of its own in the driver
process, and on unified memory one of them is wrong. comfy-aimdo, which places
every weight of a DynamicVRAM model, reads MemAvailable from `/proc/meminfo` on
an integrated Linux GPU, against a floor of a sixteenth of the device clamped
to 2 and 8 GiB (7.6 GiB on a Spark). ComfyUI's Python
`model_management.get_free_memory` reads `torch.cuda.mem_get_info`, which on
GB10 follows MemFree: a few GiB once the page cache is full, with tens of GiB
available. With DynamicVRAM on that reading does not place weights. With it
off, ComfyUI's classic loader reads it to choose which models to unload and,
under `--disable-dynamic-vram`, how much of a model to load. It sets how many
images a VAE takes in a batch, whether SeedVR2's VAE decodes tiled, whether
stock sampling runs cond and uncond in one forward, when the allocator cache is
flushed and the free figure the UI shows, so those choices moved with the page
cache, and a VAE's result for an image depends on the batch it shared. At node
import the pack replaces the device-free term of that function with MemAvailable
less comfy-aimdo's floor (`driver_uma_memory.install_driver`), on Linux and
only where the driver's CUDA device reports itself integrated, the gate the
actors' correction uses (TROUBLESHOOTING #12). Every other device and the
allocator's cached-free bytes stay ComfyUI's own. The floor is the driver's
alone: an actor's loads are priced before a byte is read, and nothing prices a
VAE batch. `DGXM_DISABLE_DRIVER_UMA_MEMORY=1` leaves ComfyUI's reading in
place. What the reading alone does not settle: a batch whose estimate is most
of the box (six 2048 views in one VAE batch are priced at 82.8 GiB) would
still split by what the session has available. The next rule settles that for
encodes. `dgxm doctor`'s `driver memory reading` row says which reading the
running driver has, from the driver's own `/system_stats`.

**The driver encodes a batch of images one image a call.** Any rule that
divides memory by an estimate moves when memory moves, and a VAE's result for
an image depends on the batch it shared. Only one split never depends on
memory: one image. So on the same GPUs as the reading, and by default,
`vae_encode_item` runs an image VAE's encode of N images as N calls of
ComfyUI's own `VAE.encode` on one image each, joined in order. Each call's
batch count is 1 whatever memory reads, so a graph's conditioning is one
fixed tensor at every size and in every memory state, and image i's latent is
what stock gives for image i alone. Three things bound it:

- **Encode only.** `VAE.decode` is not wrapped, and neither is
  `VAE.encode_tiled`: measured with the UltraTex VAE on a Spark, a decode gave
  the same result in any batch, and one image a call cost up to 12 percent.
  No other VAE's decode was measured, and its batches still follow the
  reading. A video
  VAE's frames are one item along time and stay one call. The test for an
  image VAE is stock's own: `VAE.encode` treats the first dimension as
  separate items exactly when `latent_dim` is 2, or 3 with `not_video` set.
  An audio VAE can have a 2-D latent too; it takes a waveform, which is no 4-D
  image batch and stays whole for that, and most also carry `extra_1d_channel`
  (MiniMax H3's does not). A VAE that lacks one of the three
  attributes is left whole.
- **It steps aside, it does not break a render.** A call with arguments this
  version does not know, a batch it cannot slice or results that are not one
  image's latent each (another type, shape, dtype, layout or device) hand the call
  back to stock's whole batch, once and for the life of the process, with one
  WARNING. An error ComfyUI itself raises on an image (out of memory, a
  cancelled prompt) is passed on, and so is running out of memory while the
  results are joined: nothing runs again after either, no larger whole-batch
  encode follows under the same pressure, and the rule stays on for the next
  batch. The surface canary holds the call's shape and the canary runs the
  rule's test on ComfyUI's real `VAE`.
- **It is not what a box without this pack gives.** A stock ComfyUI with room
  for the whole batch encodes each image beside the others and gets other
  bits (one BF16 step on most values). A single image matches either way. A
  stock render and a DGX Monarch render in the same driver take the driver's
  conditioning, so they compare on the same bits.

Measured on a Spark with the UltraTex VAE (2026-11-11, 4 and 6 images at 1024 and
2048): one image a call took 0.86 to 0.96 of the whole batch's time and peaked
at 2.28 GiB, where six 2048 images in one batch took 12.41 GiB. The same
measurement is why decode is left alone: its results were identical either
way and one image a call took 1.00 to 1.12 of the batch's time. On the FLUX.1
and Chroma autoencoder an encode is slower this way: 1.115 and 1.142 of the
batch's time at four and six images at 1024. Each image's latent equalled
stock's own there, on FLUX.2's VAE and on Qwen Image 2.1's; no time is on record
for those two ([VALIDATION](VALIDATION.md)). `DGXM_DISABLE_VAE_ENCODE_ITEM=1` on
the driver turns the rule off; the reading's switch does not. The driver
publishes the rule's state in `/dgxm/telemetry` (`driver_rules`, read for
each answer and never cached with the rest of the payload), and doctor's
`driver memory reading` row repeats it: on, off by the switch, or stepped
aside.

**Before a decode priced above free memory, the driver frees what the decode
needs.** ComfyUI prices a VAE decode and asks its loader for that much room.
With DynamicVRAM on, every model in the driver is dynamic, the loader unloads
none of them for another dynamic model and logs `0 models unloaded.`, and the
decode runs whole anyway, because its batch is at least one item. On a
discrete GPU the allocator then fails at the card's limit and ComfyUI falls
back to tiles. On unified memory nothing fails until the kernel does. On
2026-11-12, in two one-GPU video renders on a DGX Spark under its clock cap
(max 2100 MHz, highest reading 2093 MHz), a decode that ComfyUI prices at
16.1 GiB, 18.1 with its
reserve, started with 6.7 GiB read as free, used 9.3 and took the box to 6.7
GiB available while the driver held 32 GiB of text encoders no later node
needed; and a decode priced at 5.2 GiB, 7.2 with the reserve, started with
4.9 read as free and took the box from 12.5 to 7.8 GiB. The prices are the
ones the relief's own line printed for the same two decodes on the next
build. No fault followed either. Both graphs set `lora_low_rss`
off, which on those builds kept ComfyUI's weight backup on the Worker
through the render (section 5.5 gives when it is now given up); rerun on a fresh
fleet, the first graph read a low of 11.63 GiB with nothing given back, 11.41
with the driver's memory reading switched off (so the reading is not what
took the box down), and 34.47 with the Spark's default `lora_low_rss`. A
driver that has run other graphs first holds
their text encoders too, which is ordinary use. So on the same GPUs as the
reading, with DynamicVRAM on, and by default, `vae_decode_relief` wraps
`VAE.decode` in the driver. When the decode's price plus ComfyUI's reserve
exceeds what ComfyUI reads as free, it calls ComfyUI's own `free_memory` for
that requirement, as ComfyUI's classic loader does there, keeping every model
loaded except the text encoders. ComfyUI frees just what the call needs from
the text encoders it holds, in its own order, and a DynamicVRAM model gives
up pages without being unloaded where that is enough. Then ComfyUI's decode
runs. Whenever the relief acts, whatever the text encoders' free returned,
the driver also asks the Workers for memory they hold idle. Until
2026-11-13 it asked only where the decode was still priced above ComfyUI's
reading after the free; on two held pair renders that day the free met the
price on that reading (7.3 GiB free against 7.2 needed, ComfyUI's reading
being MemAvailable less its own floor), the Workers were never asked, and
the first Spark read 10.3 GiB through the decode. The ask is one call of the
trim the driver unload already makes (`driver_unload.trim_actors`, every actor's
`clear_vram` at `pool`), which empties each Worker's device pool and collects, and drops
nothing. A Worker keeps the pool its sampler grew reserved after the last
step, 6.4 GiB on record beside a driver whose decode then took 2.4 to 4.4
(a pair, 2026-11-13, the first Spark under its clock cap, max 2100 MHz,
highest reading 2093 MHz: the box read 4.29 GiB at that decode). The call goes to the fleet attached NOW:
the driver keeps only a weak note of the fleet it last submitted to, and
reads the one attached in its place if a reset retired it
(`vae_decode_relief.serving_now`). It never runs under a sample: the relief
does nothing while one of the driver's samplers runs, the Worker takes the
call under its GPU lock, and the claim on the mesh's render session fails
within seconds where a pipelined render owns it, after which the decode runs
as before. The relief's line always ends its Worker clause with one of three
things: the Workers released (with MemAvailable on each side), they were not
asked and why, or no fleet was attached to ask. On dev `fd03947` (2026-11-13,
a pair, both boxes held, the backups kept by the switch, the first Spark
under its clock cap, max 2100 MHz, highest reading 2093 MHz) two Worker
actors released their idle pools, MemAvailable went from 14.8 to 21.0 GiB,
and the first Spark's decode low read 16.08 GiB where it had read 10.34
without the ask ([VALIDATION](VALIDATION.md#proof-block-fd03947)). Eight things bound the relief:

- **Only text encoders are freed in the driver.** By an allow-list, not a deny-list: a text
  encoder is the one kind of model ComfyUI marks for certain (`is_clip` on its
  patcher, set in `comfy.sd.CLIP`), nothing samples with one, and every gain
  on record is one (24 and 7.7 GiB in the first record, 6.3 in the second). A
  diffusion model, the VAE in hand, another VAE, CLIP vision, a ControlNet, an
  adapter or a model patch is never touched, whoever calls, from whatever
  thread and whatever sampler. A text encoder on another device than the
  decode's is left too, since ComfyUI's call frees on one device. What the
  Workers are asked for drops no model either: their device pools at the
  level `pool`, which keeps a Worker's own decode VAE.

- **The trigger is ComfyUI's own.** The price is `VAE.memory_used_decode` and
  the requirement is the one `load_models_gpu` computes from it
  (`minimum_inference_memory`, `extra_reserved_memory`), both called and not
  copied, against the reading ComfyUI takes a moment later. It is the state in
  which ComfyUI itself logs `0 models unloaded.` A decode that fits costs two
  calls and nothing else. The VAE's own weights are left out of the trigger:
  DynamicVRAM places them against its own budget.
- **It computes nothing that reaches the picture.** The wrapper calls ComfyUI's
  decode with the caller's own arguments in every path. A decode of several
  images takes `free / price` images a batch, as it always did, and that free
  figure already counted what DynamicVRAM could evict
  (`ModelPatcher.get_free_memory`), so the count barely moves. A decode of one
  item (every video, every single image) takes a batch of one before and after.
  But two VAEs choose how they decode one item by the free memory they read, in
  every ComfyUI from 0.45.0 to 0.50.0, on one machine without this pack too.
  SeedVR2's is decoded whole or tiled as its price fits, and its tiles and
  slices are sized by the same reading (`comfy/sd.py`,
  `comfy_decode_estimate_is_reliable` and `preferred_decode_tile`;
  `comfy/ldm/seedvr/vae.py`, `_plan_pass`). MiniMax H3's takes the tiles of a
  row in smaller groups when little is free (`comfy/ldm/minimax/vae.py`,
  `_decode_tile_row`), which changed values in fp16
  ([VALIDATION](VALIDATION.md#split-decode-6f90cb91)). The relief raises that
  reading, so for these two it can change the choice, towards the one a machine
  with room takes. Freeing changes no weight: ComfyUI faults a page back, or
  loads a model again, with the same bytes when a node next asks for it.
- **Never while a sampler runs.** Preview nodes call `VAE.decode` at every
  step, and a stock sampler in the driver is nothing the pack's own render
  tracker sees. So `comfy.samplers.CFGGuider.sample` is wrapped with a
  process-wide depth count, the relief does nothing while it is above zero,
  whichever thread the decode comes from, and the decode wrapper is never
  installed without that guard. ComfyUI runs the nodes of one prompt
  at a time, also with `--max-concurrent-workflows` above 1, so a process-wide
  count loses nothing. A sampler that builds its own loop and
  never reaches `CFGGuider.sample` is not counted; for that one the allow-list
  is the whole protection, and it is enough.
- **Its tests of "in use" are its own.** The render-site unload asks
  `driver_unload.busy_reason` because it drops every model and calls the
  Workers. The relief frees text encoders alone. While a fleet is attached it
  calls every Worker too, but only for its idle device pool, under the Worker's
  GPU lock and with the mesh's render session claimed. It does not ask that check: on
  2026-11-12 the check read "a call to the Workers is still in flight" after a
  render had finished (a stopped mesh's handle after a reset, fixed in the
  same release), and a relief that leaned on it would go dead exactly
  where a decode follows a render. The sampler guard and the allow-list are
  the whole test. A render on the Workers uses no model in the driver's
  process.
- **It honours the unload switch and DynamicVRAM off.**
  `DGXM_DISABLE_DRIVER_UNLOAD=1` means the driver unloads none of ComfyUI's
  models on its own, and the relief then keeps everything. With DynamicVRAM
  off ComfyUI's classic loader already unloads for the decode, and unloading a
  classic model on unified memory copies it first, so the relief does nothing.
- **It adds room; it does not bound a decode.** It frees what ComfyUI prices,
  and ComfyUI's prices have run above the use in every record (16.1 GiB priced
  for the decode that used 9.3). With nothing idle the decode runs as ComfyUI
  runs it, and one line says so. The Workers are asked for nothing but their
  idle device pools, and only once the driver's own text encoders have given
  what they can or where it holds none: the one Worker call there is reaches
  every box, though only the driver host's Workers share the decode's memory.
- **It steps aside, it does not break a decode.** If a call it makes raises,
  ComfyUI's own decode answers then and for the life of the process, with one
  WARNING. A VAE that cannot price its latent is that decode's matter alone.
  ComfyUI's interrupt passes through.

What it costs when it acts: a text encoder that gave up pages faults them
back, or loads again, when a prompt's text next changes; an unchanged
prompt's conditioning is cached. On dev `e77694c` on 2026-11-12, with the
first Spark under its clock cap (max 2100 MHz, highest reading 2093 MHz), the
free returned 19.0 GiB of available memory before the first of the two
decodes above and 5.2 GiB before a later one, and the box read 13.0 GiB at
its lowest where it had read 6.7; with the relief switched off the same
render read 6.2 GiB. A render with one word of its prompt changed took 12.8 s
longer than one whose conditioning was cached, which is the encode with the
encoder the relief had partly freed, plus its relief
([VALIDATION](VALIDATION.md#release-build-low-memory)). `DGXM_DISABLE_VAE_DECODE_RELIEF=1` on the driver turns the
relief off, for diagnosis; the reading's switch does not. The driver
publishes its state beside the encode rule's in `/dgxm/telemetry`
(`driver_rules`), and doctor's `driver memory reading` row adds a clause only
when it is off, stepped aside or not installed. `VAE.decode_tiled` is not
wrapped (it is already the bounded form) and neither is `VAE.encode`
(TROUBLESHOOTING #12).

**The driver opens a text model's cache where ComfyUI builds no queue for it.** The
launcher and the unit in STUDIO pass `--disable-async-offload`. From 0.48.0 on
ComfyUI keeps the key and value cache of a Qwen3.5 text model, and of others
that write text, in weights that DynamicVRAM can move out of GPU memory and back
(`KVCacheModel`, `comfy.ops.WritableWeight`). Such a weight may be opened only
after ComfyUI has made it ready, and ComfyUI does that in the queue that loads
the next layer ahead of time. With the option, and with `--deterministic`, it
builds no queue (`make_prefetch_queue`), so Generate Text ended in "Writable
weights require prefetch" at the first layer. At node import
`driver_text_generation` wraps the method that opens one layer's cache
(`comfy.text_encoders.llama.FixedKV.cast`).
Where a weight of the cache is one that ComfyUI moves and nothing has made it
ready, ComfyUI's own `pin_modules` runs first and `cleanup_prefetched_modules`
after the layer, as ComfyUI does it for Qwen-Image 2.1's cache
(`PrefixCache.layer`). Those are the conditions under which ComfyUI raises, so a
queue that ComfyUI builds, a cache that stays in GPU memory and a ComfyUI before
0.48.0 run as they did, and no switch is offered. The queue itself is not built
in ComfyUI's place: it would also load the text model's own layers ahead and let
ComfyUI record and replay each layer's GPU work, and neither runs with these
options today. So each step runs every layer's work anew, without ComfyUI's
recorded replay; what that costs against a driver without the options is not
measured. ComfyUI's errors are passed
on, and the weights are released first. The canary runs ComfyUI's own Qwen3.5
forward over such a cache, and warns once ComfyUI no longer needs the correction
([TROUBLESHOOTING #164](TROUBLESHOOTING.md#164-generate-text-fails-with-writable-weights-require-prefetch)).

**A Worker makes room for its CUDA context before it creates one.** The
rules above are the driver's. This one is the Worker's, because the context
is made there: a Worker's first CUDA call is ComfyUI's import of
`comfy.model_management` inside `comfy_bridge.ensure_comfy`, which every
setup reaches by one door, `worker_env.setup_impl` (an attached Worker, a
local mesh and a respawn alike). No endpoint that runs before setup touches
CUDA: status and `clear_vram` both say so and return early. On a GPU that
shares the host's memory the NVIDIA driver needs free memory for a new
context, and the page cache does not count: on 2026-11-12, on a DGX Spark,
three Worker starts failed in `cuDevicePrimaryCtxRetain`, with 1.52, 4.61
and 8.85 GiB free while 44.7, 47.4 and 50.8 GiB were available, and the
kernel log read `NV_ERR_NO_MEMORY` from the driver's allocation of the
context's main buffer. Other starts made their contexts with 8.87 GiB free
and with 10.6 or more, and later ones with the step switched off did so
with 5.13 and 4.25, so the failure is intermittent and the record gives no
line. Each failure came while a program held tens of GiB (a test hold).
Reading files does not by itself bring the box there: 260 GiB of model files
read with nothing held left 26 to 28 GiB free, and the context that
followed was made with 10.6 to 11.5 GiB free. An ordinary GPU allocation
meets the same answer from the kernel and gets past it: the same day a
Worker that was already up began a model load with 2.4 and then 1.8 GiB
free (30 GiB available), the kernel logged the driver's `NV_ERR_NO_MEMORY`
once with no context line, and the load went on and the render finished. So
the step belongs before the first CUDA call and nowhere else: a load
recovers by itself, and the context's main buffer does not.
`actor/context_room.py` holds two rules for it.

- **Room first, then the context at once.** Setup calls the bootstrap through
  `context_room`, which reads `/proc/meminfo` before the bootstrap runs.
  With 16 GiB free or more it does nothing else. With less, and 21 GiB or
  more available (the 16 GiB mark and the 5 GiB floor), on a GPU that shares
  the host's memory, it writes to anonymous memory in steps of 1 GiB up to
  16 GiB, holds every
  step, and releases all of it together. The kernel gives page cache back to
  serve the writes, and the release leaves that memory free. Before each
  step it checks that the step leaves 5 GiB available, and stops if not. It
  locks nothing. The amount is the mark and not the mark less what is free:
  a process's first writes take the free pages, so writing 7 GiB on a box
  with 5 GiB free leaves about 7 free afterwards. Free memory does not stay
  free, since any file read on the box turns it into page cache again. So
  torch is in the process before the writes (a Worker has imported it by
  then; the step makes sure), and straight after the release the
  Worker makes the context itself by the call ComfyUI's import makes first
  (`torch.cuda.mem_get_info`); the bootstrap then finds it made. Under
  comfy-managed residency the Worker makes no context of its own, because
  stage A of that bring-up runs in the bootstrap and stays ahead of the
  context: the room is made, the bootstrap's import makes the context a
  moment later, and memory freed can be taken again in between. There the
  bootstrap reads free memory once more just ahead of that import and logs
  it, so the record has the figure the driver met.
- **The gate asks the driver library, not torch.** Whether the GPU shares the
  host's memory is the CUDA driver's device attribute
  (`cuDeviceGetAttribute`, `CU_DEVICE_ATTRIBUTE_INTEGRATED`), which answers
  from a device handle with no context. The pack's other gates read torch's
  device properties, which is right where a context exists; before one, no
  torch call is known to make none. The reading comes first, so a start with
  room makes no driver call either.
- **A refusal in words behind it.** If the context cannot be made for want
  of memory, at the Worker's own try or in the bootstrap before
  `comfy.model_management` has imported, the Worker raises a class C refusal
  (`ContextMemoryError`, guard `gpu_context_memory`, no card: no consent
  makes memory free) that says what
  failed, what is free and what is available on its box, what the make-room
  step did or why it did nothing, and what to do. It carries the Worker's
  rank, and the driver names the box of any error a Worker raises at setup,
  as it does at a load (`worker_box.name` in
  `mesh_setup_transition.ensure_setup`, from the rank whose answer was the
  error, which covers a Fleet's actors too). Any other error passes on
  as it was raised. On a pair the refusal is not prompt. The rank that
  cannot make its context raises before it joins the group
  (`worker_env.setup_impl` calls the bootstrap ahead of
  `dist.init_process_group`). The driver awaits the answers in rank order,
  a slice of `SETUP_POLL_S` (2 s) at a time, and between slices asks each
  later rank, with no wait, whether it has answered; Monarch's
  `Future.get(timeout)` leaves an endpoint's future running on a timeout, so
  the passing path reads the same answers in the same order. Where the head
  (rank 0) failed, the driver has its refusal at once. The sibling is by then waiting to connect to the store the head
  never opened; that wait holds the sibling's GPU lock (the connect has a
  600 s limit and then tries again), the rollback's `teardown_group` call
  queues behind it on that lock, and the driver raises the refusal, opening
  "On the head, this Worker could not start on its GPU", only when the rollback
  reaches its own limit (`rollback_cleanup_s`, 600 s). On 2026-11-12 the raw
  error took 610 s to show that way, and the
  driver logged that the rollback had timed out. Where the sibling failed,
  the head has opened its store and waits for the sibling to join. The
  driver reads the sibling's refusal within a slice of its return, logs at
  WARNING that the rollback waits, and rolls back; the rollback's
  `teardown_group` call queues behind the head's wait at its store (600 s
  from the head's own start). That rollback keeps what the setup's limit
  had left on top of its own, so it ends no sooner than it did when the
  driver awaited the head to the setup's limit first, and the driver then
  raises the sibling's refusal, opening "On the sibling, this Worker could
  not start on its GPU", where 1.4 raised a bare timeout (not run on a
  pair). Ending the head's wait at the
  sibling's failure is a change to the setup protocol and is not in this
  rule. The remedy it names is a reset of the attached
  mesh after memory is freed: no record shows a second try in the same process
  making a context, and a setup that failed leaves the Worker marked as not
  torn down until a reset or a teardown settles it.
- **It fails open, and it has one switch.** A fault anywhere in the step is
  logged once and the bootstrap goes on as before. `DGXM_DISABLE_CONTEXT_ROOM=1`
  on the Worker (in its `worker.env`, then a recycle:
  [CLUSTER.md](CLUSTER.md#setting-a-worker-side-variable)) turns the step
  off, for diagnosis; the refusal stays. The worker loop's environment filter lets that name through to the
  actors (`cli/worker_process_env.py`). One line in the Worker's journal
  says what the step did whenever free memory was short, and the Worker's
  status carries the same (`context_room`: the GiB touched, the seconds,
  free memory before the step, after the release and at the context, and
  whether the Worker made the context at once or left it to the bootstrap).

The mark is 16 GiB because the record gives no safe figure under it: a
start failed with 8.85 GiB free, and none on record has failed with more.
16 keeps about 7 GiB over that, at no cost on a roomy start.

What it costs when it acts: about 4 s, and up to 16 GiB of page cache that
files must be read into again. The Worker's unit sets no memory limit, so
the reading is the box's. On hardware (dev `48e0509`, 2026-11-12 and 13, the first Spark under its stability clock cap, max 2100 MHz, highest reading 2093 MHz), every start with under 16 GiB free was lifted to about 16 GiB
free and made its context: eighteen starts, on one GPU and on the pair, from
1.1 to 15.8 GiB free, each in 3.8 to 4.2 s. The context
was made at once where the Worker makes it, and under comfy-managed
residency through ComfyUI's own start a moment later, with 16.7 and 16.8
GiB free when it asked. The lowest available memory inside the step was
6.83 GiB. Every load that followed went on or was refused at its price, so
ComfyUI's import is content with a context made before it. Two
comfy-managed renders then stalled for another cause
([VALIDATION](VALIDATION.md#found-on-dev-48e0509)), which dev `45e07cc`
answers ("The loader's log level, and who may read the allocator", above). With the step switched off the failure did not come
back in four tries, so the refusal has no hardware row and CPU tests hold
it ([VALIDATION](VALIDATION.md#worker-context-starts)).

**A LoRA stack's classic bake has a price, and where it does not fit the
Worker bakes in place if the identity gate allows.** With `lora_low_rss` off a
Worker bakes a stack ComfyUI's classic way: the slot is dropped, base and
stack load fresh from the host, and ComfyUI keeps a host backup of every
patched weight (the Worker now gives it up before the first step where a
whole load leaves the sampler short: section 5.5). The stock price (the file, the host copy it is placed from and
the floor) had no term for the stack. On one GPU of a DGX Spark under its
clock cap (max 2100 MHz, highest reading 2093 MHz), 2026-11-12, as the rise of the Worker's GPU figure
over the same model's load with no stack, and what stays after a soft clear:

| checkpoint and how its patched layers bake | stack on disk | patched weights | switch | rise | stays |
|---|---:|---:|---|---:|---:|
| LTX 2.3 scaled FP8, ComfyUI's classic bake | 7.08 GiB | 1660 (18.07 GiB) | off | 12.34 GiB | 10.65 GiB |
| the same, a smaller stack | 0.305 GiB | 480 (12.0 GiB) | off | 5.03 GiB | 3.40 GiB |
| MiniMax H3 INT8 ConvRot, cast-time math | 1.82 GiB | 208 | off | 1.21 GiB | 0.12 GiB |
| Qwen Image plain FP8, classic bake | 0.79 GiB | 720 | off | 0.84 GiB | not read |
| LTX 2.3, its own stack baked in place | 7.08 GiB | 1660 | on | 8.28 GiB | 0.47 GiB |
| LTX 2.3, the smaller stack baked in place | 0.305 GiB | 480 | on | 2.25 GiB | 0.62 GiB |

The latents are the same with the switch off and on, for both LTX stacks. The
rise follows how many weights the stack patches and not the stack's size
(the two LTX stacks are 23 times apart in size and 2.5 apart in rise): the
line through the two LTX points is 2.06 GiB plus 6.34 MiB a patched weight.
The first row's load was priced at 50.9 GiB and used 8.7 GiB more than that
price allows above its floor. No code on the classic path keeps a buffer for
a patched layer. The memory that stays is the allocator's own reserve and not
live tensors: after the classic load the Worker read 22.5 GiB allocated
against 34.2 reserved, and after a soft clear 21.8 against 32.5. The price
does not depend on it.

The rises above are what the term was drawn from. A second set of rows, read
the same day on the same hardware, is what a load with its stack and its
render took from the box after the Worker's price line, against what the
stock price (no term) promised it would take. It says which formats the term
is true for:

| checkpoint, patched keys, how it loaded | the price is read | reading | low | took | the stock price promised | short by | now charged |
|---|---|---:|---:|---:|---:|---:|---:|
| Wan-Animate 2 INT8 ConvRot, 1261, loaded partly and baked whole by the partial-load route | after the file | 44.6 | 10.97 | 33.6 | 32.6 | 1.0 | 2.05 (6.95 with a reserve under 8) |
| the same stack, loaded whole | after | 46.7 | 7.29 | 39.4 | 32.6 | 6.8 | 2.05 (6.95), see the INT8 rule below |
| the same whole load on a roomy box | after | 95.7 | 57.80 | 37.9 | 32.6 | 5.3 | 2.05 (6.95), the same rule |
| MiniMax H3 INT8 ConvRot, 208, whole | before the file | 50.9 | 7.73 | 43.2 | 41.0 | 2.2 | 4.7 |
| the same, the base held | after | 51.5 | 9.25 | 42.3 | 41.0 | 1.3 | 2.8 |
| Qwen Image plain FP8, 720, whole | before | 49.1 | 10.19 | 38.9 | 40.0 | none (1.1 to spare) | 2.8 |
| the same model, a second stack of 240, partly and the route | after | 50.0 | 10.74 | 39.3 | 40.0 | none | 2.0 |
| that stack loaded whole on a roomy box | after | 98.6 | 60.19 | 38.4 | 40.0 | none | 2.0 |
| LTX 2.3 scaled FP8, 1660, whole, the base held | after the file | 75.9 | 20.32 | 55.6 | 45.9 | 9.7 | 14.2 |
| the same stack into an empty Worker | before | 74.2 | 11.7 | 62.5 | 45.9 | 16.6 | 21.2 |
| the same 7.08 GiB file listed twice, empty Worker | before | 82.4 | 12.87 | 69.5 | 45.9 | 23.6 | 28.3 |
| the same file, 480, whole, the base held | after | 58.2 | 10.46 | 47.7 | 45.9 | 1.8 | 5.5 |
| Wan-Animate 2 BF16, 1261, whole, the second Spark's Worker of a pair | before | 113.6 | 36.21 | 77.4 | 64.1 | 13.3 | 11.9 |

(GiB.) **Which reading a price is held against matters as much as the
charge.** The Worker reads every LoRA file of a stack into host memory, one
read for each entry, and holds them through the bake. A price read before
those reads (a load into an empty slot, and every quote) must charge the
files; a price read after them must not. The second happens when the slot
holds the base: the store tries its hot swap, which reads the stack to count
what it would copy, declines, and the fresh load's walls then read a box
those bytes have already left. Both happen in ordinary graphs: the records
hold graphs that load the base bare and then change the stack in one
prompt, and graphs that load base and stack in one step; each run's own log
says which (one load line, or a bare load and the declined swap ahead of the
stack's price line). LTX's rows show both, 7 GiB apart, and the file listed
twice took 7 more.

The charge went through two versions that this table refutes. The first charged
the line and the files for every format on both readings, and refused seven of
the recorded loads (four of them at the readings this table shows), among them
the shipped Wan-Animate 2 template's
own pair (INT8 ConvRot with its LoRA, `lora_low_rss` off) at a reading of
44.6 against a price of 49.5, and the LTX load at 68.5 against 72.1. The
second took the per-weight share off INT8 and the files off scaled FP8 on
both readings, and came up short on four: the whole INT8 load by 4.1 GiB on the
tight box and 2.6 on the roomy one, and the two LTX loads into an empty Worker
by 2.4 and 4.7. A test holds
every row against the price (`tests/test_classic_bake_records.py`): it must
admit each reading on record and cover what the load took plus the floor,
and each earlier version fails it by name. Two rows, the same stack loaded
whole on a tight box and on a roomy one, do not assert that cover, and say
why: that whole INT8 load takes about 4 GiB more than its price promises at
the default reserve and still leaves the floor, because ComfyUI places that
model whole only from a reading of 45.1, where 39.4 taken leaves 5.7, and
places it partly under that, where the low-RSS route carries it. Those rows
assert that, and that with a reserve under the recorded one the price
covers the whole load by itself. Three rules follow.

- **The term** (`capacity_classic_bake.py`). The line lies above both LTX rows
  of the first table: 2 GiB plus 7.5 MiB a patched weight, 5.52 and 14.16 GiB
  for the two stacks that rose 5.03 and 12.34. The weights are counted from the
  checkpoint's and the LoRAs' headers, which give the Worker's own counts
  for both LTX stacks (1660 and 480); a patched bias counts as a weight, a
  stack that cannot be mapped charges every weight, and a checkpoint whose
  header cannot be read is charged as the largest stack measured (1660
  weights) and its files. What a classic price adds is the term for the
  format, and the stack's files where the price is read before them:
  - **The files.** Each file as often as the stack lists it, on a reading
    taken before the Worker reads them; none on a reading taken after
    (`stack_on_host`). "After" is a fact the store holds, not a matter of
    when freed memory returns to the box: the declined hot swap hands the
    store the stack it read (its patches, which reference the files' tensors
    and nothing of the model; `in_place_fallback.note_stack_read`), and the
    store keeps them alive through the drop of the old model and both walls
    of the fresh load that follows in the same call. Each wall asks at the
    moment it reads. The fresh load lets them go just before it reads the
    files again, so the two copies never stand together, and
    `ModelStore.ensure` lets them go on every way out, so a refused or
    failed load leaves the box as it found it. A stack let go before a wall
    reads is charged its files, and so is one held only in part: what is
    held must be the files' own bytes (at least 0.98 of them), which it is
    for every recorded stack and is not for a LoRA with tensors the model
    does not patch, such as text-encoder keys. This comparison needs a complete
    file total. If any size is missing, the fresh bake, its in-place alternative
    and the price after a clear still include each known read once. An incomplete
    total cannot prove that the held patches account for the whole stack.
  - **Scaled FP8** (an FP8 weight with its scale or ComfyUI's quant record
    beside it): the line. It leaves 3.7 to 5.0 GiB above take plus floor on
    the four LTX rows and on three more runs of them, whole loads all, so
    this price too covers the whole load by itself at any reserve.
  - **INT8 ConvRot**: the fixed 2 GiB and 4 MiB a patched key, with one
    recorded exception. Loaded whole, ComfyUI's classic bake keeps the host
    copy of every patched weight as its backup (17.8 GiB of the Worker's
    memory against 1.5 after the bare load) beside the same bytes on the
    GPU and the sampler's working memory, and the larger stack took 39.4
    GiB, 6.8 over the stock price; placed partly and baked by the
    partial-load route, which frees that backup, 33.6. The share makes the
    price cover the whole load: 44.5 after the file and 45.2 before it for
    the shipped Wan-Animate 2 template. It is a fit through that one whole
    load (0.1 GiB to spare), not a mechanism.

    **The exception, and its record.** ComfyUI places a model whole only
    when its free reading is at least the model, the Worker's reserve and
    its own estimate for the latent (`load_models_gpu`: model + reserve +
    max(0.8 GiB, estimate)); under that it places the model partly, which
    on one GPU the route carries. A whole load therefore starts with the
    reserve still free, and what it then takes beyond ComfyUI's accounting
    comes out of the reserve. That was read once: on Wan-Animate 2's INT8
    ConvRot file at the default reserve of 8 GiB, ComfyUI placed the shipped
    template whole only from a reading of 45.1, the load took 39.4, and so
    it ended with the reserve less 2.3 GiB: 5.7, above the floor by 0.7.
    (The 2.3 is about 1.8 that the load holds beside the model, its backup
    and the sampler's memory, and about 0.5 by which the sampler's 6.7 GiB
    passed ComfyUI's estimate of 6.2 for that clip.) So for that model, at
    a Worker reserve of 8 GiB or more, the share is not charged
    (`reserve_keeps_floor`): the price is 39.6 after the file and 40.3
    before it, and on one GPU every reading from there up renders, by the
    route under 45.1 and whole above it. (On a pair a rank that loads
    partly is refused, typed, with nothing sampled: there the fleet admits
    from the price and a rank loads this template whole only from about
    49.5, as it did before this price existed. Above that edge a rank's
    whole load with the backup kept took the first Spark to 4.29 GiB at
    readings near 53 on dev `48e0509` (2026-11-13, under its clock cap, max
    2100 MHz, highest reading 2093 MHz); from dev `45e07cc` the ranks free
    their backups together where a rank is short, and refuse together where
    that is not enough, as section 5.5 gives.) The exception holds for any
    LoRA stack on that model, because of the 2.3 only the backup follows
    the stack and a backup cannot pass the model, which ComfyUI's condition
    already counts. The model is named by the pack's own header read (the
    family `wan_animate2`), not by a file name. It is one model's record
    and nothing more:
    - **Every other INT8 ConvRot model pays the share at every reserve**,
      until a whole load of its own is read against ComfyUI's condition
      (MiniMax H3's two recorded loads are admitted and covered at that
      price; the others are listed for the measured pass).
    - **A reserve under 8 pays the share.** The reserve is the Init node's
      `reserve_vram_gb` widget (or `[worker_args]` in `cluster.toml`; 0
      keeps the default 8). A lower one lets ComfyUI place the model whole
      at readings where a whole load does not leave the floor (at a reserve
      of 3, from about 40.1, where it would leave under 1 GiB). The
      arithmetic would allow 7.3; the edge is the reserve on record because
      one load's take varies by 0.5 to 1.0 GiB between runs, which is all
      of the 0.7 GiB left at 8.
    - **A Worker whose ComfyUI does not budget its loads pays the share.**
      ComfyUI weighs the free reading only in its NORMAL and LOW memory
      states; the price reads that state with the reserve
      (`in_place_fallback.worker_reserve`).
    - **A longer clip is on record (dev `48e0509`, 2026-11-12 and 13).**
      At the default reserve the whole load at 81 frames read lows of 7.51,
      7.68 and 7.01 GiB in three fresh Workers. The take grows with the
      clip, 36.3 GiB at 41 frames, 38.8 to 39.1 at 81, 42.2 to 42.4 at 121
      and 50.5 to 52.4 at 241, and no price knows the clip. No one-GPU
      reading went under 5.0 GiB; at ComfyUI's whole-load edge 241 frames
      projects to 4.4 to 6.3 GiB, a projection and not a reading
      ([VALIDATION](VALIDATION.md#found-on-dev-48e0509)). The exception
      stays in the price. From dev `45e07cc` the Worker gives ComfyUI's
      backup up before the first step where a whole load leaves the sampler
      short ("No price knows the clip", below). In its proof block the
      whole load at 81 frames read a low of 15.82 GiB at about the reading
      where the three above read 7.01 to 7.68, and 241 frames read 25.07 at a reading of 61.5
      (2026-11-13, the first Spark under its clock cap, max 2100 MHz,
      highest reading 2093 MHz;
      [VALIDATION](VALIDATION.md#proof-block-45e07cc)).
    - The rule leans on ComfyUI's code, which is not pinned, so a canary
      seam (`whole load condition`, `tests/canary/comfy_seam_contracts.py`)
      turns the daily lane red if the condition, its gate, the estimate for
      this model or the Worker's own free reading changes. It did so on its
      first run: ComfyUI commit c5751c8 (2026-11-11, "Remove directml
      support") had deleted `lowvram_available`, a flag the gate and the
      price both read, and the seam caught it in CI against ComfyUI master
      before any box met it. The gate is otherwise unchanged, so the rule
      holds there; `worker_reserve` and the seam now read the gate with or
      without that flag, and both hold on ComfyUI 4d64a8bc and on master at
      c1eece6.
  - **Plain FP8** (an FP8 weight with no marker): the fixed 2 GiB, no share.
    Two stacks on one model took 2.7 to 5.0 GiB less than that allows. Its
    price covers its recorded whole load by itself, so it does not lean on
    ComfyUI's whole-load condition and the reserve does not change it.
  - **Small keys beside such weights.** In a stack whose patched bytes are
    mostly INT8 ConvRot or plain FP8 weights, a patched key under 1 MiB (a
    bias, a norm weight) takes that format's share and not the line's, and a
    larger weight of another format keeps the line's (the Wan-Animate 2 file
    has 480 INT8 weights among the 1261 keys its LoRA patches; 774 of the
    rest are at most 640 KiB, and the file's next tensor up is 1.4 MiB).
    Every other stack is counted as the line was fitted, its biases
    included; that difference is a fitting choice and not physics. A stack
    is read by the format that holds most of its patched bytes, so one stray
    key of another format does not change how it is charged.
  - **Full precision** (BF16, FP16, FP32): the line. A Klein
    BF16 stack of 121 patched weights rose 1.00 GiB against a line of 2.89
    and the BF16 Wan-Animate 2 stack of 1261 at most 7.4 against 11.24.
    The table's last row took about 1.35 GiB more than the price allows
    above the 5 GiB floor. The regression test keeps that shortfall
    visible. Separate synthetic costs check the arithmetic. The price
    stays unchanged pending a full measurement on the pair at 81 frames
    and six steps near 82 GiB available.
  - **The bytes guard** (0.75 of a format's patched bytes, for a weight
    larger than any measured) has no record behind it and is off. Both LTX
    stacks' largest patched weight is 64.0 MiB; a scaled FP8 file with
    larger ones is past the records and unmeasured.

  Four constants hold those choices: `LIGHT_SHARE_BYTES` (a format's own
  share in place of the line's), `RECORDED_WHOLE_LOAD_FAMILY` and
  `RECORDED_WHOLE_LOAD_RESERVE_BYTES` (the model and the reserve of the INT8
  exception's one record) and `GUARDED_BY_BYTES`. The Worker's reserve
  reaches the one price function at the quote, at both walls and at the
  in-place choice (`in_place_fallback.worker_reserve`, read from ComfyUI's
  own `extra_reserved_memory`); a price that is not told it charges the
  share. A LoRA in a form the mapping does not know (LoHa, LoKr, GLoRA, OFT,
  BOFT) reads as unmapped and is charged for every weight of its
  checkpoint, the dearer side, and so does a file that mixes such keys with
  ordinary LoRA pairs. ComfyUI's `comfy.lora_convert.convert_lora` rewrites
  a LoRA whose keys match one of four sets, and the price follows what each
  converter does. The Flux BFL and MOSS-Image control forms are charged
  whole: their converters turn bare keys into applied patches (the MOSS
  control `video_embedder` pair becomes a set_weight, a BFL `.lora_B.bias` a
  bias diff). So is USO, whose converter names `linear1_qkv`, a slice of the
  fused `linear1` the mapping cannot place. Wan Fun's converter only renames
  the prefix `lora_unet__` to `lora_unet_`, which the mapping ignores, so a
  Wan Fun file is charged for the weights it patches. The comfy seam canary
  pins the sets, their order and each one's treatment against the
  converters' code (`capacity_lora_bake._CONVERT_LORA_TRIGGERS`). It reads a
  converter as a rename in one exact form only: a plain one-parameter def,
  the very code its module holds under that name in its namespace and as
  its attribute alike, whose whole body returns
  `comfy.utils.state_dict_prefix_replace` of that parameter and the one
  table `{"lora_unet__": "lora_unet_"}`, called by a `convert_lora` branch
  on `convert_lora`'s own argument alone, in a `convert_lora` that holds
  nothing but its key tests and a last `return sd`. Any other form of the
  Wan Fun converter, its table or its branch fails the canary, and a person
  then reads the change. Of the helper, the canary checks only that it runs
  the def in `comfy/utils.py` as that file spells it and that, on one
  sample, it moves a prefixed key and keeps another. In any other file, a bare
  `.weight` or `.bias` whose module carries no other key, and whose name is
  no adapter part ComfyUI reads, is one `load_lora` reports as "lora key not
  loaded", so it adds nothing; LoCon's `.lora_mid.weight` prices with its
  pair.
  The mapping from a
  LoRA's keys to the weights it patches knows ComfyUI's spellings of a LoRA
  pair (`.lora.down.weight` and four more were missing, so one Qwen Image
  LoRA was counted as 1933 patched weights where the Worker counts 240).
  `StockFit` carries the term, so the Worker's two walls and the quote the
  driver reads charge one figure by one function, and every refusal prints
  it. The partial-load route's room rule charges the same term for the layers
  still to bake, by each layer's own format (2 GiB, and for each layer 7.5 MiB
  where it is scaled FP8 or full precision, 4 MiB where it is INT8 ConvRot,
  nothing where it is plain FP8), without the bytes guard and without the
  INT8 exception: its BF16 cell ran on hardware under the rule without the
  term. Charged by the line for every format, 371 INT8 layers still off the
  device were asked 8.4 GiB with 8.1 there (2026-11-12), the route was
  declined, and the render ran from cast-time weights with ComfyUI's backup
  kept, to a low of 5.97 GiB; by format the ask is 7.2. The default
  (`lora_low_rss` on) and FSDP,
  which takes no classic bake, are charged nothing new. The loader node's own
  preflight runs before any LoRA node and cannot know the stack.
- **The fallback** (`actor/in_place_fallback.py`). Baking in place on the
  loaded base is the default's own path and leaves almost none of that
  memory. So where the classic price, credited what dropping the slot's
  resident returns, does not fit, and the in-place price does (one copy of
  the stack and 2 GiB of working memory), the store bakes in place. That
  drop is credited only where it copies nothing to the host, the rule of the
  swap credit below (`in_place_fallback.route`): elsewhere neither bake is
  chosen or priced with it, so a reading that admits the change is never
  followed, higher up, by one that refuses it. The term
  and the fallback belong to a change that ends in a fresh load. A change
  ComfyUI's classic hot swap makes in place (the held stack's backup covers
  the new one, as for a strength change, or the other slot holds a model)
  has neither and keeps its price: such a change grew the Worker by 0.8 GiB
  on the 2026-11-05 hardware leg. So the store asks after the hot swap has
  declined and before it drops anything. The quote reads the same fact the
  hot swap acts on, for every format: whether ComfyUI's backup on the slot
  holds every weight the new stack patches (the held stack's own files, or
  for another file the weights its headers map to), and whether the other
  slot holds a model. It prices by the same arguments, so both pick the same
  bake. Both read "the slot holds this base" by the store's one comparison
  (`in_place_fallback.holds_base`): the file name and the loader options
  together. A request that keeps the file and changes an option (the weight
  dtype, for one) is a fresh load, and is priced as one. A slot whose
  checkpoint file has changed on disk since its load is set aside by the
  store: base and stack load fresh and no in-place bake is offered, and the
  quote prices that. A request whose key is the slot's own is quoted a reuse
  only while the checkpoint and the stack's LoRA files still carry the
  fingerprints the slot recorded, which is the store's own rule for a reuse.
  A LoRA file rewritten under its own name makes the same request a stack
  change on the held base, priced as any other, with ComfyUI's backup
  credited only where it still covers the stack. For the second model of a dual-model render the bake is chosen against the
  reading less the first model's charge, as the store chooses it beside the
  loaded first model, and the first slot is counted as held, as the store
  finds it. Three places still work out a second time what the store
  decides, and are known duplications until one function serves both sides,
  which is planned for the release after this one. In every case found the
  Worker's own check still priced the load that ran, so the worst outcome
  was a typed refusal and never a load that nothing guarded.
  The pair's budget is the reading less the first model's peak price and not
  what its load leaves, which errs toward a refusal. The quote matches the
  slab-retry flag's base by file name where the store compares the whole key;
  no classic bake is in play there, since slab residency needs `lora_low_rss`
  on. And `in_place_fallback.loads_fresh` restates the gates of
  `store_bake.copies_off_the_gpu` (the other slot, stock residency, placed
  bytes) and does not share them. Where the slot holds the
  base bare the bake runs on it. Where it holds anything else (nothing,
  another model, this base with a stack of either kind) the slot is dropped,
  the base loads bare at the stock price and the bake runs on that: a stack
  is never baked on top of another, and a base counts as bare only when
  ComfyUI's backup of it is empty too. The baked slot keeps no backup and no
  un-bake record, so the next stack change reloads the base. One line says
  the fallback was taken, and the quote's measured block says which bake was
  priced. A refusal at the Worker's own wall comes after the slot is
  dropped, as with any refused fresh load. A bake that is stopped once it has
  begun drops the slot as well, so no later render meets half baked weights,
  and the load that follows is a fresh one: in the same request after an
  ordinary error of a single model, in the next request after a cancel, a
  refusal, a changed file, or any error in a dual-model render, all of which
  are raised.
- **The permission** (`nodes/in_place_bake_permission.py`). The in-place bake
  is another bake path, and a memory rule must not move a combination onto a
  path the identity gate has not passed. The partial-load route
  (`actor/lora_partial_load.py`) is not such a path and needs no gate: it
  loads the rest of the model through ComfyUI's own loader on the model's
  own patcher, so every key is baked by the function a whole classic load
  uses, and what changes is residency (the backup is freed, the slot is
  marked baked). The in-place bake restores and re-bakes each key by the
  pack's own protocol, and whether that equals ComfyUI's bake for a
  combination is what the gate proves. A graph that turns low RSS off starts
  no first-use check for its stack: a Worker then loads no slab and swaps no
  stack lazily. The Identity Gate node still runs a ceremony there, whose
  renders never carry permission to bake in place, so where the classic bake
  does not fit, that proof cannot finish. To use this fallback, a render needs an
  exact ledger PASS with low RSS on, automatic or omitted. Only the pair can grant
  permission for a dual render. A FAIL in the ledger or this session for
  the pair or either model alone under any of those three settings, or
  under the render's own, withholds the fallback. The classic bake keeps its own price. The PASS must
  sit under this graph's other worker arguments unchanged, so a graph whose
  Init node differs in more than the switch from the one that earned it gets
  none. It rides the
  per-dispatch request and not the worker arguments, which the gate's
  capability context holds whole. Absent means no fallback, on every path
  that does not set it: the classic price decides alone, and the refusal
  names both prices and both cures (free memory, or render the combination
  once with `lora_low_rss` on so the gate can prove it). The quote reads the
  same permission, so the fleet is not admitted to a change a Worker would
  refuse. A slot baked in place is not reused by a request with the switch
  off and no permission; it is dropped and loaded the classic way, and the
  quote prices it as that load. Only a sample dispatch carries the
  permission: a loader node or the scheduler node that loads a model with
  its stack keeps the classic bake.

Run on hardware on 2026-11-12 as first built (the line and the files for
every format): the refusal with no permission, the gate's PASS, the in-place
bake with the classic latent on a held base, on an empty slot and on the
pair, the classic bake admitted at its price, and the fleet's own refusal
where neither fits. The charge by format and by reading is built on the
second table, whose rows are that day's three hardware blocks. What no row
holds: a whole INT8 Wan-Animate 2 load at a reserve other than 8 GiB or at
a clip other than the template's; any other INT8 ConvRot model's whole load
read against ComfyUI's condition, or a second one loaded whole with many
patched keys; the second plain FP8 stack's whole load at its price's edge
(ComfyUI placed it partly at a reading 3.0 GiB above the price, so its one
whole load on record is on a roomy box); a full-precision stack with a low
read on a held base; a scaled FP8 file with weights over 64 MiB; and a
pair's rank loading the INT8 template whole on a tight box.

**No price knows the clip.** Every figure above is worked at the loader, before
a latent exists. With a classic bake's backup held, what a render takes grows
with the clip: the sampler's memory follows the latent, and it outruns
ComfyUI's own estimate by more as the latent grows (0.5 GiB at 81 frames, 2.6
at 241). ComfyUI's whole-load condition leaves only its reserve for that, so
the low at the tightest reading that still loads the model whole falls with
the clip: about 6 to 7 GiB at the shipped 81 frames and about 4.4 projected at
241, from one roomy render of 2026-11-12 that took 52.4 GiB where 81 frames
takes 39. Three shipped templates run this path as shipped (the Wan-Animate 2
template and its BF16 and memory-saver variants, with `lora_low_rss` off and a
LoRA), all at 81 frames. `lora_low_rss` on keeps no backup and is not on it.
The same is so on the last release, which priced this load lower. The Worker
now gives that backup up before the first step where a whole load leaves less
room than the sampler may ask (`lora_partial_load.free_backup_for_sampling` on
one GPU; on a pair the ranks together, `backup_agreement`; section 5.5), which
takes the projected low at the 241-frame edge from 4.4 to about 10 by the
route's record of the same step (5.8 GiB returned before the trim was added).
On dev `45e07cc` a whole load's free at 241 frames returned 16.1 GiB with
its trim, and the low read 25.07 GiB at a reading of 61.5, which is above
the edge; at 81 frames, at the reading where three loads with the backup
kept had read 7.0 to 7.7, it read 15.82 (2026-11-13, one GPU of the first
Spark under its clock cap, max 2100 MHz, highest reading 2093 MHz;
[VALIDATION](VALIDATION.md#proof-block-45e07cc)). A pair's rank at its whole-load edge read 4.29 GiB on the
first Spark on 2026-11-13 with the backup kept (dev `48e0509`, under its
clock cap, max 2100 MHz, highest reading 2093 MHz); the pair's agreement and
its room check are the answer to that reading. On dev `45e07cc` both ranks
freed where one or both were short, and the first Spark (the same cap and
reading) read 22.28 GiB at readings near 58.5 where it had read 9.68 near 60
with the backup kept; a
fault on one rank stopped every rank before the first step, though that
rank's own refusal reached no one there (on dev `fd03947` the refusal led
with that rank's words and that box logged it:
[VALIDATION](VALIDATION.md#proof-block-fd03947)); the room check's own refusal has no
hardware reading ([VALIDATION](VALIDATION.md#proof-block-45e07cc)). The
same block found that the pair's need did not count the shared memory a
fresh rank maps in its first forward, about 2.7 GiB, which the need now
counts (section 5.5; [VALIDATION](VALIDATION.md#found-on-dev-45e07cc)). What stays as above: a load placed partly
whose route could not run.

**Freed host memory goes back at once.** torch's wheels allocate host memory
through a bundled mimalloc, which gives freed pages back to the box only at a
purge, and a purge runs only when the thread that owns them allocates again
after the purge delay. A stock load frees its host copy as it places weights,
the last of those frees come just before the load returns, and nothing
allocates between them and the next price, so no positive delay can fire in
that window. torch 2.15.0 carries mimalloc 2.5.2, which purges far less than
the 2.2.6 in 2.12.0 even on later allocations: with flux1-dev placed, the head
actor's anonymous memory was 15.0 and 16.1 GiB on 2.15.0 against 2.5 GiB on
2.12.0 with the same source and ComfyUI (2026-11-05 and 2026-11-06), and the
actor held 17.8 GiB of resident memory after the Kandinsky 5 Pro video file's
placement and through the gate's drop, so the ceremony's re-price came up 6.9
GiB short on a box with room. The
worker loop therefore sets `MIMALLOC_PURGE_DELAY=0` in the environment every
cluster actor inherits, the driver's launch does the same for a local actor
(`cli/worker_process_env.HOST_ALLOCATOR_PURGE_ENV`; a value the loop or the
driver inherits stands, and the unit `dgxm update` installs starts from an
empty environment), and `scripts/comfy-driver.sh` exports the same for the
driver, so a free on the thread that allocated the memory gives it back at
once. That setting is for torch's own allocator. The weights of a quantized
file are the loader's own tensors, and a probe found them in the C library's
per-thread arenas (2026-11-13, section 5.5): there, from a process's second
load of a file on, the freed pages of blocks under 32 MiB come back only at a
trim. The code trims after the free of a backup for a sampler and after the
store drops a slot (the hard clear among them), and nowhere else in this
release: a load's placement, a released LoRA stack and a soft clear are not
followed by one, so a Worker's anonymous memory can rest about 10 GiB above a
fresh Worker's after its second load of the INT8 Wan-Animate 2 file, until a
drop, a hard clear or a recycle. A small block freed from another thread still waits for that thread's
next allocations. The cost is about 20 percent on a loop that does nothing but
allocate and free host memory (0.44 s against 0.36 s for ten rounds of 16
blocks of 128 MiB). Release test v5 ran on this setting on dev `07cc636`
on 2026-11-15, as it did on `f297c70` and as v4 did, so its walls are
renders with the purge delay in place
([VALIDATION](VALIDATION.md#release-test-v5-07cc636)); no pass read the
same renders without it. These passes ran before the driver had its second
setting, below.
Each actor logs the value it started with in its `UMA posture` line.

The driver's launch also sets `MIMALLOC_PURGE_DECOMMITS=0`. With the purge delay
alone, a purge drops the pages (`MADV_DONTNEED`), so each tile of a VAE decode
on one GPU was copied from the GPU into new pages, at about 0.1 GB/s on a Spark.
With both, a purge leaves the pages in place until the kernel needs them
(`MADV_FREE`). MemAvailable counts them at once, and torch can use them again.
Measured on 2026-12-27 on one Spark with torch 2.15.0: six tiles of up to 104 MB
through ComfyUI's tile loop took 4.05 s with the purge delay alone, 1.69 s with
both settings and 1.11 s with neither, and the pictures were equal. After 16 GiB
were freed by three threads, MemAvailable was at most 0.2 GiB short with both
settings, 0.4 GiB with the purge delay alone and 7.5 to 9.5 GiB with neither.
Such pages still count in the driver's `RssAnon` and in `AnonPages`, and not in
MemFree. `LazyFree` in `/proc/<pid>/smaps_rollup` gives their size. The retained
pool that the panel shows leaves them out (`telemetry_pool.py`), and the prices
read MemAvailable.

What the GPU writes into such a page is safe: the write marks the page, and the
kernel takes only pages that nobody has written since. Checked on 2026-12-27 on
one Spark (NVIDIA driver 580.196.07, kernel 7.0.0-1028-nvidia), while the kernel
was made to take the probe's own free pages during and after the copies. In 8
rounds of 104 MiB the kernel saw every page that the GPU wrote as written, and
no byte was lost, while the pages beside them that nobody wrote were taken. In
44 rounds of ComfyUI's tile loop each picture was equal to the same tiles taken
through one kept buffer.

No Worker gets this second setting. A split VAE decode copies there into pages
that the CPU has written before (`vae_decode_host_memory.py`), so most decoders
would gain nothing from it, and the Workers' memory figures in VALIDATION were
read without it. The name is not on the Worker's allowlist, and a local actor
takes only names from that list. A value that the driver inherits stands.

**A model in the way offers a clear, not a credit.** A refusal priced over a
Worker resident names the old model and its box: "the old model (flux1-dev)
is still loaded on the head". The driver then works out what a clear of the
attached mesh, the same teardown as Reset attached mesh, gives back on each
short box: the file bytes of each stock resident, whose GPU copy an in-process
drop returned on 2026-11-04, plus the actor's anonymous memory above what it
held at its first load (`actor/actor_footprint.py`). Pages that the actor has
given back but the kernel has not taken yet are left out: `RssAnon` still counts
them, and MemAvailable has them already. Their size is `LazyFree` in
`/proc/self/smaps_rollup`. For that file the kernel walks every mapped page, a
slab's too. So where the Worker holds no model, a slab or an FSDP shard, a price
does not read it when the figure is within the 2 GiB that a clear must beat
anyway, and reports 0: with one rank on the box that memory alone cannot make an
offer. Two ranks that share a box may beat the 2 GiB together and then miss an
offer. Beside a stock resident a small figure can decide too, so there a price
reads the file for it. The sentence about that memory in a refusal that the
Worker writes itself does so with any resident. A load cast to another
weight dtype is credited a lower bound of the copy its cast built (below):
on 2026-11-05 the store's drop of a 26.6 GiB bf16-cast Wan 2.2 DiT raised the
head from 58.7 to 88.5 GiB, and from 57.9 to 88.5 GiB on a warm re-queue. Where
the price already credited the slot's own resident (the swap credit below), a
clear is weighed against the uncredited price, the row's figure plus its
credit, because a cleared box holds no copy to drop, and the refusal says that
figure is the whole price. With a LoRA stack and `lora_low_rss` off the
Worker states that price itself (`cleared_required_bytes`, from
`capacity_classic_bake.cleared_required_bytes`): a change ComfyUI's hot swap
makes in place bakes nothing, but the fresh load on a cleared box bakes the
stack, classic or, with the in-place permission, in place after a bare load,
so a clear must cover a fresh bake even when the stack read sets the
current price. The estimate can count the requested slot's reported stock
copy once when it also charges the full fresh load for that slot. A kept
name alone never makes the requested model an old one.

The driver reads a Worker's prices in the order it asked that Worker to
load the slots. It checks the placement, checkpoint size, charges, credit,
remaining bytes and verdict together. A contradictory price makes that
Worker's answer unavailable before the driver can admit the load or
offer a clear. A genuine reuse needs no load price. For reuse or a
same-model LoRA read, a reported resident name must match the requested
checkpoint in that slot. Older replies can omit the name, but an
unidentified copy cannot pay for a clear. Each Worker reads its residents
and arena once for all slots. Conflicting arena readings contribute nothing
to a clear. A contradiction about the identity or size a price depends on
invalidates that price. The driver relies on the Worker
for the actual request key, file sizes and available memory. A sharding adapter
can refuse on its own memory check even when the preceding read missed
or still showed room. For an explicit dtype cast the adapter skips that
capacity check, so it cannot report a measured price or a capacity refusal.

For every fresh classic bake estimate, the Worker adds
`cleared_classic_bytes` to the measured block beside the minimum
`cleared_required_bytes`, including when both prices agree. The driver
checks the slots and stacks it asked each rank to price. A lower
alternative needs this request's in-place permission. The refreshed
stock probe must still describe the original checkpoint and cast.
The driver restores the amounts already deducted and prices the slots in order.
If the room after the margin covers the classic bake, the Worker chooses
it first. Otherwise a permitted in-place bake may leave more room for
the next slot. Missing or contradictory evidence for this choice cannot
justify a clear. A managed refusal carries no classic bake price. This
check addresses the short rank's quoted costs. It cannot establish how
much memory a reset will actually return or whether a previously fitting
rank will fit after it reloads.

Each slot retries missing file sizes before taking its first read charge.
Every bake and the next slot's balance use that same observation. A
failed lookup still disqualifies the stack from backup credit. A later
build measures the files again.

The measured block records the known reads in `cleared_stack_bytes` for
a fresh bake. This lets the driver check that the price covers placement
and the reads in their respective windows. It does not add those reads
again. If the fresh probe fails or the managed Worker cannot take the
requested stack, `clear_blocked` rules out a clear. Ordinary loads
without a stack require neither field.

When that resident is the only old model on a short
box, the card gives the memory earlier loads left behind there ("the head
still holds about 12.0 GiB that earlier loads left behind") rather than the model, which
the price already dropped; a refusal no clear can fix leaves that sentence out. A slab or comfy-managed resident
and an FSDP shard are credited the arena only. A slot the request reuses, and a model this graph's loader
nodes load, are neither old nor counted in what a clear gives back: a fresh fleet would only load them
again. One slot is the exception, the LoRA case of the swap credit: the slot a
change prices as a swap when its resident is the very file the change asks for
(`old_model.changes_in_place`). That copy is not reused as it is, and the host
copy of the weights its stack patches is what holds the memory: on 2026-11-05 a
BF16 Wan-Animate 2 actor kept about 34 GiB of anonymous memory after loading
base and LoRA, and a strength change was refused 14.3 GiB short, while a fresh
head reads about 95 GiB against the 69.1 GiB a fresh load needs. That change
now reuses the backup and is credited it (below); a LoRA the held stack lacks
still meets this card. That slot is
weighed like any credited one, and the card names the model asked for: "The
model loaded earlier (wan_animate_2_bf16) holds about 29.6 GiB on the head that
this change needs." A loader `weight_dtype` cast of the file the slot holds
is the same change, priced as a swap, and gets the same card at the agreement
and at the loader. Only a row the price credited the slot's own stock copy
counts toward that same-file exception. A slab, comfy-managed or FSDP resident
of the same file keeps the plain rule. The exception reads the file the agreement names, which at the sampler is the
cond model's, so an uncond row counts only when it holds that same file. A model an earlier sampler of the same graph loaded is
still old, since
the later sampler fits on a fresh fleet, so the card and the log say "loaded
earlier", not "an earlier render". Only when
every short box is short by less than that, with 2 GiB to spare for what a
fresh Worker takes back, does the refusal become "Old model in the way"
(`old_model.py`), at the agreement and at the loader windows. The loader asks
the Workers on the driver host for the same facts after its own estimate
refused, and a clear must make room in both of its windows, against their
unclamped budgets. The card's Clear and retry grants nothing: it writes no
memo and no ledger row and lifts no guard, so its kind stays outside the frozen
audit vocabulary. A card resets only the fleet that refused, and every reset,
from any door, answers every open card. With Always clear and retry ticked
(`auto_clear` in the consent memo) or `DGXM_ALLOW_CLEAR_RETRY` set on the
driver, the driver clears by itself, at most once per load attempt, under the
reset route's single-flight gate and never under a Pipeline or Gate session
pinned to its mesh, waits for the driver host's MemAvailable to settle,
attaches a fresh fleet and prices again. That price decides: a load that still
does not fit refuses in the plain words above. A model the load does not
replace, in another slot, is never credited, because nothing drops it. The Worker's own wall prices after its in-process drop, so it
names no old model; when the arena it still holds would cover its shortfall,
its refusal says so and names Reset attached mesh.

**A refusal names a box the way the user does.** The box the driver runs on is
"the head". With one other box, that box is "the sibling"; with more, each is
"the sibling at `<host name>`", so no two read alike. A fleet on the driver's box
alone, a local fleet or a cluster.toml that lists only that box, is "this box",
and a box that runs more than one rank names its GPU too ("GPU 1 on the head").
The head is the `[[hosts]]` entry that resolves to the driver's own machine, the
check rank 0's co-residency already makes, never the first entry by position;
when that check cannot resolve the driver's entry, every box reads "the sibling
at `<host name>`". One module words it (`box_names.py`). The agreement stamps the
name on every rank's answer, and the refusals under its guard (its own, and the
undeliverable-actor refusals that end its wait, `restart_reattach.py`), the Old
model in the way card, the agreement's log line, the FSDP clean-reload
refusal and the Fleet timeline take their words from it. So none of those
names a box by its rank number or by the address cluster.toml gives it. Machine fields keep the host
name, the address and the rank number for operators and parsers: the attach
trace, ledger rows, and the warning a reply that names another rank leaves in
the log.

**A Worker's own refusal says "here", and the driver names the box.** A
Worker words no sentence about a peer and does not know which box the driver
runs on, so its walls say where in its own voice: "stock residency cannot load
X here", "the LoRA bake for X cannot proceed here", "model X was not found
here", "sampler X is not registered with ComfyUI here". The driver knows which
box each rank sits on, and it names the box where it receives the error, before
any other reader sees it (`worker_box.py`, at `mesh_rpc.call_all_bound`,
`mesh_lease.collect_sample`, the Fleet drain, the check that every Fleet Worker
holds the same files (`mesh_rpc.verify_request_artifacts`) and a failed setup
(`mesh_setup_transition.ensure_setup`)): "On the sibling, stock
residency cannot load X here: ...", after the tag, with the words from
`box_names.py`. A fleet on the driver's box alone gets no prefix, since "here"
is already the box the user reads about. A Fleet job takes the box of the actor
the driver sent it to. At a collective call of more than one rank, Monarch's
wrapper says nothing of which rank raised, so the Worker adds one machine line
naming its rank (`actor/failure.mark_rank`), which the driver reads and takes
off, so no user reads the number. An error that prints from several arguments,
such as an `OSError` with its errno, has no line to add to: it keeps its
arguments and carries the rank as an attribute, and the first line of Monarch's
wrapper names the box. The line is no tag, a Worker one release
behind sends none and keeps its host name, and the partial-load refusal, which
every rank raises alike and which speaks for the fleet, gets none. The label
never rides the setup key.

**Every rank prices before any rank allocates.** Before eager loading and again
before collective sampling, the driver asks every rank for a memory estimate
through a read-only endpoint outside the GPU lock. The lowest-headroom rank
determines whether the fleet may load.

Each request has a deadline. This avoids leaving ranks waiting inside an
all-reduce, allows the refusal to identify the affected rank, and handles a
future that never returns. A render with an unconditional model asks its LoRA
bake check, its price and its model file check under one shared deadline, and a
rank silent in any of the three gets the same refusal, which names its box
(`capacity_quote_errors.refuse_silent_round`). The refusal gives the time that
question had, not the whole of the shared deadline. Under 10 s, the loader's
own limit for the same question, it says a rank that ran out of time may be
slow and not gone, and asks for another try before a reset; a rank that failed
or reports a stuck read is not excused that way. A deadline spent with every
answer in is a plain timeout, since no box is at fault. A refusal longer than
4,000 characters, which a sentence for each rank and slot can reach from four
ranks on, is cut in the middle and logged whole (`refusal.bounded`): the
leanest rank leads it and the remedy closes it. Silence beyond the 30 s fleet
budget, missing or duplicate rank responses, and inconsistent checkpoint byte
counts all refuse. So does a reply set that leaves a requested slot unpriced on
a rank that will hold it (`capacity_reply.fleet_slot_problem`): outside the
split two-machine CFG preset every rank holds both slots, so every rank's reply
must price both; under it each slot must come from its own rank
(`capacity_reply.slot_owners`, the Worker's `dm_cfg2_residency.priced_specs`
read from the driver's published topology). That check comes before any rank's
verdict is read, since a verdict covers only the rows a rank sent. These are
protocol or liveness failures, not capacity verdicts.

If at least one rank needs rescue and none refuses, the driver offers the
stock-load rescue before any allocation. The offer carries the descriptor of the
leanest rank whole, and the driver compares no field of it between ranks: the
host name, the memory measurements and the file identity are each box's own.
The offer uses the ordinary consent-registration path. World 1 needs no
agreement.

**A swap over a stock resident is priced after its drop.** The quote reads a
request whose key differs from the slot's resident as a swap. When that
resident is stock, the store never holds both copies: it keeps the resident and
re-applies a stack in place (the LoRA case below), or it drops the slot before
it loads (`actor/store_load.fresh_load`), and an in-process drop of a stock
resident returns its GPU copy (2026-11-04, and the readings in the paragraph
on a model in the way). So the stock price at the agreement credits that copy,
which the Worker reports beside the slot's residency
(`capacity_lora_bake.credit_stock_swap`, fed by
`actor/worker_capacity._resident_bytes`), and still charges the new load's host
copy and the floor. A credit is never more than the drop returns, or the fleet
admits what a rank's own ladder refuses after its drop: an uncast resident is
credited its file, a cast one each float tensor at the smaller of its stored
and its cast size (ComfyUI builds fp32 auxiliaries at the cast's width on a
copying load, and a widening cast is unmeasured), and a cast one whose header
cannot be read nothing. Each figure is read when the resident loads, from the
file that load read (`StoredModel.resident_bytes`), and never again from the
path: a file replaced under the same name afterwards, of another size, does
not change what the drop is credited. The price's own cast figure is an upper bound and is
never a credit, and the sentences say the drop "frees at least" the credit. The
quote endpoint runs outside the GPU lock, so its figures are bound to the
request key the snapshot publishes for each slot: a slot whose resident changed
between the two reads gets no credit and no old-model figures. The arena a stock load retains is not credited, nor is a slab, comfy-managed or FSDP resident, a slab rung's own price, or a slot whose load or cleanup is in flight: those still price as held, except a LoRA change the store makes in place on that slab or shard, which is priced as the change (`capacity_lora_change.py`). Until 2026-11-05 every
swap priced as held, charging a same-slot swap its old resident twice; once a
cast was priced, `dgx-monarch-wan22-t2v`, whose two stages swap in the cond
slot, refused its stage 2 at 58.7 GiB available against 60.9 GiB, where the
hardware had rendered it with 39.9 GiB left at its lowest. Credited, stage 2
needs 34.3 GiB. The Worker's own ladder prices after its drop, so it never
needs the credit. The identity gate's stock reference leg can leave such a
resident. Since 1.5 a slab PASS, once its rows are written, drops the stock
copy that leg loaded with the Workers' own unload when every rank's status reports
matching identity, setup generation, and whole device residency for each expected
slot, including dual-model ceremonies whose conditional and unconditional slots are
both proved whole (`nodes/gate_cross_mode.return_to_proved_residency`), so the user's
render loads the slab residency the gate proved. A copy a rank holds only in
part, with an unexpected second model, or with incomplete, stale, changed, or
conflicting proof stays, because the store-wide unload would
offload its device part to the host: the policy returns from off to `auto`
over it, the store keeps it (`actor/store_residency.policy_keeps_resident`),
and the user's render reuses it, so slab residency engages at the next fresh
load of that file, through the family memo; the PASS proved the two
residencies bit-identical, and on 2026-11-13 (40af2d7) the head Worker held
about 23 GiB in either one.

**The driver host's own prices count the same drop.** The loader preflight and
the render-site checks that charge a pending DiT load (the driver footprint,
the MiniMax H3 activation price, the reference and pose price) read the driver
host's MemAvailable, where the head's Worker shares the box. Until 2026-11-11
they priced the new DiT beside the model its slot was about to drop, so a user
who changed model in one session met the Old model in the way card with room
on the box: flux1-dev held and then LTX 2.3 needed 80.8 GiB against 67.5
available with 22.2 GiB about to be dropped, and MiniMax-H3-Image INT8 after
BF16 needed 46.0 GiB against 34.1 with the 37.5 GiB BF16 DiT in the same slot.
Now a price that does not fit asks the Workers on the driver host the
agreement's own quote and counts the copy the load's own slot drops first
(`swap_credit.py`, `nodes/loader_relief.py`). At the render site the quote
carries the model's own spec, LoRA stack included, read from the model as the
dispatch reads it (`pending_load_relief.model_spec`), since a request carries
it only once dispatch sets it, after these checks. It counts only what the
Worker's own price credited, the row that names the drop and its bytes, so the
driver never admits on a drop the agreement would not count: a stock resident
only, never a slab-priced row, a reuse or a LoRA change that keeps its base.
The render memory price (`render_memory_price.py`), ComfyUI's own sample-time
estimate, reads the same MemAvailable and takes the same credit. It and the
reference and pose price run only where a Worker shares the driver's box;
elsewhere nothing samples on the memory they read. It charges no
weights, so it counts the drop less the new DiT's own bytes. Where a load is
still to come and sequence or cfg ranks share the render, it charges the DiT, 9
GiB that a Worker holds beside it (`SHARED_RENDER_BYTES`) and the reserve, and
counts the whole drop. That estimate and
the reference and pose price are one rank's: a data-parallel rank is priced at
its slice of the batch, and a sequence-parallel or cfg-parallel rank at the
whole of it. A loader refusal can still offer a clear when the Workers report
enough memory held beyond the swap. The loader checks the same setup and both
slots through card construction. A changed report or a newer placement retires
the old answer, including its gain and the words describing the drop. The
pending card and its fleet binding refresh together. The loader checks its
answer again after waiting for the pending card list. Until that check
succeeds, readers see the previous card, if any. A dismissal or a newer refresh
during the check retires the older attempt. Every panel read either sees an
approved update or closes that check. If the loader still owns the question, it
can check twice more. If all three attempts overlap reads, the refusal stands
without a new card. A published card can be dismissed even before the loader
returns. If the loader took no swap allowance, it can still weigh a clear
against its full price when the resident evidence stands. The rule under the
credit is one sentence: no credit where the drop copies anything to the host
before it frees the old model. A drop through ComfyUI's global unload did that
in two cases. The store pins only a whole load to its device, so ComfyUI's
detach copied the device weights of a model it held only partly
(`model_lowvram`) to the host. And only the dropped slot was pinned, so a model
the other slot held was unloaded to the host with it. Both copies are waste on
unified memory, where an offload frees nothing, and both are gone there for a
stock resident (`actor/resident_ledger.unload_dropped`; a discrete GPU keeps
the global unload, since an offload frees device memory). The drop runs under
the actor's GPU lock as before and touches fewer models than the global unload
did, so nothing a running render needs is moved. It takes only the dropped
model's records out of ComfyUI's loaded list: a whole load pinned and unloaded
by ComfyUI's own `model_unload`, a partly loaded one by the step ComfyUI takes
when it replaces a clone (`detach(unpatch_all=False)`), which moves no weight.
The slot that stays is left loaded, and it is pinned to its device as slab and
shard bases already are, so the unload ComfyUI runs at the next load that does
not use it moves nothing either (with smart memory off, as on a Worker,
`load_models_gpu` unloads every other model). Its next render therefore moves
no weight. This holds within one setup. A request whose topology, attention
kernel or `sync_ulysses` differs from the live setup's rebuilds the process
groups first, and that teardown unloads every model in both slots on every rank
([TROUBLESHOOTING #33](TROUBLESHOOTING.md#33-a-live-topology-or-residency-policy-change-times-out-while-retiring-a-large-resident)),
so the drop then meets an empty store. After a single-model render in between,
ComfyUI loads the pinned model again in place; a LoRA stack in hot-swap mode is
applied again then, and its backup sits on the device from there on. ComfyUI
prices the next load of an unloaded model at its whole size whether its weights
went to the host or stayed pinned, and reads free memory live, so the pin
changes no whole-or-partial load decision. The Worker reports where its drop
copies nothing (`drop_copy_free` in the slot's snapshot entry, from the same
predicate the drop runs on), and only there does the credit stand beside a
partly loaded resident or a held other slot. It does not where the other slot
is partly loaded or comfy-managed (the drop is the targeted one there too, so
that slot's host copy moves from the drop to the next load that does not use
it, unpriced there as it was at the drop), on a discrete GPU, for a slab or
shard build, which keep the global unload their owners close after, or under
`DGXM_DISABLE_COPY_FREE_DROP=1`, which restores the earlier drop. The
store-wide unload (`unload_all`, the clear) keeps the global unload too, since
ComfyUI must hold no model after it. A resident with no credit is priced as
held, at the agreement and here, and the card's clear replaces it. The
agreement's one exception is a LoRA change made in place on a slab or a shard,
which replaces nothing and is priced as the change (above). The tests run the
drop on ComfyUI's real classes on CPU (the copy-free drop seam of the canary);
the dip itself, the memory that returns and the kept slot's next render are
hardware legs. It counts only the slot the load goes into, and only onto a
price for a load still to come: one that reads the weights as resident (the
loader's memo; an explicit preset at the render-site footprint and H3 prices)
has no drop to count. In a dual-model graph each of these prices charges one
DiT alone, and the old models, priced as held, used to hide that. So the credit
for one slot is taken less what the other slot's load adds to the host: that
load's file less what its own Worker's price credits for the model it drops,
read from one more quote that carries both loads as the sample-time agreement
asks them (`swap_credit.growth`). Where that leaves nothing, or the other load
cannot be read from the graph or priced, nothing is credited. A rank answers
from the topology it last held, so under an explicit preset other than cfg2,
where every rank loads both models, a rank that sends no row for the other slot
counts as no answer. A load that fits asks no Worker. The credit is spent only
against memory that is back before it is needed, and that depends on when the
Worker drops. An eager load drops at the loader node, before the driver builds
what it has not yet built. A deferred load drops at the first render, after the
driver has built the graph's text encoder and VAEs beside the old model, so
those models must fit on the reading as it is, with no credit. Under `auto` the
load is deferred. Under an explicit preset it is eager unless one of five
reasons defers it (`nodes/loaders.py`): an identity ceremony, the dm-cfg2
split, a dual-model graph under an explicit `uly4` or `uly8`, an attention
kernel whose waiver check must see the whole LoRA stack, or a Qwen Image 2.1
Cache node behind the loader, whose policy is part of the key the load is kept
under. That is decided after
the price, on the live fleet; so there a credited price must hold both
ways: the load is priced as one that waits, and the driver models still to
build must fit beside the old model with no credit. The other slot's load is
read from the nodes ComfyUI will run (`graph_live.live_nodes`, the walk the
graph price uses), so a loader behind a lazy switch's unselected branch takes
no room and cancels no credit. The loader's H3 and LTX activation prices, the
checkpoints a consent covers and the Old-Model card spares
(`loader_graph.unet_names`, which names DGX Monarch loaders only, since a stock
loader's file loads on the driver), and the explicit dp batch check read the
same live set: a canvas, a loader or a sampler that never runs counts for
nothing there. The render site still checks every tensor it is handed. The
credit is tried before any card and before the driver unloads ComfyUI's models,
a refusal that still stands says what was counted, and the card is weighed
against the uncredited price as at the agreement. A credited load forgets the
dropped model's loader memo for its own fleet, so that model is priced when it
comes back there. Nothing here clears a Worker: the store drops the slot as it
did before, and the agreement then prices the load on every rank with its own
credit.

When the credit does not make room, the loader also unloads the models ComfyUI
holds on the driver host, as the render-site checks do before they refuse, and
prices the whole load again from a fresh reading with the graph's driver
models charged whole. It does so once a load, never while a render is running
in this driver, and not under `DGXM_DISABLE_DRIVER_UNLOAD=1`. That switch
leaves the credit on at both sites, since the credit is a price and not a
rescue; `DGXM_DISABLE_SWAP_CREDIT=1` turns the credit off at both. The loader's
price already counts held models against the graph's own, so the unload makes
room only by what ComfyUI held beyond them, another graph's larger encoder;
in the two records above it would have added nothing, and the credit alone
makes the room. At a render site, where a sampler or Identity Gate (DGX
Monarch) prices a re-queue whose loader ComfyUI kept, the graph's encodes have
run, so the price after the unload keeps the encoders out of the load window
(above), and there the unload makes room by all it frees. Every unload the
driver makes that takes a model from ComfyUI empties the loader's memo of
driver models it charged, at the loader, at a render site and at a Clear VRAM
node set to `hard`: nothing ComfyUI held is loaded then, so no earlier charge
stands for it. The memo keys each model by the name its loader widget shows,
the path relative to its model folder, so a file of the same name in another
folder is charged on its own. ComfyUI's own unloads leave the memo, as they did in 1.4.0: its
`/free` route and the models it evicts itself during execution. A loader that
runs again after one of them with nothing held still credits the stack an
earlier loader charged, so whatever of that stack loads again in that queue
goes uncharged there. On a shipped template that is the VAE, at the decode.
Unload Models in the frontend (`/free` without `free_memory`) and an eviction
keep ComfyUI's node cache, so the encodes come from it and the encoders do not
load. Free Model and Node Cache (`/free` with `free_memory`) empties it, so the
CLIP loaders run again, and each encoder is either held when the loader prices
or priced at its loader node by the driver spend price: a CLIP loader that runs
before the loader prices finds no mark, and one that runs after it finds none
either, since a stack the memo credited writes no node marks
(`driver_spend_marks.note_charged`). The VAE loader is outside the spend
price, so the VAE still goes uncharged. The
encoders go uncharged too only after Unload Models or an eviction, in a graph
whose loader runs before an encode that has to run again: its CLIP loader keeps
its cached output and does not run, so the encoder loads back inside the
encode, which nothing prices. Where ComfyUI holds no model the same step
still returns the allocator's cached blocks, and the load is priced again if
the reading rose by a tenth of a GiB or more. The driver's ComfyUI keeps that
cache for longer since its free-memory reading follows MemAvailable
(`driver_uma_memory.install_driver`, above), and on the driver host the kept
blocks count against the Worker's load.

**A LoRA change on a held base is the same credit.** When the resident is a
stock copy of the same file and the store would keep it and re-apply the new
stack in place (`actor/store_bake.swaps_in_place`, published in the store
snapshot), the load places no second copy of the file. So the stock price
credits the file's own copy and still charges the host copy of the weights the
stack patches and the floor (`capacity_lora_bake.credit_hot_swap`). When the
in-place swap would first copy the model off the GPU, the store drops the copy
and loads base and stack fresh instead (section 5.5). That reload is the swap
above, so the credit is the slot's own copy either way: over a cast resident
it is the lower bound the Worker reports, never the price's cast figure, and
nothing when the Worker reports none. A rank whose drop returned less refuses
at its own wall before it reads a byte
([TROUBLESHOOTING #94](TROUBLESHOOTING.md#94-a-multi-rank-render-refuses-saying-a-peer-rank-could-not-load)).
The host copy a held stack keeps (ComfyUI's backup) is credited too, as a lower
bound, for a change to a stack of the held stack's own files: a strength, an
order, a LoRA removed. ComfyUI keeps each weight a stack patches, as it was, on
the host; every clone of the base shares that copy, and an in-place change puts
those weights back from it and places again only what it lacks. For the BF16
Wan-Animate 2 base and its distill LoRA the headers put the backup at the file:
1261 of its 1303 tensors, 32,785,804,928 bytes, and the 42 left out hold 3.8
MiB. Each in-place change also reads the new stack's LoRA files again, through
the pread backend into anonymous memory (`actor/pread_backend.py`). On
2026-11-05, on one Spark, a strength change on that base grew the actor by 0.8
GiB, about the 0.69 GiB LoRA file and the patch temporaries, took 1.7 s of
`gpu_load` and rendered a fresh load's latent bit for bit, where the agreement
charged it 38.6 GiB and, on the pair's head at 24.5 GiB, raised Old model in
the way. The agreement prices the whole swap. The Worker also checks room to
read the LoRA stack before building it, even on one rank. On unified memory,
both checks require at least the sum of the known file sizes, counting every
read of a repeated file, plus the host floor. A missing size leaves the other
reads in that lower bound and disallows credit for the backup. One quote
keeps each size it observes for that slot across the credit calculation,
the read check and the reload estimate. The Worker checks the files again
before the build. The fleet
identifies the unconditional slot even when its placement price is
larger than the read price. This estimates the reads from
file sizes rather than measuring the tensor storage the patches retain.
The quote takes the larger of that price and the usual placement price after
credit. The old slot is still live during the read, even if the Worker later
drops it to load fresh. Reusing an unchanged stack reads nothing. The Worker
reports the bytes of the backup's host tensors
(`actor/worker_capacity._backup_bytes`) only for that state: classic mode, a
stock, uncast, full-precision resident placed whole, the other slot empty, and
a held stack whose every patched weight the backup holds. The price credits
them up to the host copy it charges, net of the new stack's own files, and
credits no backup when those files cannot be sized or cost as much
(`capacity_lora_bake.held_backup_credit`,
`capacity_lora_bake.stack_file_bytes`): 1.1 times the file less the backup,
plus the files and the floor, about 8.7 GiB there, where a stack of three LoRAs
of 2.97 GiB prices 11.0 GiB. A LoRA the held stack lacks gets no backup credit,
covered or not: the quote cannot read ComfyUI's key map without loading the
file, and when its keys are not covered the store reloads, which keeps the
backup through the fresh load (the actor rose from 33.9 to 64.8 GiB). The
credit carries both copies, so a clear is still weighed against the price a
cleared box pays. A base the
low-RSS bake consumed with no un-bake record reloads after the store drops it,
so the swap credit above covers it with the same figure; explicit
`slab_weights=on` drops the stock resident and loads slab, whose price takes
no credit. On 2026-11-04 an explicit-preset
Wan-Animate 2 graph loaded its bare BF16 base at the UNET Loader and then asked
for the base and its LoRA: priced whole, the change needed 69.1 GiB against
61.8 GiB on the head, and credited it needs 38.6 GiB. The INT8 file took the
same path: the hot swap took about 16 GiB of the head's free memory against
22.1 GiB priced this way, and the one-step sample about 10 GiB more. The
Worker's own ladder never applies the credit, because `store_residency.resolve`
prices with no store snapshot, so a change the store cannot make in place falls
back to a fresh load that is priced whole there.

**The agreement does not correct a price.** It enforces the lowest-headroom
rank's estimate before allocation; an underestimated load can still exhaust
memory. The partial-load guard, post-load readiness exchange
([TROUBLESHOOTING #94](TROUBLESHOOTING.md#94-a-multi-rank-render-refuses-saying-a-peer-rank-could-not-load)),
and byte-verify certificate still run, and a capacity-certified row grants no
authority. The estimate also excludes shared memory: a slab in an untouched
slot or retained after a failed load can make reported availability too high.
The quote records these limitations.

### 5.10 Upstream forward-contract breaks

ComfyUI is tracked at nightly (§6.3), and adapters depend on its forward
contracts. Import canaries detect moved names and signatures. Behavioral
canaries detect semantic changes behind an unchanged signature. Each incident
keeps its detail in its own record; operator diagnoses are in
[TROUBLESHOOTING.md #36](TROUBLESHOOTING.md#36-packed-audiovideo-sampling-fails-after-denoising) and [#64](TROUBLESHOOTING.md#64-a-packed-audiovideo-custom-render-dies-on-the-last-step).

**Triage ladder.** Follow these steps in order.

1. **Which side moved?** Run the behavioral suite against the previous comfy
   commit. A contract test that already failed indicates a dgx-monarch bug; one
   that starts failing after the ComfyUI update indicates an upstream change.
   Establish that difference before filing against ComfyUI.
2. **Typed refuse, or adapt?** Adapt where stock's new behavior is expressible
   without re-deriving family math. Refuse, typed and named, where it is not:
   use §5.9 to select the refusal class instead of allowing an unclassified
   mid-render crash.
3. **Canary first.** The transaction that proves the break goes in before the
   fix, and must fail on the unfixed tree.

**The fix-extends-canary rule.** A fix for an upstream contract break does not
merge until it extends `tests/canary/comfy_seam_contracts.py` with a transaction
that fails against the broken behavior and passes against the fixed one. The
rule prevents the same break from becoming silent again.
`tests/test_comfy_seam_contracts.py` holds the suite's shape in both directions,
so a table row without a transaction, an unreferenced transaction, or a
transaction that stops asserting fails the unit tier without Comfy installed.

**The inventory.** `SEAMS` in `tests/canary/comfy_seam_contracts.py` lists the
behavioral contracts. `tests/test_comfy_seam_contracts.py` checks that its
module docstring lists the same contracts in run order. Consult that canary
file for the current inventory. The behavioral tier runs on the comfy-canary
schedule against comfy master and the newest release tag; the signature tier is
`comfy_surface.TOUCHPOINTS`, aggregated and re-exported by
`comfy_forward_contracts.py`. It covers the whole package: what the driver and
the Worker read of ComfyUI outside the adapters stands in
`comfy_render_reads.py`, with the reads whose absence costs nothing in a list of
their own, and `tests/test_adapter_imports_are_manifested.py` fails on a name
that no list holds. Exact rebound contracts live in
`comfy_rebound_signatures.py`, the static `self.bind`/`Adapter.bind` inventory
in `comfy_rebound_sites.py`, and the runtime comparator in
`comfy_rebound_validation.py`. Repository tests require the AST inventory and
declarations to be bijective and prove each replacement accepts the declared
stock call shapes. The canary imports every declared target and rejects added,
removed, reordered, kind-changed, or requiredness-changed parameters even when
a replacement's `**kwargs` could otherwise accept the changed signature.

Kandinsky 5 accepts two stock `_forward` signatures. Both require the input
and timestep. Context and pooled text are either both required or both
default to `None`. Both forms default the frame replacement to `None` and
the transformer options to an empty dict. Only plain text-conditioned
image and video models qualify, including under a forced family choice.
Pure CFG trims stamped text rows before calling the stock class method,
so odd grids keep the installed version's output size. Sequence parallelism
with or without CFG keeps stock's outer forward and calls its query and
key helper on each shard. The Worker does not stamp text rows in that path.

Seven seams are held outside the behavioral suite:

| seam | where the pack rides it | held by |
|---|---|---|
| LoRA bake | `actor/lora_cast_time`, `actor/model_store` per-key bake | `bake_equivalence_canary.py` |
| legacy quant conversion | `actor/unbake` | `slab_hook_canary.py` |
| node-pack entrypoint, routes | `__init__.py`, PromptServer registration | `comfy_entrypoint_canary.py` |
| object-patch model sampling | `nodes/model_sampling.py` | `comfy_entrypoint_canary.py` |
| packed transaction and message | gate identity, latent return | `comfy_entrypoint_canary.py` |
| family forward overrides | every adapter `bind` | exact rebound signature inventory and per-family tests |
| node widget schemas | committed templates, sweep converter | `template_widget_canary.py` |

---

## 6. Operations and installation

### 6.1 Install paths

These paths install the ComfyUI pack. The engine has no install path yet.

1. **Source install:** follow [INSTALL.md](INSTALL.md) to place the checkout in
   ComfyUI's custom-node path and install its Python package. A first graph run
   with a local-only mesh (single host, N local GPUs) needs no cluster config or
   persistent Worker service.
2. **Multi-node:** `dgxm` CLI (installed with the pack, also `python -m dgx_monarch`):
   - `dgxm setup`: explicit-host, plan-first bring-up. The parser, bounded
     probes, pure compile-time profiles, config transaction, owned source/unit
     installation, verification, and receipts are separate leaves. Operational
     behavior is canonical in [INSTALL.md](INSTALL.md#guided-multi-node-setup);
     profile mappings are canonical in
     [CLUSTER.md](CLUSTER.md#guided-setup-profiles).
   - `dgxm doctor`: preflight with a check that the hostname does not resolve
     to loopback (cleared by a configured `client_bind`), fabric IP reachability,
     NCCL env sanity, torch/monarch version match across hosts, UMA/page-cache
     headroom warnings (drop_caches guidance for page cache alone, without the
     shared memory Linux counts in it), rail health. `--repair` is
     limited to a confirmed, inode/content-rechecked `chmod 0600` of the exact
     config; network/SSH/package/service/process/mesh/power remedies remain manual.
   - `dgxm init`: legacy interactive `cluster.toml` writer; config publication
     shares the destination lock and exact transaction used by the newer paths,
     and the whole file passes the config loader before anything is published.
   - `dgxm up / down / status / restart`: Worker service lifecycle (idempotent;
     systemd-backed when its user unit is installed, with a nohup fallback).
     `up` and `down` also sweep worker actor processes that outlived their
     client, by exact procfs identity, never by pattern. An outcome a host
     did not confirm exits 75 (install-service and uninstall too), a definite
     failure 1. A stop, a start and an install wait up to 10 s for the old loop
     to end, never kill it, and start nothing beside one that is still there. A
     start or an install counts only once the new loop owns the listener,
     within 10 s. A start that misses it stops the new unit, or signals the new
     loop, with the same waits: it has failed once no loop is left, and is
     unknown while one is. Mutating lifecycle legs cooperate on the target
     user's per-host lock; its exact scope and limitations are canonical in
     [INSTALL.md](INSTALL.md#guided-multi-node-setup).
   - `dgxm reap`: the same sweep on demand, including on a local-mode box
     with no `cluster.toml`; `--dry-run` prints the plan and signals nothing.
   - `dgxm update`: plain update refuses while ComfyUI runs or when any Worker
     runs from a release slot. It fetches, checks the fetched commit's exact
     torchmonarch pin and dependencies, and fast-forwards only after that check
     passes. It then installs the pin and dgx-monarch with `--no-deps` and, on
     a cluster, the pin on each Worker host, restarts the Workers and runs
     doctor. It never resolves torch/NCCL/xfuser.
     `--verify` selects the certainty-aware remote-cluster transaction split
     across inspection, remote release-slot, staged driver-pin, smoke, receipt,
     and state-machine leaves; its operational contract is canonical in
     [INSTALL.md](INSTALL.md#updating).
   - `dgxm top`: live TUI; `dgxm gate`: identity-gate the last prompt;
     `dgxm install-service`: refuses a unit it does not own and runs a start's
     checks (the loop lookup, another account's loop, the user manager's view
     after a checked daemon-reload) before it syncs the package, then installs
     and starts each host's Worker service as a systemd user unit, and fails a
     host whose unit's loop does not own its listener or whose user lingering
     is off. It checks the manager's view again after the reload and after the
     enable, before it stops or starts any loop on that host, and a refusal
     there says how far the host got.
   - `dgxm diagnostics`: read-only capture of the driver's existing
     `/dgxm/telemetry` endpoint into a new private JSON file named by
     `--output`, bounded by duration, event count and bytes. It never attaches,
     creates an admin listener or stops a Worker. A partial capture exits 3,
     and `--capabilities` reports the runtime's limits without connecting.
     Usage is canonical in [CLUSTER.md](CLUSTER.md#monarchdiagnostics).
   - `dgxm version`: prints the dgx-monarch version and its torchmonarch pin.
   - `dgxm launcher`: separately owned local CLI launcher installation, offered
     during onboarding. It plans by default, binds the selected executable and
     config, preserves unmanaged commands, and makes no Worker or dependency
     changes. Ordinary-shell PATH and dashboard endpoint verification belong
     to the launch handoff.
   - `dgxm sol-install`: stages per-host optional package plans and binds apply
     to their fleet digest under host lifecycle locks. Existing core runtime
     versions and files remain protected; other existing dependency changes
     require explicit names. A `sol-attn` that stays installed and records
     another commit than the pinned one refuses, in the plan and in apply.
     `dgxm sol-smoke` separately runs the opt-in GPU
     dense control after passive idle checks, without creating a mesh, and
     imports the package from the source each host's Worker service runs.
   - `dgxm uninstall`: under the shared config lock, stops Worker services,
     removes units, and offers a checked unlink of the reread config path.
     The ComfyUI node-pack checkout, Python environments, and models stay in place.
   - Operator lifecycle/readiness APIs share **Worker service**, **Attached
     mesh**, and **Render session** vocabulary. Unavailable live telemetry reports unknown;
     doctor's adapter preserves its legacy aggregate and exit semantics while
     projecting missing mesh evidence as unknown. The canonical meanings are in
     [CONCEPTS.md](CONCEPTS.md#operator-words).
   - Setup, safe repair, and verified update share one bounded receipt adapter;
     publication and disclosure behavior is canonical in
     [INSTALL.md](INSTALL.md#operator-receipts).
3. **cluster.toml**: single config file for hosts, bind addresses, transport,
   NCCL env as named **fabric profiles** (`[fabric.dgx-spark-pair]` ships
   pre-tuned: SOCKET_IFNAME, IB_HCA both rails, GID_INDEX 3, GDR_LEVEL SYS,
   BUFFSIZE; `[fabric.generic-roce]`, `[fabric.generic-ib]`, `[fabric.single-node]`
   templates included).

On its own, the pack writes into ComfyUI's input folder in one place, at
import, and only the demo inputs its shipped templates name
(`example_workflows/input`, drawn by `tools/gen_demo_inputs.py`).
`demo_inputs.py` copies each one into that folder when its name is absent
there. It never creates the folder. It creates each file exclusively, never
replaces, truncates or follows a file, link or folder already there, removes
a copy it could not finish, logs every name it placed, and raises no error of
its own into ComfyUI's startup; a copy that stops part way logs one WARNING
that names what it placed. A Ctrl+C is held back while one file is made and
acts right after it, so it leaves no empty or part file. A process killed there
can: the next start removes a part file under the pack's own temporary name once
it is over an hour old, and keeps a short file under a demo name, which it cannot
tell from the user's own. A demo file a user deletes returns at the next start.
`DGXM_DEMO_INPUTS=off` turns the copy off. pytest imports the entrypoint as
the root package before any fixture runs, so the test battery assigns that
switch when its conftest loads, and the entrypoint canary assigns it before it
runs the entrypoint, each whatever the shell exports. The tests of the copy
point it at scratch folders. So none writes into a shared ComfyUI tree. Two
other paths put files in that folder at a person's request, and this rule
does not cover them: a Studio upload, through ComfyUI's own upload route, and
the sweep's test media, when an operator runs `benchmark/sweep/media.py`.

Readiness, profile compilation, guided setup, repair, receipts, verified update,
and cluster smoke have CPU unit tests and two-Spark hardware checks.
Fresh installation, setup reruns, repair, and stopped-Worker readiness results
are recorded in [Validation](VALIDATION.md#operator-checks), with their scope
and limits. These checks do not establish model fidelity or fabric performance.
Verified update runs from a frozen controller snapshot and journals
migration of recognized units and source layouts to immutable releases on
both Sparks. It retains prior installations for guarded compensation.
[Validation](VALIDATION.md#operator-checks) records the normal CLI update
results and rollback scope; [INSTALL](INSTALL.md#updating) gives requirements.
Native latent RDMA remains default-off; §5.6 defines the selected-rail
qualification boundary and links the current evidence.

### 6.2 Operator and contributor skills (`skills/`)

- **`dgx-monarch`** (user skill): install, update, uninstall, cluster bring-up,
  doctor-driven troubleshooting, and topology selection.
- **`dgx-monarch-dev`** (contributor skill): adapter-authoring guide (how to
  bring a new model family up, with the cross-rank consistency and fidelity
  acceptance gates), release checklist, benchmark-harness usage, the licensing
  rules from §3 as a hard checklist.

Skills call `dgxm` rather than reimplementing operations.

### 6.3 Versioning and compatibility policy

- semver. `dgxm doctor` compares each torchmonarch reading with the pin, not
  with the other hosts. It fails its `torchmonarch` row when the driver's
  installed version is not the pin or none is installed; a host's `env` row
  when the torchmonarch in that Worker's environment is not the pin, or
  torch or torchmonarch is missing there, or its ComfyUI folder is absent;
  a host's `listener
  generation` row when the running loop recorded a torchmonarch other than
  the pin, or none, or one it could not parse (a reading the probe could not
  take is an unobserved warning); and `torch version match` when the driver
  and the hosts report different torch versions. Each row shows the versions
  it read. The attach refuses a loop on a torchmonarch other than the one
  the driver loaded before it dials (section 5.1), and Gate authority
  refuses a pair whose torch, CUDA or xFuser builds differ (section 5.2).
- torchmonarch is pinned and bumped with a changelog entry per bump; the
  developer skill documents the introspection-first upgrade process.
- xFuser runs as stock 0.8.0 or as the patched `0.7.0+dgxm.npuimport1` that
  1.4.0 installed. No version range names exactly those two, so the
  requirement admits every 0.7 release and 0.8.0, and doctor and Worker setup
  hold the exact list; a Gate PASS names the xFuser build (section 3.1, rule 3).
- yunchang must load on the installed torch. A torch that has `torch.jit.script`
  passes doctor's `yunchang` rows and Worker setup at no cost. On one that has not,
  a child of the same Python imports yunchang, without a GPU and with a time limit,
  and only an import that fails for want of that function is a failure. No version
  limit stands in the requirement, so a yunchang that stops asking for it passes,
  and so does a patched one that loads. A child that gives no answer is a warning,
  and setup goes on. A Worker process keeps a clear answer until it ends.
- ComfyUI: track nightly (project policy), with a CI canary job that runs the
  node-pack import and a CPU-only graph-build daily against comfy master and
  the newest release tag. The release entry's ComfyUI changes only when ComfyUI
  tags a release, so a red master beside a green release indicates an upstream
  change. A red release on an unchanged tag indicates a change in this
  repository or in torch and ComfyUI's requirements, which the job installs
  unpinned.
- Templates follow master's widget order. A stock widget that ComfyUI
  inserts mid-node or appends, and that a ComfyUI release this project
  supports still lacks, is a row in `stock_widget_drift.py`: the widget, the widget it
  follows, and the value every template holds, its default. The row leaves
  when the support floor passes the release that added the widget. A reader
  that maps `widgets_values` by a running ComfyUI's order re-reads with the
  row only when the values outrun that order, and drops the widget only at that
  value; the frontend extension restores the node by name. On every node it
  restores by name, a saved choice this ComfyUI does not list stays as saved,
  so ComfyUI reports it and refuses the prompt; the extension never puts
  another file, sampler or option in its place. The canary requires that value
  on every ComfyUI it runs against.
- A model-family forward that ComfyUI rebuilt between releases this project
  supports keeps one stock form per construction
  (`comfy_forward_contracts.STOCK_FORMS`). A module constant that only that
  construction defines names the form, and the adapter builds the form the
  installed ComfyUI has; with neither, it refuses class P at the first
  forward. The canary requires exactly one form on a tree, whole, and each
  form's stock-equivalence tests on the trees that have it. A form leaves
  when the support floor passes the release that dropped it.
- The upstream gate replays master's checkpoint prefix rule. A part of that
  rule a supported release still has and master dropped lives in
  `stock_prefix_drift.py` and applies where the ComfyUI an answer is for has
  it: the loaded function answers in a process that has loaded detection,
  and otherwise the source the process would import or the checkout a caller
  names. Where that cannot be told, the gate refuses a file either rule
  refuses. The canary holds the reading against ComfyUI's own function on
  master and the newest release, and the part leaves when the support floor
  passes the release that dropped it.

---

## 7. Repository layout & maintainability

This is a selected map of the files that own a contract, not a full file
inventory. Add a file here when it takes ownership of a lifecycle,
compatibility, or release boundary that a maintainer must be able to find.

```
dgx-monarch/
├── LICENSE                    # Apache-2.0
├── NOTICE                     # copyright line, vendored-kernel notice
├── README.md                  # §8
├── pyproject.toml             # package metadata + pins, dgxm entrypoint
├── src/dgx_monarch/
│   ├── nodes/                 # thin nodes + setup binding
│   │   ├── abandoned_heal.py  # the #87 abandoned-lease reset, shared with Fleet
│   │   ├── action_security.py # same-origin checks for browser driver actions
│   │   ├── empty_schedule.py  # Sampler Custom's answer to a schedule without
│   │   │                      #   one sigma, given without a Worker
│   │   ├── execution_event_routes.py # GET /dgxm/execution-events: every read
│   │   │                      #   renews the observer lease
│   │   ├── fleet_cleanup.py   # cancellation-safe Fleet resource retirement
│   │   ├── fleet_jobs.py      # Fleet job-list assembly, its per-prompt limit, one progress bar
│   │   ├── gate_capacity_stop.py # a ceremony's stop when its request cannot fit
│   │   ├── gate_ceremony.py   # one ceremony's render legs, frozen as evidence
│   │   ├── gate_nothing_to_gate.py # a no-material verdict from the Workers'
│   │   │                      #   swap cycle, with no proof render
│   │   ├── gate_process_state.py # process-lifetime first-use Gate state
│   │   ├── gate_process_verdicts.py # one process-verdict publication and its reads
│   │   ├── gate_provenance.py # mandatory all-rank Gate source bracket
│   │   ├── gate_verdict.py    # verdict derivation, lever quarantine, publication
│   │   ├── metrics_route.py   # bounded finite Prometheus projection
│   │   ├── model_patch_preflight.py # driver refusals for the per-render skip,
│   │   │                      #   context-window, shift and LoRA patches,
│   │   │                      #   the H3 image latent's shift, a mask or
│   │   │                      #   references the Flux family or Qwen-Image
│   │   │                      #   cannot shard, MOSS-Image reference images
│   │   │                      #   and text bias, and a quantized kind, INT8
│   │   │                      #   included, its family has not compared sharded
│   │   ├── h3_context_windows.py # the node that carries ComfyUI's MiniMax H3
│   │   │                      #   context windows to the Workers
│   │   ├── pending.py         # terminal sample-result ownership and cleanup
│   │   ├── pending_load_relief.py # the render site frees the driver's models
│   │   │                      #   before a model load still to come that the
│   │   │                      #   Workers would not fit; refuses nothing
│   │   ├── pipeline.py        # bounded FIFO submission/abort orchestration
│   │   ├── pipeline_abort.py  # a refused quote's pipeline abort, on a
│   │   │                      #   thread of its own
│   │   ├── recycle_guard.py   # reset single-flight/rate ownership past HTTP timeout
│   │   ├── render_session.py  # node-side names for the mesh_session.py API
│   │   ├── residency_record.py # what this box's Workers hold in each model slot,
│   │   │                      #   tracked at load and dispatch; every
│   │   │                      #   check that credits a loaded DiT reads it
│   │   ├── resolved_topology.py # what auto read and chose, for telemetry, and
│   │   │                      #   the ranks that split a batch, for the memory checks
│   │   ├── sampler_wire.py    # sampler output merge and stock noise rebuild
│   │   ├── strict_json.py     # non-finite-safe public JSON normalization
│   │   └── setup_binding.py   # follow-up RPC topology/token reassertion
│   ├── actor/                 # GPUWorker, model store, failure decorators
│   │   ├── comfy_custom_nodes.py # headless custom-node discovery/cleanup
│   │   ├── comfy_start.py     # ComfyUI's own start steps a Worker repeats:
│   │   │                      #   model folders and the packs' import path
│   │   ├── context_room.py    # free memory for the Worker's CUDA context
│   │   │                      #   before its first CUDA call, and the refusal
│   │   ├── pread_backend.py   # lazy safetensors backend shim
│   │   ├── load_profile_file.py # bounded per-host directory of Init
│   │   │                      #   load_profile reports
│   │   ├── capacity_quote.py  # one rank's price for one slot, as data: the
│   │   │                      #   ladder's arithmetic and the wire row it fills
│   │   ├── rescue_offer.py    # capacity rescue offer parts, shared by the
│   │   │                      #   ladder that raises one and the quote row
│   │   ├── rank_readiness.py  # the post-load readiness flag every whole-model
│   │   │                      #   topology crosses before the first collective
│   │   ├── render_stage.py    # how far this rank's render has come, which
│   │   │                      #   decides who a failure's report names
│   │   ├── sample_protocol.py # the GPUWorker sample body `_sample_impl` runs
│   │   ├── comfy_ephemeral.py # ComfyUI's end-of-node clean-up, after each
│   │   │                      #   sample
│   │   ├── slab_wrap.py       # minimal DLPack view of slab-owned byte ranges
│   │   ├── resident_ledger.py # tells comfy what a slab or a shard already
│   │   │                      #   holds, so its sample-time load stops asking;
│   │   │                      #   and drops a slot with no host copy
│   │   ├── store_load.py      # fresh-load path of ensure: ladder, load, adoption
│   │   ├── store_load_ownership.py # exact fresh-load resource/slot transaction
│   │   ├── store_slab_admit.py # the slab capacity check, its card text, and
│   │   │                      #   the sentence printed when neither fits
│   │   ├── stored_model.py    # resident-slot resource identity and close order
│   │   ├── worker_capacity.py # the capacity_quote endpoint body: this rank's
│   │   │                      #   slots, one snapshot, one running budget
│   │   ├── worker_compile.py  # opt-in DiT block compilation boundary
│   │   ├── guidance_render.py # Skip Layer Guidance on the render clone, and
│   │   │                      #   its Worker refusal
│   │   ├── context_windows_render.py # MiniMax H3 context windows on the render
│   │   │                      #   clone, and the Worker refusals in the load guard
│   │   ├── model_sampling_render.py # the SD3 or MiniMax H3 shift node on the
│   │   │                      #   render clone, and the H3 shift's Worker refusals
│   │   ├── lora_shape_guard.py # the refusal of a LoRA patch that changes a
│   │   │                      #   weight's shape, before any bake
│   │   ├── lora_partial_load.py # a one-GPU partial load with a LoRA stack: the
│   │   │                      #   low-RSS bake taken for that load, or the
│   │   │                      #   refusal where an FP8 layer would differ
│   │   ├── in_place_fallback.py # a classic LoRA bake that does not fit is
│   │   │                      #   baked in place on the held base, when the
│   │   │                      #   driver sent the gate's permission (§5.9)
│   │   ├── vae_decode.py      # the vae_decode endpoint and the one resident
│   │   │                      #   decode VAE an actor may hold (§5.6)
│   │   └── rdma_handoff.py    # durable worker descriptor ownership + ACK
│   ├── adapters/              # §5.3 registry (one file per family)
│   │   ├── flux_shared.py     # control-span/shard helpers the flux forwards
│   │   │                      #   share with hunyuan, lens, and qwen_image,
│   │   │                      #   and the scan and refusal of a mask they
│   │   │                      #   cannot apply
│   │   ├── attention_inputs.py # what ComfyUI hands a model-level attention
│   │   │                      #   op, and the closed keyword set it accepts
│   │   ├── stock_attention.py # stock attention left in place under sequence
│   │   │                      #   parallelism, run without an attention
│   │   │                      #   module's kernel pin
│   │   ├── index_cache.py     # bounded per-device cache of the Ulysses pad
│   │   │                      #   path's index tensors
│   │   ├── flux3_packing.py   # FLUX.3 Klein span clipping, stream shards, and
│   │   │                      #   pad rows
│   │   ├── moss_image_seams.py # MOSS-Image window cut, block-patch vetting,
│   │   │                      #   fused-norm route and attention ledger
│   │   ├── ltx_timestep.py    # LTXAV's per-frame timestep rows on one rank
│   │   ├── wan_timestep.py    # Wan's per-frame timestep rows on one rank
│   │   ├── wan_norm_parity.py # Wan's fused norm at one GPU's rows on every rank
│   │   ├── wan_dancer_size.py # the picture sizes WanDancer's audio takes and
│   │   │                      #   those Wan-Animate 2 splits, one question each
│   │   │                      #   for the driver and every rank
│   │   ├── ring_merge.py      # the ring's merge as a plain function, so every
│   │   │                      #   render rounds alike
│   │   └── minimax_h3_packing.py # MiniMax H3 per-token packing, masked-row
│   │                          #   times and checkpoint timestep embeddings
│   ├── kernels/               # proven-exact kernel replacements (§4)
│   │   ├── int8_gemm.py       # the int8_gemm option: knob, install points,
│   │   │                      #   fallbacks and their log lines
│   │   └── int8_gemm_triton.py # MIT, vendored (§3.1): the Triton INT8 GEMM,
│   │                          #   its proxy and the import hook
│   ├── fp8_compute.py         # [worker_args] fp8_matrix_mult on each actor
│   │                          #   build, and the `FP8 compute:` line a wrapper
│   │                          #   on comfy.ops.pick_operations logs per build
│   ├── demo_inputs.py         # copies the templates' demo inputs into ComfyUI's
│   │                          #   input folder where a name is absent (§6.1)
│   ├── comfy_surface.py       # runtime Comfy touchpoint/signature assertion
│   ├── comfy_render_reads.py  # the ComfyUI names read outside the adapters,
│   │                          #   part of the same inventory
│   ├── stock_widget_drift.py  # stock widgets older supported ComfyUI
│   │                          #   releases lack, and what templates hold
│   ├── stock_prefix_drift.py  # stock's checkpoint prefix rule on key names,
│   │                          #   and the part older supported releases keep
│   ├── comfy_forward_contracts.py # aggregate/re-export forward compatibility map
│   ├── comfy_rebound_signatures.py # exact stock rebound-method contracts
│   ├── comfy_rebound_sites.py # declared static self.bind/Adapter.bind inventory
│   ├── comfy_rebound_validation.py # exact signature/requiredness comparator
│   ├── topology.py            # dataclasses + auto-mode resolution
│   ├── topology_table.py      # the auto-mode table rows (data)
│   ├── topology_cfg_evidence.py # dated evidence each cfg row needs
│   ├── skip_layer_guidance.py # Skip Layer Guidance wire, activity test and
│   │                          #   refusal reasons (stdlib leaf)
│   ├── h3_context_windows.py  # MiniMax H3 context-window wire, refusal reasons,
│   │                          #   window schedule and row count (stdlib leaf)
│   ├── h3_sigma_shift.py      # the MiniMax H3 shift node's refusal reasons and
│   │                          #   the one-frame image latent it guards (stdlib leaf)
│   ├── refusal.py             # the four refusal classes, their guards and tags (§5.9)
│   ├── render_models.py       # the models one render runs, each with its own
│   │                          #   options and LoRA stack, for the waivers
│   ├── split_sampling.py      # two models on cfg2 that sample with different
│   │                          #   settings: the refusal both sides print
│   ├── start_noise_rows.py    # start noise whose rows do not fit the batch under
│   │                          #   dp: the refusal both sides print
│   ├── file_lock.py           # another process's file lock, waited for with an
│   │                          #   end and a log line that names the lock
│   ├── xfuser_build.py        # the exact xFuser builds that may run, checked by
│   │                          #   doctor and by Worker setup
│   ├── yunchang_load.py       # whether yunchang loads on the torch beside it,
│   │                          #   read by doctor and by Worker setup
│   ├── error_utils.py         # total diagnostics + cancellation-first composition
│   ├── retry_policy.py        # bounded retry outcomes without stale diagnostics
│   ├── actor_lifetime.py      # actor-side reaper (stdlib leaf; watcher installed
│   │                          #   at bootstrap, lease trigger armed by the client)
│   ├── client_lease.py        # driver-side lease renewer for live fleets
│   ├── mesh.py                # attach/spawn/shutdown, registry lock + callback
│   ├── mesh_attach.py         # transport enable, the pre-dial id gate, heal
│   │                          #   and the in-process retry
│   ├── automatic_restart.py   # the driver's own Worker restart, only while no
│   │                          #   actor runs, and the final attach errors
│   ├── worker_proc_id.py      # per-start Worker proc id: derive, dial, refuse
│   ├── worker_runtime.py      # each rank's torch/CUDA build against the
│   │                          #   driver's, the rule Gate authority holds
│   ├── rank_failure.py        # a failed rank's report, and the driver's grace
│   ├── delivery_faults.py     # the fault hook's delivery failures and the price
│   │                          #   wait that ends on one (stdlib leaf)
│   ├── restart_reattach.py    # the render's re-attach after every Worker loop
│   │                          #   restarted: id check, teardown, refusals
│   ├── restart_pinned.py      # a Pipeline's or Gate's restart: retire, refuse
│   ├── mesh_capacity_consent.py # capacity-rescue consent constants + grant check
│   ├── mesh_creation.py       # creation publication, claims, and recovery
│   ├── mesh_lease.py          # setup-generation and raw-RDMA-read leases
│   ├── mesh_lease_retirement.py # lease retirement, finalization, owner handoff
│   ├── mesh_liveness.py       # out-of-process proof that a dead fleet's worker
│   │                          #   processes are gone, and the latch release
│   ├── mesh_recycle.py        # typed deliberate-stop outcomes and transaction
│   ├── mesh_session.py        # driver-side exclusion for logical render sessions
│   ├── mesh_setup.py          # setup generations, budgets, acks + dispatch tokens
│   ├── mesh_setup_state.py    # typed same-handle process-group transition state
│   ├── mesh_setup_transition.py # worker-policy broadcast and process-group
│   │                          #   setup behind MeshHandle's methods
│   ├── rendezvous_port.py     # which port a setup's rendezvous store gets,
│   │                          #   across every fleet of the driver process
│   ├── mesh_safety.py         # lifecycle classification + pure safety policy
│   ├── mesh_teardown.py       # stop authority and supervision reconciliation
│   ├── monarch_semantics.py   # stdlib-only torchmonarch behavior probes
│   ├── monarch_surface.py     # the torchmonarch names and call shapes the pack
│   │                          #   uses, which the weekly canary compares under
│   │                          #   the pin and under the latest wheel
│   ├── monarch_lifecycle_touchpoints.py # the part of that list that teardown and
│   │                          #   the fault hook rest on
│   ├── monarch_touchpoint_spec.py # touchpoint record + signature comparison
│   │                          #   (stdlib leaf; keeps the manifest importable)
│   ├── monarch_policy.py      # validated Monarch process policy: installed
│   │                          #   before the runtime import, then read back
│   ├── monarch_policy_io.py   # policy, trust-fingerprint and driver-host
│   │                          #   readers that import neither Monarch nor Torch
│   ├── monarch_launch.py      # explicit process launch policy that keeps the
│   │                          #   controller's environment out
│   ├── monarch_capabilities.py # path-redacted Monarch artifact and native-load
│   │                          #   facts, without hardware probes
│   ├── monarch_diagnostics.py # opt-in Monarch metrics on a bounded daemon
│   │                          #   queue; no Jobs, servers or spans
│   ├── absorb_fire.py         # one greppable INFO line per teardown-absorption
│   │                          #   site (stdlib leaf; used by soak diagnostics)
│   ├── fault_repeats.py       # report an unhandled cluster fault once, then
│   │                          #   count its exact repeats (stdlib leaf)
│   ├── attach_trace.py        # one greppable line per cluster-attach phase:
│   │                          #   the vocabulary, the timer, and the parser
│   │                          #   the TROUBLESHOOTING #101 grep depends on
│   ├── attention_pins.py      # per-module kernel pins: one walk per load, the
│   │                          #   render record's counts, the class-K waiver
│   ├── attention_pins_record.py # the record fields folded across ranks, and
│   │                          #   their one line
│   ├── capacity_agreement.py  # driver-mediated pre-load fan out: every rank
│   │                          #   prices before any rank allocates
│   ├── capacity_memory.py     # one /proc/meminfo parser and what it may claim
│   ├── consent_observe.py     # worker refusal descriptors as consent-panel cards
│   ├── driver_footprint.py    # driver-side footprint policy (no torch or
│   │                          #   monarch import; render-path pending-load refusal)
│   ├── host_locality.py       # whether a configured host is this box: one
│   │                          #   lookup a name, a failed one repeated
│   │                          #   after 60 s on its own thread
│   ├── driver_unload.py       # free ComfyUI's driver models, then the actors'
│   │                          #   allocator caches, before a render-site
│   │                          #   capacity refusal, checking again after each
│   ├── swap_credit.py         # the copy a load's own slot drops first, counted
│   │                          #   at the driver host's prices from the Worker's
│   │                          #   own credit (nodes/loader_relief.py asks)
│   ├── driver_uma_memory.py   # on unified memory, ComfyUI's free-memory reading
│   │                          #   in the driver is MemAvailable less a floor (§5.9)
│   ├── vae_encode_item.py     # on unified memory, the driver encodes a batch
│   │                          #   of images one image a call (§5.9)
│   ├── driver_text_generation.py # a text model's cache opens in the driver where
│   │                          #   ComfyUI builds no queue for it (§5.9)
│   ├── capacity_classic_bake.py # what a LoRA stack's classic bake adds to the
│   │                          #   stock price, and the in-place bake's own
│   │                          #   price (§5.9)
│   ├── capacity_lora_change.py # what a LoRA change made in place on a held
│   │                          #   slab or shard asks for (§5.9)
│   ├── vae_decode_relief.py   # on unified memory, before a VAE decode ComfyUI
│   │                          #   prices above its free memory the driver has it
│   │                          #   free that much from its text encoders (§5.9)
│   ├── vae_decode_route.py    # Worker-assisted VAE decode (§5.6): the knob,
│   │                          #   the keyed stock-decode wrappers and the split
│   ├── vae_decode_pumps.py    # one thread per Worker rank that carries units out
│   │                          #   and replies back
│   ├── vae_decode_piece.py    # the small decode that the driver and each Worker
│   │                          #   compare before a Worker's first unit
│   ├── vae_decode_plan.py     # unit plans read off ComfyUI's own loops, and
│   │                          #   their verified replays
│   ├── vae_decode_host_memory.py # copies from the GPU into host pages that the
│   │                          #   CPU has written before (stdlib leaf)
│   ├── vae_decode_h3_tiles.py # how many MiniMax H3 tiles go into each call of
│   │                          #   the decoder, the same on both sides, the
│   │                          #   memory a split needs for that on the driver,
│   │                          #   and how finished chunks get into the picture
│   ├── vae_decode_schedule.py # the two-ended unit board: the driver takes the
│   │                          #   front, the ranks the back (stdlib leaf)
│   ├── vae_decode_families.py # which VAEs split, through which stock decode,
│   │                          #   and why the rest do not
│   ├── vae_decode_env.py      # what a Worker's decode shares with the
│   │                          #   driver's: compared, or adopted for the decode
│   ├── vae_decode_flags.py    # torch's settings that change what a decode
│   │                          #   computes, read and set by name, and the
│   │                          #   start options that end a split (leaf)
│   ├── vae_decode_protocol.py # required evidence for each unit request
│   ├── vae_decode_census.py   # the census of a VAE's code both sides take,
│   │                          #   so a split runs only on the same code
│   │                          #   (stdlib leaf)
│   ├── vae_decode_attention.py # where a decoder binds its attention, and
│   │                          #   which functions may be shared (stdlib leaf)
│   ├── vae_decode_compare.py  # where two censuses differ (stdlib leaf)
│   ├── vae_decode_pythons.py  # the Python versions a decode splits on
│   │                          #   (stdlib leaf)
│   ├── vae_decode_instructions.py # the closed list of Python instructions the
│   │                          #   census can follow (stdlib leaf)
│   ├── vae_decode_comprehension.py # a comprehension on Python 3.11, followed
│   │                          #   where it stands (stdlib leaf)
│   ├── vae_decode_operators.py # the methods Python runs for an operator
│   │                          #   (stdlib leaf)
│   ├── vae_decode_writes.py   # whether a decoder changes or keeps a buffer or
│   │                          #   a weight of its own (stdlib leaf)
│   ├── vae_decode_instance.py # a decoder object's own attributes, read without
│   │                          #   running its code (stdlib leaf)
│   ├── vae_decode_process.py  # memory and transfer settings that only one of
│   │                          #   the two processes has (stdlib leaf)
│   ├── vae_decode_loader.py   # what ComfyUI's two model loaders keep on a VAE,
│   │                          #   and the weights a layer is handed (stdlib leaf)
│   ├── vae_decode_outside.py  # refuses functions from outside ComfyUI and
│   │                          #   torch (stdlib leaf)
│   ├── vae_decode_code.py     # digests of Python code without its file
│   │                          #   name or line numbers (stdlib leaf)
│   ├── vae_decode_reads.py    # the names a function's code reads, followed
│   │                          #   to what they are bound to (stdlib leaf)
│   ├── vae_decode_remote.py   # the per-unit RPC, its wire shape and the VAE's
│   │                          #   file identity
│   ├── vae_decode_telemetry.py # one INFO line per decode, the fallback
│   │                          #   WARNING and the last record
│   ├── fsdp_proof_scope.py    # FSDP clean-reload scope + the topology test
│   │                          #   that selects it, below either caller
│   ├── operator_actions.py    # inert, safety-classed readiness remediation catalog
│   ├── operator_activity.py   # additive health/activity/maintenance presentation
│   ├── operator_profiles.py   # compile-time safe/balanced/advanced authoring policy
│   ├── operator_readiness.py  # canonical three-layer readiness normalizer
│   ├── rails.py               # RDMA rail byte counters and link state from
│   │                          #   sysfs (stdlib leaf; telemetry reads both)
│   ├── telemetry_events.py    # bounded strict-JSON event-tail projection
│   ├── telemetry_fleet.py     # the last Fleet wave's per-job rows: rank, host,
│   │                          #   box, duration, prompt digest, driver-clock start
│   │                          #   and end, and a marker when another box's host answers
│   ├── telemetry_steps.py     # per-render step marks: each render times a step
│   │                          #   against its own last one (stdlib leaf)
│   ├── telemetry_ceremony.py  # Gate ceremony windows and the first-render
│   │                          #   claim for the progress tracker (stdlib leaf)
│   ├── telemetry_pool.py      # the bounded /proc scan behind the retained-pool
│   │                          #   figure (stdlib leaf; telemetry keeps its cache)
│   ├── telemetry_request.py   # when the driver first heard from the ComfyUI
│   │                          #   request a render belongs to (request_since)
│   ├── runtime_diagnostics.py # bounded advisory phase timings shared by the
│   │                          #   driver and actors (stdlib leaf)
│   ├── runtime_timing.py      # advisory queue-wait and GPU-phase timers; the
│   │                          #   asyncio lock and executor behave as before
│   ├── diagnostic_session.py  # finite sanitized dgxm diagnostics captures and
│   │                          #   their private export
│   ├── execution_events.py    # opt-in prompt-bound observation journal and its
│   │                          #   observer lease; never runtime authority
│   ├── runtime_observer.py    # render, Fleet and RDMA hooks that publish to
│   │                          #   that journal only while a lease holds
│   ├── residency_doors.py     # the mesh layer's doors through which every rank's
│   │                          #   models go, announced to the record nodes/ keeps
│   ├── finite_json.py         # dependency-free non-finite-to-null JSON
│   │                          #   normalization for the driver and companion
│   ├── studio_resource_validation.py # data-only check of packaged Studio files,
│   │                          #   run by setup, update and Worker cleanup
│   ├── engine/                # the engine without ComfyUI, under construction (§12)
│   ├── studio/                # optional Studio companion and its optional
│   │                          #   user unit, with the compiled bundle
│   │                          #   (frontend source in studio/); see
│   │                          #   docs/STUDIO.md for its contracts
│   ├── transfer.py            # messaging + RDMA return paths
│   ├── transfer_utils.py      # pure tensor-tree/split/read helpers
│   ├── rdma_poison.py         # process-lifetime poison records + one-time report
│   ├── rdma_ownership.py      # process-lifetime handoff registry + tombstones
│   ├── rdma_job_registry.py   # bounded process roots for unresolved reads
│   ├── rdma_read_attempt.py   # durable per-contender operation state
│   ├── rdma_read_driver.py    # root/start/join/recovery envelope
│   ├── rdma_read_job.py       # exact-once scratch-read state machine
│   ├── rdma_read_token.py     # read-token publication, proof, and retirement
│   ├── rdma_receiver.py       # fail-closed read/drop/ACK transaction
│   ├── rdma_settlement.py     # durable local-drop publication helpers
│   ├── native_return_latch.py # driver latch: messaging after a failed native
│   │                          #   read, cleared only by a driver restart
│   ├── occupancy_metrics.py   # opt-in occupancy gauges, sampled on
│   │                          #   the existing metrics thread (stdlib leaf)
│   ├── return_phases.py       # one native return's phase split for the result
│   │                          #   row, the render log line and the qualifier
│   ├── return_diagnostics.py  # observational return counters; never evidence
│   │                          #   for ACK, release or reuse
│   ├── tui/readiness_view.py  # pure canonical readiness renderer for the TUI
│   ├── tui/diagnostics_view.py # fixed, bounded display of recent driver timings
│   ├── tui/view_helpers.py    # dashboard rendering/recording helpers
│   └── cli/                   # dgxm command adapters and lifecycle leaves
│       ├── arguments.py        # public parser; command effects stay in leaves
│       ├── ask.py              # every question on the terminal; a missing answer
│       │                       #   is one error, whatever closed standard input
│       ├── cluster_smoke.py    # owned DP/NCCL/source-cohort smoke + typed cleanup
│       ├── config_removal.py   # checked lock-bound durable config unlink
│       ├── diagnostics_command.py # dgxm diagnostics: bounded read-only capture
│       │                       #   of the driver's telemetry endpoint
│       ├── doctor_nccl.py      # loaded NCCL library probe and the cross-host row
│       ├── doctor_permissions.py # config-mode diagnostic row
│       ├── doctor_repair.py    # exact-file chmod-only repair transaction
│       ├── doctor_worker_context.py # the host's owned Worker release for
│       │                       #   Doctor's environment probe
│       ├── gate_last.py        # pure `gate --last` rewrite of one chosen
│       │                       #   history entry, shared with Studio
│       ├── launcher.py         # managed local command ownership and publication
│       ├── loopback_http.py    # the opener for reads of a server on this box,
│       │                       #   which ignores the environment's proxy, and
│       │                       #   a JSON read with a limit on the whole reply
│       ├── comfy_ports.py      # the addresses where a local ComfyUI may answer,
│       │                       #   and whether a driver with this pack is there
│       ├── comfy_processes.py  # which processes are ComfyUI, what their flags
│       │                       #   say and where they listen; sends no request
│       ├── comfy_top.py        # foreground driver and owned dashboard supervisor
│       ├── comfy_top_process.py # bounded owned-process signal and settlement helpers
│       ├── comfy_top_signal.py # owned foreground signal observation and startup gate
│       ├── legacy_init.py      # compatibility interactive config writer
│       ├── legacy_update.py    # plain update: fetch, dependency check,
│       │                       #   fast-forward, pin install, restart
│       ├── legacy_update_dependencies.py # plain update's candidate dependency
│       │                       #   check before the fast-forward
│       ├── release_slot.py     # read-only release-slot probe for Doctor and plain update
│       ├── lifecycle.py        # Worker service lifecycle and package/pin effects
│       ├── lifecycle_generation.py # Worker generation marker/fence capabilities
│       ├── lifecycle_host.py   # host certainty, locality, and listener proofs
│       ├── lifecycle_lock.py   # shared per-user service-mutation serialization
│       ├── lifecycle_scripts.py # lock-held Worker start/stop payload builders
│       ├── lifecycle_systemd.py # canonical legacy unit + ownership proof
│       ├── lifecycle_unit_proof.py # the update's own unit as proof where its
│       │                       #   generation record is gone
│       ├── lifecycle_units.py  # install-service and uninstall unit commands
│       ├── loop_lookup.py      # this account's Worker loop processes, one shell reading
│       ├── listener_generation.py # which process holds a loop's LISTEN socket,
│       │                       #   how long it has held it, the id it serves,
│       │                       #   and the doctor row
│       ├── operator_receipt.py # bounded disclosure-safe receipt schema/writer
│       ├── receipt_files.py    # receipt folder walk (writer and preflight) and
│       │                       #   no-clobber file steps
│       ├── receipt_preflight.py # read-only refusal of an unusable receipt path,
│       │                       #   before any operation runs
│       ├── receipt_sanitize.py # conservative receipt-note redaction leaf
│       ├── sol_attn_prerequisites.py # passive optional dependency/header/cache evidence
│       ├── sol_install.py      # per-host plans and reviewed fleet digest
│       ├── sol_install_payload.py # isolated wheel staging and protected package apply
│       ├── sol_staging.py      # removes the private Sol staging of abandoned
│       │                       #   Studio reviews on one host, under the lifecycle lock
│       ├── sol_install_guard.py # bounded passive maintenance idle guard
│       ├── sol_install_inventory.py # installed metadata and proven editable companions
│       ├── sol_install_protected_links.py # read-only protected link and target evidence
│       ├── sol_install_requirements.py # built-wheel dependency checks before mutation
│       ├── sol_smoke.py        # explicit model-free GPU dense kernel control
│       ├── setup_apply.py      # confirmed lock-held setup mutation/settlement
│       ├── setup_cli.py        # strict public setup parsing/presentation boundary
│       ├── setup_command.py    # plan/confirmation/config-lock coordinator
│       ├── setup_config_carry.py # operator tables a re-apply keeps from the existing file
│       ├── setup_config_fd.py  # cancellation-safe bounded fd primitives
│       ├── setup_config_io.py  # strict rendering/snapshot/atomic config I/O
│       ├── setup_config_lock.py # shared per-destination config-mutation lock
│       ├── setup_config_parent.py # durable no-follow parent creation and the plan's read-only check of it
│       ├── setup_config_transaction.py # prepublished config recovery authority
│       ├── setup_config_types.py # config snapshot/mutation records
│       ├── setup_models.py     # immutable setup requests, plans, and outcomes
│       ├── setup_probe.py      # explicit-host bounded discovery and comparison
│       ├── setup_probe_script.py # bounded remote probe script payload
│       ├── setup_receipt_timing.py # bounded receipt timing/outcome helpers
│       ├── setup_recheck.py    # confirmation-bound config/host identity recheck
│       ├── process_inspector.py # temporary root-authenticated marker-only inventory
│       ├── setup_process_inspection.py # source/UID/boot/freshness-checked inspection client
│       ├── setup_services.py   # certainty-aware owned service/source transaction
│       ├── setup_services_compensation_script.py # intent-latched owned cleanup
│       ├── setup_services_generation.py # embedded generation marker/fence helpers
│       ├── setup_services_platform.py # concrete SSH/systemd transaction adapter
│       ├── setup_services_probe_script.py # read-back of what the transaction published
│       ├── setup_services_report.py # words for a host that refused or keeps the new service
│       ├── setup_services_evidence.py # what setup must see on a host before any change
│       ├── private_group.py    # one rule for folders only this account can write, and a helper that creates them 0700
│       ├── setup_services_activation_scripts.py # exact systemd effect scripts
│       ├── setup_services_manifest_script.py # trusted remote manifest/JSON reader
│       ├── setup_services_scripts.py # bounded remote ownership/effect scripts
│       ├── setup_services_rsync_lock.py # token/inode-bound staging lock
│       ├── setup_services_storage_scripts.py # private release reservation/cleanup
│       ├── setup_source.py     # imported source identity/manifest binding
│       ├── setup_verification.py # doctor-first cluster-smoke evidence adapter
│       ├── studio_command.py   # dgxm studio: config-derived launch, the Studio
│       │                       #   user unit, tunnel line
│       ├── update_activity.py  # read-only driver activity and opt-in
│       │                       #   privileged process checks
│       ├── update_bootstrap.py # runs the update controller from a copy of its own
│       │                       #   package, apart from the checkout it updates
│       ├── update_cancellation.py # cancellation-precedence helper
│       ├── update_check_outcome.py # how a doctor or smoke process ended: verdict,
│       │                       #   unknown, or no verdict (a named failure)
│       ├── update_command.py   # concrete verified-update platform adapter
│       ├── update_dependency_contract.py # read-only dependency closure checks
│       │                       #   run in each target interpreter
│       ├── update_dependency_diagnostics.py # bounded local dependency remedies,
│       │                       #   never copied into receipts
│       ├── update_doctor_diagnostics.py # bounded Doctor categories for updater
│       │                       #   stderr
│       ├── update_driver_pin.py # driver-pin change: stage both wheels, switch or restore offline
│       ├── update_end_state.py # where an update that stopped short left the hosts
│       ├── update_entrypoint.py # serialized execution and receipt publication
│       ├── update_inspect.py   # exact target dependency/source inventory checks
│       ├── update_installation.py # recognizes and journals the Worker installation
│       │                       #   layouts a verified update supports
│       ├── update_lock.py      # per-checkout flock: one driver-side update at a time
│       ├── update_pin_diagnostic.py # bounded local ownership errors, separate from receipts
│       ├── update_receipt.py   # bounded update step-to-receipt adapter
│       ├── update_repository.py # read-only checkout and origin observations
│       │                       #   the update controllers share
│       ├── update_release.py   # private remote release slots: one host at a time
│       │                       #   switch, readback, compensation, finalize
│       ├── update_release_report.py # per-host stderr lines when a release change stops short
│       ├── update_release_types.py # slot value types, runner seams, metadata checks
│       ├── update_retire_proof.py # host side: the few uninspectable processes the system vouches for
│       ├── update_retire_remote.py # host side: remove only release slots proven dead
│       ├── update_retirement.py # release_retirement step: per-host runs and counts
│       ├── update_stage_cleanup.py # total pre-activation cleanup settlement
│       ├── update_stage_failure.py # cleanup-aware staging failures
│       ├── update_support.py   # private staging dir and process-enumeration guards
│       ├── update_transaction.py # certainty-aware verified-update state machine
│       ├── update_types.py     # certainty-bearing update operation contract
│       ├── update_worker_lifecycle.py # generation-bound Worker update settlement
│       ├── vae_decode_row.py   # doctor row: the decode knob and the driver's
│       │                       #   last VAE decode, read over HTTP
│       ├── driver_memory_row.py # doctor row: which free-memory reading the
│       │                       #   running driver has, from its /system_stats,
│       │                       #   and what it says of its encode rule
│       ├── update_worktree.py  # owned detached-worktree cleanup
│       ├── update_worker_attestation.py # exact remote source/pin-payload proof
│       └── worker_loop.py      # `python -m dgx_monarch.cli.worker_loop`, the
│                               #   process each Worker host's unit starts
├── web/js/dgx_monarch_readiness_model.js # pure fail-closed browser normalizer
├── tests/canary/              # Comfy and torchmonarch surface canaries
├── tools/check_artifacts.py   # offline manifest check, and the only writer of
│                              #   example_workflows/artifacts.toml
├── tools/gen_studio_inventory.py # the only writer of
│                              #   src/dgx_monarch/studio/resource_hashes.py,
│                              #   the Studio data files and
│                              #   web/js/dgx_monarch_presentation.js; --check verifies
├── tools/fp8_paths.py        # ComfyUI's operations pick for a checkpoint, read
│                              #   from its header; the comfy canary checks the
│                              #   reproduced rule against comfy master
├── tools/gen_dgxm_top_image.py # renders docs/media/dgxm-top.svg from a
│                              #   synthetic recording
├── tools/gen_demo_inputs.py   # draws example_workflows/input from code
├── tools/suite_parts.py       # which test files each part of the CPU suite
│                              #   runs; scripts/test_cpu.sh and CI use it
├── example_workflows/artifacts.toml # the model files each template needs
│                              #   staged: models subfolder, source, size, sha256
├── example_workflows/input/   # the demo images, clips and music the templates'
│                              #   input nodes name
├── benchmark/                 # matrix and sweep harnesses + quality gates
├── benchmark/engine/          # guarded speed measurements for the engine's parts,
│                              #   on random numbers; its README has the order
├── docs/                      # DESIGN.md (this), INSTALL, CLUSTER, MODELS,
│                              #   TROUBLESHOOTING, VALIDATION, ADAPTERS
├── skills/                    # §6.2
└── .github/workflows/         # lint, and the CPU suite in parts on x86 and
                               #   ARM64; daily comfy canary on
                               #   master and the newest release tag, weekly
                               #   torchmonarch canary
```

Maintainability rules: type public and internal boundaries; run ruff, mypy and
pytest in CI; keep each module at 500 lines or fewer unless the ledger below
lists it; keep per-model conditionals in `adapters/`, and those of the engine in
its own `models/` folder (§12.2); represent the auto-mode table as data;
cite dated evidence for empirical constants; record release changes in CHANGELOG.md.

Keep concurrency order, failure direction, lifetime, math, and empirical
provenance close to the code. Record release history in CHANGELOG.md and public results in docs/VALIDATION.md.
Keep private operational logs outside the repository.

Single-home rule: each fact has one canonical home, and every other surface
links to it instead of restating it. Surfaces an operator acts on with no docs
open may keep a one-sentence summary beside the link: the `dgxm doctor` rows,
the `dgxm init` prompt, and rendered `cluster.toml` comments. Version-anchored
prose belongs in dated records (CHANGELOG.md, docs/VALIDATION.md, the ledgers
below); evergreen prose states version-neutral facts.
`tests/test_doctrine_hygiene.py` enforces the version rule on every docs/ page
except VALIDATION.md, on README, SECURITY, CONTRIBUTING, cluster.example.toml
and the skills, and on src and benchmark code. It also enforces the single
home of five facts by one fragment each: fabric trust in SECURITY.md, RDMA
latent-return posture and its qualification boundary in §5.6 F3, attach timeout and wedge
recovery in [docs/TROUBLESHOOTING.md #1](TROUBLESHOOTING.md#1-attach-fails-with-mesh_attach_config_timeout) and [#2](TROUBLESHOOTING.md#2-every-attach-times-out-after-one-failed-attach), and the attached-mesh self-heal
in [docs/TROUBLESHOOTING.md #87](TROUBLESHOOTING.md#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn).

Line-rule exception ledger: `CEILINGS` in `tests/line_limit_helpers.py` lists
every module above the 500-line default cap with its ceiling.
`test_module_line_limit_exception_ledger`
(`tests/test_surface_remediation.py`) fails when the set of modules over 500
lines differs from that list or a module passes its ceiling, and
`test_design_ceiling_table_matches_the_ledger` beside it holds the table below
to that list. A ceiling is an upper limit, and some modules stand below theirs;
the room is no allowance for additions. Changing the set or a ceiling
requires a reviewed ledger edit; new behavior should prefer an extracted
module. An exception is not permission to fold a focused lifecycle, policy,
validation, or compatibility module back into the listed file. No test reads the
reasons column; it is context, not an enforced requirement. The current
exceptions are:

| module | ceiling | cohesive reason |
|---|---:|---|
| `mesh.py` | 690 | driver mesh lifecycle, actor dispatch, teardown, and recovery orchestration; deliberate-recycle outcomes live in `mesh_recycle.py`, creation publication in `mesh_creation.py`, worker-policy broadcast and process-group setup in `mesh_setup_transition.py`, behavior probes in `monarch_semantics.py`, and diagnostic composition in `error_utils.py` |
| `cli/doctor.py` | 765 | user-facing preflight plus the hardware failure catalogue |
| `cli/actor_reaper.py` | 603 | procfs actor identity, orphan provenance, the termination sequence and the doctor report; the read-only liveness answer the driver asks after a stop times out lives in `actor_liveness.py`, a candidate's parent is settled in `actor_parent.py`, and what its driver marker can say here in `driver_marker.py` |
| `adoption_evidence.py` | 726 | opt-in, request-bound resident-adoption authority, full-file identity/cache, and strict worker/result validation; the render path retains only narrow integration hooks; the stat record and the load's stat keys live in `gate_artifacts.py` |
| `actor/unbake.py` | 692 | byte-verified checkpoint capture/restore engine |
| `config.py` | 638 | typed cluster schema, fabric profiles, validation, and TOML rendering; strict table-key vocabulary lives in `config_schema.py` |
| `actor/sampling.py` | 620 | worker sampler protocol and distributed execution paths; per-adapter data-parallel exemptions keep raw token/weight sequences intact across ranks; what a data-parallel rank takes from the full batch (step noise, masks, joined images) lives in `actor/dp_rows.py` |
| `actor/comfy_bridge.py` | 531 | Comfy worker bootstrap and narrowly-scoped runtime patching; DynamicVRAM state, latches, and policy live in `actor/comfy_dynamic.py`, the pread shim lives in `pread_backend.py`, and the INT8 GEMM option lives in `kernels/int8_gemm.py`, which bootstrap configures before ComfyUI imports comfy-kitchen |
| `actor/capacity_quote.py` | 539 | residency memory estimates and the response fields parsed by the driver, including slab LoRA bake memory and default LoRA-path selection |
| `capacity_agreement.py` | 567 | the driver's collection, its one pure decision function and the fleet card it composes |
| `actor/worker.py` | 509 | ordered checks and adapter installation for each freshly loaded base in `_inject_for_topology` |
| `comfy_surface.py` | 515 | one executable inventory of every stock ComfyUI touchpoint, deliberately flat so a failing canary identifies the changed API |
| `adapters/fsdp.py` | 589 | the FSDP launch contract in one place: admitted kinds and profiles, the live precision rescan, the wrap with ignored islands and quantized shards, the streaming shard build hand-off, and the shard-build price |
| `nodes/gate_identity.py` | 524 | canonical normal/Fleet capability construction, proof-scope binding, authorization, and typed denial; the explicit-slab sibling contexts live in `nodes/gate_slab_siblings.py` |
| `nodes/loader_preflight.py` | 593 | the loader-site capacity answer in one place: the two windows, the residency ladder they are priced against and the slab rescue offer |
| `runtime_provenance.py` | 596 | stdlib-only exact Git/source inventory, loaded-origin validation, and runtime snapshot boundary |
| `adapters/flux_family.py` | 560 | the flux-family adapters and the sharded forwards they install |
| `actor/lora_partial_load.py` | 525 | the one-GPU LoRA load checks and the two rules the pair's vote shares with them: which load carries a stack (`carries_stack`) and the room a sampler draws on, the Worker's idle device pool included |
| `capacity_classic_bake.py` | 523 | the classic bake's price, the in-place alternative chosen from the same reading, and the price a cleared box pays, one arithmetic for the quote, the store and the old-model card |
| `actor/worker_capacity.py` | 518 | the Worker's quote endpoint: the snapshot facts, the classic bake's probe and the cleared box's price each row carries |

Refusal-class ledger (enforced by `tests/test_refusal_classes.py`, doctrine in
section 5.9): a typed refusal declares its class through `refusal.refusal()`.
`tests/refusal_class_ledger.json` records every classified site and, per
module, the count of sites not yet classified. That count has a ceiling, the
ledger's `grandfathered_ceiling`, which is the present count and may only fall: a
new or edited typed refusal must declare its class rather than join the
unclassified sites. The check holds the total to the ceiling, so `--write` takes a
module's higher count beside a site that gained its class, and only the ledger's
diff shows that rise. The ceiling was 198 before 1.0. The
ledger's `new_sites_awaiting_a_class` is a branch-local work list and must be
empty on every merged head. The walker reads `raise` statements, so it sees a
class only where the refusal is raised. A helper that builds its exception and
returns it for a caller to raise, as
`nodes/consent_rescue._uncertified_slab_load` does, declares a class the
ledger never records: the site is absent from the classified sites and from
the untagged counts alike, and only that site's own test holds the letter.
Prefer raising where the class is declared. Where a helper must build the
exception, pin its class in a test, because the ledger cannot see it and its
ceiling does not cover that site.

---

## 8. Documentation contract

- **README** gives the general reader a short description, headline measured
  speedups, a two-Spark quickstart, a "when not to use this"
  section (one small GPU, a model that already fits and meets its render time,
  quick low-resolution images where the orchestration cost rivals the gain), a
  pointer to the docs/MODELS.md support matrix, which is its only home,
  dependency credits, and the Apache-2.0 badge.
- **docs/INSTALL.md** covers source installation; **docs/CLUSTER.md** the
  cluster.toml reference and fabric profiles; **docs/MODELS.md** the support
  matrix, which marks what `auto` selects for each family, and one section per
  family with its validated scope and known limits;
  **docs/BENCHMARKS.md** the measured timings and peak memory;
  **docs/TROUBLESHOOTING.md** the symptom-first diagnosis catalogue;
  **docs/VALIDATION.md** the tested scope and limitations; **docs/ADAPTERS.md** the §5.3
  authoring guide.
- Public claims name the tested model, settings, dependency versions and scope.
  A documentation edit does not count as hardware validation. Retain dates and
  source identities in run records where they help reproduce a result, without
  making readers reconstruct the development timeline. `benchmark/run_matrix.py`
  records settings, hardware and artifact identities. `tools/campaign_stats.py`
  generates campaign pages from the retained sweep exports.

---

## 9. Release acceptance gates

The release targets two DGX Sparks. The records below support only their
named configurations. Other hardware has not been validated. The full benchmark
matrix remains incomplete, and published claims must stay within the measured subset.
Hardware checks run manually on an approved pair. Hosted CI does not access the
Sparks, and passing CPU checks does not establish hardware acceptance.

| Area | Status | Evidence and remaining work |
|---|---|---|
| Packaging, license and CPU checks | Recorded | Apache-2.0 source distribution, wheel/sdist installation checks, CPU suite and ComfyUI canary checks have passed. Required CI must also pass for the release commit. |
| Image rendering and parallel modes | Recorded for named configurations | [Validation](VALIDATION.md) records Krea2, Chroma, Ideogram4 and other image comparisons. Ideogram4 dual-model Ulysses matched DP2; Ring2 missed the fidelity limit. These results do not qualify every precision or topology. |
| Residency, LoRA reuse and FSDP | Recorded for named configurations | [Memory measurements](VALIDATION.md#memory-calibration) cover retained weights, LoRA swaps and capacity limits. Each model's supported scope remains in [MODELS.md](MODELS.md). |
| Video rendering | Recorded for named configurations | LTX, Wan, HunyuanVideo, H3 and other video results are recorded in [Validation](VALIDATION.md). Completion, cross-rank agreement and reference fidelity remain separate results. |
| Operator setup, repair and update | Passed for the recorded two-Spark scope | Setup, repair, stopped-Worker readiness and verified-update results are recorded in [operator checks](VALIDATION.md#operator-checks), with their limits and rollback evidence. |
| Default-off messaging return | Passed for the boundary check | Zero-step production cases passed below, at and above 8 MiB and after fresh attach, with intact primary/denoised tensors and clean ownership. Section 5.6 records the scope; no denoising or native RDMA qualification follows. |
| Native latent RDMA | Scoped selected-rail checks; one-step at-threshold sampling; one full render | Disabled by default. Section 5.6 and [Validation](VALIDATION.md#native-rdma) separate CPU-staged protocol checks, one-step sampling, one full 20-step render and untested recovery paths. Messaging or NCCL results do not qualify native return. |
| Fresh installation on two Sparks | Passed within the documented scope | A fresh agent installed Python, ComfyUI and Monarch, saved two distributed renders, and checked a safe setup rerun. Existing OS, drivers and model files were retained; see [fresh installation](VALIDATION.md#fresh-agent-installation). |
| Full launch benchmark matrix | Incomplete | The campaign selected 2,632 of 7,192 cases; 35 selected cases lacked a usable reference and did not run. Published results cover the recorded subset. See [campaign limits](VALIDATION.md#campaign-summary). |
| DGX Monarch Engine (§12) | Not run | Under construction and in no release. It needs records of its own: each fast path against its plain version, equal bytes on one host and on two, a comparison with reference data from outside the project, and runs on a pair with no ComfyUI installed. No result of the ComfyUI path counts for it. |

## 10. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Monarch 0.x API churn | hard pin; deliberate bumps by the developer skill's introspection-first procedure (surface canary snapshot, dispatch probe, hardware gate); a weekly canary against the latest stable torchmonarch |
| Third-party implementation copied into project code | §3 contributor rules, source/provenance prompts in the PR template, and dependency-boundary review |
| A dependency exception hides an unrelated failure | [Dependency-check guards and tests](TRUST.md#installation-dependency-checks); [the maintained exception procedure](TROUBLESHOOTING.md#109-pip-check-reports-cusparselt-is-not-supported-on-this-platform) |
| Per-family attention complexity | each adapter lands behind its own cross-rank identity and fidelity gates |
| Wan 2.2 MoE and capacity constraints | FSDP capacity mode and an independent family acceptance gate |
| ComfyUI nightly breakage | daily canary against Comfy master and the newest release tag; bind to model classes; wrap stock nodes instead of copying them (§5.7) |
| Bare-metal Monarch behavior lacks upstream detail | runnable probes, symptom-first diagnoses, and focused upstream repros |
| Single-maintainer continuity | contributor skills, canonical docs, and a CPU test suite and canaries that run on hosted CI |
| GPL-3 runtime-host boundary | distribution boundary and dependency inventory in LICENSE-NOTES.md |

---

## 11. Release quality bar

Every milestone must satisfy this checklist:

1. **Failure reports are actionable.** Dispatch and shutdown use bounded
   timeouts and typed errors wherever possible.
2. **A LoRA change swaps in place where it can.** Re-rendering a changed LoRA
   stack bakes the new stack into the loaded base without loading the whole
   base again; with `lora_low_rss` on, it first reads the weights the old stack
   changed back from the checkpoint. It loads base and LoRA fresh instead
   (`actor/store_bake.py`) when a swap would first have to copy the whole model
   off the device, as adding a LoRA to a bare base does with `lora_low_rss`
   off, when there is no complete record of the weights the last bake replaced,
   when the new stack does not fit the slab, or when the swap fails
   recoverably.
3. **Recovery retires the whole fleet.** A supervision failure evicts the
   fleet, and the next Init or render brings up a fresh one once the old
   processes are confirmed gone; until then the attach refuses with its
   remedy. An endpoint error leaves the live fleet and its warm state in
   place. A Worker loop that stayed down longer than the driver channel's
   one-day reconnect bound still needs a fresh driver (§5.1).
4. **The default topology is benchmark-seeded.** Auto mode logs the row it took
   and why. A row seeded from a sibling family, a scope the table records as
   unmeasured, and the unknown-family fallback each say so in that reason.
5. **Bring-up is one command per stage**: install, `dgxm setup` (or `dgxm up`
   for a hand-written or `dgxm init` config), `dgxm doctor`. Every stage is
   idempotent, except that `dgxm setup` refuses a managed source or unit that
   already exists instead of adopting it (docs/INSTALL.md). `dgxm doctor` may
   check the static environment rows before the Worker services start; only
   the full preflight, once they are up, is authoritative.
6. **Every observed failure mode has a documented diagnosis.**
7. **A newcomer completes the documented first distributed render on two Sparks.**
   The setup skill covers discovery, configuration, validation and safe recovery.
8. **Licensing is explicit.** Project code is Apache-2.0 and dependency boundaries are
   documented.

---

## 12. DGX Monarch Engine

**Status: under construction. It is not in any release, and there is nothing to
install or switch on.** Nothing changes for ComfyUI users today. On a machine
without the engine, nodes, workflows, settings and commands will stay as they
are. Where both are installed, a ComfyUI job can be told that the engine is busy
(§12.4). This section is the contract that engine code must meet before it
ships, not a description of a feature.

### 12.1 What it is

DGX Monarch Engine, in short the engine, is an inference program of this project
that will run a model on the GPUs of the pair without ComfyUI. It is not
part of PyTorch Monarch, which it uses to run its processes. It takes a job, reads the weights, computes
every step and writes the finished file. It lives in this package, under
`src/dgx_monarch/engine/`, with the same version and update path as the rest.
At run time it will use its own Python environment, its own Worker loops and
its own ports, so the ComfyUI environment stays untouched. Monarch will start,
watch and stop its processes; NCCL will carry the tensors between the hosts.

The ComfyUI pack remains a front end in its own right. No model moves from the
ComfyUI path to the engine before the engine can do for it all that the ComfyUI
path does today. Until then the ComfyUI path of that model stays.

### 12.2 Five rules

1. **The core knows no model.** Model names, sizes and step counts stay in the
   engine's `models/` folder. The parts around a network (§12.6) keep theirs in
   one module each, `published.py`, which only a model folder may import.
2. **Model code knows no machine.** A forward pass works on the rows it is
   given. It sees no rank, no cable and no disk.
3. **The plan is data.** What stays in memory, what is read and when, and what
   crosses the cable are decided before the first step by a function that needs
   no GPU. Tests can therefore check plans for machines the project does not own.
4. **Every fast path has a plain twin.** Each fast kernel, the path that streams
   weights and the path that splits work have a slow, simple version. The fast
   one is admitted by a dated comparison with it and has an off switch for
   diagnosis.
5. **One job, one record.** Each job, also a failed one, keeps its plan, the
   measured values, the software versions, the identity of the weights and the
   digests of its results. What was submitted is fixed before the job starts and
   has its own digest; what was measured is added when the job ends and never
   changes the submitted part.

### 12.3 What it may import

From this package the engine may import its own files and these modules, and
nothing else:

- `actor_lifetime.py`, `config.py`, `fabric_rails.py`, `refusal.py` and
  `safetensors_header.py`;
- `actor/fabric_env.py`, `actor/rendezvous.py` and `actor/worker_io.py`.

ComfyUI, xFuser, `nodes/`, `adapters/` and `mesh.py` are never allowed, neither
directly nor through a module on the list. From outside this package an engine
file may import the standard library, `torch`, `monarch` and `safetensors`.
Files in `engine/kernels/` may also import `triton` and `sageattention`, inside
the function that builds or calls a kernel, so that nothing else needs them.
`tests/test_engine_boundaries.py` holds both lists, follows each module to the
end and fails on any other import. Adding a module is a change to this section.

Two outside programs are needed, and neither is an import: `ffmpeg` writes the
finished file, and `ffprobe` counts its frames and samples again before the file
gets its name. Both come from the system's package `ffmpeg` and are found
through `PATH`. This package does not install them. A job looks for both, and for
the encoders `libx264` and `aac`, before its first step, and is refused with the
name of what is missing. The record holds the version. Only `engine/output/`
starts a program.

Inside the engine the folders stand on each other in one direction. A folder may
import what its line names, and nothing that stands above it. The same test
holds the table.

| Folder in `engine/` | May import |
|---|---|
| `api`, `ops`, `formats`, `weights` | Themselves |
| `planner` | `api` |
| `parts` | `ops`; a part never another part (§12.6) |
| `link` | Itself and the started exchange in `pending.py` |
| `kernels` | From `weights` the kinds of memory in `buffers.py`. `streams_plain.py`, the plain twin of the stream kernels, only `ops`. Never `maths` |
| `maths` | `contract.py`: `ops`, and the records of the stream kernels in `kernels/streams_plain.py`. The plain side: `ops`, the contract, and the plain twin in `kernels/streams_plain.py`. The fast side also `kernels`, and the records for the plan's choices |
| `loop` | `link`, `maths/contract.py` and the started exchange in `pending.py` |
| `models` | `ops`, `loop/contract.py`, `maths/contract.py`, `api`, `planner`, `parts`, `formats`, `weights`. Never `kernels`, `link`, `output` or `session` |
| `output` | The writer of sound tracks in `parts/sound/wav.py` |
| `session` | Everything below it, a model only through the package `models`. Nothing imports `session` |

`rows.py`, which holds the block size, and `unbuilt.py`, which holds the error of
parts that are not written yet, are open to all.

### 12.4 Sharing the pair with ComfyUI

Both front ends may be installed on one pair, but only one may have a model in
memory on a host at a time. Each host will have one lock, which the operating
system frees when its holder dies:

- The pack and its Workers will hold the lock as shared for as long as a model is
  resident, not only while it loads, because Workers keep models between renders.
- The engine will hold it as exclusive on every host it uses, taken in a fixed
  order. If it cannot get them all, it gives back those it has.
- Either side may ask the other to release its memory. Neither ends the other's
  running job; a busy holder says that it is busy.

Other programs do not know this lock, so the engine must also read the free
memory before each job. On a machine without the engine, ComfyUI users must
notice nothing of the lock. None of this exists yet between the two front ends:
today's pack takes no such lock. The engine's own jobs already keep each other
out on one machine, and the measuring scripts take the same lock.

### 12.5 Words for results and formats

These words have one meaning each wherever the project describes the engine:

- **Complete:** every step, every layer, every expert the model chose and every
  attention pair is computed from current values. Nothing is skipped, reused or
  estimated. The word says nothing about number formats, so a result from
  weights stored in 4 or 8 bits can be complete.
- **Exact:** equal bit for bit to a named run. Without that run's name the word
  is not used. Complete does not imply exact.
- **Named number formats:** every result says in which format the weights were
  stored and in which format the arithmetic ran, for example "stored as INT8,
  computed in BF16". Where parts of a model differ, each is named. A result from
  rounded weights is never called equal to one from the original weights.

The exact-math policy of section 2.1 is older than these definitions. For the
engine it means that every result is complete.

### 12.6 What exists so far

The core exists: the public records, the planner, the exchange over gloo, the
plain operations, the step loop, and Tiny, a small model with random weights
that proves the core on a CPU. MAGI-2 has made one whole clip with its real
weights, on one Spark. Fast kernels, a link over NCCL and a source that
streams weights from the drive exist as parts that no job uses yet (§12.7). The
plain readers for the published weight formats (§12.8) serve MAGI-2's weight
sources and nothing else. The parts around a video model's network exist too: text
encoder, picture coders and sound coder.

Of MAGI-2, the first real model, these parts
exist in `engine/models/magi2/`: its sizes, the table of its tensors, a slow,
plain forward pass, the sources that read the published files, the sampler,
the noise rule, the clip sizes and lengths with their limits, the layout of the
prompt rows, the stage that turns a prompt into text rows with the published text
encoder, the preparation of given pictures and sounds, its description and sheet
for the planner, and the cards of its published weight sets.

**What has met the real weights.** One whole job, from its file to the film, since
2027-01-01. It ran on one Spark with the published NVFP4 set and all operations
plain: 448 by 256 pixels, 65 frames at 12.5 frames per second, 16 steps. The last
15 steps continued from the saved first one. The user who asked for the clip
confirmed that the scene, the spoken sentence and the sounds match the prompt.

The plain forward pass was also measured one step at a time, on one GPU, with the
same set and since the same day. It gets the last latents
of a clip, mixed with known noise at a known level, and its answer is compared
with noise minus clean. A score of 0 is perfect, and an answer of zero scores 1.
The mark to beat is the noisy input itself, times the one factor that fits best.

| Noise level of the picture | Clips | Picture, answer | Picture, input alone | Sound, answer | Sound, input alone |
|---|---|---|---|---|---|
| 0.81, 0.50 and 0.32 | four | 0.06 to 0.19 | 0.50 to 1.00 | 0.15 to 0.53 | 0.54 to 1.00 |
| 0.98, 0.95 and 0.92 | four at 0.95, two at the others | 0.12 to 0.36 | 0.37 to 0.67 | 0.43 to 0.83 | 0.63 to 0.83 |
| 0.81, one clip at its full size, 32 by 56 cells | one | 0.06 | 0.58 | 0.17 | 0.99 |

The answer wins in every picture, and in every sound but one: a clip with speech
at 0.95 scored 0.83 there, against 0.63 for its input. That is not explained.

Both readings of the files agree bit for bit in the tensors that were compared,
and three layers of a real run, two dense ones and one with experts, agree with a
second version in FP64 to the rounding of the BF16 state. The measuring tool is
`benchmark/engine/magi2/`; its [README](../benchmark/engine/magi2/README.md)
explains every mark.

That run found one fault. The mixing table of the hyper-connections was balanced
in twenty rounds that began with the columns. In the trained tables that start
still shows after twenty rounds, and the picture was hardly better than the noisy
input. Every row is now a softmax first, and then come the same twenty rounds.

**What has not.**

- No second whole clip: one prompt, one size, one length and one seed, judged by
  one person. Since then the model calls its operations through
  `maths/plain.py`. The first step of the same clip was run again after that, on
  the same Spark, and gave the same bytes. So did small copies with random
  weights. No whole clip with the real weights has run since.
- No clip from elsewhere. The four behind the scores were made by MAGI-2 in
  another program, so they cannot settle the quiet conventions that this program
  chose too. All are wide, at 12.5 frames per second, and all but one score come
  from a piece of 16 by 28 cells. No given picture and no reference has run.
- No other stored format than NVFP4, and only with the slow readers.
- The sound is weaker than the picture, and its scores move by several percent when
  an input changes in its last bit. They settle little on their own.

What is still unknown stands in two tables in `choices.py`, which are no setting.
No size of it is called tested, and none of its levels is installed. The
published decoders and the reader of the published weights are joined to it. The
fast kernels, the link over NCCL, the streamed weights, the text stage and the
picture encoder are not. So a job runs on one machine, brings finished text
features and takes no given picture. No node and no Studio page uses the engine.

**From a prompt to text rows.** `text_features.py` reads the layers of the
published text encoder one after the other from the drive, runs each and lets it
go, so the encoder is never in memory as a whole. Several ranks can share the
layers out, and the cut changes no byte. Finished features can be saved and read
again. Both ways give the same type, and its record says which encoder, settings
and prompt the rows were made from. A job that brings a file of features also
names the folder of the encoder. It is refused when the file was made for another
prompt, by another encoder or from other tokens, or when its numbers are not
those that were written. On one GPU the published encoder gave rows that lie
about 0.01 from the same calculation in FP32, as its BF16 rounding lets expect
(A17, 2027-01-01).

| Rule of §12.2 | State | Held by |
|---|---|---|
| 1. The core knows no model | In force. Constants too live under `engine/models/` and in `engine/parts/*/published.py` only. The core imports no part, and a part imports neither its own `published.py` nor another part | `tests/test_engine_boundaries.py` |
| 2. Model code knows no machine | In force. Weights reach a forward pass through `BankSource` or `WeightSource` in `loop/contract.py`, and a part through `NamedTensors` in `parts/weights.py` | `tests/test_engine_ops.py`, `tests/test_engine_boundaries.py`; equal bytes on 1, 2 and 4 processes in `tests/test_engine_loop.py` |
| 3. The plan is data | In force. The planner is a pure function of its arguments | `tests/test_engine_planner.py`, `tests/test_engine_planner_shares.py`, `tests/test_engine_forecast.py`; for MAGI-2 `tests/test_engine_magi2_plans.py`, `tests/test_engine_plan_edges.py`; Tiny run as planned in `tests/test_engine_tiny.py` |
| 4. Every fast path has a plain twin | The plain operations in `engine/ops/` are there, and `maths/plain.py` offers them under the names that a model calls. The fast kernels have plain twins there, in `engine/kernels/plain.py` and in `engine/kernels/streams_plain.py`, but no off switch yet. Only the pass over the streams and the small passes between the products have a dated comparison with their twins on a GPU, on random numbers (§12.7). The text encoder can use torch's joined attention kernel; `Manner.joined` turns it off | `tests/test_engine_ops.py`, `tests/test_engine_kernels_interpreted.py`, `tests/test_engine_streams.py`, `tests/test_engine_small_passes.py`, `tests/test_engine_turned_heads.py`, `tests/test_engine_route.py`; `tests/test_engine_part_qwen_text.py` both ways |
| 5. One job, one record | The records exist. Each saved step holds the results of all steps before it, so a clip that stopped or failed keeps what it did. A job on one rank writes its record at the start, after each step and at the end, whatever the end is. There is no plan in it yet | `tests/test_engine_loop.py`, `tests/test_engine_records.py`, `tests/test_engine_session.py`, `tests/test_engine_session_ends.py` |

**The plan of a clip.** `make_plan` in `engine/planner/plan.py` takes what one or
more machines say of themselves, the sheet of a model and the size of a clip. It
answers with a plan or with a refusal. No job calls it yet, and a job on one rank
counts its memory from the same lines.

- **Shares.** In every layer the expert heads can start only when the rows of all
  machines are there, and the rows only when all heads are back. So a step is as
  long as the longest work with rows plus the longest work with heads, and the
  planner makes each of the two as short as it can be by itself. More rows on a
  machine cannot make up for fewer heads, because the others would wait for it.
  Rows are cut where a call begins, and heads are never cut. Each machine has its
  own pace, and nothing assumes that two are equally fast. Tests try every cut
  between two and between three machines, and none gives a shorter step.
- **Memory.** Every line is counted from the sizes of the model or was measured.
  While one operation is plain, the larger memory of the plain pass is counted.
  The lines of the kernels also say how those are called: the router scores one
  expert head at a time, and a dense layer holds the product of all its rows, but
  only one call of the values behind the activation. Code that holds more has to
  change the line too.
- **Time.** A forecast needs measured times. Without them the plan says what is
  missing, and nothing is guessed.
- **Refusals** name the machine, the missing amount and who holds the memory. They
  offer only what would fit, and say where a memory was never measured.

**One job on one rank.** `engine/session/` runs a job file to its film:
`python -m dgx_monarch.engine.session.command run job.json`. It works like this:

- **Nothing that can be known before is found later.** Files and their digests,
  the folder, `ffmpeg`, the room on the drive, the lock and the free memory are
  checked before the first step. A refusal has a code, says what to do, and
  leaves no trace in the folder. The memory is compared with an estimate that
  leaves a share of the machine free, so a job never makes it swap.
- **The record is whole at every moment.** It is written beside its old version
  and then takes its name. One that still says `running` while no job runs
  belongs to a job that was killed.
- **A job goes on from its last saved step** with `--continue`, after a stop, a
  fault or a kill, and ends with the digests of a job in one go. Another job in
  the same folder is refused with the names of what differs, and so are steps of
  other weights, text features or choices. A damaged step is refused with the
  file to remove, and the job then goes on from the step before it.
- **Ctrl-C and SIGTERM** end a job before its next layer or frame. A closed
  terminal or a full drive of the log ends only the lines of progress.
- **The network goes before the decoders come.** Its weights are closed, and the
  memory is checked again. Weights that `open_held` opened for several jobs stay.
- **A model is a name.** The package `engine/models` hands out a job of a model
  behind the interface in `models/contract.py`, and loads the model's folder
  only then. The session opens a clip in one place.
- **The device is a choice and no fallback.** Rows, latents and the sampler stay
  in main memory; the network and the decoders run on the GPU or, when asked, on
  the CPU. The two round in another order, so their steps do not mix.

The small copy of MAGI-2 with small random decoders ran whole jobs on one GPU
(2027-01-01). Three jobs, one of them stopped after a step and continued, gave
equal bytes in every step, frame, sample and file. With the real weights a
second job repeated the first step, with equal bytes. No other step has run twice.

The published weights of the network are read through one function,
`published_weights` in `engine/models/magi2/opening.py`. It looks at every header
and every file length before anything starts, and refuses files that are stored
in another way than the level of the job says. On a CPU it gave the same bytes as
the reader alone (2027-01-01), and the whole clip above came through it.

All operations run plain and the record says so. Several ranks and fast kernels
are refused with the name of what is missing.

**The contracts for the first clip.** A model calls its operations by name on the
`Maths` that its clip was given, and asks for its weights and exchanges the same
way. `maths/plain.py` does all of them on `ops`. Every clip of MAGI-2 runs
through it, with the bytes that it had before. The fast side is not built. Tiny
is smaller than its maths would be, so it keeps its own sums, on the same
exchanges. `output` writes the finished file, and `session` runs one rank's whole
job and keeps its record. The frames go to `ffmpeg` one by one, and a film whose
frames and samples are not all there never gets its name. A call to a missing
part raises `NotBuiltYet`, which names the work that brings it and what can be
used until then. These rules bind every model:

- **One step is one run of the network.** A sampler that needs two runs for a
  step counts two. What it remembers between steps are named tensors of the
  latent, there from the first latent on. `Job.steps` stays the number that the
  user gave.
- **A weight got by name is good until the next layer begins**, so a source may
  use its memory again. `CountedWeights` in `engine/models/counted.py` keeps such
  weights to the end of a job, so only a source that leaves its answers alone may
  stand behind it.
- **The model rounds, the exchange does not.** An exchange keeps the number type
  that it is given. It only starts when it is called, and the model waits for it
  where it needs the rows, so other work fits between. A rank without rows or
  without heads starts every exchange as well.
- **Counters are read once a step.** They add up where the numbers lie, and all
  ranks sum them at the end of a step. One of them counts rows that hold a
  number that is not finite. Such a row ends the clip on every rank, with the
  name of the first place that saw one, and the step is not saved. So no
  operation of `Maths` may refuse such a row in the middle of a layer.
- **The life of a model is not the life of a clip.** Link, weight source, slots
  and kept layers may stay open from one job to the next. The maths belongs to
  one clip, because calls are cut by its rows.
- **A border begins a new sequence.** A model may name rows where one begins, as
  for a prompt and a negative prompt in one run. Rows look only at rows of their
  own sequence, the numbering of calls starts again there, and a cut between
  ranks may lie there. Each sequence has the bytes that it has alone. MAGI-2 has
  no borders. Its first and last matrices are not cut at them yet, so a model
  that brings some must see to that.
- **A record may grow.** A missing key takes the default of its field, and a key
  that nobody knows is refused.

**The parts around a network.** A part is plain functions over named tensors. It
asks for its weights by name, layer by layer, each once per pass, so it never has
to be in memory as a whole. Its `costs.py` gives peak memory and work as formulas.

| Folder in `engine/parts/` | What is there | Number formats |
|---|---|---|
| `qwen` | The text encoder of Qwen3.5-27B: tokenizer, chat form, pictures and clips, and the text layers in one pass or in pieces | Computed in BF16 or FP32 |
| `picture` | The picture coder of Wan 2.2, both directions, and the TurboVAED decoder, whose windows two machines can share out | The caller chooses. FP32 is meant for the encoder and for the slow decoder as a reference, BF16 for TurboVAED |
| `sound` | The sound coder of EAR-VAE 44k, both directions, WAV files, 16-bit samples and resampling | Always computed in FP32 |

The published weights of both picture coders and of the sound coder gave the
stored results of the makers' programs within rounding. The text encoder did so
with small random weights; its published weights have run from the first layer to
the last that is used, but have not been compared with another program. All of
that was on a CPU (2027-01-01).

The three decoders then ran on one GPU with their published weights and the
stored latents of a real clip of 65 frames at 896 x 512 (2027-01-01): TurboVAED in
BF16 and in FP32, the decoder of Wan 2.2 in FP32, and the sound decoder. Every
repeat gave equal bytes, and so did the windows when two ranks shared them out.
Both ranks were played by one machine. A window of TurboVAED took 2.7 GiB in BF16
and 3.5 GiB in FP32, and the decoder of Wan 2.2 took 9.8 GiB. That is more than
the slices that the formulas in `costs.py` count, so the memory plan of a job
adds room for it. The picture encoder and the sound encoder have not run on a GPU
with their published weights.

The repository's own tests need no weight file: they compare each part with a
second calculation on small random weights.

**No pickle.** Nothing in the engine unpickles a file, with or without a
restricted loader. The sound coder is published as a torch file with a pickle as
its list of contents. `parts/sound/opcodes.py` reads that list as text, knows 24
opcodes and refuses the rest. Before first use the caller compares the file's
SHA-256 with the published one and calls `checks.check_file`.

**A fault to know about.** torch 2.15.0 on this ARM CPU returns wrong numbers,
without an error, from a dilated one-dimensional convolution when channels x
kernel x samples x 4 bytes passes 2^32 for one clip. The sound coder refuses such
a piece and works in short pieces by default. A reference program that runs there
in one piece can be wrong.

**Without torch.** `engine/api/`, `engine/planner/`, the record and the job file
in `engine/session/`, the `planning.py` of a model folder, and the sizes,
published numbers and costs of each part load no torch, so a process that only
describes or plans stays light. A test runs that import and looks.

**Between ranks.** Before the first step all ranks compare what they were given,
and different weights, text, parts or starting steps are refused. A rank lost in
the middle of an exchange ends the others with `LinkError`, at the latest after
the timeout.
A callback that fails on one rank (`on_step`, `cancelled`) stops every rank at the same place: that rank
raises its own error, the others raise `LinkError` with its number.

### 12.7 Kernels, slots and measurements

These parts are built and tested on a CPU, and the pass over the streams and the
small passes also on a GPU with random numbers. The streamed weights ran on a GPU
with the published files, and with no maths behind them. The link ran between two
GPUs, with no model on it. No job uses any of it yet. Only the direct reads have
served a model: the plain reader of MAGI-2's files uses them, without the slots
(§12.6).

- **`engine/kernels/`** has Triton kernels for experts in BF16 and INT8 and for
  unpacking 4-bit and turned weights, and thin calls for attention: torch's own
  in BF16 and SageAttention's in INT8. `plain.py` is the slow truth for all of
  them. Sizes and activation constants are arguments, never defaults. Each kernel
  has a card that names what it computes and the record that proved it. A card
  without a record may not be picked by the planner; today no card has one.
  Before a kernel starts, tensors and buffers of another size, type or layout
  are refused.
- **Three ways to unpack.** Packed weights can be unpacked for a whole piece
  before the products, a few experts at a time into one or two small buffers
  (`expert_groups.py`), or inside the product kernel. With two buffers the
  groups alternate between two GPU streams, and each buffer belongs to one
  stream. The groups must give the bytes of the full unpacking.
- **A published 4-bit file is read where it lies.** Such a file has the first
  number in the high half of a byte, keeps its block scales in tiles, and starts
  a plane at any byte. Each byte order is a form with a name of its own
  (`BYTE_ORDERS` in `packing.py`), and the order and the start are constants of
  the compiled kernel. The start comes from the address of the plane and is
  never passed in. `bank_views.py` turns the planes of a bank and its factors
  into the weights of one head and copies nothing but the factors. The GPU may
  not load four bytes from an odd address. So a kernel loads whole words from
  the multiple of 4 at or below the first byte, and shifts neighbours together.
  Each word it loads holds at least one byte of the plane. A slot is made of
  whole blocks, so none of them lies outside, and a plane for which that does
  not hold is refused. So is an expert that does not fill whole tiles of scales.
- **The factor of an expert goes to the results.** The published files have one
  FP32 number for each expert. It multiplies the output rows and never the BF16
  weights, which could not hold the product exactly. When weights are rounded
  to INT8 on the way, the new scale of a row is multiplied by it.
- **The small passes between the products** hold FP32 in registers and write only
  BF16: the norm and turn of queries and keys and the head gates in
  `turned_heads.py`, the gated activation and the sum of three parts in
  `small_passes.py`. Their plain twins are the operations in `engine/ops/`. In
  plain torch the numbers between go to memory in FP32. A pass gets a kernel only
  where torch on a few rows at a time is clearly slower, which A18 measures. The
  head gates have none. The sum is the close case. Its kernel saves 0.05 to
  0.12 s of a step and stays, because torch needs hundreds of calls for the same
  work, and the one thread that makes them has to keep the GPU busy. On 2027-01-01
  A18 compared all of them with FP64 and with their twins on one Spark, and every
  mark was met. Each pass has a card, the head gates too, and none names that run
  as its record yet.
- **The choice of experts** in `route.py` gives the lower expert the place
  between equal scores, as the stable sort of the plain twin does, and returns
  the experts in rising order. A kernel cannot stop at a row whose score is no
  number, so it marks the row: its shares are no numbers, and its experts are
  valid ones, so that no later kernel reads from a wrong address. The plain twin
  marks it alike when it is asked to, as plain maths do, and refuses it otherwise.
  The count of lost rows ends the clip before that step is saved (§12.6).
- **Rows by number.** Gate and up read each row from the inputs by its number,
  so no sorted copy of the rows is made. The places behind the last row hold
  the number of a real row, because a kernel reads past the end of an expert.
- **`engine/kernels/streams.py`** joins the write after one sublayer and the read
  before the next into one pass over the residual streams. Its plain twin is
  `streams_plain.py`. Three designs were timed on the worker Spark on 2027-01-01,
  without a clock cap, at about 2.5 GHz. The quickest at every size is `again`:
  10.9 ms for a pass at 540p, 20.3 ms at 540p with 25 frames and 25.5 ms at 720p
  with 6 seconds, against 172, 324 and 403 ms in plain torch. It makes the
  numbers from the streams within 7e-6 of FP64 where they have a size of 1 to 6,
  and 1 in 10,000 normed values differs from the plain twin. For that, each tile
  starts its own sum in the tensor cores and FP32 adds the tiles. The rounding
  inside the tensor cores leans one way, and one sum for a whole row was up to
  1.8e-4 off. The form of the mixing table (`rounds`, `softmax` or
  `softmax-rounds`) is a named setting of the recipe and has no default there,
  so each model has to name its own. For MAGI-2 tests with the real weights chose
  `softmax-rounds` (2027-01-01): the softmax of each row, then 20 rounds. The
  runs on the GPU above had tables of the form `rounds`. The pass takes a
  finished table, so the form changes neither its work nor its times. The small
  kernel that makes the tables was compared with its twin in Triton's
  interpreter only.
- **`engine/weights/`** reads from the drive with direct reads only and fills a
  fixed set of slots. A slot becomes free in one place, when the GPU events of
  every stream that used it have passed. Slots are registered memory unless
  someone asks for another kind. A kernel that reads its weights more than once
  refuses pinned slots, since the GPU's cache does not keep what it reads from
  there. A pass that reads every byte once may take them.
- **A clip's weights come in fills.** A fill is one layer and one run of
  neighbouring heads (`weights/fills.py`). A plan counts in parts, and a part is
  one piece of heads, so each model turns the parts of a plan into the heads of
  its fills in one place (`heads_of_fills` of MAGI-2). Each plane keeps the odd
  start that it has in the file, and no block of a slot serves two planes. `FillStream` in
  `weights/fill_stream.py` reads the fills ahead on one thread, in the order of
  the plan, clip after clip. A fill that stays is read once and needs a slot of
  its own beside those that the others take turns in. A file that changes while
  the model is open, a short file, a failed read, an order that cannot work and
  a wait past its limit each end the clip with one named error.
- **`StreamedBanks`** in `engine/models/magi2/source.py` is the weight source on
  top of it, for published 4-bit sets that the kernels can read in place. It
  lends one fill for a `with` block, as the planes that the kernels take and as
  single heads from the slow reader, and gives the slot back once, also after an
  error. What it cannot stream it refuses when it opens, by name. `AskedBanks`
  beside it reads each bank when it is asked for. It is slow, takes every format
  that has a reader, and is there for comparison. Both have the same identity.
  On a CPU, heads of several layers of the real set came out of the slots bit for
  bit as the slow reader gives them, and small clips gave equal steps with both.
  A19 runs the source alone on a GPU. On one Spark (2027-01-01), with 8 heads a
  fill and three slots, the 36 fills of a step came in 23.5 s, which is 5.55 GB/s.
  With 0.8 s of other work for each bank the clip waited for its first fill only.
  All 36 banks were equal to ordinary reads of the files. No job opens it yet.
- **`engine/link/nccl.py`** gathers rows and swaps heads over NCCL with unequal
  parts. It refuses an address that is not on the cable, and a watcher notices
  a rank that has died. `CableLink` in `engine/link/cable.py` is the `Link` over
  it. An exchange only starts, and its `wait` holds up the GPU's stream and never
  the host. Notes go over the store in which the ranks met, and each one carries
  the order of the exchanges so far. Ranks that started different ones refuse at
  the next note, because NCCL would pair them without an error. A lost rank ends
  the others; while the main thread hangs inside CUDA, another one is told. The
  tests run it over gloo on a CPU. On 2027-01-01 it ran over the cable between two
  GPUs, with the gathers and swaps of a clip, and every byte was right. A gather can
  go straight from each GPU to the other (`pairs`) or through NCCL's own gather of
  equal parts (`collective`). Both gave the same bytes. `pairs` was the quicker one
  and is used unless a caller names the other. Swaps go the same way with both.
- **`benchmark/engine/`** measures all of this on random numbers, behind a guard
  for memory, time, other GPU programs and a clock cap. It is no part of the
  installed package. Its [README](../benchmark/engine/README.md) has the order.

**One clip, one 4-bit form.** 4-bit weights with block scales have two forms:
unpacked before the products, whole or in small groups, or widened inside the
product kernel. A clip uses one of them from its first step to its last, on
every Spark. Both forms multiply the same weight values, but the compiler gives
the tensor cores the input columns in other groups of 16, and a sum rounds after
each group. So the two forms give different bytes. A clip that changed the form
on the way, or ran one on each Spark, would equal neither, and no comparison of
digests would hold for it. Codes with a level table do not have this limit:
their pass and their kernel must give equal bytes. Published files read in place
are summed in the same groups of 16 both ways, at any start, and a test on the
compiled code holds that. The rule of one form for a clip covers them too, since
another compiler could change it.

On a CPU the tests compile the kernels for the Spark's chip and run their code
in Triton's interpreter against the plain twins. That proves indices, masks and
sums. It says nothing about speed, about the rounding order of the GPU, or about
equal bytes on one and two Sparks. Those need a record from a GPU.

### 12.8 Weight formats

`src/dgx_monarch/engine/formats/` holds one card and one plain reader for each
way a published file stores a matrix. The readers are the slow, simple side: a
fast path for a format is compared with its reader. One thing loads a model
through them: `PublishedWeights` in `engine/models/magi2/published.py`. It
checks a whole set from its headers, then reads and unpacks each tensor when it
is asked for, and keeps none. The two sources in `source.py` stand on it: they
take the headers and the tensors by name from there. A job keeps what is no expert
bank, so it reads those tensors once. The kernels have fast paths for the three
layouts of 4-bit numbers with FP8 block scales (§12.7). Their tests compare every bit with
`nvfp4.py`, and A14 does so on a real file with scales in tiles. A fast path
cannot refuse a scale byte that is no number, as the reader does. It writes no
number there, but the clamps behind gate and up turn that into their limit, and
the clip is then wrong without an error. So the code that fills the slots looks
for the bytes 7F and FF as soon as a fill has arrived and before a kernel may
read it (`weights/scale_bytes.py`). It refuses the file by name, with the layer,
the part and the byte. Only the weight source knows which bytes of a fill are
scales, so it marks their ranges when it makes the fill. The look is on the CPU,
on the thread that reads, and once for each range while the file is open.

- **The bytes decide.** `registry.py` asks every reader, and exactly one must
  say yes from markers, names, types and shapes. The name of a file or a
  repository is never looked at.
- **A reading has to be proven.** A card says `REAL_BYTES` only with the date
  and the numbers of a run that compared the reading with the original weights.
  A format without that is refused, and so are an unknown one, an unclear one
  and a damaged file. There is no similar reader to fall back to and no setting
  that forces one; only the proof scripts may ask for an unproven reader.
- **The proof is of the format, not of every part.** At the fewest bits some
  sampled parts did not pass the acceptance rule. Their cards name them, and
  the readers still read them.
- **Every refusal is class P** (§5.9), raised in `formats/refusals.py`. The
  reader cannot tell the right weights from such a file, so no consent could
  make the result right. The text names what to use instead. Three of the
  seven have no caller yet: another version of a set, a missing file beside the
  weights, and a closed format. The code that opens a whole set
  (`engine/models/magi2/published_set.py`) refuses what is missing, doubled or
  of another shape, as damaged. It does not compare a set with the cards below,
  so it does not notice another version. The identity in a job's record comes
  from the headers too, and is the same for two versions with equal headers.
- **Which sets exist is knowledge of a model.** The cards of the published
  MAGI-2 sets are in `engine/models/magi2/weight_sets.py`, each pinned to one
  revision.

`benchmark/engine/formats/` fetches small pieces of published files and proves a
reading on them; its [README](../benchmark/engine/formats/README.md) is the
guide for a new format. A rule number such as S-FMT-6 in a card or a comment
names a rule of the project's own format notes, which are not in the repository.

---

## Appendix A: empirical design inputs

- Earlier measurements found cfg-parallel winning at or below about 1 MP and
  USP above about 1.5 MP (Krea2 and Chroma), so the `topology_table.py` rows
  that split by resolution switched at 1.2 MP. On 2026-10-14, after the 2026-10
  sequence parallel fixes, Campaign K measured cfg2 bit-identical to one GPU
  and faster than uly2 at every measured size of each new band: Chroma BF16,
  FP8 and INT8 from 1.2 to 1.64 MP (row 19), Qwen-Image FP8 from 1.2 to
  1.77 MP (row 68), Krea2 FP8 and BF16 from 1.2 to 2.36 MP (row 15), and
  Boogu FP8 and Anima BF16 below 1.2 MP (rows 79 and 47; since 2026-11-07
  these and Chroma's rows 20 and 19 take only a prompt pair whose text rows
  differ, and row 47 was withdrawn on 2026-11-10; since 2026-11-24 row 19 takes
  every FP8 pair again, and rows 20 and 79 take an equal pair of an MXFP8,
  NVFP4 or cast file). Each upper band
  ends at the largest size measured; the two lower bands follow rows 20 and 28
  and rest on one size, 1.05 MP. Krea2 INT8 cfg2 was exact but ran 0.97x to
  1.08x against uly2, so it kept Ulysses; LongCat cfg2 above 1.2 MP was not
  bit-identical, and Kandinsky5's image and video checkpoints share one
  family, so neither gained a row (BENCHMARKS.md).
- FLUX.3 Klein Base cfg2, measured by Campaign K's method on 2026-10-15 and
  2026-10-16 with the first Spark capped at 2100 MHz, beat uly2 at every size
  from 1024 to 1536 square and was exact when the prompt encoded past one
  80-row block. On a one-block prompt one GPU folds cond and uncond into one
  batch-2 call and cfg2 did not match it, so FLUX.3 has no cfg2 row
  (VALIDATION.md).
- MOSS-Image cfg2 refuses on the shipped graphs, whose Skip Layer Guidance
  runs the two passes as separate calls. With the skip off, measured on
  2026-10-21 with the first Spark capped at 2100 MHz, cfg2 was exact and
  faster than uly2 on a pair of different lengths at 1024 square, and read
  one-step NRMS 0.023 to 0.026 on a pair of equal length, so MOSS-Image has
  no cfg2 row (VALIDATION.md).
- Ideogram4 head_dim 256, FP8 pair on a latent of 128 by 128 cells (2048
  square): Ulysses2 matched DP2 at NRMS 0.000; Ring2 measured 0.102 against the
  0.100 limit (2026-08-11).
- Sage attention helps only fp8 with USP at high resolution (about 5-8% at
  1536 in the 2026-06 campaign) and loses on bf16 at 1024. Campaign K
  (2026-10-14) read the SAGE route 1 to 5 percent faster than Torch Flash
  uly2 on Krea2 and Chroma FP8, at 1-step NRMS 0.030 to 0.078 against one
  GPU, where Torch Flash uly2 was bit-identical.
- FSDP is a capacity tool, not a speed tool; NCCL_PROTO=LL can deadlock FSDP,
  so never set it.
- GB10 has GPUDirect RDMA off (`cuMemGdrSupport 0`), so NCCL stages through
  host memory. A two-rail all-reduce on the pair read 19.5 to 20.1 GiB/s at 1
  GiB and 10.4 to 11.4 at 16 MiB
  ([VALIDATION](VALIDATION.md#nccl-2-32-3-comparison)).
- On unified memory the page cache competes with GPU allocations, so doctor
  warns and suggests drop_caches. It takes shared memory out of that figure
  first: Linux counts resident slab weights inside `Cached`, and drop_caches
  frees none of them. ComfyUI's own planner also read free memory
  there; the pack corrects that reading in its actors and in the driver
  (§5.9, "ComfyUI in the driver reads the box as it is"), and doctor's
  `driver memory reading` row says which reading the running driver has, and
  whether it encodes a batch of images one image a call.
- Monarch bring-up failures map to preflight checks and troubleshooting entries.
- `scripts/setup_env.sh` documents the aarch64 torchaudio constraint, which
  applies only to ComfyUI before v0.38.0.

Measurement scope and limitations are recorded in [VALIDATION.md](VALIDATION.md).
